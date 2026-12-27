"""IRCoT baseline (Trivedi et al., 2023) with gpt-4o-mini and dense retrieval with text-embedding-3-small.

Step 0 retrieves k passages with the question. Then, up to four times, the LLM writes the next sentence of the
reasoning chain and that sentence retrieves k more passages. It stops when the sentence contains "answer is".
Variant A ranks passages by order of appearance; variant B by their highest similarity to the question or to
any sentence of the chain.

Run:    PYTHONPATH=src python experiments/baselines/ircot_baseline.py dense <split> ...
        PYTHONPATH=src python experiments/baselines/ircot_baseline.py ircot <split> --k 3 [--variants A,B] [--run-name <run>] [--threads 8] [--limit n]
Input:  the question set and the passage embeddings of <split>
Output: artifacts/wiki2/results_<run>.jsonl and aggregates_<run>.json, ircot_traces_<run>.jsonl (sentences and
        passages per step) and ircot_cost_<run>.json. LLM answers and embeddings are cached in ircot_cache.sqlite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
import assertrag.config  # noqa: E402
from openai import OpenAI  # noqa: E402
from assertrag.retrieval.fact_graph import (EMB_MODEL, DIM_EMB, EMB_SUFFIX, WIKI2_DIR,  # noqa: E402
                                                  _load_corpus, encode_texts)
from assertrag.eval.benchmarks import load_split, evaluate, show  # noqa: E402

LLM_MODEL = "gpt-4o-mini"
STEPS = 4
MAX_TOKENS = 120
# OpenAI list prices (USD per million tokens)
PRICE = {"gpt-4o-mini": (0.15, 0.60), "text-embedding-3-small": (0.02, 0.0)}
CACHE = WIKI2_DIR / "ircot_cache.sqlite"

# one-example prompt in the style of IRCoT; the example is a HotpotQA training question
INSTRUCTION = (
    "You answer multi-hop questions by reasoning step by step over the Wikipedia paragraphs provided, "
    "ONE sentence at a time. Given the paragraphs, the question Q and the reasoning written so far after A:, "
    "write ONLY the next sentence of the reasoning (do not repeat earlier sentences, do not write more than "
    "one sentence). When the final answer is known, write the sentence \"So the answer is: <answer>.\" "
    "If Q is a claim rather than a question, the answer is SUPPORTED or NOT_SUPPORTED.\n\n"
)
DEMO = (
    "Wikipedia Title: Arthur's Magazine\n"
    "Arthur's Magazine (1844–1846) was an American literary periodical published in Philadelphia in the "
    "19th century. Edited by T.S. Arthur, it featured work by Edgar A. Poe, J.H. Ingraham, Sarah Josepha Hale, "
    "Thomas G. Spear, and others. In May 1846 it was merged into \"Godey's Lady's Book\".\n\n"
    "Wikipedia Title: First for Women\n"
    "First for Women is a woman's magazine published by Bauer Media Group in the USA. The magazine was started "
    "in 1989. It is based in Englewood Cliffs, New Jersey. In 2011 the circulation of the magazine was "
    "1,310,696 copies.\n\n"
    "Q: Which magazine was started first Arthur's Magazine or First for Women?\n"
    "A: Arthur's Magazine was started in 1844. First for Women was started in 1989. So Arthur's Magazine was "
    "started first. So the answer is: Arthur's Magazine.\n\n"
)

_ABBREV = ("Mr.", "Mrs.", "Ms.", "Dr.", "St.", "Jr.", "Sr.", "No.", "vs.", "U.S.", "Inc.", "Ltd.", "Co.")


def first_sentence(passage_text: str, earlier: str) -> str:
    """First new sentence of the generation."""
    t = passage_text.strip()
    t = re.sub(r"^(A:|Answer:)\s*", "", t)
    if earlier and t.startswith(earlier.strip()):
        t = t[len(earlier.strip()):].strip()
    t = t.split("\n")[0].strip()
    # cut at the first end of sentence
    for m in re.finditer(r"[.!?](?=\s+[\"'(A-Z])", t):
        end_pos = m.end()
        head = t[:end_pos]
        if any(head.endswith(a) for a in _ABBREV):
            continue
        return head.strip()
    return t


class Cache:
    def __init__(self, fpath: Path):
        self.con = sqlite3.connect(fpath, timeout=120, check_same_thread=False)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("CREATE TABLE IF NOT EXISTS llm (k TEXT PRIMARY KEY, r TEXT, pt INT, ct INT)")
        self.con.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB, t INT)")
        self.con.commit()
        self.lock = threading.Lock()

    @staticmethod
    def ckey(model_id: str, passage_text: str) -> str:
        return hashlib.sha256((model_id + "\x00" + passage_text).encode()).hexdigest()

    def llm_get(self, k):
        with self.lock:
            return self.con.execute("SELECT r, pt, ct FROM llm WHERE k=?", (k,)).fetchone()

    def llm_put(self, k, r, pt, ct):
        with self.lock:
            self.con.execute("INSERT OR REPLACE INTO llm VALUES (?,?,?,?)", (k, r, pt, ct)); self.con.commit()

    def emb_get(self, k):
        with self.lock:
            f = self.con.execute("SELECT v, t FROM emb WHERE k=?", (k,)).fetchone()
        return (np.frombuffer(f[0], dtype=np.float32), f[1]) if f else None

    def emb_put(self, k, v: np.ndarray, t: int):
        with self.lock:
            self.con.execute("INSERT OR REPLACE INTO emb VALUES (?,?,?)", (k, v.astype(np.float32).tobytes(), t)); self.con.commit()


class CallCounter:
    def __init__(self):
        self.lock = threading.Lock()
        self.d = {"llm_calls": 0, "llm_cache": 0, "pt": 0, "ct": 0, "pt_cache": 0, "ct_cache": 0,
                  "emb_calls": 0, "emb_cache": 0, "emb_tokens": 0, "emb_tokens_cache": 0}

    def add_counts(self, **kw):
        with self.lock:
            for k, v in kw.items():
                self.d[k] += v

    def cost(self, model_id=LLM_MODEL) -> dict:
        pi, po = PRICE[model_id]; pe = PRICE[EMB_MODEL][0] if EMB_MODEL in PRICE else 0.02
        paid = (self.d["pt"] * pi + self.d["ct"] * po + self.d["emb_tokens"] * pe) / 1e6
        total = ((self.d["pt"] + self.d["pt_cache"]) * pi + (self.d["ct"] + self.d["ct_cache"]) * po
                 + (self.d["emb_tokens"] + self.d["emb_tokens_cache"]) * pe) / 1e6
        return {**self.d, "usd_paid_now": round(paid, 4), "usd_equivalent_uncached": round(total, 4)}


class DenseIndex:
    """Dense index of a split: passage matrix and a cached question encoder."""

    def __init__(self, split: str, client: OpenAI, cache: Cache, tally: CallCounter):
        self.client, self.cache, self.tally = client, cache, tally
        corpus = _load_corpus(split)
        self.ids = [c["title"] for c in corpus]
        self.text_list = {c["title"]: c["text"] for c in corpus}
        self.base_title = {c["title"]: c.get("base_title", c["title"]) for c in corpus}
        fpath = WIKI2_DIR / f"emb_chunks_{split}{EMB_SUFFIX}.npz"
        if not fpath.exists():
            raise SystemExit(f"missing {fpath} (corpus embeddings); create it with dense_retrieval.py")
        d = np.load(fpath, allow_pickle=False)
        assert list(d["ids"]) == self.ids, "emb_chunks not aligned with the corpus"
        M = d["mat"].astype(np.float32)
        self.M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)

    def embed(self, passage_text: str) -> np.ndarray:
        k = Cache.ckey(EMB_MODEL, passage_text)
        hit = self.cache.emb_get(k)
        if hit is not None:
            self.tally.add_counts(emb_cache=1, emb_tokens_cache=hit[1])
            return hit[0]
        r = self.client.embeddings.create(input=[passage_text], model=EMB_MODEL)
        v = np.array(r.data[0].embedding, dtype=np.float32)
        v /= max(np.linalg.norm(v), 1e-9)
        t = int(getattr(r.usage, "prompt_tokens", 0) or 0)
        self.cache.emb_put(k, v, t)
        self.tally.add_counts(emb_calls=1, emb_tokens=t)
        return v

    def embed_batch(self, text_list: list[str], batch: int = 256) -> list[np.ndarray]:
        """Embed texts in batches; only texts not in the cache go to the API."""
        out: list[np.ndarray | None] = [None] * len(text_list)
        missing = []
        for i, t in enumerate(text_list):
            hit = self.cache.emb_get(Cache.ckey(EMB_MODEL, t))
            if hit is not None:
                out[i] = hit[0]; self.tally.add_counts(emb_cache=1, emb_tokens_cache=hit[1])
            else:
                missing.append(i)
        for a in range(0, len(missing), batch):
            ids = missing[a:a + batch]
            r = self.client.embeddings.create(input=[text_list[i] for i in ids], model=EMB_MODEL)
            t_tot = int(getattr(r.usage, "prompt_tokens", 0) or 0)
            for j, dat in zip(ids, r.data):
                v = np.array(dat.embedding, dtype=np.float32); v /= max(np.linalg.norm(v), 1e-9)
                self.cache.emb_put(Cache.ckey(EMB_MODEL, text_list[j]), v, t_tot // max(len(ids), 1))
                out[j] = v
            self.tally.add_counts(emb_calls=len(ids), emb_tokens=t_tot)
        return out  # type: ignore[return-value]

    def retrieve_titles(self, v: np.ndarray, k: int) -> list[str]:
        s = self.M @ v
        return [self.ids[j] for j in np.argsort(-s)[:k]]


def call_llm(client: OpenAI, cache: Cache, tally: CallCounter, prompt: str, model_id: str = LLM_MODEL) -> str:
    k = Cache.ckey(model_id, prompt)
    hit = cache.llm_get(k)
    if hit:
        tally.add_counts(llm_cache=1, pt_cache=hit[1] or 0, ct_cache=hit[2] or 0)
        return hit[0]
    for attempt in range(5):
        try:
            r = client.chat.completions.create(model=model_id, temperature=0.0, max_tokens=MAX_TOKENS,
                                               messages=[{"role": "user", "content": prompt}])
            break
        except Exception as e:  # retry with a wait
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
            print(f"  retry {attempt + 1}: {type(e).__name__}", file=sys.stderr, flush=True)
    raw = r.choices[0].message.content or ""
    pt, ct = int(r.usage.prompt_tokens), int(r.usage.completion_tokens)
    cache.llm_put(k, raw, pt, ct)
    tally.add_counts(llm_calls=1, pt=pt, ct=ct)
    return raw


def prompt_ircot(idx: DenseIndex, qtext: str, passages: list[str], chain: list[str]) -> str:
    paragraphs = "".join(f"Wikipedia Title: {idx.base_title[t]}\n{idx.text_list[t].strip()}\n\n" for t in passages)
    a = (" " + " ".join(chain)) if chain else ""
    return f"{INSTRUCTION}{DEMO}{paragraphs}Q: {qtext}\nA:{a}"


def ircot_question(idx: DenseIndex, client: OpenAI, cache: Cache, tally: CallCounter, q: dict, k: int,
                   steps: int = STEPS) -> dict:
    qtext = q["question"]
    vq = idx.embed(qtext)
    accumulated: list[str] = []
    by_step = []
    vectors = [vq]
    new_ones = idx.retrieve_titles(vq, k)
    accumulated.extend(t for t in new_ones if t not in accumulated)
    by_step.append({"is_query": qtext, "top": new_ones})
    chain: list[str] = []
    stop_reason = "steps"
    for step in range(steps):
        raw = call_llm(client, cache, tally, prompt_ircot(idx, qtext, accumulated, chain))
        sentence = first_sentence(raw, " ".join(chain))
        if not sentence:
            stop_reason = "empty"
            break
        chain.append(sentence)
        vf = idx.embed(sentence)
        vectors.append(vf)
        new_ones = idx.retrieve_titles(vf, k)
        for t in new_ones:
            if t not in accumulated:
                accumulated.append(t)
        by_step.append({"is_query": sentence, "top": new_ones, "raw": raw})
        if "answer is" in sentence.lower():
            stop_reason = "answered"
            break
    # variant B: highest cosine with the question or any sentence of the chain
    Q = np.stack(vectors)
    pos = {t: i for i, t in enumerate(idx.ids)}
    sim = Q @ idx.M[[pos[t] for t in accumulated]].T
    points = sim.max(axis=0)
    order_b = [accumulated[i] for i in np.argsort(-points, kind="stable")]
    # fill for @10/@20: dense order of the question
    padding = [t for t in idx.retrieve_titles(vq, 20 + len(accumulated)) if t not in accumulated]
    return {"_id": q["_id"], "qtext": qtext, "k": k, "chain": chain, "stop_reason": stop_reason,
            "n_calls": len(chain), "steps": by_step, "accumulated": accumulated,
            "A": (accumulated + padding)[:20], "B": (order_b + padding)[:20],
            "score_B": [round(float(x), 4) for x in np.sort(points)[::-1]]}


def run_dense(splits: list[str]) -> None:
    client = OpenAI(); cache = Cache(CACHE); tally = CallCounter()
    for split in splits:
        questions, _ = load_split(split)
        idx = DenseIndex(split, client, cache, tally)
        vecs = idx.embed_batch([q["question"] for q in questions])
        rank = {q["question"]: idx.retrieve_titles(v, 20) for q, v in zip(questions, vecs)}
        run_name = f"dense_only_te3small_{split}"
        already_there = (WIKI2_DIR / f"results_{run_name}.jsonl").exists()
        a = evaluate(lambda qq, k: rank[qq][:k], questions, run_name=run_name, save=not already_there)
        print(f"{split:>18} dense retrieval te3-small n={a['n']}: R@2 {100*a['recall@2']:.1f}  R@5 {100*a['recall@5']:.1f}  "
              f"FC@2 {100*a['full_chain@2']:.1f}  FC@5 {100*a['full_chain@5']:.1f}  FC@10 {100*a['full_chain@10']:.1f}  "
              f"R@20 {100*a['recall@20']:.1f}  -> {'compared with the existing one' if already_there else 'WRITTEN ' + run_name}", flush=True)
        if already_there:
            ref = json.load(open(WIKI2_DIR / f"aggregates_{run_name}.json"))
            print(f"{'':>18} existing file: R@5 {100*ref['recall@5']:.1f}  FC@5 {100*ref['full_chain@5']:.1f}", flush=True)
    print("cost", json.dumps(tally.cost()))


def run_ircot(split: str, k: int, variants: list[str], run_name: str | None, threads: int, limit: int,
                 steps: int) -> None:
    client = OpenAI(); cache = Cache(CACHE); tally = CallCounter()
    questions, _ = load_split(split)
    if limit:
        questions = questions[:limit]
    idx = DenseIndex(split, client, cache, tally)
    t0 = time.time()
    fact = [0]
    lock = threading.Lock()

    def task(q):
        r = ircot_question(idx, client, cache, tally, q, k, steps)
        with lock:
            fact[0] += 1
            if fact[0] % 50 == 0:
                c = tally.cost()
                print(f"  {fact[0]}/{len(questions)}  {time.time()-t0:5.0f} s  new calls {c['llm_calls']}  "
                      f"cache {c['llm_cache']}  USD paid {c['usd_paid_now']:.3f}", flush=True)
        return r

    with ThreadPoolExecutor(max_workers=threads) as ex:
        traces = list(ex.map(task, questions))
    dur = time.time() - t0
    base_label = run_name or f"ircot_k{k}{{v}}_{split}"
    names = {}
    for v in variants:
        n = base_label if (run_name and len(variants) == 1) else (run_name + f"_{v}" if run_name else base_label.format(v=v))
        names[v] = n
        rank = {t["qtext"]: t[v] for t in traces}
        a = evaluate(lambda qq, kk: rank[qq][:kk], questions, run_name=n, save=not limit)
        show(a)
    if not limit:
        with open(WIKI2_DIR / f"ircot_traces_{names[variants[0]] if len(variants) == 1 else base_label.format(v='')}.jsonl",
                  "w", encoding="utf-8") as f:
            for t in traces:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
    c = tally.cost()
    summary = {"split": split, "k": k, "steps": steps, "model_id": LLM_MODEL, "encoder": EMB_MODEL, "n": len(questions),
               "seconds": round(dur, 1), "calls_per_question": round(float(np.mean([t["n_calls"] for t in traces])), 3),
               "mean_accumulated_passages": round(float(np.mean([len(t["accumulated"]) for t in traces])), 2),
               "stop_reasons": {p: sum(t["stop_reason"] == p for t in traces) for p in ("answered", "steps", "empty")},
               "cost": c, "names": names}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if not limit:
        n0 = names[variants[0]] if len(variants) == 1 else base_label.format(v="")
        json.dump(summary, open(WIKI2_DIR / f"ircot_cost_{n0}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["dense", "ircot"])
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--variants", default="A,B")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "dense":
        run_dense(args.splits)
    else:
        for split in args.splits:
            run_ircot(split, args.k, args.variants.split(","), args.run_name, args.threads, args.limit, args.steps)


if __name__ == "__main__":
    main()
