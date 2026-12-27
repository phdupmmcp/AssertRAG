"""Reader over saved rankings: answer scores comparable with HippoRAG 2 and CatRAG.

The reader sees the first five passages, with HippoRAG 2's prompt. EM and F1 use the MRQA normalization.
JSR is 1 when the chain is complete at five and the answer contains the gold answer.

Run:    python -m assertrag.eval.answer_reader <run> [--split S] [--reader <model>] [--k 5] [--n N] [--vs <run>]
Input:  artifacts/wiki2/results_<run>.jsonl
Output: artifacts/wiki2/reader_<run>__<reader>.jsonl (per question) and aggregates_reader_<run>__<reader>.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sqlite3
import string
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from ..config import ROOT
from .benchmarks import WIKI2_DIR, load_split

load_dotenv(ROOT / ".env")
_TEMPLATE = ROOT / "HippoRAG" / "src" / "hipporag" / "prompts" / "templates" / "rag_qa_musique.py"


def _hipporag_template() -> list[dict]:
    spec = importlib.util.spec_from_file_location("rag_qa_musique", _TEMPLATE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.prompt_template


_VERIF_SYSTEM = (
    "You are a scientific claim verifier. Given a claim and retrieved abstracts, decide whether the "
    "abstracts SUPPORT the claim, CONTRADICT it, or give NOT ENOUGH INFO. Reason briefly after "
    "\"Thought: \" and conclude with \"Answer: \" followed by exactly one label: SUPPORT, CONTRADICT or NOT_ENOUGH_INFO."
)


def _verification_template() -> list[dict]:
    """Verification prompt (SciFact, HoVer): same format as the QA prompt, a label instead of a span."""
    return [{"role": "system", "content": _VERIF_SYSTEM},
            {"role": "user", "content": "${prompt_user}"}]


def normalize_answer(s: str) -> str:
    """MRQA / SQuAD answer normalization."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def answer_f1(gold: str, pred: str) -> float:
    g, p = normalize_answer(gold).split(), normalize_answer(pred).split()
    common = sum((Counter(g) & Counter(p)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def _api_client(reader: str) -> tuple[OpenAI, str]:
    """API client by model prefix: groq/, openrouter/, deepseek-; no prefix = OpenAI."""
    if reader.startswith("groq/"):
        return OpenAI(base_url="https://api.groq.com/openai/v1",
                      api_key=os.environ["GROQ_API_KEY"]), reader.split("/", 1)[1]
    if reader.startswith("openrouter/"):
        ckey = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("PENROUTER_API_KEY")
        if not ckey:
            raise RuntimeError("OPENROUTER_API_KEY missing in .env")
        return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=ckey), reader.split("/", 1)[1]
    if reader.startswith("deepseek"):
        return OpenAI(base_url="https://api.deepseek.com",
                      api_key=os.environ["DEEPSEEK_API_KEY"]), reader
    return OpenAI(), reader


class Reader:
    def __init__(self, reader: str, k: int = 5, task: str = "qa"):
        self.reader, self.k, self.task = reader, k, task
        self.cli, self.model_tag = _api_client(reader)
        self.template = _hipporag_template() if task == "qa" else _verification_template()
        self.cache = sqlite3.connect(WIKI2_DIR / "reader_cache.sqlite", timeout=120)
        self.cache.execute("CREATE TABLE IF NOT EXISTS llm (k TEXT PRIMARY KEY, r TEXT)")
        self.n_calls = 0

    def msgs(self, qtext: str, passages: list[tuple[str, str]]) -> list[dict]:
        if self.task == "verification":
            prompt_user = "".join(f"Abstract Title: {t}\n{x}\n\n" for t, x in passages)
            prompt_user += "Claim: " + qtext + "\nThought: "
        else:
            prompt_user = "".join(f"Wikipedia Title: {t}\n{x}\n\n" for t, x in passages)
            prompt_user += "Question: " + qtext + "\nThought: "
        return [{"role": m["role"], "content": m["content"].replace("${prompt_user}", prompt_user)}
                for m in self.template]

    def _llm(self, msgs: list[dict]) -> str:
        k = hashlib.sha256((self.reader + "\x00" + json.dumps(msgs, ensure_ascii=False)).encode()).hexdigest()
        record = self.cache.execute("SELECT r FROM llm WHERE k=?", (k,)).fetchone()
        if record:
            return record[0]
        self.n_calls += 1
        for attempt in range(7):
            try:
                r = self.cli.chat.completions.create(model=self.model_tag, temperature=0.0,
                                                     max_tokens=512, messages=msgs)
                raw = r.choices[0].message.content or ""
                break
            except Exception as e:                       # rate limits
                wait = min(60, 4 * 2 ** attempt)
                print(f"  [llm] {type(e).__name__}: retry in {wait}s", file=sys.stderr, flush=True)
                time.sleep(wait)
        else:
            raise RuntimeError("the reader did not answer after 7 attempts")
        self.cache.execute("INSERT OR REPLACE INTO llm VALUES (?,?)", (k, raw))
        self.cache.commit()
        return raw

    def answer_question(self, qtext: str, passages: list[tuple[str, str]]) -> tuple[str, str]:
        raw = self._llm(self.msgs(qtext, passages))
        pred = raw.split("Answer:")[1].strip() if "Answer:" in raw else raw.strip()
        return pred.rstrip("."), raw


def _ci(x: np.ndarray, B: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [round(100 * float(np.percentile(b, 2.5)), 1), round(100 * float(np.percentile(b, 97.5)), 1)]


def infer_split(run_name: str) -> str:
    base = ("hotpot_benchmark" if "hotpot" in run_name else "musique_benchmark" if "musique" in run_name
            else "scifact_benchmark" if "scifact" in run_name else "hover_benchmark" if "hover" in run_name
            else "benchmark")
    return base.replace("benchmark", "probe") if "probe" in run_name else base


def _verdict_label(pred: str) -> str:
    p = pred.upper().replace(" ", "_")
    for et in ("NOT_ENOUGH_INFO", "CONTRADICT", "SUPPORT"):
        if et in p or (et == "CONTRADICT" and "REFUTE" in p) or (et == "SUPPORT" and "SUPPORTS" in p):
            return et
    return "NOT_ENOUGH_INFO"


def run_system(run_name: str, split: str | None, reader: str, k: int, n: int | None,
           task: str = "qa") -> dict:
    split = split or infer_split(run_name)
    questions, corpus = load_split(split)
    text_list = {c["title"]: c["text"] for c in corpus}
    rows = {}
    for l in open(WIKI2_DIR / f"results_{run_name}.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l); rows[r["_id"]] = r
    questions = [q for q in questions if q["_id"] in rows][: n or None]
    L = Reader(reader, k, task)
    label = reader.replace("/", "_") + (f"_k{k}" if k != 5 else "")
    output = WIKI2_DIR / f"reader_{run_name}__{label}.jsonl"
    regs, t0 = [], time.time()
    for i, q in enumerate(questions, 1):
        r = rows[q["_id"]]
        passages = [(t, text_list.get(t, "")) for t in r["top"][:k]]
        pred, raw = L.answer_question(q["question"], passages)
        gold_answers = [q["answer"]] + list(q.get("answer_aliases", []) or [])
        if task == "verification":
            # label accuracy; em = f1 = contains = correct
            pred = _verdict_label(pred)
            em = f1 = contains = float(pred == q["answer"].upper())
        else:
            em = max(float(normalize_answer(o) == normalize_answer(pred)) for o in gold_answers)
            f1 = max(answer_f1(o, pred) for o in gold_answers)
            contains = max(float(normalize_answer(o) in normalize_answer(pred)) for o in gold_answers)
        fc5 = float(r.get("full_chain@5", 0.0))
        regs.append({"_id": q["_id"], "type": q.get("type"), "qtext": q["question"], "gold": gold_answers[0],
                     "prediction": pred, "em": em, "f1": f1, "contains": contains, "fc5": fc5,
                     "jsr": float(fc5 == 1.0 and contains == 1.0), "jsr_em": float(fc5 == 1.0 and em == 1.0),
                     "r5": float(r.get("recall@5", 0.0))})
        if i % 100 == 0:
            print(f"  {i}/{len(questions)} · EM {100*np.mean([x['em'] for x in regs]):.1f} · F1 {100*np.mean([x['f1'] for x in regs]):.1f} · uncached {L.n_calls} · {round(time.time()-t0)}s", flush=True)
    if n is None:
        with open(output, "w", encoding="utf-8") as f:
            for x in regs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    M = {m: np.array([x[m] for x in regs]) for m in ("em", "f1", "contains", "fc5", "jsr", "jsr_em")}
    agg = {"run_name": run_name, "split": split, "reader": reader, "k": k, "n": len(regs), "task": task,
           "uncached": L.n_calls, "seconds": round(time.time() - t0)}
    for m, v in M.items():
        agg[m] = round(100 * float(v.mean()), 1)
        agg[m + "_ci"] = _ci(v)
    by_type = defaultdict(list)
    for x in regs:
        by_type[x["type"]].append(x)
    agg["by_type"] = {t: {"n": len(xs), **{m: round(100 * float(np.mean([x[m] for x in xs])), 1) for m in ("em", "f1", "jsr")}}
                       for t, xs in by_type.items()}
    if n is None:
        json.dump(agg, open(WIKI2_DIR / f"aggregates_reader_{run_name}__{label}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k_: v for k_, v in agg.items() if k_ != "by_type"}, ensure_ascii=False), flush=True)
    print("by type:", json.dumps(agg["by_type"], ensure_ascii=False), flush=True)
    return agg


def paired(a: str, b: str, reader: str, k: int = 5) -> None:
    """Paired differences in EM, F1 and JSR between two runs, with bootstrap intervals."""
    label = reader.replace("/", "_") + (f"_k{k}" if k != 5 else "")
    def load_index(run_name):
        return {json.loads(l)["_id"]: json.loads(l) for l in open(WIKI2_DIR / f"reader_{run_name}__{label}.jsonl", encoding="utf-8") if l.strip()}
    A, Bd = load_index(a), load_index(b)
    ids = [i for i in A if i in Bd]
    print(f"\n=== paired reader: {a} - {b} ({reader}; n={len(ids)}) ===")
    for m in ("em", "f1", "contains", "jsr", "jsr_em"):
        d = np.array([A[i][m] - Bd[i][m] for i in ids])
        ci = _ci(d)
        wins, loses = int((d > 0).sum()), int((d < 0).sum())
        print(f"  {m:9s} {100*d.mean():+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]  wins {wins} / loses {loses}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_name", help="name of results_<name>.jsonl")
    ap.add_argument("--split", default=None)
    ap.add_argument("--reader", default="groq/llama-3.3-70b-versatile")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n", type=int, default=None, help="test with the first n (nothing is saved)")
    ap.add_argument("--vs", default=None, help="another run already read with the same reader: paired comparison")
    ap.add_argument("--task", choices=["qa", "verification"], default=None,
                    help="verification = SUPPORT/CONTRADICT label (SciFact, HoVer); qa by default, "
                         "or verification if the name contains scifact/hover")
    args = ap.parse_args()
    task = args.task or ("verification" if any(s in args.run_name for s in ("scifact", "hover")) else "qa")
    run_system(args.run_name, args.split, args.reader, args.k, args.n, task)
    if args.vs:
        paired(args.run_name, args.vs, args.reader, args.k)


if __name__ == "__main__":
    main()
