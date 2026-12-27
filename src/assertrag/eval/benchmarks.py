"""Question sets, corpora and metrics.

Retrieval is open, against the whole corpus of each benchmark. Gold passages are the titles of the supporting
facts. Metrics, on passage titles:
  recall@k      fraction of gold passages among the first k
  full_chain@k  1 if all gold passages are among the first k, else 0
Both are reported overall and by question type, with a 95% bootstrap interval.

Splits: 'benchmark' is the test set (1,000 questions); 'probe' is the development probe, drawn from labelled
questions outside the test set, with its own small corpus. Prefixes: none = 2WikiMultihopQA, 'hotpot_',
'musique_', 'hover_', 'scifact_'.

Run:    python -m assertrag.eval.benchmarks --make-splits
        python -m assertrag.eval.benchmarks --bm25 <split> [--k 2 5 10 20]
Use:    evaluate(retrieve_titles, questions, run_name=<run>), where retrieve_titles(query, k) returns a ranked list of titles
Output: artifacts/wiki2/results_<run>.jsonl (per question) and aggregates_<run>.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict

import numpy as np

from ..config import ARTIFACTS_DIR, ROOT, DATA_DIR

_DS = ROOT / "HippoRAG" / "reproduce" / "dataset"
# benchmarks: the subsets released with HippoRAG 2; labelled source for the probe; prefix of the split names
DATASETS = {
    "2wiki": {"subset": _DS / "2wikimultihopqa.json", "corpus": _DS / "2wikimultihopqa_corpus.json",
              "labelled": DATA_DIR / "2wiki" / "train.json", "file_prefix": ""},
    "hotpot": {"subset": _DS / "hotpotqa.json", "corpus": _DS / "hotpotqa_corpus.json",
               "labelled": DATA_DIR / "hotpotqa" / "hotpot_train_v1.1.json", "file_prefix": "hotpot_"},
    "musique": {"subset": _DS / "musique.json", "corpus": _DS / "musique_corpus.json",
                "labelled": DATA_DIR / "musique" / "musique_ans_v1.0_train.jsonl", "file_prefix": "musique_"},
    # HoVer (subset prepared by CatRAG): the probe is drawn from its 1,000 claims and the rest is the test set
    # SciFact: files written by experiments/checks/prepare_scifact.py
    "scifact": {"subset": ARTIFACTS_DIR / "wiki2" / "scifact_benchmark.json",
                "corpus": ARTIFACTS_DIR / "wiki2" / "scifact_corpus.json",
                "labelled": None, "file_prefix": "scifact_"},
    "hover": {"subset": ROOT / "CatRAG" / "reproduce" / "dataset" / "hover.json",
              "corpus": ROOT / "CatRAG" / "reproduce" / "dataset" / "hover_corpus.json",
              "labelled": None, "file_prefix": "hover_"},
}
SUBSET_PATH = DATASETS["2wiki"]["subset"]
CORPUS_PATH = DATASETS["2wiki"]["corpus"]
DEV_LABELLED_PATH = DATASETS["2wiki"]["labelled"]
WIKI2_DIR = ARTIFACTS_DIR / "wiki2"

DEFAULT_KS = (2, 5, 10, 20)
N_BOOTSTRAP = 2000
SEED = 13

# question types grouped by hop structure, per benchmark
HOP_STRUCTURE = {
    "A no bridge":    ("comparison",),
    "B single bridge": ("compositional", "inference"),
    "C double bridge":  ("bridge_comparison",),
}
STRUCTURES = {
    "2wiki": HOP_STRUCTURE,
    "hotpot": {"A no bridge": ("comparison",), "B single bridge": ("bridge",)},
    "musique": {"2 hops": ("2hop",), "3 hops": ("3hop",), "4 hops": ("4hop",)},
    "hover": {"3 hops": ("3hop",), "4 hops": ("4hop",)},
}


# --- loading

def dataset_of(split: str) -> str:
    """Benchmark of a split name."""
    for run_name, d in DATASETS.items():
        if d["file_prefix"] and split.startswith(d["file_prefix"]):
            return run_name
    return "2wiki"


def base_title(chunk_id: str) -> str:
    """Original title of a passage identifier (drops the suffix ' [k]')."""
    return re.sub(r" \[\d+\]$", "", chunk_id)


def disambiguate_titles(corpus: list[dict]) -> list[dict]:
    """Give each passage a unique identifier: repeated titles (MuSiQue) get the suffix ' [k]'."""
    count = Counter(c["title"] for c in corpus)
    if not count or max(count.values()) == 1:
        return corpus
    seen: Counter = Counter()
    out = []
    for c in corpus:
        if count[c["title"]] > 1:
            c = dict(c)
            seen[c["title"]] += 1
            c["base_title"] = c["title"]
            c["title"] = f"{c['title']} [{seen[c['title']]}]"
        out.append(c)
    return out


def normalize_text(q: dict, dataset: str, passage_map: dict | None = None) -> dict:
    """Bring a question to the common schema: _id, question, answer, type, supporting_facts."""
    if dataset == "musique":
        q = dict(q)
        q["_id"] = q.get("_id") or q["id"]
        q["type"] = f"{len(q.get('question_decomposition', []))}hop"
        mp = passage_map or {}
        q["supporting_facts"] = [[mp.get((p["title"], p.get("paragraph_text", "")), p["title"]), p.get("idx", i)]
                                 for i, p in enumerate(q["paragraphs"]) if p.get("is_supporting")]
    elif dataset == "hover":
        # HoVer: the claim is the query; the type is the number of hops
        q = dict(q)
        q["_id"] = q.get("_id") or q["hover_id"]
        q["question"] = q.get("question") or q["claim"]
        q["answer"] = q.get("answer") or q.get("label", "")
        q["type"] = f"{q['num_hops']}hop"
    return q


def load_benchmark(dataset: str = "2wiki") -> tuple[list[dict], list[dict]]:
    d = DATASETS[dataset]
    corpus = disambiguate_titles(json.loads(d["corpus"].read_text(encoding="utf-8")))
    mapping = {(c.get("base_title", c["title"]), c["text"]): c["title"] for c in corpus}
    questions = [normalize_text(q, dataset, mapping) for q in json.loads(d["subset"].read_text(encoding="utf-8"))]
    reserved = WIKI2_DIR / f"{d['file_prefix']}test_ids.json"      # hover: test = 1,000 minus the probe
    if reserved.exists():
        ids = set(json.loads(reserved.read_text(encoding="utf-8")))
        questions = [q for q in questions if q["_id"] in ids]
    return questions, corpus


def load_probe(dataset: str = "2wiki") -> tuple[list[dict], list[dict]]:
    pre = DATASETS[dataset]["file_prefix"]
    questions = json.loads((WIKI2_DIR / f"{pre}probe_questions.json").read_text(encoding="utf-8"))
    corpus = disambiguate_titles(json.loads((WIKI2_DIR / f"{pre}probe_corpus.json").read_text(encoding="utf-8")))
    return questions, corpus


def load_split(split: str) -> tuple[list[dict], list[dict]]:
    """Load the questions and the corpus of a split."""
    ds = dataset_of(split)
    return load_probe(ds) if split.endswith("probe") else load_benchmark(ds)


def corpus_file(split: str):
    """Corpus file of a split."""
    if split.endswith("probe"):
        return WIKI2_DIR / f"{split}_corpus.json"
    return DATASETS[dataset_of(split)]["corpus"]


def gold_titles(qtext: dict) -> set[str]:
    return {t for t, _ in qtext["supporting_facts"]}


# --- splits

def _labelled_candidates(dataset: str, ids_benchmark: set[str]) -> list[dict]:
    """Labelled questions outside the test set, in the common schema."""
    fpath = DATASETS[dataset]["labelled"]
    if dataset == "musique":
        raw_rows = [json.loads(l) for l in open(fpath, encoding="utf-8")]
    elif dataset == "hotpot" and not fpath.exists():
        raw_rows = _hotpot_from_parquet(fpath.parent)
    else:
        raw_rows = json.loads(fpath.read_text(encoding="utf-8"))
    out = []
    for q in raw_rows:
        q = normalize_text(q, dataset)
        if q["_id"] in ids_benchmark or not q.get("answer"):
            continue
        if dataset == "hotpot" and q.get("level") != "hard":
            continue
        if dataset == "musique" and not q.get("answerable", True):
            continue
        out.append(q)
    return out


def _hotpot_from_parquet(folder) -> list[dict]:
    """Read the HotpotQA training file from parquet and convert it to the original schema."""
    import pyarrow.parquet as pq
    files = sorted(folder.glob("train-*.parquet"))
    if not files:
        raise FileNotFoundError(f"neither JSON nor parquet of the HotpotQA training set in {folder}")
    out = []
    for f in files:
        t = pq.read_table(f).to_pylist()
        for r in t:
            sf, cx = r["supporting_facts"], r["context"]
            out.append({"_id": r["id"], "question": r["question"], "answer": r["answer"],
                        "type": r["type"], "level": r["level"],
                        "supporting_facts": [[a, b] for a, b in zip(sf["title"], sf["sent_id"])],
                        "context": [[a, list(b)] for a, b in zip(cx["title"], cx["sentences"])]})
    return out


def _mini_corpus(probe: list[dict], dataset: str) -> dict[str, str]:
    """Union of the contexts of the questions, without repeated titles."""
    mini: dict[str, str] = {}
    for q in probe:
        if dataset == "musique":
            for p in q["paragraphs"]:
                mini.setdefault(p["title"], p["paragraph_text"])
        else:
            for title, sentences in q["context"]:
                mini.setdefault(title, " ".join(sentences))
    return mini


def make_splits(n_per_type: int = 50, seed: int = SEED, dataset: str = "2wiki") -> None:
    """Draw the probe, stratified by question type, and write it with its corpus."""
    WIKI2_DIR.mkdir(parents=True, exist_ok=True)
    pre = DATASETS[dataset]["file_prefix"]
    benchmark, corpus = load_benchmark(dataset)
    ids_benchmark = {q["_id"] for q in benchmark}
    if DATASETS[dataset]["labelled"] is None:
        # no external source (HoVer): the probe comes from the subset itself and the rest is kept as test
        candidate_set = list(benchmark)
    else:
        candidate_set = _labelled_candidates(dataset, ids_benchmark)

    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for q in sorted(candidate_set, key=lambda x: x["_id"]):
        by_type[q["type"]].append(q)
    probe: list[dict] = []
    for kind in sorted(by_type):
        probe.extend(rng.sample(by_type[kind], min(n_per_type, len(by_type[kind]))))

    mini = _mini_corpus(probe, dataset)
    mini_corpus = [{"title": t, "text": x} for t, x in sorted(mini.items())]

    # check: the gold of each split is in its corpus
    outside_bench = {t for q in benchmark for t in gold_titles(q)} - {c["title"] for c in corpus}
    outside_probe = {t for q in probe for t in gold_titles(q)} - set(mini)
    if outside_bench or outside_probe:
        raise RuntimeError(f"Gold outside the corpus: benchmark={outside_bench} probe={outside_probe}")

    probe_ids = {q["_id"] for q in probe}
    calibration = [q["_id"] for q in candidate_set if q["_id"] not in probe_ids]
    if DATASETS[dataset]["labelled"] is None:
        (WIKI2_DIR / f"{pre}test_ids.json").write_text(json.dumps(calibration), encoding="utf-8")
        print(f"RESERVED test set: {len(calibration)} ids in {WIKI2_DIR / f'{pre}test_ids.json'}")

    (WIKI2_DIR / f"{pre}probe_questions.json").write_text(
        json.dumps(probe, ensure_ascii=False, indent=1), encoding="utf-8")
    (WIKI2_DIR / f"{pre}probe_corpus.json").write_text(
        json.dumps(mini_corpus, ensure_ascii=False, indent=1), encoding="utf-8")
    (WIKI2_DIR / f"{pre}calibration_ids.json").write_text(
        json.dumps(calibration), encoding="utf-8")

    print(f"{dataset} benchmark: {len(benchmark)} questions / {len(corpus)} passages (left as it is)")
    print(f"Probe: {len(probe)} questions ({dict(Counter(q['type'] for q in probe))}) "
          f"/ mini-corpus {len(mini_corpus)} passages")
    print(f"Calibration: {len(calibration)} ids in {WIKI2_DIR / f'{pre}calibration_ids.json'}")


# --- metrics

def _bootstrap_ci(value_list: np.ndarray, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    avgs = rng.choice(value_list, size=(N_BOOTSTRAP, len(value_list)), replace=True).mean(axis=1)
    return float(np.percentile(avgs, 2.5)), float(np.percentile(avgs, 97.5))


def evaluate(retrieve_titles, questions: list[dict], ks=DEFAULT_KS, run_name: str = "system",
            save: bool = True) -> dict:
    """Score a retriever on a list of questions; write per-question results and return the aggregates."""
    kmax = max(ks)
    rows = []
    for q in questions:
        top = list(retrieve_titles(q["question"], kmax))
        gold = gold_titles(q)
        record = {"_id": q["_id"], "type": q["type"], "n_gold": len(gold),
                "top": top[:kmax]}
        for k in ks:
            inter = len(gold & set(top[:k]))
            record[f"recall@{k}"] = inter / len(gold)
            record[f"full_chain@{k}"] = float(inter == len(gold))
        rows.append(record)

    agg: dict = {"run_name": run_name, "n": len(rows), "by_type": {}}
    for k in ks:
        r = np.array([f[f"recall@{k}"] for f in rows])
        fc = np.array([f[f"full_chain@{k}"] for f in rows])
        agg[f"recall@{k}"] = float(r.mean())
        agg[f"full_chain@{k}"] = float(fc.mean())
        agg[f"recall@{k}_ci"] = _bootstrap_ci(r)
        agg[f"full_chain@{k}_ci"] = _bootstrap_ci(fc)
    for kind in sorted({f["type"] for f in rows}):
        sel = [f for f in rows if f["type"] == kind]
        agg["by_type"][kind] = {"n": len(sel)}
        for k in ks:
            agg["by_type"][kind][f"recall@{k}"] = float(
                np.mean([f[f"recall@{k}"] for f in sel]))
            agg["by_type"][kind][f"full_chain@{k}"] = float(
                np.mean([f[f"full_chain@{k}"] for f in sel]))
    # hop structure: A no bridge, B one bridge, C two bridges
    agg["by_hop"] = {}
    present_types = {f["type"] for f in rows}
    structure = next((e for e in STRUCTURES.values()
                       if present_types <= {t for ts in e.values() for t in ts}), HOP_STRUCTURE)
    for label, qtypes in structure.items():
        sel = [f for f in rows if f["type"] in qtypes]
        if not sel:
            continue
        agg["by_hop"][label] = {"n": len(sel)}
        for k in ks:
            agg["by_hop"][label][f"recall@{k}"] = float(
                np.mean([f[f"recall@{k}"] for f in sel]))
            agg["by_hop"][label][f"full_chain@{k}"] = float(
                np.mean([f[f"full_chain@{k}"] for f in sel]))

    if save:
        WIKI2_DIR.mkdir(parents=True, exist_ok=True)
        fpath = WIKI2_DIR / f"results_{run_name}.jsonl"
        with open(fpath, "w", encoding="utf-8") as f:
            for record in rows:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        with open(WIKI2_DIR / f"aggregates_{run_name}.json", "w", encoding="utf-8") as f:
            json.dump(agg, f, ensure_ascii=False, indent=1)
    return agg


def show(agg: dict, ks=DEFAULT_KS) -> None:
    print(f"\n== {agg['run_name']} (n={agg['n']}) ==")
    header = "  ".join(f"     @{k}" for k in ks)
    print(f"{'':16s}{header}")
    print("recall        " + "  ".join(f"{100*agg[f'recall@{k}']:6.1f}%" for k in ks))
    print("full_chain    " + "  ".join(f"{100*agg[f'full_chain@{k}']:6.1f}%" for k in ks))
    lo, hi = agg[f"recall@5_ic"]; flo, fhi = agg[f"full_chain@5_ic"]
    print(f"CI95 @5: recall [{100*lo:.1f}, {100*hi:.1f}]  full_chain [{100*flo:.1f}, {100*fhi:.1f}]")
    for kind, d in agg["by_type"].items():
        print(f"  {kind:18s} (n={d['n']:4d})  " + "  ".join(
            f"R@{k} {100*d[f'recall@{k}']:5.1f}% FC@{k} {100*d[f'full_chain@{k}']:5.1f}%"
            for k in (2, 5)))
    if agg.get("by_hop"):
        print("  -- by hop structure --")
        for et, d in agg["by_hop"].items():
            print(f"  {et:18s} (n={d['n']:4d})  R@5 {100*d['recall@5']:5.1f}%  "
                  f"FC@5 {100*d['full_chain@5']:5.1f}%")


# --- BM25

_TOKEN = re.compile(r"\w+")


def _tokens(passage_text: str) -> list[str]:
    return _TOKEN.findall(passage_text.lower())


class BM25Index:
    """Plain BM25 over a corpus (a check of the scorer)."""

    def __init__(self, corpus: list[dict], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.titles = [c["title"] for c in corpus]
        docs = [_tokens(c.get("base_title", c["title"]) + " " + c["text"]) for c in corpus]
        self.length = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.length.mean())
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.postings[term].append((i, tf))
        n = len(docs)
        self.idf = {t: math.log((n - len(p) + 0.5) / (len(p) + 0.5) + 1.0)
                    for t, p in self.postings.items()}

    def retrieve_titles(self, query: str, k: int = 10) -> list[str]:
        scores = np.zeros(len(self.titles), dtype=np.float32)
        for term in set(_tokens(query)):
            if term not in self.postings:
                continue
            idf = self.idf[term]
            for i, tf in self.postings[term]:
                denom = tf + self.k1 * (1 - self.b + self.b * self.length[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        order = np.argsort(-scores)[:k]
        return [self.titles[i] for i in order if scores[i] > 0]


# --- command line

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--make-splits", action="store_true")
    ap.add_argument("--dataset", choices=list(DATASETS), default="2wiki")
    ap.add_argument("--n-per-type", type=int, default=50)
    ap.add_argument("--bm25", help="runs the BM25 baseline on that split "
                    "(benchmark, probe, hotpot_benchmark, hotpot_probe, musique_*)")
    ap.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS))
    args = ap.parse_args()

    if args.make_splits:
        make_splits(n_per_type=args.n_per_type, dataset=args.dataset)
    if args.bm25:
        questions, corpus = load_split(args.bm25)
        bm25 = BM25Index(corpus)
        agg = evaluate(bm25.retrieve_titles, questions, ks=tuple(args.k),
                      run_name=f"bm25_{args.bm25}")
        show(agg, ks=tuple(args.k))


if __name__ == "__main__":
    main()
