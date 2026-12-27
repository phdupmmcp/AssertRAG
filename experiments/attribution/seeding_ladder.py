"""Seeding ladder: who chooses the seeds. Same index, same model, same propagation.

Rungs:
  lite      similarity seeds, no LLM
  judge      HippoRAG 2-style LLM filter (up to four facts)
  analyst  the analyst's plan
  repair_hop     plan plus repair
  v4        plan, repair and packing (the whole system)

Run:    PYTHONPATH=src python experiments/attribution/seeding_ladder.py <split> [model] [n]
Input:  the index of <split> and the cache of LLM answers
Output: artifacts/wiki2/results_ladder_<rung>_<split>.jsonl and aggregates_ladder_<rung>_<split>.json,
        experiments/ladder_<split>_summary.json, and paired comparisons between rungs
"""
import sys, json, time, os, subprocess
import numpy as np
sys.path.insert(0, "src")
from assertrag.retrieval.fact_graph import FactGraphRetriever, EMB_SUFFIX
from assertrag.retrieval.frozen_system import FrozenSystem
from assertrag.eval.benchmarks import load_split, evaluate

split = sys.argv[1]
model_id = sys.argv[2] if len(sys.argv) > 2 else "gpt-4o-mini"
n = int(sys.argv[3]) if len(sys.argv) > 3 else None
questions, _ = load_split(split)
questions = questions[:n] if n else questions

RUNGS = {
    "lite":       lambda: FactGraphRetriever(split=split, variant="lite", mode="parity", canonical=True, memory="_v4", linker="l2"),
    "judge":      lambda: FactGraphRetriever(split=split, variant="judge", mode="parity", canonical=True, memory="_v4", linker="l2"),
    "analyst":    lambda: FrozenSystem.v4(split=split, model_id=model_id, use_repair=False, use_packing=False),
    "repair_hop": lambda: FrozenSystem.v4(split=split, model_id=model_id, use_packing=False),
    "v4":         lambda: FrozenSystem.v4(split=split, model_id=model_id),
}
res = {}
for p, ctor in RUNGS.items():
    t0 = time.time(); r = ctor()
    agg = evaluate(r.retrieve_titles, questions, run_name=f"ladder_{p}{EMB_SUFFIX}_{split}", save=n is None)
    record = {"FC@2": 100 * agg["full_chain@2"], "R@5": 100 * agg["recall@5"], "FC@5": 100 * agg["full_chain@5"],
            "FC@10": 100 * agg["full_chain@10"], "seg": round(time.time() - t0)}
    if hasattr(r, "calls_per_question"):
        ll = np.array(list(r.calls_per_question.values()))
        record["mean_calls"] = float(ll.mean()); record["uncached"] = getattr(r, "n_calls", None)
    res[p] = record
    print(f"{p:>9}: FC@2 {record['FC@2']:.1f}  R@5 {record['R@5']:.1f}  FC@5 {record['FC@5']:.1f}  FC@10 {record['FC@10']:.1f}"
          + (f" | calls/question {record['mean_calls']:.2f} uncached {record['uncached']}" if "mean_calls" in record else "")
          + f" | {record['seg']}s", flush=True)
if n is None:
    json.dump(res, open(f"experiments/ladder{EMB_SUFFIX}_{split}_summary.json", "w"), indent=1)
    pairs = [("judge", "lite"), ("analyst", "judge"), ("repair_hop", "analyst"), ("v4", "repair_hop"), ("analyst", "v4"), ("judge", "v4")]
    for a, b in pairs:
        print(f"\n=== {a} vs {b} ===", flush=True)
        out = subprocess.run([sys.executable, "-m", "assertrag.eval.paired_bootstrap", f"ladder_{a}{EMB_SUFFIX}_{split}", f"ladder_{b}{EMB_SUFFIX}_{split}"],
                             capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "src"}).stdout
        print("\n".join(l for l in out.splitlines() if "full_chain@5" in l or "recall@5" in l or "full_chain@2 " in l), flush=True)
