"""Ablation on MuSiQue: an entity named by the analyst counts only if a shown fact or the question names it.

Run:    PYTHONPATH=src python experiments/checks/closed_parametric_channel.py
Input:  the index of musique_benchmark and the cache of LLM answers
Output: artifacts/wiki2/results_<run>.jsonl and aggregates, and the paired comparison with the frozen system
"""
import sys, time
sys.path.insert(0, "src")
from assertrag.retrieval.ablations import PlannerAblation
from assertrag.eval.benchmarks import load_split, evaluate, show
from assertrag.eval import paired_bootstrap
questions, _ = load_split("musique_benchmark")
r = PlannerAblation.v4(split="musique_benchmark", model_id="gpt-4o-mini", no_mentions=True)
t0 = time.time(); n = [0]
def retrieve_titles(q, k=20):
    n[0] += 1
    if n[0] % 100 == 0: print(f"  {n[0]}/1000 · uncached {getattr(r,'n_calls','?')} · {round(time.time()-t0)}s", flush=True)
    return r.retrieve_titles(q, k)
agg = evaluate(retrieve_titles, questions, run_name="f1_no_mentions_musique_benchmark", save=True); show(agg)
print("uncached:", getattr(r, "n_calls", "?"), flush=True)
paired_bootstrap.compare("f1_no_mentions_musique_benchmark", "plan_v4_4omini_musique_benchmark")
