"""AssertRAG with deepseek-chat as planner (the packing of the frozen system), on a whole test set.

Run:    PYTHONPATH=src python experiments/checks/assertrag_stronger_llm.py <split>
Input:  the index of <split> and the cache of LLM answers
Output: artifacts/wiki2/results_plan_v4_deepseek_<split>.jsonl and aggregates, and paired comparisons
"""
import sys, time
import numpy as np
sys.path.insert(0, "src")
from assertrag.retrieval.frozen_system import FrozenSystem
from assertrag.eval.benchmarks import load_split, evaluate, show
from assertrag.eval import paired_bootstrap
split = sys.argv[1]
questions, _ = load_split(split)
r = FrozenSystem.v4(split=split, model_id="deepseek-chat")
run_name = f"plan_v4_deepseek_{split}"
t0 = time.time(); done = [0]
def retrieve_titles(query, k=20):
    r._begin(); out = r.retrieve_titles(query, k); r._finish(query)
    done[0] += 1
    if done[0] % 100 == 0:
        print(f"  {done[0]}/{len(questions)} · uncached {getattr(r,'n_calls','?')} · {round(time.time()-t0)}s", flush=True)
    return out
agg = evaluate(retrieve_titles, questions, run_name=run_name, save=True); show(agg)
ll = list(r.calls_per_question.values())
print(f"calls per question: mean {np.mean(ll):.2f} · uncached {getattr(r,'n_calls','?')} · {round(time.time()-t0)}s", flush=True)
for ref in [f"plan_v4_4omini_{split}", f"v4proc_deepseek_{split}", f"hipporag2_k40_dsfilter_{split}", f"hipporag2_dsfilter_{split}", f"hipporag2_k40_{split}"]:
    try: paired_bootstrap.compare(run_name, ref)
    except Exception as e: print("paired comparison not available:", ref, str(e)[:80], flush=True)
