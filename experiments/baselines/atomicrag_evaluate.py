"""AtomicRAG baseline, step 3 of 3: score AtomicRAG's rankings with our scorer.

Run:    PYTHONPATH=src python experiments/baselines/atomicrag_evaluate.py <split> [--vs <run> ...]
Input:  artifacts/wiki2/atomicrag_<split>/output_<split>.json (written by atomicrag_run.py)
Output: artifacts/wiki2/results_atomicrag_<split>.jsonl and aggregates_atomicrag_<split>.json (full pipeline),
        results_atomicrag_ppr_<split>.jsonl (PPR alone), and paired comparisons with the runs given in --vs.
"""
from __future__ import annotations

import argparse
import json

from assertrag.eval.benchmarks import WIKI2_DIR, load_split, evaluate, show
from assertrag.eval.paired_bootstrap import compare


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("split")
    ap.add_argument("--vs", nargs="*", default=[], help="names of the reference results_<name>.jsonl")
    ap.add_argument("--smoke", action="store_true", help="reads the _smoke folder and writes no files")
    ap.add_argument("--fix", action="store_true", help="repaired variant: folder atomicrag_<split>_fix, names atomicrag_fix_*")
    args = ap.parse_args()

    folder = WIKI2_DIR / f"atomicrag_{args.split}{'_smoke' if args.smoke else ''}{'_fix' if args.fix else ''}"
    pref = "atomicrag_fix" if args.fix else "atomicrag"
    output = json.loads((folder / f"output_{args.split}.json").read_text(encoding="utf-8"))
    questions, _ = load_split(args.split)
    by_id = {p["_id"]: p for p in output["by_question"]}
    questions = [q for q in questions if q["_id"] in by_id]
    assert len(questions) == len(by_id), (len(questions), len(by_id))
    ids_by_question = {q["question"]: q["_id"] for q in questions}

    aggregates = {}
    for variant, run_name in (("official", f"{pref}_{args.split}"), ("ppr", f"{pref}_ppr_{args.split}")):
        def retrieve_titles(query: str, k: int, variant=variant) -> list[str]:
            return by_id[ids_by_question[query]][variant][:k]
        agg = evaluate(retrieve_titles, questions, run_name=run_name, save=not args.smoke)
        show(agg)
        aggregates[run_name] = agg

    c = output["cost_usd"]
    print(f"\nmeasured cost {c['usd_total']:.3f} $ (LLM in {c['llm_prompt_tokens']}, out {c['llm_completion_tokens']}, "
          f"emb {c['emb_tokens']} tokens); decomposed {output['decomposed_questions']}/{output['n_questions']}; "
          f"timings {output['timings_s']}")
    if args.smoke:
        return
    for ref in args.vs:
        compare(f"{pref}_{args.split}", ref)
    if args.vs:
        compare(f"{pref}_{args.split}", f"{pref}_ppr_{args.split}")


if __name__ == "__main__":
    main()
