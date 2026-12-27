"""Run AssertRAG, or the no-graph control, on a question set and score it.

Run:    python -m assertrag.eval.run_system --split <split> --model-id gpt-4o-mini [--run-name <run>]
        [--system v4|dense] [--exemplars v4|alt] [--paired <run> ...]
Input:  the index of <split> in artifacts/wiki2/
Output: artifacts/wiki2/results_<run>.jsonl and aggregates_<run>.json; paired comparisons with --paired.
        The default run name is plan_v4_<model>_<split>.
"""
from __future__ import annotations

import argparse
import re
import time

from .benchmarks import load_split, evaluate, show
from ..retrieval.planner import Planner


def _model_label(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", model_id.split("/")[-1].lower().replace("gpt-", "")
                  .replace("deepseek-chat", "deepseek"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="probe",
                    help="benchmark, probe, hotpot_benchmark, hotpot_probe, musique_*")
    ap.add_argument("--model-id", default="gpt-4o-mini")
    ap.add_argument("--memory", default="_v4", help='suffix of the entity memory ("" = v3)')
    ap.add_argument("--linker", default="l2", choices=["l2", "v3"])
    ap.add_argument("--no-packing", action="store_true")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--packing-only-non-comparison", action="store_true",
                    help="no packing on comparison questions")
    ap.add_argument("--max-rounds", type=int, default=3)
    ap.add_argument("--exemplars", choices=["v4", "alt"], default="v4",
                    help="alt = alternative exemplars from the pool (robustness check)")
    ap.add_argument("--limit", type=int, default=0, help="only the first n questions (smoke test)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--paired", nargs="*", default=None,
                    help="names of the results to compare against (paired_bootstrap)")
    ap.add_argument("--system", choices=["v4", "dense", "dense_only", "dense_plus"], default="v4",
                    help="v4 = the planner over the graph; dense = no-graph CONTROL with an index of "
                         "titles; dense_only = control without graph or titles; dense_plus = control "
                         "strengthened post hoc (re-plans without new passages, anchors at 700 characters)")
    args = ap.parse_args()

    if args.system == "v4":
        r = Planner(split=args.split, model_id=args.model_id, memory=args.memory,
                         linker=args.linker, use_packing=not args.no_packing,
                         use_repair=not args.no_repair,
                         packing_on_comparison=not args.packing_only_non_comparison,
                         max_rounds=args.max_rounds, exemplars=args.exemplars)
    else:
        from ..retrieval.no_graph_control import NoGraphControl
        r = NoGraphControl(split=args.split, model_id=args.model_id, titles=(args.system != "dense_only"),
                      use_packing=not args.no_packing, use_repair=not args.no_repair,
                      max_rounds=args.max_rounds, replan_without_extra=(args.system == "dense_plus"))
    questions, _ = load_split(args.split)
    if args.limit:
        questions = questions[:args.limit]
    if args.run_name is None:
        abl = ("_mem3" if args.memory == "" else "") + ("_link3" if args.linker == "v3" else "") \
            + ("_nopacking" if args.no_packing else "") + ("_norepair" if args.no_repair else "") \
            + ("_packcomp" if args.packing_only_non_comparison else "") \
            + (f"_r{args.max_rounds}" if args.max_rounds != 3 else "")
        base = {"v4": "plan_v4", "dense": "dense_plan", "dense_only": "denseonly_plan",
                "dense_plus": "denseplus_plan"}[args.system]
        if args.system != "v4":
            abl = abl.replace("_mem3", "").replace("_link3", "")
        args.run_name = f"{base}{abl}_{_model_label(args.model_id)}_{args.split}"
    print(f"config: system={args.system} split={args.split} model={args.model_id} memory={args.memory!r} linker={args.linker} "
          f"packing={not args.no_packing} (on comparison: {not args.packing_only_non_comparison}) "
          f"repair={not args.no_repair} rounds<={args.max_rounds} n={len(questions)} -> {args.run_name}")
    t0 = time.time()
    agg = evaluate(r.retrieve_titles, questions, run_name=args.run_name,
                  save=not args.no_save and not args.limit)
    show(agg)
    print(f"time {time.time()-t0:.0f}s; new LLM calls (not cached): {r.n_calls}")
    if args.paired:
        from .paired_bootstrap import compare
        for other in args.paired:
            compare(args.run_name, other)


if __name__ == "__main__":
    main()
