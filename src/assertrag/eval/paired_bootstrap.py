"""Paired comparison of two runs on the same questions.

For each metric: mean difference A - B with a 95% paired bootstrap interval, number of questions won and lost,
and the breakdown by type.

Run:    python -m assertrag.eval.paired_bootstrap <run A> <run B>
Input:  artifacts/wiki2/results_<run>.jsonl of both runs
Output: printed table and artifacts/wiki2/paired_<A>__vs__<B>.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .benchmarks import WIKI2_DIR, N_BOOTSTRAP, SEED

METRICS = ("recall@2", "recall@5", "full_chain@5", "full_chain@10", "full_chain@20")


def _load(run_name: str) -> dict[str, dict]:
    fpath = WIKI2_DIR / f"results_{run_name}.jsonl"
    return {f["_id"]: f for f in (json.loads(l) for l in open(fpath, encoding="utf-8"))}


def compare(a: str, b: str, metrics=METRICS) -> dict:
    A, B = _load(a), _load(b)
    ids = [i for i in A if i in B]
    rng = np.random.default_rng(SEED)
    output = {"A": a, "B": b, "n": len(ids), "metrics": {}}
    print(f"\n== {a}  vs  {b}  (n={len(ids)} paired questions) ==")
    for m in metrics:
        da = np.array([A[i][m] for i in ids]); db = np.array([B[i][m] for i in ids])
        diff = da - db
        boots = rng.choice(diff, size=(N_BOOTSTRAP, len(diff)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        sig = "SIG" if (lo > 0 or hi < 0) else "ns"
        wins, loses = int((diff > 0).sum()), int((diff < 0).sum())
        output["metrics"][m] = {"A": float(da.mean()), "B": float(db.mean()),
                                 "diff": float(diff.mean()), "ci": [float(lo), float(hi)],
                                 "sig": sig, "wins": wins, "loses": loses}
        print(f"  {m:14s} A {100*da.mean():5.1f}  B {100*db.mean():5.1f}  "
              f"diff {100*diff.mean():+5.1f} [{100*lo:+5.1f}, {100*hi:+5.1f}] {sig:3s}  "
              f"wins {wins:3d} / loses {loses:3d}")
    # by type, full_chain@5
    print("  by type (full_chain@5):")
    output["by_type"] = {}
    for kind in sorted({A[i]["type"] for i in ids}):
        sel = [i for i in ids if A[i]["type"] == kind]
        diff = np.array([A[i]["full_chain@5"] - B[i]["full_chain@5"] for i in sel])
        boots = rng.choice(diff, size=(N_BOOTSTRAP, len(diff)), replace=True).mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        sig = "SIG" if (lo > 0 or hi < 0) else "ns"
        output["by_type"][kind] = {"diff": float(diff.mean()), "ci": [float(lo), float(hi)], "sig": sig}
        print(f"    {kind:18s} n={len(sel):3d}  diff {100*diff.mean():+5.1f} "
              f"[{100*lo:+5.1f}, {100*hi:+5.1f}] {sig}")
    with open(WIKI2_DIR / f"paired_{a}__vs__{b}.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=1)
    return output


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a"); ap.add_argument("b")
    args = ap.parse_args()
    compare(args.a, args.b)


if __name__ == "__main__":
    main()
