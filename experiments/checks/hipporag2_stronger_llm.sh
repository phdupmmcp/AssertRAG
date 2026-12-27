#!/usr/bin/env bash
# HippoRAG 2 with deepseek-chat in its query-time filter only; four test sets, pool of 5 and then pool of 40.
# The four test sets of each pool run in parallel.
# Run:    bash experiments/checks/hipporag2_stronger_llm.sh
# Output: artifacts/wiki2/results_hipporag2[_k40]_dsfilter_<split>.jsonl, logs in artifacts/wiki2/logs/
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
P=${PYTHON:-python}
L=artifacts/wiki2/logs; mkdir -p $L
for K in 5 40; do
  for S in benchmark hotpot_benchmark musique_benchmark hover_benchmark; do
    $P -m assertrag.eval.hipporag2_baseline --split $S --topk $K --query-llm deepseek-chat > $L/hipporag2_dsfilter_k${K}_$S.log 2>&1 &
  done
  wait
done
echo "== finished"
