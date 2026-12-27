#!/usr/bin/env bash
# HippoRAG 2 (official code) at a pool of forty in setting B (NV-Embed-v2) on HotpotQA and MuSiQue, with and
# without node specificity. Sequential, needs a GPU.
# Run:    bash experiments/baselines/setting_b_pool40.sh smoke|all
# Output: artifacts/wiki2/results_hipporag2_nvembed_k40_<split>.jsonl and results_diagh2k40_*_nvembed_<split>.jsonl
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src WIKI2_EMB=nvembed TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
W=artifacts/wiki2
t() { date "+%d-%m %H:%M:%S"; }
quiet() { grep -v -i warn | grep -v -E "it/s\]|%\|"; }
mode=${1:-smoke}
if [ "$mode" = "smoke" ]; then
  echo "== smoke test: hotpot_benchmark, pool of 40, 3 questions $(t)"
  $P -m assertrag.eval.hipporag2_baseline --split hotpot_benchmark --topk 40 --max-items 3 2>&1 | quiet | tail -8
  echo "== smoke test finished $(t)"; exit 0
fi
for sp in hotpot_benchmark musique_benchmark; do
  echo "== [1] HippoRAG 2 from its code, pool of 40, $sp $(t)"
  $P -m assertrag.eval.hipporag2_baseline --split $sp --topk 40 2>&1 | quiet | tail -14
  echo "== [2] reproduced loop with and without node specificity, pool of 40, $sp $(t)"
  $P experiments/attribution/pool_and_node_specificity.py --split $sp --fact-pool 40 2>&1 | quiet | tail -12
done
echo "== finished $(t)"
