#!/usr/bin/env bash
# Setting B (NV-Embed-v2, GPU with 24 GB): dense retrieval, AssertRAG, the no-graph control and HippoRAG 2 on
# 2WikiMultihopQA, HotpotQA and MuSiQue. Sequential: each process loads the encoder on the GPU.
# Run:    bash experiments/baselines/setting_b_three_benchmarks.sh smoke|all
# Output: artifacts/wiki2/results_*_nvembed_<split>.jsonl
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src WIKI2_EMB=nvembed TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
W=artifacts/wiki2
t() { date "+%d-%m %H:%M:%S"; }
quiet() { grep -v -i warn | grep -v -E "it/s\]|%\|"; }
mode=${1:-smoke}

if [ "$mode" = "smoke" ]; then
  echo "== smoke test, AssertRAG (benchmark, 3 questions; creates the NV-Embed embeddings of 2Wiki) $(t)"
  $P -m assertrag.eval.run_system --split benchmark --model-id gpt-4o-mini --limit 3 --no-save --run-name smoke_nvembed 2>&1 | quiet | tail -6
  echo "== smoke test, HippoRAG 2 (benchmark) $(t)"
  $P -m assertrag.eval.hipporag2_baseline --split benchmark --smoke 2>&1 | quiet | tail -8
  echo "== smoke test finished $(t)"
  exit 0
fi

for sp in benchmark hotpot_benchmark musique_benchmark; do
  echo "== dense retrieval, $sp $(t)"
  $P experiments/baselines/dense_retrieval.py $sp 2>&1 | quiet | grep -E 'embedded|R@2'
  echo "== AssertRAG, $sp $(t)"
  $P -m assertrag.eval.run_system --split $sp --model-id gpt-4o-mini --run-name plan_v4_4omini_nvembed_$sp --paired plan_v4_4omini_$sp 2>&1 | quiet | tail -24
done
for sp in benchmark hotpot_benchmark; do
  echo "== no-graph control, $sp $(t)"
  $P -m assertrag.eval.run_system --split $sp --model-id gpt-4o-mini --system dense --run-name dense_plan_4omini_nvembed_$sp --paired dense_plan_4omini_$sp 2>&1 | quiet | tail -16
done
for sp in benchmark hotpot_benchmark musique_benchmark; do
  echo "== HippoRAG 2, default pool, $sp $(t)"
  $P -m assertrag.eval.hipporag2_baseline --split $sp 2>&1 | quiet | tail -14
done
for sp in benchmark hotpot_benchmark musique_benchmark; do
  echo "== paired bootstrap, AssertRAG against HippoRAG 2, $sp $(t)"
  $P -m assertrag.eval.paired_bootstrap plan_v4_4omini_nvembed_$sp hipporag2_nvembed_$sp 2>&1 | quiet | grep -E '^==|recall@5 |full_chain@5 '
done
echo "== finished $(t)"
