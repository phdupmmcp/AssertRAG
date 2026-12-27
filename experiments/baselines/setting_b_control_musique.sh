#!/usr/bin/env bash
# No-graph control on MuSiQue, setting B (NV-Embed-v2, needs a GPU).
# Run:    bash experiments/baselines/setting_b_control_musique.sh
# Output: artifacts/wiki2/results_dense_plan_4omini_nvembed_musique_benchmark.jsonl
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src WIKI2_EMB=nvembed TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
W=artifacts/wiki2
t() { date "+%d-%m %H:%M:%S"; }
quiet() { grep -v -i warn | grep -v -E "it/s\]|%\|"; }
SP=musique_benchmark
echo "== no-graph control, MuSiQue, setting B $(t)"
$P -m assertrag.eval.run_system --split $SP --model-id gpt-4o-mini --system dense --run-name dense_plan_4omini_nvembed_$SP --paired dense_plan_4omini_$SP 2>&1 | quiet | tail -24
if [ ! -f $W/results_dense_plan_4omini_nvembed_$SP.jsonl ]; then echo "== FAILED: no results file $(t)"; exit 1; fi
echo "== paired bootstrap against AssertRAG $(t)"
$P -m assertrag.eval.paired_bootstrap plan_v4_4omini_nvembed_$SP dense_plan_4omini_nvembed_$SP 2>&1 | quiet | grep -E '^==|recall@5 |full_chain@5 '
echo "== finished $(t)"
