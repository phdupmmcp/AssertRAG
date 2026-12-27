#!/usr/bin/env bash
# HoVer in setting B (NV-Embed-v2, needs a GPU): dense retrieval, AssertRAG, the no-graph control and HippoRAG 2
# at pools of 5 and 40, with and without node specificity. Sequential.
# Run:    bash experiments/baselines/setting_b_hover.sh encode|runs|all
#         (encode: embeddings of the index and smoke tests; runs: the complete runs)
# Output: artifacts/wiki2/results_*_nvembed_hover_benchmark.jsonl
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src WIKI2_EMB=nvembed TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
W=artifacts/wiki2
t() { date "+%d-%m %H:%M:%S"; }
quiet() { grep -v -i warn | grep -v -E "it/s\]|%\|"; }
SP=hover_benchmark
mode=${1:-encode}

encode() {
  echo "== [1] dense retrieval (passage embeddings) $(t)"
  $P experiments/baselines/dense_retrieval.py $SP 2>&1 | quiet | grep -E "embedded|R@2|Error|Traceback"
  echo "== [2] smoke test, AssertRAG, 3 questions (creates the embeddings of assertions, cards and aliases) $(t)"
  $P -m assertrag.eval.run_system --split $SP --model-id gpt-4o-mini --limit 3 --no-save --run-name smoke_nvembed_hover 2>&1 | quiet | tail -12
  echo "== [3] smoke test, HippoRAG 2 $(t)"
  $P -m assertrag.eval.hipporag2_baseline --split $SP --smoke 2>&1 | quiet | tail -10
  n=$(ls $W | grep -c -E "emb_(chunks|assertions|cards|alias).*${SP}.*_nvembed.npz")
  if [ "$n" -ge 4 ]; then echo "== embeddings ready ($n files) $(t)"; return 0
  else echo "== embeddings incomplete ($n of 4 files) $(t)"; return 1; fi
}

runs() {
  echo "== [4] AssertRAG, frozen system $(t)"
  $P -m assertrag.eval.run_system --split $SP --model-id gpt-4o-mini --run-name plan_v4_4omini_nvembed_$SP --paired plan_v4_4omini_$SP 2>&1 | quiet | tail -24
  echo "== [5] HippoRAG 2 from its code, default pool of 5 (builds its index) $(t)"
  $P -m assertrag.eval.hipporag2_baseline --split $SP 2>&1 | quiet | tail -14
  echo "== [6] HippoRAG 2 from its code, pool of 40 $(t)"
  $P -m assertrag.eval.hipporag2_baseline --split $SP --topk 40 2>&1 | quiet | tail -14
  echo "== [7] reproduced loop with and without node specificity, pool of 40 $(t)"
  $P experiments/attribution/pool_and_node_specificity.py --split $SP --fact-pool 40 2>&1 | quiet | tail -12
  echo "== [8] reproduced loop with and without node specificity, pool of 5 $(t)"
  $P experiments/attribution/baseline_code_diagnosis.py base,s_div --split $SP 2>&1 | quiet | tail -12
  echo "== [9] no-graph control $(t)"
  $P -m assertrag.eval.run_system --split $SP --model-id gpt-4o-mini --system dense --run-name dense_plan_4omini_nvembed_$SP --paired dense_plan_4omini_$SP 2>&1 | quiet | tail -16
  echo "== [10] paired bootstrap $(t)"
  for b in hipporag2_nvembed_$SP hipporag2_nvembed_k40_$SP dense_plan_4omini_nvembed_$SP; do
    $P -m assertrag.eval.paired_bootstrap plan_v4_4omini_nvembed_$SP $b 2>&1 | quiet | grep -E '^==|recall@5 |full_chain@5 '
  done
  echo "== finished $(t)"
}

case "$mode" in
  encode) encode ;;
  runs)   runs ;;
  all)    encode && runs ;;
  *)      echo "usage: $0 encode|runs|all"; exit 2 ;;
esac
