#!/usr/bin/env bash
# Attribution by components in setting B (NV-Embed-v2) on 2WikiMultihopQA: index decomposition and seeding ladder.
# Sequential: each process loads the encoder on the GPU.
# Run:    bash experiments/attribution/setting_b_attribution.sh smoke|all
# Output: results_idx_*_nvembed_benchmark.jsonl and results_ladder_*_nvembed_benchmark.jsonl in artifacts/wiki2/
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src WIKI2_EMB=nvembed TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
W=artifacts/wiki2
t() { date "+%d-%m %H:%M:%S"; }
quiet() { grep -v -i warn | grep -v -E "it/s\]|%\|"; }
mode=${1:-smoke}

if [ "$mode" = "smoke" ]; then
  echo "== smoke test, seeding ladder, 5 questions $(t)"
  $P experiments/attribution/seeding_ladder.py benchmark gpt-4o-mini 5 2>&1 | quiet | tail -8
  echo "== smoke test, HippoRAG 2, pool of 40, 3 questions $(t)"
  $P -m assertrag.eval.hipporag2_baseline --split benchmark --topk 40 --max-items 3 2>&1 | quiet | tail -6
  echo "== smoke test finished $(t)"
  exit 0
fi

echo "== [1/4] fragmented graphs, synonymy edges with NV-Embed-v2 $(t)"
$P -m assertrag.ingest.graph_builder --split benchmark --title-mention --output-suffix _t80nv 2>&1 | quiet | tail -4
$P -m assertrag.ingest.graph_builder --split benchmark --output-suffix _nv 2>&1 | quiet | tail -4
$P -m assertrag.ingest.graph_builder --split benchmark --openie-suffix _h2 --output-suffix _h2nv 2>&1 | quiet | tail -4

echo "== [2/4] index decomposition $(t)"
D="$P experiments/attribution/index_decomposition.py benchmark"
$D --graph-suffix _nv 2>&1 | quiet | grep -v '^  [0-9]*/1000' | tail -8                                              # rows 5, 7 and 8
$D --cells frag_flat,frag_facts --graph-suffix _t80nv --label _t80 2>&1 | quiet | tail -3                           # row 6
$D --cells frag_flat,frag_facts --graph-suffix _h2nv --assertions-suffix _h2 --label _h2 2>&1 | quiet | tail -3     # rows 3 and 4
$D --cells frag_flat,frag_facts --graph-suffix _h2nv --assertions-suffix _h2 --label _h2k5 --filter-topk 5 2>&1 | quiet | tail -3   # row 2

echo "== [3/4] seeding ladder $(t)"
$P experiments/attribution/seeding_ladder.py benchmark gpt-4o-mini 2>&1 | quiet | grep -E 'FC@5|===|full_chain@5|recall@5' | tail -30

echo "== [4/4] HippoRAG 2 from its code, pool of 40 $(t)"
$P -m assertrag.eval.hipporag2_baseline --split benchmark --topk 40 2>&1 | quiet | tail -14
echo "== finished $(t)"
