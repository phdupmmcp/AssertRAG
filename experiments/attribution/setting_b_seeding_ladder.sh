#!/usr/bin/env bash
# Seeding ladder in setting B (NV-Embed-v2) on HotpotQA, MuSiQue and HoVer. Sequential, needs a GPU.
# Run:    bash experiments/attribution/setting_b_seeding_ladder.sh          (checks, smoke test and whole run)
#         bash experiments/attribution/setting_b_seeding_ladder.sh smoke    (checks and 3 questions per test set, nothing saved)
#         SPLITS="hover_benchmark" bash experiments/attribution/setting_b_seeding_ladder.sh
# Output: artifacts/wiki2/results_ladder_<rung>_nvembed_<split>.jsonl
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src WIKI2_EMB=nvembed TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${PYTHON:-python}
W=artifacts/wiki2
t() { date "+%d-%m %H:%M:%S"; }
quiet() { grep -v -i warn | grep -v -E "it/s\]|%\|"; }
G=experiments/attribution/seeding_ladder.py
SPLITS=${SPLITS:-"musique_benchmark hover_benchmark hotpot_benchmark"}
mode=${1:-all}
RUNGS="lite judge analyst repair_hop v4"
PAT="lite:|judge:|analyst:|repair_hop:|v4:|Error|Traceback|OutOfMemory"

# [0] checks: nothing is launched if one fails
ok=1
for SP in $SPLITS; do
  n=$(ls $W | grep -c -E "emb_(chunks|assertions|cards|alias).*${SP}.*_nvembed.npz")
  echo "== $SP: $n NV-Embed embedding files (4 needed)"; [ "$n" -ge 4 ] || ok=0
  [ -f $W/results_plan_v4_4omini_nvembed_$SP.jsonl ] || { echo "== MISSING results_plan_v4_4omini_nvembed_$SP.jsonl"; ok=0; }
done
if [ $ok -ne 1 ]; then echo "== FAILED in the checks $(t)"; exit 1; fi

# [1] smoke test: 3 questions per test set, the five rungs, nothing saved
for SP in $SPLITS; do
  echo "== [smoke test] $SP $(t)"
  $P $G $SP gpt-4o-mini 3 2>&1 | quiet | grep -E "$PAT" | tail -8
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "== FAILED in the smoke test of $SP $(t)"; exit 1; fi
done
if [ "$mode" = "smoke" ]; then echo "== smoke test finished, nothing saved $(t)"; exit 0; fi

# [2] the whole ladder, one test set after another
for SP in $SPLITS; do
  echo "== [ladder] $SP $(t)"
  $P $G $SP gpt-4o-mini 2>&1 | quiet | grep -E "$PAT|=== |full_chain@5|recall@5" | tail -40
  for r in $RUNGS; do
    if [ ! -f $W/results_ladder_${r}_nvembed_$SP.jsonl ]; then echo "== FAILED: results_ladder_${r}_nvembed_$SP.jsonl is missing $(t)"; exit 1; fi
  done
  echo "== [paired bootstrap] $SP $(t)"
  for pair in "ladder_judge_nvembed_$SP hipporag2_nvembed_k40_$SP" "ladder_v4_nvembed_$SP ladder_judge_nvembed_$SP" \
              "ladder_v4_nvembed_$SP hipporag2_nvembed_k40_$SP" "ladder_v4_nvembed_$SP plan_v4_4omini_nvembed_$SP"; do
    $P -m assertrag.eval.paired_bootstrap $pair 2>&1 | quiet | grep -E '^==|full_chain@5 ' | tail -2
  done
done
echo "== finished $(t)"
