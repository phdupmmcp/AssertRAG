#!/usr/bin/env bash
# Answer scores (EM, F1, JSR) of AssertRAG on MuSiQue with the Llama-3.3-70B reader.
# Eight processes fill the reader cache in parallel, then the scores are computed.
# Run:    bash experiments/checks/reader_musique.sh
# Output: artifacts/wiki2/aggregates_reader_plan_v4_4omini_musique_benchmark__<reader>.json
set -u
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
P=${PYTHON:-python}
L=artifacts/wiki2/logs; mkdir -p $L
for s in 0 1 2 3 4 5 6 7; do
  $P experiments/checks/warm_reader_cache.py plan_v4_4omini_musique_benchmark qa $s 8 > $L/warm_qa_$s.log 2>&1 &
done
wait
$P -m assertrag.eval.answer_reader plan_v4_4omini_musique_benchmark --reader openrouter/meta-llama/llama-3.3-70b-instruct --vs hipporag2_musique_benchmark 2>&1 | grep -v -i warn | tail -12
echo "== finished"
