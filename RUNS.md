# Log of runs

This file lists the runs behind the paper *AssertRAG: Seeding the Bridge for Full-Chain Multi-Hop Retrieval*: for each family of runs, the script or module and the
configuration that produced it, and the output files. It was compiled from the authors' working log.

**Run names.** Every run is saved under a name: `artifacts/wiki2/results_<run>.jsonl` holds the twenty top-ranked
passages of each question and `artifacts/wiki2/aggregates_<run>.json` the aggregate metrics. The archive ships the
same rankings under descriptive names; the tables below give, for each archive file, the run it is a copy of. The
correspondence was verified by content (same question identifiers and same twenty passages per question).

**Question sets.** `benchmark` = `2wiki_test`, `probe` = `2wiki_probe`, `hotpot_benchmark` = `hotpotqa_test`,
`hotpot_probe` = `hotpotqa_probe`, `musique_benchmark` = `musique_test`, `hover_benchmark` = `hover_test`,
`hover_probe` = `hover_probe`.

**Settings.** Setting A: gpt-4o-mini and text-embedding-3-small (the default). Setting B: gpt-4o-mini and
NV-Embed-v2, selected with the environment variable `WIKI2_EMB=nvembed` (run names carry `nvembed`); it needs a GPU
with 24 GB. All commands are run from the root of the repository with `PYTHONPATH=src`.

**Tables.** The tables of the paper that each file supports, and its R@5 and FC@5, are in
`supplementary_archive/MANIFEST.csv`.

## Indexing

| Step | Command |
|---|---|
| Assertion extraction (one LLM call per passage) | `python -m assertrag.ingest.assertion_extraction --split <split>` |
| Canonical entity memory | `python -m assertrag.ingest.entity_memory --split <split> --ver _v4` |
| Graph | `python -m assertrag.ingest.graph_builder --split <split> --canonical --ver _v4` |
| HippoRAG 2's index | built by its own code on the first call of `assertrag.eval.hipporag2_baseline` |

## Runs behind the ranking files

### 1. AssertRAG, frozen system

`python -m assertrag.eval.run_system --split <split> --model-id gpt-4o-mini --run-name <run>` (class `FrozenSystem.v4` of `retrieval/frozen_system.py`: analyst, repair, packing; at most 14 LLM calls per question). `rerun1` and `rerun2` are two further complete runs on 2WikiMultihopQA. In setting B the same command is run with `WIKI2_EMB=nvembed`; where two run names are given, the last rung of the seeding ladder (`ladder_v4_*`) and the run of the system produced identical rankings.

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/A/assertrag__2wiki_probe.jsonl` | 200 | 97.0 | `plan_v4_4omini_probe` |
| `rankings/A/assertrag__2wiki_test.jsonl` | 1000 | 96.0 | `plan_v4_4omini_benchmark` |
| `rankings/A/assertrag__hotpotqa_probe.jsonl` | 200 | 97.5 | `plan_v4_4omini_hotpot_probe` |
| `rankings/A/assertrag__hotpotqa_test.jsonl` | 1000 | 90.2 | `plan_v4_4omini_hotpot_benchmark` |
| `rankings/A/assertrag__hover_probe.jsonl` | 200 | 76.5 | `plan_v4_4omini_hover_probe` |
| `rankings/A/assertrag__hover_test.jsonl` | 800 | 74.1 | `plan_v4_4omini_hover_benchmark` |
| `rankings/A/assertrag__musique_test.jsonl` | 1000 | 44.8 | `plan_v4_4omini_musique_benchmark` |
| `rankings/A/assertrag_rerun1__2wiki_test.jsonl` | 1000 | 95.4 | `plan_v4_4omini_rerun1_benchmark` |
| `rankings/A/assertrag_rerun2__2wiki_test.jsonl` | 1000 | 95.6 | `plan_v4_4omini_rerun2_benchmark` |
| `rankings/B/assertrag__2wiki_test.jsonl` | 1000 | 97.4 | `ladder_v4_nvembed_benchmark`, `plan_v4_4omini_nvembed_benchmark` |
| `rankings/B/assertrag__hotpotqa_test.jsonl` | 1000 | 92.8 | `ladder_v4_nvembed_hotpot_benchmark`, `plan_v4_4omini_nvembed_hotpot_benchmark` |
| `rankings/B/assertrag__hover_test.jsonl` | 800 | 76.9 | `ladder_v4_nvembed_hover_benchmark`, `plan_v4_4omini_nvembed_hover_benchmark` |
| `rankings/B/assertrag__musique_test.jsonl` | 1000 | 48.5 | `ladder_v4_nvembed_musique_benchmark`, `plan_v4_4omini_nvembed_musique_benchmark` |

### 2. AssertRAG with alternative in-context examples

The same command with `--exemplars alt`: the two in-context examples of the analyst are replaced by two questions drawn at random from the development pool (seed 19).

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/A/assertrag_alternative_examples__2wiki_probe.jsonl` | 200 | 96.0 | `plan_v4alt_4omini_probe` |
| `rankings/A/assertrag_alternative_examples__2wiki_test.jsonl` | 1000 | 95.6 | `plan_v4alt_4omini_benchmark` |
| `rankings/A/assertrag_alternative_examples__hotpotqa_probe.jsonl` | 200 | 95.5 | `plan_v4alt_4omini_hotpot_probe` |
| `rankings/A/assertrag_alternative_examples__hotpotqa_test.jsonl` | 1000 | 90.5 | `plan_v4alt_4omini_hotpot_benchmark` |

### 3. No-graph control

`python -m assertrag.eval.run_system --split <split> --model-id gpt-4o-mini --system dense --run-name <run>` (`retrieval/no_graph_control.py`: the same planner over dense passage retrieval, without the graph). Setting B, MuSiQue: `experiments/baselines/setting_b_control_musique.sh`.

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/A/control_no_graph__2wiki_probe.jsonl` | 200 | 89.0 | `dense_plan_4omini_probe` |
| `rankings/A/control_no_graph__2wiki_test.jsonl` | 1000 | 83.3 | `dense_plan_4omini_benchmark` |
| `rankings/A/control_no_graph__hotpotqa_probe.jsonl` | 200 | 93.5 | `dense_plan_4omini_hotpot_probe` |
| `rankings/A/control_no_graph__hotpotqa_test.jsonl` | 1000 | 83.9 | `dense_plan_4omini_hotpot_benchmark` |
| `rankings/A/control_no_graph__hover_probe.jsonl` | 200 | 56.0 | `dense_plan_4omini_hover_probe` |
| `rankings/A/control_no_graph__hover_test.jsonl` | 800 | 50.4 | `dense_plan_4omini_hover_benchmark` |
| `rankings/A/control_no_graph__musique_test.jsonl` | 1000 | 38.3 | `dense_plan_4omini_musique_benchmark` |
| `rankings/B/control_no_graph__2wiki_test.jsonl` | 1000 | 89.3 | `dense_plan_4omini_nvembed_benchmark` |
| `rankings/B/control_no_graph__hotpotqa_test.jsonl` | 1000 | 92.6 | `dense_plan_4omini_nvembed_hotpot_benchmark` |
| `rankings/B/control_no_graph__hover_test.jsonl` | 800 | 68.2 | `dense_plan_4omini_nvembed_hover_benchmark` |
| `rankings/B/control_no_graph__musique_test.jsonl` | 1000 | 47.0 | `dense_plan_4omini_nvembed_musique_benchmark` |

### 4. Dense retrieval

`python experiments/baselines/dense_retrieval.py <split> [<split> ...]` (cosine between question and passage, no LLM; the encoder is the one of the active setting).

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/A/dense__2wiki_probe.jsonl` | 200 | 49.0 | `dense_only_te3small_probe` |
| `rankings/A/dense__2wiki_test.jsonl` | 1000 | 41.5 | `dense_only_te3small_benchmark` |
| `rankings/A/dense__hotpotqa_probe.jsonl` | 200 | 80.5 | `dense_only_te3small_hotpot_probe` |
| `rankings/A/dense__hotpotqa_test.jsonl` | 1000 | 65.0 | `dense_only_te3small_hotpot_benchmark` |
| `rankings/A/dense__hover_probe.jsonl` | 200 | 29.0 | `dense_only_te3small_hover_probe` |
| `rankings/A/dense__hover_test.jsonl` | 800 | 22.8 | `dense_only_te3small_hover_benchmark` |
| `rankings/A/dense__musique_test.jsonl` | 1000 | 21.4 | `dense_only_te3small_musique_benchmark` |
| `rankings/B/dense__2wiki_test.jsonl` | 1000 | 50.9 | `dense_only_nvembed_benchmark` |
| `rankings/B/dense__hotpotqa_test.jsonl` | 1000 | 86.1 | `dense_only_nvembed_hotpot_benchmark` |
| `rankings/B/dense__hover_test.jsonl` | 800 | 53.1 | `dense_only_nvembed_hover_benchmark` |
| `rankings/B/dense__musique_test.jsonl` | 1000 | 36.9 | `dense_only_nvembed_musique_benchmark` |

### 5. HippoRAG 2 from its official code

`python -m assertrag.eval.hipporag2_baseline --split <split>` (default pool of five facts) and `... --topk 40` (pool of forty; the option sets `linking_top_k` of the released code). `eval/hipporag2_baseline.py` builds the baseline's index with its own code and evaluates its ranking with our scorer. Setting B: `experiments/baselines/setting_b_three_benchmarks.sh`, `experiments/baselines/setting_b_pool40.sh` and `experiments/baselines/setting_b_hover.sh`.

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/A/hipporag2_pool40__2wiki_test.jsonl` | 1000 | 76.6 | `hipporag2_k40_benchmark` |
| `rankings/A/hipporag2_pool40__hotpotqa_test.jsonl` | 1000 | 84.8 | `hipporag2_k40_hotpot_benchmark` |
| `rankings/A/hipporag2_pool40__hover_test.jsonl` | 800 | 49.4 | `hipporag2_k40_hover_benchmark` |
| `rankings/A/hipporag2_pool40__musique_test.jsonl` | 1000 | 35.7 | `hipporag2_k40_musique_benchmark` |
| `rankings/A/hipporag2_pool5__2wiki_test.jsonl` | 1000 | 65.8 | `hipporag2_benchmark` |
| `rankings/A/hipporag2_pool5__hotpotqa_test.jsonl` | 1000 | 77.3 | `hipporag2_hotpot_benchmark` |
| `rankings/A/hipporag2_pool5__hover_probe.jsonl` | 200 | 40.5 | `hipporag2_hover_probe` |
| `rankings/A/hipporag2_pool5__hover_test.jsonl` | 800 | 37.5 | `hipporag2_hover_benchmark` |
| `rankings/A/hipporag2_pool5__musique_test.jsonl` | 1000 | 31.0 | `hipporag2_musique_benchmark` |
| `rankings/B/hipporag2_pool40__2wiki_test.jsonl` | 1000 | 77.7 | `diagh2k40_base_nvembed_benchmark`, `hipporag2_nvembed_k40_benchmark` |
| `rankings/B/hipporag2_pool40__hotpotqa_test.jsonl` | 1000 | 93.6 | `diagh2k40_base_nvembed_hotpot_benchmark`, `hipporag2_nvembed_k40_hotpot_benchmark` |
| `rankings/B/hipporag2_pool40__hover_test.jsonl` | 800 | 70.0 | `diagh2k40_base_nvembed_hover_benchmark`, `hipporag2_nvembed_k40_hover_benchmark` |
| `rankings/B/hipporag2_pool40__musique_test.jsonl` | 1000 | 48.7 | `diagh2k40_base_nvembed_musique_benchmark`, `hipporag2_nvembed_k40_musique_benchmark` |
| `rankings/B/hipporag2_pool5__2wiki_test.jsonl` | 1000 | 74.2 | `hipporag2_nvembed_benchmark` |
| `rankings/B/hipporag2_pool5__hotpotqa_test.jsonl` | 1000 | 92.6 | `hipporag2_nvembed_hotpot_benchmark` |
| `rankings/B/hipporag2_pool5__hover_test.jsonl` | 800 | 64.9 | `hipporag2_nvembed_hover_benchmark` |
| `rankings/B/hipporag2_pool5__musique_test.jsonl` | 1000 | 46.2 | `hipporag2_nvembed_musique_benchmark` |

### 6. IRCoT

`python experiments/baselines/ircot_baseline.py` (our implementation of IRCoT with gpt-4o-mini and dense retrieval with text-embedding-3-small; the usage is in the docstring of the script).

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/A/ircot__2wiki_test.jsonl` | 1000 | 83.9 | `ircot_benchmark` |
| `rankings/A/ircot__hotpotqa_test.jsonl` | 1000 | 84.5 | `ircot_hotpot_benchmark` |
| `rankings/A/ircot__hover_test.jsonl` | 800 | 54.2 | `ircot_hover_benchmark` |
| `rankings/A/ircot__musique_test.jsonl` | 1000 | 39.4 | `ircot_musique_benchmark` |

### 7. AtomicRAG from its code

Three steps: `experiments/baselines/atomicrag_export.py` (export the question set), `experiments/baselines/atomicrag_run.py` (index and retrieve with AtomicRAG's own code, in its own environment) and `experiments/baselines/atomicrag_evaluate.py` (score with our scorer).

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/A/atomicrag__2wiki_test.jsonl` | 1000 | 47.1 | `atomicrag_benchmark` |
| `rankings/A/atomicrag__hover_test.jsonl` | 800 | 39.0 | `atomicrag_hover_benchmark` |

### 8. Seeding ladder (who chooses the seeds)

`python experiments/attribution/seeding_ladder.py <split>`: on the index of AssertRAG, the rungs `lite` (similarity seeds, no LLM), `judge` (HippoRAG 2's LLM filter over forty candidate facts), `analyst` (the analyst's plan), `repair_hop` (plan plus repair) and `v4` (plus packing, i.e. the whole system run again). Setting B: `experiments/attribution/setting_b_attribution.sh` (2WikiMultihopQA) and `experiments/attribution/setting_b_seeding_ladder.sh` (HotpotQA, MuSiQue, HoVer).

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/attribution/setting_A/ladder_analyst_plan__2wiki_test.jsonl` | 1000 | 89.1 | `ladder_analyst_benchmark` |
| `rankings/attribution/setting_A/ladder_analyst_plan__hotpotqa_test.jsonl` | 1000 | 85.0 | `ladder_analyst_hotpot_benchmark` |
| `rankings/attribution/setting_A/ladder_analyst_plan__hover_test.jsonl` | 800 | 62.3 | `ladder_analyst_hover_benchmark` |
| `rankings/attribution/setting_A/ladder_analyst_plan__musique_test.jsonl` | 1000 | 37.4 | `ladder_analyst_musique_benchmark` |
| `rankings/attribution/setting_A/ladder_hipporag2_filter_on_our_index__2wiki_test.jsonl` | 1000 | 91.7 | `ladder_judge_benchmark` |
| `rankings/attribution/setting_A/ladder_hipporag2_filter_on_our_index__hotpotqa_test.jsonl` | 1000 | 86.5 | `ladder_judge_hotpot_benchmark` |
| `rankings/attribution/setting_A/ladder_hipporag2_filter_on_our_index__hover_test.jsonl` | 800 | 60.2 | `ladder_judge_hover_benchmark` |
| `rankings/attribution/setting_A/ladder_hipporag2_filter_on_our_index__musique_test.jsonl` | 1000 | 38.9 | `ladder_judge_musique_benchmark` |
| `rankings/attribution/setting_A/ladder_plan_plus_repair__2wiki_test.jsonl` | 1000 | 94.3 | `ladder_repair_hop_benchmark` |
| `rankings/attribution/setting_A/ladder_plan_plus_repair__hotpotqa_test.jsonl` | 1000 | 86.4 | `ladder_repair_hop_hotpot_benchmark` |
| `rankings/attribution/setting_A/ladder_plan_plus_repair__hover_test.jsonl` | 800 | 67.2 | `ladder_repair_hop_hover_benchmark` |
| `rankings/attribution/setting_A/ladder_plan_plus_repair__musique_test.jsonl` | 1000 | 40.7 | `ladder_repair_hop_musique_benchmark` |
| `rankings/attribution/setting_A/ladder_plus_packing_assertrag_rerun__2wiki_test.jsonl` | 1000 | 96.0 | `ladder_v4_benchmark` |
| `rankings/attribution/setting_A/ladder_plus_packing_assertrag_rerun__hotpotqa_test.jsonl` | 1000 | 90.3 | `ladder_v4_hotpot_benchmark` |
| `rankings/attribution/setting_A/ladder_plus_packing_assertrag_rerun__hover_test.jsonl` | 800 | 73.9 | `ladder_v4_hover_benchmark` |
| `rankings/attribution/setting_A/ladder_plus_packing_assertrag_rerun__musique_test.jsonl` | 1000 | 45.0 | `ladder_v4_musique_benchmark` |
| `rankings/attribution/setting_A/ladder_similarity_seeds_no_llm__2wiki_test.jsonl` | 1000 | 46.9 | `ladder_lite_benchmark` |
| `rankings/attribution/setting_A/ladder_similarity_seeds_no_llm__hotpotqa_test.jsonl` | 1000 | 56.3 | `ladder_lite_hotpot_benchmark` |
| `rankings/attribution/setting_A/ladder_similarity_seeds_no_llm__hover_test.jsonl` | 800 | 19.9 | `ladder_lite_hover_benchmark` |
| `rankings/attribution/setting_A/ladder_similarity_seeds_no_llm__musique_test.jsonl` | 1000 | 21.0 | `ladder_lite_musique_benchmark` |
| `rankings/attribution/setting_B/ladder_analyst_plan__2wiki_test.jsonl` | 1000 | 92.1 | `ladder_analyst_nvembed_benchmark` |
| `rankings/attribution/setting_B/ladder_analyst_plan__hotpotqa_test.jsonl` | 1000 | 90.5 | `ladder_analyst_nvembed_hotpot_benchmark` |
| `rankings/attribution/setting_B/ladder_analyst_plan__hover_test.jsonl` | 800 | 70.6 | `ladder_analyst_nvembed_hover_benchmark` |
| `rankings/attribution/setting_B/ladder_analyst_plan__musique_test.jsonl` | 1000 | 41.5 | `ladder_analyst_nvembed_musique_benchmark` |
| `rankings/attribution/setting_B/ladder_hipporag2_filter_on_our_index__2wiki_test.jsonl` | 1000 | 93.2 | `ladder_judge_nvembed_benchmark` |
| `rankings/attribution/setting_B/ladder_hipporag2_filter_on_our_index__hotpotqa_test.jsonl` | 1000 | 89.9 | `ladder_judge_nvembed_hotpot_benchmark` |
| `rankings/attribution/setting_B/ladder_hipporag2_filter_on_our_index__hover_test.jsonl` | 800 | 69.1 | `ladder_judge_nvembed_hover_benchmark` |
| `rankings/attribution/setting_B/ladder_hipporag2_filter_on_our_index__musique_test.jsonl` | 1000 | 41.4 | `ladder_judge_nvembed_musique_benchmark` |
| `rankings/attribution/setting_B/ladder_plan_plus_repair__2wiki_test.jsonl` | 1000 | 95.5 | `ladder_repair_hop_nvembed_benchmark` |
| `rankings/attribution/setting_B/ladder_plan_plus_repair__hotpotqa_test.jsonl` | 1000 | 90.1 | `ladder_repair_hop_nvembed_hotpot_benchmark` |
| `rankings/attribution/setting_B/ladder_plan_plus_repair__hover_test.jsonl` | 800 | 71.6 | `ladder_repair_hop_nvembed_hover_benchmark` |
| `rankings/attribution/setting_B/ladder_plan_plus_repair__musique_test.jsonl` | 1000 | 42.7 | `ladder_repair_hop_nvembed_musique_benchmark` |
| `rankings/attribution/setting_B/ladder_plus_packing_assertrag_rerun__2wiki_test.jsonl` | 1000 | 97.4 | `ladder_v4_nvembed_benchmark`, `plan_v4_4omini_nvembed_benchmark` |
| `rankings/attribution/setting_B/ladder_plus_packing_assertrag_rerun__hotpotqa_test.jsonl` | 1000 | 92.8 | `ladder_v4_nvembed_hotpot_benchmark`, `plan_v4_4omini_nvembed_hotpot_benchmark` |
| `rankings/attribution/setting_B/ladder_plus_packing_assertrag_rerun__hover_test.jsonl` | 800 | 76.9 | `ladder_v4_nvembed_hover_benchmark`, `plan_v4_4omini_nvembed_hover_benchmark` |
| `rankings/attribution/setting_B/ladder_plus_packing_assertrag_rerun__musique_test.jsonl` | 1000 | 48.5 | `ladder_v4_nvembed_musique_benchmark`, `plan_v4_4omini_nvembed_musique_benchmark` |
| `rankings/attribution/setting_B/ladder_similarity_seeds_no_llm__2wiki_test.jsonl` | 1000 | 57.9 | `ladder_lite_nvembed_benchmark` |
| `rankings/attribution/setting_B/ladder_similarity_seeds_no_llm__hotpotqa_test.jsonl` | 1000 | 69.3 | `ladder_lite_nvembed_hotpot_benchmark` |
| `rankings/attribution/setting_B/ladder_similarity_seeds_no_llm__hover_test.jsonl` | 800 | 29.2 | `ladder_lite_nvembed_hover_benchmark` |
| `rankings/attribution/setting_B/ladder_similarity_seeds_no_llm__musique_test.jsonl` | 1000 | 27.2 | `ladder_lite_nvembed_musique_benchmark` |

### 9. Index decomposition (from the baseline's index to ours)

`python experiments/attribution/index_decomposition.py <split> --cells <cells>` under HippoRAG 2's seeding recipe. Cells: `frag_flat` (unresolved entities, triples as edges), `frag_facts` (unresolved entities, facts as nodes), `canon_facts` (canonical entity memory, facts as nodes), `canon_own` (plus the own-passage term). Labels: `_h2` = on HippoRAG 2's own extraction (`experiments/attribution/convert_hipporag2_openie.py`, then `--graph-suffix _h2 --assertions-suffix _h2 --label _h2`); `_h2k5` = the same with `--filter-topk 5`; `_t80` = fragmented graph with the passage title added as a mention (`python -m assertrag.ingest.graph_builder --split <split> --title-mention --output-suffix _t80`, then `--graph-suffix _t80 --label _t80`). Setting B: `experiments/attribution/setting_b_attribution.sh`.

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/attribution/setting_A/row2_its_extraction_triple_edges_our_code_pool5__2wiki_test.jsonl` | 1000 | 69.4 | `idx_frag_flat_h2k5_benchmark` |
| `rankings/attribution/setting_A/row2_its_extraction_triple_edges_our_code_pool5__hover_test.jsonl` | 800 | 35.0 | `idx_frag_flat_h2k5_hover_benchmark` |
| `rankings/attribution/setting_A/row3_same_pool40__2wiki_test.jsonl` | 1000 | 84.4 | `idx_frag_flat_h2_benchmark` |
| `rankings/attribution/setting_A/row3_same_pool40__hover_test.jsonl` | 800 | 49.1 | `idx_frag_flat_h2_hover_benchmark` |
| `rankings/attribution/setting_A/row4_same_fact_nodes__2wiki_test.jsonl` | 1000 | 87.8 | `idx_frag_facts_h2_benchmark` |
| `rankings/attribution/setting_A/row4_same_fact_nodes__hover_test.jsonl` | 800 | 50.0 | `idx_frag_facts_h2_hover_benchmark` |
| `rankings/attribution/setting_A/row5_our_extraction_fragmented_fact_nodes__2wiki_test.jsonl` | 1000 | 78.9 | `idx_frag_facts_benchmark` |
| `rankings/attribution/setting_A/row5_our_extraction_fragmented_fact_nodes__hover_test.jsonl` | 800 | 52.1 | `idx_frag_facts_hover_benchmark` |
| `rankings/attribution/setting_A/row6_title_as_mention__2wiki_test.jsonl` | 1000 | 87.5 | `idx_frag_facts_t80_benchmark` |
| `rankings/attribution/setting_A/row7_canonical_memory__2wiki_test.jsonl` | 1000 | 89.5 | `idx_canon_facts_benchmark` |
| `rankings/attribution/setting_A/row7_canonical_memory__hotpotqa_test.jsonl` | 1000 | 83.3 | `idx_canon_facts_hotpot_benchmark` |
| `rankings/attribution/setting_A/row7_canonical_memory__hover_test.jsonl` | 800 | 54.2 | `idx_canon_facts_hover_benchmark` |
| `rankings/attribution/setting_A/row7_canonical_memory__musique_test.jsonl` | 1000 | 39.0 | `idx_canon_facts_musique_benchmark` |
| `rankings/attribution/setting_A/row8_mention_links_own_passage__2wiki_test.jsonl` | 1000 | 90.7 | `idx_canon_own_benchmark` |
| `rankings/attribution/setting_A/row8_mention_links_own_passage__hotpotqa_test.jsonl` | 1000 | 85.2 | `idx_canon_own_hotpot_benchmark` |
| `rankings/attribution/setting_A/row8_mention_links_own_passage__hover_test.jsonl` | 800 | 58.6 | `idx_canon_own_hover_benchmark` |
| `rankings/attribution/setting_A/row8_mention_links_own_passage__musique_test.jsonl` | 1000 | 37.5 | `idx_canon_own_musique_benchmark` |
| `rankings/attribution/setting_B/row2_its_extraction_triple_edges_our_code_pool5__2wiki_test.jsonl` | 1000 | 86.7 | `idx_frag_flat_h2k5_nvembed_benchmark` |
| `rankings/attribution/setting_B/row3_same_pool40__2wiki_test.jsonl` | 1000 | 88.4 | `idx_frag_flat_h2_nvembed_benchmark` |
| `rankings/attribution/setting_B/row4_same_fact_nodes__2wiki_test.jsonl` | 1000 | 93.7 | `idx_frag_facts_h2_nvembed_benchmark` |
| `rankings/attribution/setting_B/row5_our_extraction_fragmented_fact_nodes__2wiki_test.jsonl` | 1000 | 85.2 | `idx_frag_facts_nvembed_benchmark` |
| `rankings/attribution/setting_B/row6_title_as_mention__2wiki_test.jsonl` | 1000 | 90.3 | `idx_frag_facts_t80_nvembed_benchmark` |
| `rankings/attribution/setting_B/row7_canonical_memory__2wiki_test.jsonl` | 1000 | 92.0 | `idx_canon_facts_nvembed_benchmark` |
| `rankings/attribution/setting_B/row8_mention_links_own_passage__2wiki_test.jsonl` | 1000 | 93.2 | `idx_canon_own_nvembed_benchmark` |

### 10. Diagnosis inside HippoRAG 2's code, default pool

`python experiments/attribution/baseline_code_diagnosis.py base,s_div,s_cap,c_bd --split <split>`: the reproduced loop of the official code as shipped (`base`), without the node-specificity division (`s_div`), without the cap on seeded entities (`s_cap`) and without both (`c_bd`).

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/baseline_code_diagnosis/setting_A/as_shipped__2wiki_test.jsonl` | 1000 | 65.8 | `diagh2_base_te3small_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/as_shipped__hotpotqa_test.jsonl` | 1000 | 77.2 | `diagh2_base_te3small_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/as_shipped__hover_test.jsonl` | 800 | 37.4 | `diagh2_base_te3small_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/as_shipped__musique_test.jsonl` | 1000 | 31.0 | `diagh2_base_te3small_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_cap_on_seeded_entities__2wiki_test.jsonl` | 1000 | 67.1 | `diagh2_s_cap_te3small_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_cap_on_seeded_entities__hotpotqa_test.jsonl` | 1000 | 77.5 | `diagh2_s_cap_te3small_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_cap_on_seeded_entities__hover_test.jsonl` | 800 | 37.6 | `diagh2_s_cap_te3small_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_cap_on_seeded_entities__musique_test.jsonl` | 1000 | 30.6 | `diagh2_s_cap_te3small_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_node_specificity__2wiki_test.jsonl` | 1000 | 67.9 | `diagh2_s_div_te3small_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_node_specificity__hotpotqa_test.jsonl` | 1000 | 73.6 | `diagh2_s_div_te3small_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_node_specificity__hover_test.jsonl` | 800 | 34.4 | `diagh2_s_div_te3small_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_node_specificity__musique_test.jsonl` | 1000 | 31.5 | `diagh2_s_div_te3small_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_node_specificity_no_cap__2wiki_test.jsonl` | 1000 | 70.1 | `diagh2_c_bd_te3small_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_node_specificity_no_cap__hotpotqa_test.jsonl` | 1000 | 73.5 | `diagh2_c_bd_te3small_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_node_specificity_no_cap__hover_test.jsonl` | 800 | 34.9 | `diagh2_c_bd_te3small_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/no_node_specificity_no_cap__musique_test.jsonl` | 1000 | 31.8 | `diagh2_c_bd_te3small_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/as_shipped__2wiki_test.jsonl` | 1000 | 74.2 | `diagh2_base_nvembed_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/as_shipped__hotpotqa_test.jsonl` | 1000 | 92.6 | `diagh2_base_nvembed_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/as_shipped__hover_test.jsonl` | 800 | 64.9 | `diagh2_base_nvembed_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/as_shipped__musique_test.jsonl` | 1000 | 46.2 | `diagh2_base_nvembed_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_cap_on_seeded_entities__2wiki_test.jsonl` | 1000 | 76.3 | `diagh2_s_cap_nvembed_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_cap_on_seeded_entities__hotpotqa_test.jsonl` | 1000 | 92.8 | `diagh2_s_cap_nvembed_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_cap_on_seeded_entities__musique_test.jsonl` | 1000 | 46.4 | `diagh2_s_cap_nvembed_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_node_specificity__2wiki_test.jsonl` | 1000 | 83.3 | `diagh2_s_div_nvembed_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_node_specificity__hotpotqa_test.jsonl` | 1000 | 90.7 | `diagh2_s_div_nvembed_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_node_specificity__hover_test.jsonl` | 800 | 62.5 | `diagh2_s_div_nvembed_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_node_specificity__musique_test.jsonl` | 1000 | 46.2 | `diagh2_s_div_nvembed_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_node_specificity_no_cap__2wiki_test.jsonl` | 1000 | 83.5 | `diagh2_c_bd_nvembed_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_node_specificity_no_cap__hotpotqa_test.jsonl` | 1000 | 90.4 | `diagh2_c_bd_nvembed_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/no_node_specificity_no_cap__musique_test.jsonl` | 1000 | 46.7 | `diagh2_c_bd_nvembed_musique_benchmark` |

### 11. Diagnosis inside HippoRAG 2's code, pool of forty

`python experiments/attribution/pool_and_node_specificity.py --split <split> --fact-pool 40`: the same loop with a pool of forty facts, with and without the node-specificity division. Setting B: `experiments/baselines/setting_b_pool40.sh`, `experiments/baselines/setting_b_hover.sh`.

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/baseline_code_diagnosis/setting_A/pool40_as_shipped__2wiki_test.jsonl` | 1000 | 76.6 | `diagh2k40_base_te3small_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/pool40_as_shipped__hotpotqa_test.jsonl` | 1000 | 84.8 | `diagh2k40_base_te3small_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/pool40_as_shipped__hover_test.jsonl` | 800 | 49.9 | `diagh2k40_base_te3small_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/pool40_as_shipped__musique_test.jsonl` | 1000 | 35.9 | `diagh2k40_base_te3small_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/pool40_no_node_specificity__2wiki_test.jsonl` | 1000 | 83.7 | `diagh2k40_s_div_te3small_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/pool40_no_node_specificity__hotpotqa_test.jsonl` | 1000 | 83.5 | `diagh2k40_s_div_te3small_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/pool40_no_node_specificity__hover_test.jsonl` | 800 | 51.0 | `diagh2k40_s_div_te3small_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_A/pool40_no_node_specificity__musique_test.jsonl` | 1000 | 37.9 | `diagh2k40_s_div_te3small_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/pool40_as_shipped__2wiki_test.jsonl` | 1000 | 77.7 | `diagh2k40_base_nvembed_benchmark`, `hipporag2_nvembed_k40_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/pool40_as_shipped__hotpotqa_test.jsonl` | 1000 | 93.6 | `diagh2k40_base_nvembed_hotpot_benchmark`, `hipporag2_nvembed_k40_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/pool40_as_shipped__hover_test.jsonl` | 800 | 70.0 | `diagh2k40_base_nvembed_hover_benchmark`, `hipporag2_nvembed_k40_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/pool40_as_shipped__musique_test.jsonl` | 1000 | 48.7 | `diagh2k40_base_nvembed_musique_benchmark`, `hipporag2_nvembed_k40_musique_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/pool40_no_node_specificity__2wiki_test.jsonl` | 1000 | 85.5 | `diagh2k40_s_div_nvembed_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/pool40_no_node_specificity__hotpotqa_test.jsonl` | 1000 | 92.8 | `diagh2k40_s_div_nvembed_hotpot_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/pool40_no_node_specificity__hover_test.jsonl` | 800 | 69.9 | `diagh2k40_s_div_nvembed_hover_benchmark` |
| `rankings/baseline_code_diagnosis/setting_B/pool40_no_node_specificity__musique_test.jsonl` | 1000 | 48.5 | `diagh2k40_s_div_nvembed_musique_benchmark` |

### 12. A stronger LLM at query time

HippoRAG 2: `python -m assertrag.eval.hipporag2_baseline --split <split> [--topk 40] --query-llm deepseek-chat` (`experiments/checks/hipporag2_stronger_llm.sh`; on MuSiQue also with `--query-llm deepseek-reasoner`). AssertRAG with deepseek-chat as the model of the planner: the command of the frozen system with `--model-id deepseek-chat` (`experiments/checks/assertrag_stronger_llm.py` on HoVer).

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/stronger_llm/assertrag_deepseek-chat__2wiki_test.jsonl` | 1000 | 97.7 | `plan_v4_deepseek_benchmark` |
| `rankings/stronger_llm/assertrag_deepseek-chat__hotpotqa_test.jsonl` | 1000 | 93.0 | `plan_v4_deepseek_hotpot_benchmark` |
| `rankings/stronger_llm/assertrag_deepseek-chat__hover_test.jsonl` | 800 | 84.2 | `plan_v4_deepseek_hover_benchmark` |
| `rankings/stronger_llm/assertrag_deepseek-chat__musique_test.jsonl` | 1000 | 53.2 | `plan_v4_deepseek_musique_benchmark` |
| `rankings/stronger_llm/hipporag2_pool40_deepseek-chat__2wiki_test.jsonl` | 1000 | 78.6 | `hipporag2_k40_dsfilter_benchmark` |
| `rankings/stronger_llm/hipporag2_pool40_deepseek-chat__hotpotqa_test.jsonl` | 1000 | 88.7 | `hipporag2_k40_dsfilter_hotpot_benchmark` |
| `rankings/stronger_llm/hipporag2_pool40_deepseek-chat__hover_test.jsonl` | 800 | 53.0 | `hipporag2_k40_dsfilter_hover_benchmark` |
| `rankings/stronger_llm/hipporag2_pool40_deepseek-chat__musique_test.jsonl` | 1000 | 40.5 | `hipporag2_k40_dsfilter_musique_benchmark` |
| `rankings/stronger_llm/hipporag2_pool40_deepseek-reasoner__musique_test.jsonl` | 1000 | 42.7 | `hipporag2_k40_dsrfilter_musique_benchmark` |
| `rankings/stronger_llm/hipporag2_pool5_deepseek-chat__2wiki_test.jsonl` | 1000 | 68.7 | `hipporag2_dsfilter_benchmark` |
| `rankings/stronger_llm/hipporag2_pool5_deepseek-chat__hotpotqa_test.jsonl` | 1000 | 78.9 | `hipporag2_dsfilter_hotpot_benchmark` |
| `rankings/stronger_llm/hipporag2_pool5_deepseek-chat__hover_test.jsonl` | 800 | 39.0 | `hipporag2_dsfilter_hover_benchmark` |
| `rankings/stronger_llm/hipporag2_pool5_deepseek-chat__musique_test.jsonl` | 1000 | 32.6 | `hipporag2_dsfilter_musique_benchmark` |

### 13. Replay of the frozen system from its cache: seeds against propagation

`python experiments/attribution/replay_frozen_system.py <split> <output.json>`: one instrumented pass per question from the cache of LLM answers; it records the ranking by the seed vector alone, by the full propagation before packing and after packing, and every LLM call with its role and token counts (`supplementary_archive/llm_calls/assertrag__*`). These files have no separate run name: they are written by the replay itself.

| Archive file | Questions | FC@5 | Run |
|---|---|---|---|
| `rankings/seeds_vs_propagation/assertrag_replayed__2wiki_probe.jsonl` | 200 | 97.0 | written by the replay |
| `rankings/seeds_vs_propagation/assertrag_replayed__2wiki_test.jsonl` | 1000 | 95.9 | written by the replay |
| `rankings/seeds_vs_propagation/assertrag_replayed__hotpotqa_probe.jsonl` | 200 | 97.5 | written by the replay |
| `rankings/seeds_vs_propagation/assertrag_replayed__hotpotqa_test.jsonl` | 1000 | 90.4 | written by the replay |
| `rankings/seeds_vs_propagation/assertrag_replayed__hover_test.jsonl` | 800 | 73.6 | written by the replay |
| `rankings/seeds_vs_propagation/assertrag_replayed__musique_test.jsonl` | 1000 | 44.9 | written by the replay |
| `rankings/seeds_vs_propagation/full_propagation_before_packing__2wiki_probe.jsonl` | 200 | 94.0 | written by the replay |
| `rankings/seeds_vs_propagation/full_propagation_before_packing__2wiki_test.jsonl` | 1000 | 94.3 | written by the replay |
| `rankings/seeds_vs_propagation/full_propagation_before_packing__hotpotqa_probe.jsonl` | 200 | 96.5 | written by the replay |
| `rankings/seeds_vs_propagation/full_propagation_before_packing__hotpotqa_test.jsonl` | 1000 | 86.1 | written by the replay |
| `rankings/seeds_vs_propagation/full_propagation_before_packing__hover_test.jsonl` | 800 | 67.0 | written by the replay |
| `rankings/seeds_vs_propagation/full_propagation_before_packing__musique_test.jsonl` | 1000 | 41.0 | written by the replay |
| `rankings/seeds_vs_propagation/seed_vector_alone__2wiki_probe.jsonl` | 200 | 90.0 | written by the replay |
| `rankings/seeds_vs_propagation/seed_vector_alone__2wiki_test.jsonl` | 1000 | 93.4 | written by the replay |
| `rankings/seeds_vs_propagation/seed_vector_alone__hotpotqa_probe.jsonl` | 200 | 94.5 | written by the replay |
| `rankings/seeds_vs_propagation/seed_vector_alone__hotpotqa_test.jsonl` | 1000 | 84.4 | written by the replay |
| `rankings/seeds_vs_propagation/seed_vector_alone__hover_test.jsonl` | 800 | 63.9 | written by the replay |
| `rankings/seeds_vs_propagation/seed_vector_alone__musique_test.jsonl` | 1000 | 32.3 | written by the replay |

### 14. Exploratory extensions (not results of the frozen system)

Provenance packing and a reasoning analyst, tried on the long chains of MuSiQue. The rankings are kept in the archive because the supplementary tables on long chains use them; the code that produced them is not part of this repository.

| Archive file | Questions | FC@5 |
|---|---|---|
| `rankings/exploratory/assertrag_provenance_packing_deepseek-chat__2wiki_test.jsonl` | 1000 | 97.7 |
| `rankings/exploratory/assertrag_provenance_packing_deepseek-chat__hotpotqa_test.jsonl` | 1000 | 94.9 |
| `rankings/exploratory/assertrag_provenance_packing_deepseek-chat__hover_test.jsonl` | 800 | 84.5 |
| `rankings/exploratory/assertrag_provenance_packing_deepseek-chat__musique_test.jsonl` | 1000 | 58.8 |
| `rankings/exploratory/assertrag_provenance_packing_gpt-4o-mini__2wiki_test.jsonl` | 1000 | 95.5 |
| `rankings/exploratory/assertrag_provenance_packing_gpt-4o-mini__hotpotqa_test.jsonl` | 1000 | 91.5 |
| `rankings/exploratory/assertrag_provenance_packing_gpt-4o-mini__musique_test.jsonl` | 1000 | 47.7 |
| `rankings/exploratory/assertrag_provenance_packing_reasoning_analyst__musique_test.jsonl` | 1000 | 62.5 |
| `rankings/exploratory/assertrag_provenance_packing_same_model_reasoning_off__musique_test.jsonl` | 1000 | 58.7 |

## Measurements that are not rankings

| What | Where it is used | Script and configuration | Output |
|---|---|---|---|
| LLM calls and tokens per question, AssertRAG | table of LLM calls of the article | `experiments/attribution/replay_frozen_system.py <split> <output.json>` (replay from the cache) | `supplementary_archive/llm_calls/assertrag__<set>.jsonl` |
| Route by which each approved fact and each gold passage enters | supplementary tables on the dissimilar chains | `experiments/attribution/replay_fact_routes.py`, `experiments/attribution/replay_passage_routes.py <split> <output.json>` | `supplementary_archive/selection_routes/assertrag__<set>.jsonl` |
| Answer scores (EM, F1, JSR) with the reader | reader paragraph and table of the article | `python -m assertrag.eval.answer_reader <run> --split <split>` (reader: Llama-3.3-70B; `experiments/checks/warm_reader_cache.py`, `experiments/checks/reader_musique.sh`) | not in the archive |
| Example of Section 6.3 (the first lady) | Section 6.3 | `experiments/attribution/worked_example_trace.py` (trace from the cache) | printed |
| SciFact | paragraph "A benchmark without chains" | `experiments/checks/prepare_scifact.py`, then the indexing and run commands of the README on the split `scifact_benchmark` (runs `plan_v4_4omini_scifact_benchmark`, `hipporag2_scifact_benchmark`, `dense_only_te3small_scifact_benchmark`) | not in the archive |
| Closing the parametric channel of the analyst | Appendix A of the article | `experiments/checks/closed_parametric_channel.py` | not in the archive |

The call logs of the no-graph control (`supplementary_archive/llm_calls/control_no_graph__<set>.jsonl`) and the latency and indexing-cost figures of the article were measured with scripts that are not part of this repository.

## Analyses computed from the archive, without API access

| Script (in `supplementary_archive/`) | What it recomputes |
|---|---|
| `score.py` | R@5 and FC@5 of every ranking file (`--check`), the headline comparison (`--main`), and the paired bootstrap interval between any two files |
| `dissimilar_stratum.py` | the seeding ladder on the chains with a gold passage beyond dense rank twenty, and the tables on those chains |
| `index_steps_by_stratum.py` | the margin over the forty-fact baseline step by step, over all chains and by stratum of dense rank, in both settings |
| `encoder_shift.py` | what the 7B encoder changes from setting A to setting B |
| `bridge_title_rule.py` | bridge passages by dense rank and the two checks of the title rule |

The table numbers that each script and each ranking file supports are given in `supplementary_archive/README.md` and in
the last column of `supplementary_archive/MANIFEST.csv`.
