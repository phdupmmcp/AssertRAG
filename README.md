# AssertRAG: code and log of runs

Anonymized repository for the paper *AssertRAG: Seeding the Bridge for Full-Chain Multi-Hop Retrieval*.

![Overview of AssertRAG: the problem (a gold passage dissimilar to the question), the index of reified assertions, the bounded planner, seeding with a single propagation in closed form, and FC@5 by dense rank of the hardest gold passage with paired differences and 95% intervals](docs/visual_abstract.svg)

| Path | Content |
|---|---|
| `src/assertrag/` | The system and its evaluation harness. |
| `experiments/` | The scripts of the experiments, in three folders: `baselines/`, `attribution/` and `checks/`. |
| `RUNS.md` | The log of runs: for each family of runs, the command and the run behind each ranking file of the archive. |
| `AssertRAG_supplementary_material.pdf` | The supplementary document of the paper. |
| `docs/visual_abstract.svg` | The overview shown above: problem, method and result on a real question. |

The supplementary archive is not stored in this repository. It is the file submitted with the paper as supplementary
data: prompts, question identifiers with gold passages, the per-question rankings of every system and setting (212
files), `MANIFEST.csv` (file to tables) and the scripts that recompute the tables. Its own `README.md` describes it.

## Recomputing the tables without API access

Unpack the supplementary archive at the root of this repository under the name `supplementary_archive/`; `RUNS.md`
and the scripts refer to it by that path. Only the Python standard library is needed (`encoder_shift.py` also needs
numpy).

```bash
cd supplementary_archive
python score.py --main        # the headline comparison: AssertRAG against HippoRAG 2 with a pool of forty facts,
                              # four test sets, paired bootstrap intervals
python score.py --check       # recomputes R@5 and FC@5 of the 212 ranking files and compares them with MANIFEST.csv
python score.py rankings/A/assertrag__hover_test.jsonl rankings/A/control_no_graph__hover_test.jsonl
python dissimilar_stratum.py          # the chains with a gold passage beyond dense rank twenty
python index_steps_by_stratum.py      # the margin step by step, by stratum of dense rank
python encoder_shift.py               # what the 7B encoder changes from setting A to setting B
python bridge_title_rule.py           # bridge passages by dense rank
```

## Code

| Module of `src/assertrag/` | Content |
|---|---|
| `ingest/assertion_extraction.py` | Assertion extraction: one LLM call per passage. |
| `ingest/entity_memory.py` | Canonical entity memory, built from the corpus alone. |
| `ingest/graph_builder.py` | The graph of facts, entities and passages. |
| `retrieval/fact_graph.py` | Index access, seeding and propagation (personalized PageRank) over the fact graph. |
| `retrieval/planner.py` | The planner: analyst, repair and packing, with their three prompts and the cache of LLM answers. |
| `retrieval/frozen_system.py` | The frozen system evaluated in the paper (`FrozenSystem.v4`) and its call counting. |
| `retrieval/no_graph_control.py` | The no-graph control: the same planner over dense passage retrieval. |
| `retrieval/ablations.py` | Ablations of the frozen system. |
| `retrieval/local_encoder.py` | NV-Embed-v2 on GPU (setting B). |
| `eval/benchmarks.py` | Question sets, corpora and metrics (R@k, FC@k). |
| `eval/run_system.py` | Runs AssertRAG or the no-graph control on a question set and scores it. |
| `eval/hipporag2_baseline.py` | HippoRAG 2 from its official code: pool size and query-time LLM. |
| `eval/paired_bootstrap.py` | Paired bootstrap between two runs. |
| `eval/answer_reader.py` | Reader and answer scores. |

| Folder of `experiments/` | Scripts |
|---|---|
| `baselines/` | Dense retrieval, IRCoT, AtomicRAG from its code (three steps), and the launchers of setting B (`setting_b_*.sh`). |
| `attribution/` | Where the margin comes from: the seeding ladder (`seeding_ladder.py`), the index decomposition (`index_decomposition.py`, `convert_hipporag2_openie.py`), the diagnosis inside the baseline's code (`baseline_code_diagnosis.py`, `pool_and_node_specificity.py`), the replays of the frozen system from its cache (`replay_*.py`) and the worked example of the paper (`worked_example_trace.py`). |
| `checks/` | A stronger LLM at query time for both systems, the closed parametric channel of the analyst, the reader on MuSiQue, and the preparation of SciFact. |

Every script opens with a docstring that gives what it does, how to run it, its inputs and its outputs.

## Repeating a run (API access needed)

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # API keys
git clone https://github.com/OSU-NLP-Group/HippoRAG.git
cd HippoRAG && git checkout c617143 && pip install -e . && cd ..
export PYTHONPATH=src
```

The question sets and corpora of 2WikiMultihopQA, HotpotQA and MuSiQue are the ones released with HippoRAG 2, and the
HoVer set is the one prepared by CatRAG; they are not redistributed here. They are read from
`HippoRAG/reproduce/dataset/` and `CatRAG/reproduce/dataset/` under the root of this repository (the paths are set in
`src/assertrag/eval/benchmarks.py`). Indexes, embeddings and caches are written under `artifacts/wiki2/`.

```bash
# index 2WikiMultihopQA (split "benchmark"): extraction, canonical entity memory, graph
python -m assertrag.ingest.assertion_extraction --split benchmark
python -m assertrag.ingest.entity_memory        --split benchmark --ver _v4
python -m assertrag.ingest.graph_builder        --split benchmark --canonical --ver _v4
# AssertRAG (frozen system) and the no-graph control
python -m assertrag.eval.run_system --split benchmark --model-id gpt-4o-mini --run-name plan_v4_4omini_benchmark
python -m assertrag.eval.run_system --split benchmark --model-id gpt-4o-mini --system dense --run-name dense_plan_4omini_benchmark
# HippoRAG 2 from its code, default pool and pool of forty
python -m assertrag.eval.hipporag2_baseline --split benchmark
python -m assertrag.eval.hipporag2_baseline --split benchmark --topk 40
# paired bootstrap between two runs
python -m assertrag.eval.paired_bootstrap plan_v4_4omini_benchmark hipporag2_k40_benchmark
```

The other splits are `hotpot_benchmark`, `musique_benchmark` and `hover_benchmark`; setting B (NV-Embed-v2) is selected
with `WIKI2_EMB=nvembed`. The command of every other run is in `RUNS.md`.

## Notes

- LLM calls are cached by model and prompt and run at temperature 0. Question embeddings are not cached, so a repeated
  run can meet a slightly different candidate list and make a few new calls (the paper reports the size of this effect).
- Indexes, embeddings and LLM caches are not included (several gigabytes); they are rebuilt by the commands above.
- The code covers the system, the baselines and the experiments behind the main results. The scripts that measured
  latency and indexing cost, and the exploratory extensions on long chains, are not included; their rankings and call
  logs are in the supplementary archive (`rankings/exploratory/`, `llm_calls/`).
