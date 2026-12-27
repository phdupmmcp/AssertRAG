"""AtomicRAG baseline, step 2 of 3: index and retrieve with AtomicRAG's own code.

It runs in AtomicRAG's own environment, without our code. Setting A models: gpt-4o-mini and text-embedding-3-small.

Run:    AtomicRAG_ext/.venv/bin/python -I experiments/baselines/atomicrag_run.py <split> [--concurrency 24] [--smoke]
Input:  artifacts/wiki2/atomicrag_<split>/input_<split>.json (written by atomicrag_export.py)
Output: artifacts/wiki2/atomicrag_<split>/output_<split>.json: for each question, the passage ranking of the full
        pipeline and of its PPR alone, plus token counts and times.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "AtomicRAG_ext" / "repo"
STUBS = ROOT / "AtomicRAG_ext" / "stubs"
WIKI2 = ROOT / "artifacts" / "wiki2"

LLM_MODEL = "gpt-4o-mini"
EMB_MODEL = "text-embedding-3-small"
# OpenAI list prices (USD per million tokens), for the cost estimate only
PRICE = {"llm_in": 0.150, "llm_out": 0.600, "emb": 0.020}
KMAX = 20


def load_api_key() -> None:
    """Load OPENAI_API_KEY from .env into the environment."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.partition("=")[2].strip().strip('"').strip("'")
            return
    raise SystemExit("OPENAI_API_KEY not found in .env")


def stage_of(msgs, docs_set=frozenset()) -> str:
    """Name the stage of an LLM call from the start of its first message."""
    try:
        first = msgs[0]["content"]
        body = first if isinstance(first, str) else str(first)
    except Exception:
        return "other_stage"
    if body.startswith("Your task is to extract named entities"):
        last = msgs[-1].get("content") if isinstance(msgs[-1], dict) else None
        return "passage_ner" if last in docs_set else "query_ner"
    if body.startswith("You're a very effective entity extraction system"):
        return "query_ner"
    if body.startswith("Your task is to extract both RDF triples"):
        return "joint_extraction"
    if body.startswith("You are an expert assistant for a knowledge-graph RAG system"):
        return "question_analysis"
    if body.startswith("Your input fields are:"):
        return "atomic_screening"
    return "other_stage"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("split")
    ap.add_argument("--concurrency", type=int, default=24, help="max_concurrency of AtomicRAG (its default is 200)")
    ap.add_argument("--topk", type=int, default=25, help="retrieval_top_k (atoms); 25 in its paper")
    ap.add_argument("--smoke", action="store_true", help="small test: 3 questions, their gold passages + 20 passages")
    ap.add_argument("--repair", action="store_true",
                    help="repaired variant: normalizes the entities of each atom with text_processing before "
                         "hashing them (as its code does with the nodes), so that the atom-entity edges "
                         "survive add_new_edges; reuses the OpenIE, embeddings and LLM cache of atomicrag_<split>")
    args = ap.parse_args()

    load_api_key()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(STUBS))
    sys.path.insert(0, str(REPO))

    import numpy as np  # noqa: E402
    from atomicrag.utils.config_utils import BaseConfig  # noqa: E402
    from atomicrag.atomicrag import AtomicRAG  # noqa: E402
    from atomicrag.utils.misc_utils import compute_mdhash_id  # noqa: E402
    from atomicrag.information_extraction import openie_openai  # noqa: E402
    from atomicrag.embedding_model import OpenAI as emb_openai  # noqa: E402

    # --- two small fixes to its code
    # (1) its extractor parses the model's JSON with eval(): replaced by ast.literal_eval
    openie_openai.eval = ast.literal_eval
    # (2) its embedding client stops on a failed batch: retries added, embedding tokens counted
    usage_stats = {"emb_calls": 0, "emb_tokens": 0, "llm": {}}

    def encode_with_retries(self, texts):
        texts = [t.replace("\n", " ") for t in texts]
        texts = [t if t != "" else " " for t in texts]
        for attempt in range(6):
            try:
                resp = self.client.embeddings.create(input=texts, model=self.embedding_model_name)
                usage_stats["emb_calls"] += 1
                usage_stats["emb_tokens"] += int(getattr(resp.usage, "total_tokens", 0) or 0)
                return np.array([v.embedding for v in resp.data])
            except Exception as exc:  # noqa: BLE001
                if attempt == 5:
                    raise
                print(f"[emb] failure {type(exc).__name__}: retry {attempt + 1}", flush=True)
                time.sleep(min(60, 2 ** (attempt + 1)))

    emb_openai.OpenAIEmbeddingModel.encode = encode_with_retries

    # --- data
    split = args.split
    folder = WIKI2 / f"atomicrag_{split}{'_smoke' if args.smoke else ''}{'_fix' if args.repair else ''}"
    if args.repair and not folder.exists():
        import shutil
        base = WIKI2 / f"atomicrag_{split}"
        sub = f"{LLM_MODEL}_{EMB_MODEL}"
        (folder / sub).mkdir(parents=True)
        shutil.copy2(base / f"openie_results_ner_{LLM_MODEL}.json", folder / f"openie_results_ner_{LLM_MODEL}.json")
        for d in ("entity_embeddings", "fragment_embeddings"):
            shutil.copytree(base / sub / d, folder / sub / d)
        shutil.copytree(base / "llm_cache", folder / "llm_cache")
        print(f"[fix] reused artifacts copied from {base} a {folder}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    entry = json.loads((WIKI2 / f"atomicrag_{split}" / f"input_{split}.json").read_text(encoding="utf-8"))
    questions, corpus = entry["questions"], entry["corpus"]
    if args.smoke:
        gold_answers = {t for q in questions[:3] for t, _ in q["supporting_facts"]}
        corpus = [c for c in corpus if c["title"] in gold_answers] + corpus[:20]
        questions = questions[:3]

    docs = [f"{c['base_title']}\n{c['text']}" for c in corpus]
    doc_to_title = {compute_mdhash_id(d, "doc-"): c["title"] for d, c in zip(docs, corpus)}
    assert len(doc_to_title) == len(corpus), "document collision"

    # --- configuration (as in its run script and its paper)
    cfg = BaseConfig(
        save_dir=str(folder),
        llm_base_url=None,
        llm_name=LLM_MODEL,
        embedding_model_name=EMB_MODEL,
        force_index_from_scratch=False,
        force_openie_from_scratch=False,
        retrieval_top_k=args.topk,
        qa_top_k=args.topk,
        passage_node_weight=0.1,
        damping=0.3,
        embedding_batch_size=128,
        max_new_tokens=None,
        max_retry_attempts=5,
    )
    cfg.max_concurrency = args.concurrency

    rag = AtomicRAG(global_config=cfg)

    if args.repair:
        # fix: atom entities are normalized like entity nodes, so that atoms are not left isolated
        from atomicrag.utils.misc_utils import text_processing
        _bhfc_original = rag.build_hierarchical_fragment_connections

        def _bhfc_repaired(doc_ids, doc_fragments, doc_fragment_entities):
            normalized = [[[text_processing(e) for e in ents] for ents in doc] for doc in doc_fragment_entities]
            return _bhfc_original(doc_ids, doc_fragments, normalized)

        rag.build_hierarchical_fragment_connections = _bhfc_repaired

    # token counter per stage, wrapping its LLM client
    ainfer_original = rag.llm_model.ainfer
    docs_set = frozenset(docs)

    async def ainfer_counted(*a, **k):
        msgs = a[0] if a else k.get("messages")
        stage = stage_of(msgs, docs_set)
        res = await ainfer_original(*a, **k)
        _, meta, cache = res
        d = usage_stats["llm"].setdefault(stage, {"call_count": 0, "cache": 0, "prompt_tokens": 0, "completion_tokens": 0})
        if cache:
            d["cache"] += 1
        else:
            d["call_count"] += 1
            d["prompt_tokens"] += int(meta.get("prompt_tokens", 0) or 0)
            d["completion_tokens"] += int(meta.get("completion_tokens", 0) or 0)
        return res

    rag.llm_model.ainfer = ainfer_counted

    query_list = [q["question"] for q in questions]
    timings = {}

    async def run_async():
        t0 = time.time()
        rag.index(docs)
        timings["indexing_s"] = time.time() - t0
        print(f"[idx] {len(docs)} docs in {timings['indexing_s']:.0f} s", flush=True)
        t1 = time.time()
        sols = await rag.retrieve_async(queries=query_list, num_to_retrieve=args.topk)
        timings["official_retrieval_s"] = time.time() - t1
        return sols

    sols = asyncio.run(run_async())
    assert len(sols) == len(query_list)

    # --- atom to passages
    frag_to_titles: dict[str, list[str]] = {}
    for doc_id, frags in rag.doc_to_fragment_ids.items():
        for f in frags:
            frag_to_titles.setdefault(f, []).append(doc_to_title[doc_id])
    unmapped = [k for k in rag.fragment_node_keys if k not in frag_to_titles]
    print(f"[map] {len(rag.fragment_node_keys)} atoms in the index, {len(unmapped)} without passage", flush=True)

    def passages_of(frag_keys, cap=KMAX, already=None):
        order = list(already or [])
        seen = set(order)
        for k in frag_keys:
            for t in frag_to_titles.get(k, []):
                if t not in seen:
                    seen.add(t)
                    order.append(t)
                    if len(order) >= cap:
                        return order
        return order

    # --- variant: PPR of the question alone
    t2 = time.time()
    ppr_per_question = []
    for q in query_list:
        ids, _ = rag.graph_search_with_fact_entities(query=q, passage_node_weight=cfg.passage_node_weight)
        ppr_per_question.append(passages_of((rag.fragment_node_keys[i] for i in ids.tolist()), cap=KMAX))
    timings["ppr_only_s"] = time.time() - t2

    # --- output per question
    by_question = []
    n_dec = 0
    for q, sol, ppr in zip(questions, sols, ppr_per_question):
        assert sol.question == q["question"]
        frags = list(sol.docs)
        ckeys = [compute_mdhash_id(f, "fragment-") for f in frags]
        official_plain = passages_of(ckeys, cap=KMAX)
        official = passages_of([], cap=KMAX, already=official_plain)
        for t in ppr:
            if len(official) >= KMAX:
                break
            if t not in official:
                official.append(t)
        meta = sol.decomposition_metadata or {}
        n_dec += int(bool(meta.get("is_decomposed")))
        by_question.append({
            "_id": q["_id"], "type": q["type"], "question": q["question"],
            "official": official, "n_official_unpadded": len(official_plain),
            "ppr": ppr,
            "n_final_atoms": len(frags),
            "unmapped_atoms": sum(1 for k in ckeys if k not in frag_to_titles),
            "decomposed": bool(meta.get("is_decomposed")),
            "complexity": meta.get("complexity_score"),
            "n_sub": meta.get("num_sub_questions", 0),
            "subquestions": [s.get("question") for s in meta.get("sub_questions", [])],
            "final_atoms": frags,
        })

    # --- cost
    tot_in = sum(d["prompt_tokens"] for d in usage_stats["llm"].values())
    tot_out = sum(d["completion_tokens"] for d in usage_stats["llm"].values())
    cost = {
        "llm_prompt_tokens": tot_in, "llm_completion_tokens": tot_out, "emb_tokens": usage_stats["emb_tokens"],
        "usd_llm": tot_in / 1e6 * PRICE["llm_in"] + tot_out / 1e6 * PRICE["llm_out"],
        "usd_emb": usage_stats["emb_tokens"] / 1e6 * PRICE["emb"],
    }
    cost["usd_total"] = cost["usd_llm"] + cost["usd_emb"]
    by_stage = {}
    for stage, d in usage_stats["llm"].items():
        by_stage[stage] = dict(d, usd=d["prompt_tokens"] / 1e6 * PRICE["llm_in"] + d["completion_tokens"] / 1e6 * PRICE["llm_out"])

    output = {
        "split": split, "smoke": args.smoke, "repaired": args.repair, "n_questions": len(questions), "n_docs": len(docs),
        "config": {"llm": LLM_MODEL, "emb": EMB_MODEL, "retrieval_top_k": args.topk,
                   "passage_node_weight": cfg.passage_node_weight, "damping": cfg.damping,
                   "synonymy_edge_sim_threshold": cfg.synonymy_edge_sim_threshold,
                   "synonymy_edge_topk": cfg.synonymy_edge_topk, "entity_top_k": cfg.entity_top_k,
                   "entity_sim_threshold": cfg.entity_sim_threshold, "entity_node_weight": cfg.entity_node_weight,
                   "max_concurrency": cfg.max_concurrency, "unified_extraction": cfg.unified_extraction,
                   "max_sub_questions": rag.query_decomposer.max_sub_questions,
                   "complexity_threshold": rag.query_decomposer.complexity_threshold},
        "graph": rag.get_graph_info(),
        "n_entities": len(rag.entity_node_keys), "n_atoms": len(rag.fragment_node_keys),
        "atoms_without_passage": len(unmapped),
        "decomposed_questions": n_dec,
        "timings_s": timings,
        "atomicrag_stats": rag.get_statistics(),
        "llm_usage_by_stage": by_stage, "emb_usage": {"call_count": usage_stats["emb_calls"], "tokens": usage_stats["emb_tokens"]},
        "cost_usd": cost, "prices": PRICE,
        "by_question": by_question,
    }
    fpath = folder / f"output_{split}.json"
    fpath.write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n== AtomicRAG {split}{' (smoke test)' if args.smoke else ''}{' (repaired)' if args.repair else ''} ==")
    print(f"docs {len(docs)}  entities {output['n_entities']}  atoms {output['n_atoms']}  graph {output['graph']}")
    print(f"questions {len(questions)}  decomposed {n_dec}  "
          f"final atoms per question {np.mean([p['n_final_atoms'] for p in by_question]):.1f}  "
          f"passages without padding per question {np.mean([p['n_official_unpadded'] for p in by_question]):.1f}")
    print("timings", {k: round(v) for k, v in timings.items()})
    for stage, d in by_stage.items():
        print(f"  {stage:22s} calls {d['call_count']:6d} cache {d['cache']:6d} in {d['prompt_tokens']:10d} out {d['completion_tokens']:9d}  {d['usd']:.3f} $")
    print(f"  embedding: {usage_stats['emb_calls']} calls, {usage_stats['emb_tokens']} tokens, {cost['usd_emb']:.3f} $")
    print(f"TOTAL COST {cost['usd_total']:.3f} $  (LLM in {tot_in}, out {tot_out}; emb {usage_stats['emb_tokens']})")
    print(f"-> {fpath}")


if __name__ == "__main__":
    main()
