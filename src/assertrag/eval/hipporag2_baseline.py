"""HippoRAG 2 from its official code, scored with our scorer.

It builds HippoRAG 2's index with its own extraction and retrieves with its whole pipeline, with the same
models as our system.

Run:    python -m assertrag.eval.hipporag2_baseline --split <split> [--topk 40] [--query-llm <model>] [--smoke]
Input:  the corpus and questions of <split>; HippoRAG 2's code in HippoRAG/
Output: artifacts/wiki2/hipporag_<split>/ (its index) and artifacts/wiki2/results_hipporag2[_k40]_<split>.jsonl
        with aggregates
"""
from __future__ import annotations

import argparse
import json
import sys

from ..config import ROOT
from .benchmarks import (WIKI2_DIR, load_split, evaluate,
                    show, DEFAULT_KS)

sys.path.insert(0, str(ROOT / "HippoRAG" / "src"))

import os as _os

LLM_MODEL = "gpt-4o-mini"
_EMB_PROFILE = _os.environ.get("WIKI2_EMB", "small").lower()
EMB_MODEL = {"large": "text-embedding-3-large", "nvembed": "nvidia/NV-Embed-v2"}.get(_EMB_PROFILE, "text-embedding-3-small")
EMB_SUFFIX = {"large": "_te3large", "nvembed": "_nvembed"}.get(_EMB_PROFILE, "")


_BASE_URL_LLM = {"deepseek-chat": "https://api.deepseek.com", "deepseek-reasoner": "https://api.deepseek.com"}
_LLM_KEY = {"deepseek-chat": "DEEPSEEK_API_KEY", "deepseek-reasoner": "DEEPSEEK_API_KEY"}


def _llm_filter(rag, save_dir, llm: str) -> None:
    """Change only the query-time LLM of HippoRAG 2 (its filter); the index stays as built."""
    import copy
    from hipporag.llm.openai_gpt import OpenAICache
    from ..config import ROOT as _R
    if llm not in _BASE_URL_LLM:
        raise SystemExit(f"query-time LLM not supported: {llm}")
    ckey = _os.environ.get(_LLM_KEY[llm])
    if not ckey:
        for line in (_R / ".env").read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(_LLM_KEY[llm] + "="):
                ckey = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not ckey:
        raise SystemExit(f"missing {_LLM_KEY[llm]}")
    cfg = copy.deepcopy(rag.global_config)
    cfg.llm_name, cfg.llm_base_url = llm, _BASE_URL_LLM[llm]
    if llm == "deepseek-reasoner":
        cfg.max_new_tokens = 32768
    openai_key = _os.environ.get("OPENAI_API_KEY")
    _os.environ["OPENAI_API_KEY"] = ckey          # its client reads the key from the environment
    try:
        query_llm = OpenAICache(cache_dir=str(save_dir / "llm_cache"), global_config=cfg,
                                   max_retries=cfg.max_retry_attempts)
    finally:
        if openai_key is None:
            _os.environ.pop("OPENAI_API_KEY", None)
        else:
            _os.environ["OPENAI_API_KEY"] = openai_key
    rag.rerank_filter.llm_infer_fn = query_llm.infer
    if llm == "deepseek-reasoner":
        _infer = query_llm.infer
        def _infer_long(*a, **kw):
            kw["max_completion_tokens"] = 32768
            return _infer(*a, **kw)
        rag.rerank_filter.llm_infer_fn = _infer_long
    rag.rerank_filter.model_name = llm               # the filter passes model= in each call
    print(f"  filter of HippoRAG 2 with {llm} (index built with {LLM_MODEL})")


def run_system(split: str, smoke: bool = False, topk: int = 5, query_llm: str | None = None,
           part: str = "", max_items: int = 0) -> None:
    from hipporag import HippoRAG

    questions, corpus = load_split(split)
    if smoke:
        # smoke test: gold passages of the first 3 questions plus filler
        gold_answers = {t for q in questions[:3] for t, _ in q["supporting_facts"]}
        corpus = [c for c in corpus if c["title"] in gold_answers] + corpus[:20]
        questions = questions[:3]
    part_suffix = ""
    if part:
        i_t, n_t = map(int, part.split("/"))
        questions = questions[i_t::n_t]
        part_suffix = f"__t{i_t}of{n_t}"
    if max_items:
        questions = questions[:max_items]

    # the document keeps the original title; the unique identifier is recovered from the full text
    docs = [f"{c.get('base_title', c['title'])}\n{c['text']}" for c in corpus]
    doc_id_of = {d: c["title"] for d, c in zip(docs, corpus)}
    save_dir = WIKI2_DIR / f"hipporag_{split}{'_smoke' if smoke else ''}"
    if split.startswith("musique") and not smoke:
        # HippoRAG 2's released extraction is reused when the hashes match
        import shutil
        official = ROOT / "HippoRAG" / "outputs" / "musique" / f"openie_results_ner_{LLM_MODEL}.json"
        target = save_dir / official.name
        if official.exists() and not target.exists():
            save_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(official, target)
            print(f"  official OpenIE of HippoRAG 2 copied to {target}")
    if _EMB_PROFILE == "nvembed":
        # local NV-Embed-v2: batches of 8 and 512 tokens to fit in 24 GB
        from hipporag.utils.config_utils import BaseConfig
        cfg = BaseConfig(save_dir=str(save_dir), llm_name=LLM_MODEL, embedding_model_name=EMB_MODEL,
                         embedding_batch_size=int(_os.environ.get("NVEMBED_BATCH", "8")),
                         embedding_max_seq_len=int(_os.environ.get("NVEMBED_MAX_LEN", "512")),
                         embedding_model_dtype="float16",
                         linking_top_k=topk)
        rag = HippoRAG(global_config=cfg, save_dir=str(save_dir), llm_model_name=LLM_MODEL,
                       embedding_model_name=EMB_MODEL)
    elif topk != 5:
        # pool of candidate facts of its filter (linking_top_k, default 5)
        from hipporag.utils.config_utils import BaseConfig
        cfg = BaseConfig(save_dir=str(save_dir), llm_name=LLM_MODEL, embedding_model_name=EMB_MODEL,
                         linking_top_k=topk)
        rag = HippoRAG(global_config=cfg, save_dir=str(save_dir), llm_model_name=LLM_MODEL,
                       embedding_model_name=EMB_MODEL)
    else:
        rag = HippoRAG(save_dir=str(save_dir), llm_model_name=LLM_MODEL,
                       embedding_model_name=EMB_MODEL)
    rag.index(docs)
    if query_llm:
        _llm_filter(rag, save_dir, query_llm)

    kmax = max(DEFAULT_KS)
    query_list = [q["question"] for q in questions]
    solutions = rag.retrieve(queries=query_list, num_to_retrieve=kmax)
    by_query = {q: [doc_id_of.get(d, d.split("\n", 1)[0]) for d in s.docs]
                 for q, s in zip(query_list, solutions)}

    def retrieve_titles(query: str, k: int) -> list[str]:
        return by_query.get(query, [])[:k]

    llm_suffix = {"deepseek-chat": "_dsfilter", "deepseek-reasoner": "_dsrfilter"}.get(query_llm, "") if query_llm else ""
    agg = evaluate(retrieve_titles, questions, run_name=f"hipporag2{EMB_SUFFIX}{'' if topk == 5 else f'_k{topk}'}{llm_suffix}_{split}{part_suffix}",
                  save=not smoke and not max_items)
    show(agg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="benchmark",
                    help="benchmark, probe, hotpot_benchmark, hotpot_probe, musique_*")
    ap.add_argument("--smoke", action="store_true", help="small plumbing test")
    ap.add_argument("--topk", type=int, default=5, help="linking_top_k of HippoRAG 2 (facts shown to its filter); 5 = as shipped")
    ap.add_argument("--query-llm", default=None, help="LLM of the query-time filter ONLY (deepseek-chat); the index stays the one built with gpt-4o-mini")
    ap.add_argument("--part", default="", help="i/n: only questions i, i+n, ... (output with suffix __t<i>of<n>)")
    ap.add_argument("--max-items", type=int, default=0, help="only the first N questions, nothing saved (test)")
    args = ap.parse_args()
    run_system(args.split, smoke=args.smoke, topk=args.topk, query_llm=args.query_llm,
           part=args.part, max_items=args.max_items)


if __name__ == "__main__":
    main()
