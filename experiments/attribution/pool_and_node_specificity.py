"""HippoRAG 2's official code with a pool of forty facts, with and without the node-specificity division.

Same instrument as baseline_code_diagnosis.py; the pool is an argument and the output names carry it.
Variants: base (as shipped, with that pool) and s_div (without the division).

Run:    PYTHONPATH=src python experiments/attribution/pool_and_node_specificity.py --split <split> [--fact-pool 40] [--n N]
        (setting B: WIKI2_EMB=nvembed, needs a GPU)
Input:  HippoRAG 2's index of <split> and its filter cache
Output: artifacts/wiki2/results_diagh2k40_<variant>_<encoder>_<split>.jsonl and
        experiments/pool_specificity_k40_<encoder>_<split>_summary.json
"""
from __future__ import annotations
import argparse, ast, json, time, sys, faulthandler
faulthandler.dump_traceback_later(300, repeat=True)
T0 = time.time()
def mark(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
import numpy as np

from assertrag.eval import hipporag2_baseline as wh          # adds HippoRAG/src to sys.path
from assertrag.eval.benchmarks import load_split, evaluate, WIKI2_DIR
from hipporag.utils.misc_utils import compute_mdhash_id, text_processing
from openai import OpenAI

ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="?", default="base,s_div")
ap.add_argument("--fact-pool", type=int, default=40, help="linking_top_k of the official code (5 = default, 40 = the primary baseline of the paper)")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--split", default="benchmark", help="benchmark | hotpot_benchmark | musique_benchmark | hover_benchmark")
args = ap.parse_args()

# pieces of its code that are on (True) in each variant
SHIPPED = dict(cap=True, div=True, mm=True, wgt=True, instr=True, flt=True, passage_text=True)
def v(**off): return {**SHIPPED, **{k: False for k in off}}
VARIANTS = {
    "base":      v(),
    "s_cap":    v(cap=0),
    "s_div":     v(div=0),
    "s_mm":      v(mm=0),
    "s_weight":    v(wgt=0),
    "s_instr":   v(instr=0),
    "s_filter":  v(flt=0),
    "s_text":   v(passage_text=0),
    "s_tf":      v(passage_text=0, flt=0),
    "c_bd":      v(cap=0, div=0),
    "c_bdm":     v(cap=0, div=0, mm=0),
    "c_bdmp":    v(cap=0, div=0, mm=0, wgt=0),
    "c_bdmpi":   v(cap=0, div=0, mm=0, wgt=0, instr=0),
    "c_bdmpif":  v(cap=0, div=0, mm=0, wgt=0, instr=0, flt=0),
    "c_bdmpift": v(cap=0, div=0, mm=0, wgt=0, instr=0, flt=0, passage_text=0),
}

split = args.split
NEEDS_SENTENCE = any(not VARIANTS[v]["passage_text"] or not VARIANTS[v]["flt"] for v in args.variants.split(","))
questions, corpus = load_split(split)
if args.n:
    questions = questions[:args.n]
docs = [f"{c.get('base_title', c['title'])}\n{c['text']}" for c in corpus]
doc_id_of = {d: c["title"] for d, c in zip(docs, corpus)}

from hipporag import HippoRAG
from hipporag.utils.config_utils import BaseConfig
import os
save_dir = WIKI2_DIR / f"hipporag_{split}"
if split.startswith("musique"):
    import shutil
    official = wh.ROOT / "HippoRAG" / "outputs" / "musique" / f"openie_results_ner_{wh.LLM_MODEL}.json"
    if official.exists() and not (save_dir / official.name).exists():
        save_dir.mkdir(parents=True, exist_ok=True); shutil.copy(official, save_dir / official.name)
if wh.EMB_SUFFIX == "_nvembed":
    cfg = BaseConfig(save_dir=str(save_dir), llm_name=wh.LLM_MODEL, embedding_model_name=wh.EMB_MODEL,
                     embedding_batch_size=int(os.environ.get("NVEMBED_BATCH", "8")),
                     embedding_max_seq_len=int(os.environ.get("NVEMBED_MAX_LEN", "512")),
                     embedding_model_dtype="float16", linking_top_k=args.fact_pool)
else:
    cfg = BaseConfig(save_dir=str(save_dir), llm_name=wh.LLM_MODEL, embedding_model_name=wh.EMB_MODEL, linking_top_k=args.fact_pool)
rag = HippoRAG(global_config=cfg, save_dir=str(save_dir), llm_model_name=wh.LLM_MODEL, embedding_model_name=wh.EMB_MODEL)
mark("index...")
rag.index(docs)
mark("prepare...")
rag.prepare_retrieval_objects()
mark("queries...")
query_list = [q["question"] for q in questions]
rag.get_query_embeddings(query_list)
K = rag.global_config.linking_top_k
DAMP = rag.global_config.damping
PNW = rag.global_config.passage_node_weight

mark("facts...")
rows = rag.fact_embedding_store.get_rows(rag.fact_node_keys)
FACTS = [ast.literal_eval(rows[k]["content"]) for k in rag.fact_node_keys]
F_TUPLE = np.asarray(rag.fact_embeddings)
if NEEDS_SENTENCE:
    d = np.load(WIKI2_DIR / f"emb_assertions_{split}_h2{wh.EMB_SUFFIX}.npz", allow_pickle=False)
    assertion_row = {a: i for i, a in enumerate(d["ids"])}
    ours = {}
    for l in open(WIKI2_DIR / f"openie_{split}_h2.jsonl", encoding="utf-8"):
        for a in json.loads(l)["assertions"]:
            ckey = tuple(text_processing([a["subj_text"], a["base_relation"], a["obj_text"]]))
            if a["assertion_id"] in assertion_row:
                ours.setdefault(ckey, (assertion_row[a["assertion_id"]], a["relation_description"]))
    F_SENTENCE = F_TUPLE.copy()
    SENTENCE_MATRIX = d["mat"]
    mapped = 0
    for i, h in enumerate(FACTS):
        m = ours.get(tuple(h))
        if m is not None:
            F_SENTENCE[i] = SENTENCE_MATRIX[m[0]]; mapped += 1
    DESC = [ours[tuple(h)][1] if tuple(h) in ours else " ".join(h) + "." for h in FACTS]
    print(f"facts: {len(FACTS)} | with our sentence: {mapped} ({100*mapped/len(FACTS):.1f} %)", flush=True)
    del d, SENTENCE_MATRIX
else:
    F_SENTENCE = F_TUPLE; DESC = [" ".join(h) + "." for h in FACTS]
    print(f"facts: {len(FACTS)} (our sentence not loaded)", flush=True)

mark("weights...")
EDGE_WEIGHTS = list(rag.graph.es["weight"])
api_client = OpenAI()
FILTER_FILE = WIKI2_DIR / f"filter_diag_impl_h2{wh.EMB_SUFFIX}{'' if split == 'benchmark' else '_' + split}.json"
filter_cache = json.loads(FILTER_FILE.read_text()) if FILTER_FILE.exists() else {}
new_items = {"our": 0}
DEMOS = None


def our_filter(query: str, cand: list[int]) -> list[int]:
    """Our copy of the filter prompt, on the same candidates."""
    global DEMOS
    ckey = query + "||" + ",".join(map(str, cand))
    if ckey in filter_cache:
        return filter_cache[ckey]
    if DEMOS is None:
        from assertrag.retrieval.fact_graph import FactGraphRetriever
        DEMOS = FactGraphRetriever._FILTER_DEMOS
    lines = "\n".join(f"{i}: {DESC[j][:160]}" for i, j in enumerate(cand))
    r = api_client.chat.completions.create(
        model=wh.LLM_MODEL, temperature=0.0, response_format={"type": "json_object"},
        messages=[{"role": "user", "content":
                   "You filter facts for a question-answering system over a knowledge "
                   "graph. Select up to 4 facts from the numbered list that help "
                   "answer the question, INCLUDING intermediate-hop facts (e.g. the film's "
                   "director when the question asks about that director's family). If a "
                   "role in the question (performer, director, founder...) has several "
                   "candidate entities in the facts, keep them all — do NOT use your own "
                   "knowledge to choose. If no fact is relevant, return an empty list.\n\n"
                   f"{DEMOS}\n"
                   'Reply with JSON: {"selected": [<indices>]}\n\n'
                   f"Question: {query}\nFacts:\n{lines}"}])
    try:
        sel = json.loads(r.choices[0].message.content).get("selected", [])
        out = [int(cand[int(i)]) for i in sel if str(i).isdigit() and int(i) < len(cand)][:4]
    except (json.JSONDecodeError, ValueError, TypeError):
        out = []
    filter_cache[ckey] = out
    new_items["our"] += 1
    if new_items["our"] % 25 == 0:
        FILTER_FILE.write_text(json.dumps(filter_cache))
    return out


def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.ones_like(x)


def retrieve_titles(query: str, op: dict) -> list[str]:
    qe = rag.query_to_embedding["triple" if op["instr"] else "passage"][query]
    F = F_TUPLE if op["passage_text"] else F_SENTENCE
    raw = np.squeeze(F @ qe.T)
    norm = minmax(raw)
    cand = np.argsort(norm)[-K:][::-1].tolist()
    if op["flt"]:
        idx, facts, _ = rag.rerank_filter(query, [FACTS[i] for i in cand], cand, len_after_rerank=K)
    else:
        idx = our_filter(query, cand); facts = [FACTS[i] for i in idx]
    if not facts:
        order, _ = rag.dense_passage_retrieval(query)
    else:
        fact_scores = norm if op["mm"] else np.clip(raw, 0, None)
        n = len(rag.graph.vs["name"])
        w_ent, occurrences = np.zeros(n), np.zeros(n)
        mapping = {}
        for r, f in enumerate(facts):
            s = fact_scores[idx[r]]
            for sentence in (f[0].lower(), f[2].lower()):
                ckey = compute_mdhash_id(content=sentence, prefix="entity-")
                vid = rag.node_name_to_vertex_idx.get(ckey)
                if vid is None:
                    continue
                ws = s
                if op["div"] and len(rag.ent_node_to_chunk_ids.get(ckey, set())) > 0:
                    ws /= len(rag.ent_node_to_chunk_ids[ckey])
                w_ent[vid] += ws; occurrences[vid] += 1; mapping[vid] = sentence
        w_ent = np.divide(w_ent, occurrences, out=np.zeros_like(w_ent), where=occurrences != 0)
        if op["cap"]:
            chosen = sorted(mapping, key=lambda vid: -w_ent[vid])[:K]
            keep = np.zeros(n, bool); keep[chosen] = True
            w_ent = np.where(keep, w_ent, 0.0)
        w_pas = np.zeros(n)
        ids_dpr, sc_dpr = rag.dense_passage_retrieval(query)
        sc_dpr = minmax(np.asarray(sc_dpr))
        for i, pid in enumerate(ids_dpr.tolist()):
            w_pas[rag.node_name_to_vertex_idx[rag.passage_node_keys[pid]]] = sc_dpr[i] * PNW
        reset = w_ent + w_pas
        reset = np.where(np.isnan(reset) | (reset < 0), 0, reset)
        pr = rag.graph.personalized_pagerank(vertices=range(len(rag.node_name_to_vertex_idx)), damping=DAMP,
                                             directed=False, weights=EDGE_WEIGHTS if op["wgt"] else None,
                                             reset=reset, implementation="prpack")
        sc = np.array([pr[i] for i in rag.passage_node_idxs])
        order = np.argsort(sc)[::-1]
    return [doc_id_of.get(c, c.split("\n", 1)[0]) for c in
            (rag.chunk_embedding_store.get_row(rag.passage_node_keys[i])["content"] for i in order[:20])]


def their_cache_rows() -> int:
    import sqlite3
    c = sqlite3.connect(save_dir / "llm_cache" / f"{wh.LLM_MODEL}_cache.sqlite")
    try:
        return c.execute("select count(*) from cache").fetchone()[0]
    finally:
        c.close()


summary = {}
import pathlib
RESULTS_FILE = pathlib.Path(__file__).parent / f"pool_specificity_k{args.fact_pool}{wh.EMB_SUFFIX or '_te3small'}_{split}_summary.json"
for variant in args.variants.split(","):
    op = VARIANTS[variant]
    t0 = time.time(); n0 = dict(new_items); size0 = their_cache_rows()
    res = {}
    for i_q, q in enumerate(query_list):
        res[q] = retrieve_titles(q, op)
        if i_q % 100 == 0: mark(f"{variant} {i_q}")
    agg = evaluate(lambda query, k: res[query][:k], questions, variant=f"diagh2k{args.fact_pool}_{variant}{wh.EMB_SUFFIX or '_te3small'}_{split}", save=not args.n)
    summary[variant] = {"FC@5": 100 * agg["full_chain@5"], "R@5": 100 * agg["recall@5"], "op": op,
                       "our_filter_calls": new_items["our"] - n0["our"], "their_filter_calls": their_cache_rows() - size0, "seg": round(time.time() - t0)}
    bc = agg.get("by_type", {}).get("bridge_comparison", {}).get("full_chain@5", float("nan"))
    print(f"{variant:>10}: FC@5 {summary[variant]['FC@5']:.1f}  R@5 {summary[variant]['R@5']:.1f}  bc {100*bc:.1f} | "
          f"new filter calls: ours {summary[variant]['our_filter_calls']} / theirs {summary[variant]['their_filter_calls']} | {summary[variant]['seg']}s", flush=True)
    FILTER_FILE.write_text(json.dumps(filter_cache))
    if not args.n:
        prev = json.loads(RESULTS_FILE.read_text()) if RESULTS_FILE.exists() else {}
        prev.update({variant: summary[variant]}); RESULTS_FILE.write_text(json.dumps(prev, indent=1))
print("END", flush=True)
