"""Index decomposition under HippoRAG 2's seeding recipe: same extraction, same LLM filter, same propagation;
only the graph changes.

Cells (--cells):
  frag_flat    unresolved entities, triples as edges
  frag_facts   unresolved entities, facts as nodes
  canon_flat   canonical entity memory, triples as edges
  canon_facts  canonical entity memory, facts as nodes (the index of AssertRAG)
  canon_own  canon_facts plus linked anchors and the own-passage term

Run:    PYTHONPATH=src python experiments/attribution/index_decomposition.py <split> [n] [--cells a,b] [--graph-suffix S] [--assertions-suffix S]
        [--label S] [--filter-topk K]
Input:  the graphs and embeddings of <split> in artifacts/wiki2/
Output: artifacts/wiki2/results_idx_<cell>_<split>.jsonl and aggregates_idx_<cell>_<split>.json,
        experiments/decomposition_<split>_summary.json, and paired comparisons
"""
from __future__ import annotations
import sys, json, time, os, subprocess
import numpy as np
import networkx as nx
import scipy.sparse as sp
from assertrag.retrieval.fact_graph import FactGraphRetriever, LLM_MODEL, _INVERT, own_passages, WIKI2_DIR, EMB_SUFFIX
from assertrag.eval.benchmarks import load_split, evaluate

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("split"); ap.add_argument("n", nargs="?", type=int, default=None)
ap.add_argument("--cells", default="frag_flat,frag_facts,canon_flat,canon_facts,canon_own")
ap.add_argument("--graph-suffix", default="", help='alternative fragmented graph (e.g. "_u70", "_h2"); frag_* cells only')
ap.add_argument("--assertions-suffix", default="", help='alternative extraction for assertions/entities (e.g. "_h2"); separate filter cache')
ap.add_argument("--label", default="", help="suffix in the output names idx_<cell><label>_<split>")
ap.add_argument("--filter-topk", type=int, default=40, help="candidates shown to the filter (HippoRAG 2 as shipped: linking_top_k = 5)")
args = ap.parse_args()
split, n = args.split, args.n
SG, SA, ET, TOPK = args.graph_suffix, args.assertions_suffix, args.label, args.filter_topk
questions, _ = load_split(split)
questions = questions[:n] if n else questions
CACHE_FILE = WIKI2_DIR / f"filter_hipporag_{split}{SA}{'' if TOPK == 40 else f'_k{TOPK}'}{EMB_SUFFIX}.json"
cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}

ALL_CELLS = {  # name: (canonical memory, flat graph, own-passage term)
    "frag_flat":   (False, True,  False),
    "frag_facts":  (False, False, False),
    "canon_flat":  (True,  True,  False),
    "canon_facts": (True,  False, False),
    "canon_own": (True,  False, True),
}
CELLS = {k: ALL_CELLS[k] for k in args.cells.split(",")}


class Cell:
    def __init__(self, run_name: str, canonical: bool, flat: bool, own: bool, meta: dict):
        self.run_name, self.own = run_name, own
        self.base = FactGraphRetriever(split=split, variant="judge", mode="parity", flat=flat,
                                canonical=canonical, memory="_v4" if canonical else "", linker="l2",
                                graph_suffix="" if canonical else SG, assertions_suffix=SA)
        b = self.base
        if flat:
            # entity-entity edges both ways; entity->passage one way
            gb = nx.DiGraph(); gb.add_nodes_from(b.g.nodes())
            for u, v, d in b.g.edges(data=True):
                if v.startswith("chunk:"):
                    gb.add_edge(u, v, weight=1.0)
                else:
                    gb.add_edge(u, v, weight=1.0); gb.add_edge(v, u, weight=1.0)
            rows, cols = zip(*[(b.idx[u], b.idx[v]) for u, v in gb.edges()])
            b.A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(b.node_list), len(b.node_list)))
        self.assertion_ents = meta["ents_canon" if canonical else "ents_frag"]
        self.n_mod = len(b.assertion_pos)

    def retrieve_with(self, qvec: np.ndarray, approved: list[int], sims_all: np.ndarray, query: str, k: int = 20) -> list[str]:
        b = self.base
        pers: dict[str, float] = {}
        wgts, count = {}, {}
        for j in approved:
            for ent in self.assertion_ents[j]:
                if ent in b.idx:
                    wgts[ent] = wgts.get(ent, 0.0) + float(np.clip(sims_all[j], 0, 1))
                    count[ent] = count.get(ent, 0) + 1
        pers.update({e: wgts[e] / count[e] for e in wgts})
        if self.own and b.canonical:
            for eid in b._link_mentions(query):
                if eid in b.idx:
                    pers[eid] = max(pers.get(eid, 0.0), b.link_weight)
            for eid, w in list(pers.items()):
                pps = own_passages(b.entries.get(eid))
                for pp in pps:
                    node = f"chunk:{pp}"
                    if node in b.idx:
                        pers[node] = pers.get(node, 0.0) + b.link_weight * w / len(pps)
        s = b.chunk_emb @ qvec
        mm = (s - s.min()) / (s.max() - s.min() + 1e-9)
        for t, m in enumerate(mm):
            node = f"chunk:{b.titles[t]}"
            if node in b.idx:
                pers[node] = pers.get(node, 0.0) + b.passage_weight * float(m)
        p = b._ppr(pers, np.ones(self.n_mod))          # no modulation
        titles = []
        for i in np.argsort(-p):
            if p[i] <= 0: break
            nd = b.node_list[i]
            if nd.startswith("chunk:"):
                titles.append(nd[6:])
                if len(titles) >= k: break
        return titles


def assertion_meta() -> dict:
    """Sentences and entities of each assertion, in the order of the assertion embeddings."""
    d = np.load(WIKI2_DIR / f"emb_assertions_{split}{SA}{EMB_SUFFIX}.npz", allow_pickle=False)
    ids = list(d["ids"]); mat = d["mat"]
    record = {a: i for i, a in enumerate(ids)}
    out = {"ids": ids, "mat": mat, "desc": [""] * len(ids), "ents_frag": [[] for _ in ids], "ents_canon": [[] for _ in ids]}
    routes = [("ents_frag", f"graph_{split}{SG}.graphml"), ("ents_canon", f"graph_{split}_canon_v4.graphml")]
    routes = [r for r in routes if (r[0] == "ents_frag" and any(c.startswith("frag") for c in CELLS))
             or (r[0] == "ents_canon" and any(c.startswith("canon") for c in CELLS))]
    for ckey, fpath in routes:
        g = nx.read_graphml(WIKI2_DIR / fpath)
        for nd, dat in g.nodes(data=True):
            if dat.get("kind") == "Assertion" and nd in record:
                i = record[nd]
                out["desc"][i] = dat.get("descr", "") or ""
                out[ckey][i] = [v for _, v, dd in g.out_edges(nd, data=True) if dd.get("relation_type") in _INVERT]
        del g
    return out


def apply_filter(client, query: str, order: np.ndarray, desc: list[str], max_sel: int = 4) -> list[int]:
    """HippoRAG 2-style LLM filter: keep up to four of the candidate facts."""
    lines = "\n".join(f"{i}: {desc[j][:160]}" for i, j in enumerate(order))
    r = client.chat.completions.create(
        model=LLM_MODEL, temperature=0.0, response_format={"type": "json_object"},
        messages=[{"role": "user", "content":
                   "You filter facts for a question-answering system over a knowledge "
                   f"graph. Select up to {max_sel} facts from the numbered list that help "
                   "answer the question, INCLUDING intermediate-hop facts (e.g. the film's "
                   "director when the question asks about that director's family). If a "
                   "role in the question (performer, director, founder...) has several "
                   "candidate entities in the facts, keep them all — do NOT use your own "
                   "knowledge to choose. If no fact is relevant, return an empty list.\n\n"
                   f"{FactGraphRetriever._FILTER_DEMOS}\n"
                   'Reply with JSON: {"selected": [<indices>]}\n\n'
                   f"Question: {query}\nFacts:\n{lines}"}])
    try:
        sel = json.loads(r.choices[0].message.content).get("selected", [])
        return [int(order[int(i)]) for i in sel if str(i).isdigit() and int(i) < len(order)][:max_sel]
    except (json.JSONDecodeError, ValueError, TypeError):
        return []


t0 = time.time()
meta = assertion_meta()
print(f"assertions: {len(meta['ids'])} | {time.time()-t0:.0f}s", flush=True)
cells = {nm: Cell(nm, *cfg, meta) for nm, cfg in CELLS.items()}
print(f"cells loaded | {time.time()-t0:.0f}s", flush=True)
ref = next(iter(cells.values())).base      # shared client and encoder
row_id = {a: i for i, a in enumerate(meta["ids"])}

outputs = {nm: {} for nm in cells}
new_items = 0
for qi, q in enumerate(questions):
    qvec = ref._qvecs(q["question"], "judge")[0]
    sims_all = meta["mat"] @ qvec
    order = np.argsort(-sims_all)[:TOPK]
    ent = cache.get(q["_id"])
    if ent is None:
        apro = apply_filter(ref.client, q["question"], order, meta["desc"])
        ent = {"candidates": [meta["ids"][j] for j in order], "approved": [meta["ids"][j] for j in apro]}
        cache[q["_id"]] = ent; new_items += 1
        if new_items % 25 == 0:
            CACHE_FILE.write_text(json.dumps(cache))
    approved = [row_id[a] for a in ent["approved"] if a in row_id]
    for nm, c in cells.items():
        outputs[nm][q["_id"]] = c.retrieve_with(qvec, approved, sims_all, q["question"])
    if (qi + 1) % 50 == 0:
        print(f"  {qi+1}/{len(questions)} | new filter {new_items} | {time.time()-t0:.0f}s", flush=True)
CACHE_FILE.write_text(json.dumps(cache))

res = {}
for nm in cells:
    agg = evaluate(lambda query, k, _s=outputs[nm], _p={p["question"]: p["_id"] for p in questions}: _s[_p[query]][:k],
                  questions, run_name=f"idx_{nm}{ET}{EMB_SUFFIX}_{split}", save=n is None)
    res[nm] = {"R@5": 100 * agg["recall@5"], "FC@5": 100 * agg["full_chain@5"], "FC@10": 100 * agg["full_chain@10"],
               "by_type": {t: round(100 * v.get("full_chain@5", 0), 1) for t, v in agg.get("by_type", {}).items()}}
    print(f"{nm:>13}: R@5 {res[nm]['R@5']:.1f}  FC@5 {res[nm]['FC@5']:.1f}  FC@10 {res[nm]['FC@10']:.1f} | {res[nm]['by_type']}", flush=True)
if n is None:
    json.dump(res, open(f"experiments/decomposition{ET}{EMB_SUFFIX}_{split}_summary.json", "w"), indent=1)
    hip = "hipporag2_benchmark" if split == "benchmark" else f"hipporag2_{split}"
    if ET:
        pairs = [(f"idx_frag_flat{ET}", hip), (f"idx_frag_facts{ET}", f"idx_frag_flat{ET}"),
                 (f"idx_frag_flat{ET}", "idx_frag_flat"), (f"idx_frag_facts{ET}", "idx_frag_facts"),
                 ("idx_canon_facts", f"idx_frag_flat{ET}")]
    else:
        pairs = [("idx_frag_flat", hip), ("idx_frag_facts", "idx_frag_flat"), ("idx_canon_flat", "idx_frag_flat"),
                 ("idx_canon_facts", "idx_frag_facts"), ("idx_canon_facts", "idx_canon_flat"), ("idx_canon_facts", "idx_frag_flat"),
                 ("idx_canon_own", "idx_canon_facts"), ("ladder_judge", "idx_canon_own"), ("idx_canon_facts", hip), ("idx_canon_own", hip)]
    if EMB_SUFFIX:
        pairs = []
    for a, b in pairs:
        a = a if a.startswith("hipporag") else f"{a}_{split}"; b = b if b.startswith("hipporag") else f"{b}_{split}"
        print(f"\n=== {a} vs {b} ===", flush=True)
        out = subprocess.run([sys.executable, "-m", "assertrag.eval.paired_bootstrap", a, b],
                             capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "src"}).stdout
        print("\n".join(l for l in out.splitlines() if "full_chain@5" in l or "recall@5" in l), flush=True)
print(f"END {time.time()-t0:.0f}s", flush=True)
