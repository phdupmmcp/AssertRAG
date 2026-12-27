"""Build the graph of a split from the extraction.

Fact graph: each assertion is a node, linked to its entities and to its source passage. Flat graph: each
assertion becomes an entity-to-entity edge (HippoRAG 2 style). With --canonical the entity nodes are the entries
of the canonical entity memory.

Edge types (the names are only labels): HAS_INTERVENTION (assertion to subject), HAS_OUTCOME (assertion to
object), IN_CHUNK (assertion to passage), MENTIONED_IN (entity to passage), SYNONYM_OF (entity to entity).

Run:    python -m assertrag.ingest.graph_builder --split <split> [--canonical --ver _v4] [--title-mention]
        [--openie-suffix S] [--output-suffix S]
Input:  artifacts/wiki2/openie_<split>.jsonl (and the entity memory with --canonical)
Output: artifacts/wiki2/graph_<split>*.graphml, emb_assertions_<split>.npz and emb_entities_<split>.npz
"""
from __future__ import annotations

import argparse
import json
import re

import networkx as nx
import numpy as np
from openai import OpenAI

from ..config import ARTIFACTS_DIR

WIKI2_DIR = ARTIFACTS_DIR / "wiki2"
EMB_MODEL = "text-embedding-3-small"
# 0.80 = HippoRAG 2's default synonymy threshold
SYNONYMY_THRESHOLD = 0.80
SYNONYMY_TOPK = 100          # cap of neighbours per entity
EMB_BATCH = 512


def _fold(s: str) -> str:
    return " ".join(s.lower().split())


def _embed(client: OpenAI, text_list: list[str], fpath, ids: list[str]) -> np.ndarray:
    """Embed texts with a cache file; reuse it if the identifiers match."""
    from ..retrieval.fact_graph import EMB_SUFFIX, DIM_EMB, encode_texts
    if EMB_SUFFIX:
        fpath = fpath.with_name(fpath.stem + EMB_SUFFIX + fpath.suffix)
        text_list = [t if t.strip() else "(no text)" for t in text_list]
        if fpath.exists():
            d = np.load(fpath, allow_pickle=False)
            record = {a: i for i, a in enumerate(d["ids"])}
            if all(a in record for a in ids):
                print(f"  {fpath.name}: reused ({len(ids)} de {len(record)} ids)")
                return d["mat"][np.array([record[a] for a in ids], dtype=int)] if ids else d["mat"][:0]
        mat = np.zeros((len(text_list), DIM_EMB), dtype=np.float32)
        for i in range(0, len(text_list), EMB_BATCH):
            for j, v in enumerate(encode_texts(client, text_list[i:i + EMB_BATCH])):
                mat[i + j] = v
            if (i // EMB_BATCH) % 10 == 0:
                print(f"  emb{EMB_SUFFIX} {min(i + EMB_BATCH, len(text_list))}/{len(text_list)}", flush=True)
        np.savez_compressed(fpath, ids=np.array(ids), mat=mat)
        return mat
    if fpath.exists():
        d = np.load(fpath, allow_pickle=False)
        if list(d["ids"]) == ids:
            return d["mat"]
    text_list = [t if t.strip() else "(no text)" for t in text_list]   # the API rejects empty strings
    mat = np.zeros((len(text_list), 1536), dtype=np.float32)
    for i in range(0, len(text_list), EMB_BATCH):
        r = client.embeddings.create(input=text_list[i:i + EMB_BATCH], model=EMB_MODEL)
        for j, dat in enumerate(r.data):
            mat[i + j] = dat.embedding
        if (i // EMB_BATCH) % 5 == 0:
            print(f"  emb {min(i + EMB_BATCH, len(text_list))}/{len(text_list)}")
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    np.savez_compressed(fpath, ids=np.array(ids), mat=mat)
    return mat


def _synonymies(ids: list[str], mat: np.ndarray,
                threshold: float = SYNONYMY_THRESHOLD) -> list[tuple[str, str]]:
    """Entity pairs with cosine above the threshold, with a cap of neighbours per entity."""
    pairs = []
    for i0 in range(0, len(ids), 2000):
        block = mat[i0:i0 + 2000] @ mat.T
        for bi, record in enumerate(block):
            i = i0 + bi
            cand = np.nonzero(record >= threshold)[0]
            if len(cand) > SYNONYMY_TOPK:
                cand = cand[np.argsort(-record[cand])[:SYNONYMY_TOPK]]
            for j in cand:
                if j > i:
                    pairs.append((ids[i], ids[int(j)]))
    return pairs


def build_graph(split: str, canonical: bool = False, ver: str = "",
              threshold: float = SYNONYMY_THRESHOLD, openie_suffix: str = "",
              output_suffix: str = "", title_mention: bool = False) -> None:
    """Build and write the graph of a split."""
    # openie_suffix: another extraction (e.g. "_h2" = HippoRAG 2's); output_suffix: name of the output graph
    docs = [json.loads(l) for l in
            open(WIKI2_DIR / f"openie_{split}{openie_suffix}.jsonl", encoding="utf-8")]
    client = OpenAI()
    mapping: dict[str, str] = {}
    if canonical:
        mapping = json.loads((WIKI2_DIR / f"entities_map_{split}{ver}.json").read_text(encoding="utf-8"))
        entries = {e["id"]: e for e in
                    json.loads((WIKI2_DIR / f"entities_{split}{ver}.json").read_text(encoding="utf-8"))}

    def ent_node(title: str, form: str) -> str:
        if canonical:
            return mapping.get(f"{title}||{_fold(form)}", f"ent:{_fold(form)}")
        return f"ent:{_fold(form)}"

    # --- nodes
    g = nx.MultiDiGraph()
    flat = nx.MultiDiGraph()
    ent_form: dict[str, str] = {}      # node id -> surface form
    assertion_ids, assertion_txt = [], []
    for d in docs:
        chunk = f"chunk:{d['chunk_id']}"
        for G in (g, flat):
            G.add_node(chunk, kind="Chunk", title=d["chunk_id"])
        ents_chunk = set()
        chunk_forms: dict[str, str] = {}   # node id -> form in this passage
        entities = list(d["entities"])
        if canonical or title_mention:   # the title is also a mention (alias)
            base = re.sub(r"\(.*?\)", " ", d["chunk_id"]).strip() or d["chunk_id"].strip()
            entities.append(base)
        for e in entities:
            eid = ent_node(d["chunk_id"], e)
            ent_name = entries[eid]["name"] if canonical and eid in entries else e
            ent_form.setdefault(eid, ent_name)
            ents_chunk.add(eid)
            chunk_forms[eid] = e
        for eid in ents_chunk:
            for G in (g, flat):
                G.add_node(eid, kind="Entity", form=ent_form[eid])
                G.add_edge(eid, chunk, relation_type="MENTIONED_IN")
        for a in d["assertions"]:
            aid = a["assertion_id"]
            subj = ent_node(d["chunk_id"], a["subj_text"])
            obj = ent_node(d["chunk_id"], a["obj_text"])
            assertion_ids.append(aid)
            assertion_txt.append(a["relation_description"] or
                            f"{a['subj_text']} {a['base_relation']} {a['obj_text']}")
            # fact graph: assertion node, roles and source passage
            g.add_node(aid, kind="Assertion", base_relation=a["base_relation"],
                       descr=a["relation_description"])
            g.add_edge(aid, chunk, relation_type="IN_CHUNK")
            if subj in ent_form:
                g.add_edge(aid, subj, relation_type="HAS_INTERVENTION")
            if obj in ent_form and obj != subj:
                g.add_edge(aid, obj, relation_type="HAS_OUTCOME")
            # entities named in the sentence that are neither subject nor object also get an edge
            sentence = _fold(a.get("relation_description") or "")
            for eid in ents_chunk - {subj, obj}:
                if _fold(chunk_forms.get(eid, ent_form[eid])) in sentence:
                    g.add_edge(aid, eid, relation_type="HAS_OUTCOME")
            # flat graph: entity->entity edge (HippoRAG 2 style)
            if subj in ent_form and obj in ent_form and obj != subj:
                flat.add_edge(subj, obj, relation_type=a["base_relation"] or "REL")

    # --- embeddings
    print(f"{split}: {len(docs)} chunks, {len(ent_form)} entities, "
          f"{len(assertion_ids)} assertions")
    emb_assertions = _embed(client, assertion_txt, WIKI2_DIR / f"emb_assertions_{split}{openie_suffix}.npz",
                        assertion_ids)
    if canonical:
        # with the canonical memory, entity embeddings are its cards; no vector synonymy
        sfx = "_canon" + ver
    else:
        ent_ids = sorted(ent_form)
        emb_ent = _embed(client, [ent_form[e] for e in ent_ids],
                           WIKI2_DIR / f"emb_entities_{split}{openie_suffix}.npz", ent_ids)
        pairs = _synonymies(ent_ids, emb_ent, threshold)       # vector synonymy
        for u, v in pairs:
            for G in (g, flat):
                if G.has_node(u) and G.has_node(v):
                    G.add_edge(u, v, relation_type="SYNONYM_OF")
        print(f"synonymy (cosine>={threshold}): {len(pairs)} pairs")
        sfx = ""
    sfx = output_suffix + sfx if output_suffix else sfx

    nx.write_graphml(g, WIKI2_DIR / f"graph_{split}{sfx}.graphml")
    nx.write_graphml(flat, WIKI2_DIR / f"graph_{split}{sfx}_flat.graphml")
    print(f"OK graph_{split}{sfx}.graphml: {g.number_of_nodes()} nodes / "
          f"{g.number_of_edges()} edges | flat: {flat.number_of_nodes()} / "
          f"{flat.number_of_edges()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True,
                    help="benchmark, probe, hotpot_benchmark, hotpot_probe, musique_*")
    ap.add_argument("--canonical", action="store_true",
                    help="entity nodes = canonical memory (entity_memory)")
    ap.add_argument("--ver", default="", help="version suffix of the entity memory (e.g. _v4)")
    ap.add_argument("--threshold", type=float, default=SYNONYMY_THRESHOLD, help="synonymy threshold (non-canonical graph)")
    ap.add_argument("--openie-suffix", default="", help='alternative extraction: reads openie_<split><suffix>.jsonl (e.g. "_h2")')
    ap.add_argument("--output-suffix", default="", help='suffix of the output graph (e.g. "_u70")')
    ap.add_argument("--title-mention", action="store_true", help="fragmented graph: register the passage title as a mention")
    args = ap.parse_args()
    build_graph(args.split, canonical=args.canonical, ver=args.ver, threshold=args.threshold,
              openie_suffix=args.openie_suffix, output_suffix=args.output_suffix,
              title_mention=args.title_mention)


if __name__ == "__main__":
    main()
