"""Convert HippoRAG 2's extraction to our format, to run its recipe on its own extraction with our graph.

Each triple becomes an assertion with the sentence "subject relation object.".

Run:    PYTHONPATH=src python experiments/attribution/convert_hipporag2_openie.py <split> <path to HippoRAG 2's openie_results json>
Input:  HippoRAG 2's extraction file (entities and triples per passage)
Output: artifacts/wiki2/openie_<split>_h2.jsonl
"""
import sys, json
from assertrag.eval.benchmarks import load_split, WIKI2_DIR

split, fpath = sys.argv[1], sys.argv[2]
_, corpus = load_split(split)
titles = {c["title"] for c in corpus}
by_text = {(c.get("base_title", c["title"]) + "\n" + c["text"]).strip(): c["title"] for c in corpus}
docs = json.load(open(fpath))
docs = docs["docs"] if isinstance(docs, dict) and "docs" in docs else docs
out, unmapped, n_triples = [], 0, 0
for d in docs:
    txt = d["passage"].strip()
    t = txt.split("\n", 1)[0].strip()
    if t not in titles:
        t = by_text.get(txt)
    if t is None:
        unmapped += 1
        continue
    trip = [[y.strip() for y in x] for x in d.get("extracted_triples", [])
            if isinstance(x, list) and len(x) == 3 and all(isinstance(y, str) and y.strip() for y in x)]
    ents = list(dict.fromkeys([e for e in d.get("extracted_entities", []) if isinstance(e, str) and e.strip()]
                              + [x[0] for x in trip] + [x[2] for x in trip]))
    assertion_list = [{"assertion_id": f"{t}::h{i}", "subj_text": s, "base_relation": r, "obj_text": o, "quals": {},
              "relation_description": f"{s} {r} {o}."} for i, (s, r, o) in enumerate(trip)]
    n_triples += len(assertion_list)
    out.append({"chunk_id": t, "entities": ents, "assertions": assertion_list})
output = WIKI2_DIR / f"openie_{split}_h2.jsonl"
with open(output, "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(out)} passages converted ({unmapped} unmapped), {n_triples} triples -> {output}")
