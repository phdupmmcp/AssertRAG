"""Prepare SciFact (Wadden et al., 2020) as a retrieval test set.

Corpus: 5,183 abstracts (title and abstract as one passage). Claims: the 693 of train and dev that have evidence;
gold passages are the abstracts cited as evidence.

Run:    python experiments/checks/prepare_scifact.py
Input:  the SciFact files in data/scifact/data/
Output: artifacts/wiki2/scifact_corpus.json and artifacts/wiki2/scifact_benchmark.json
"""
import json, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "scifact" / "data"
OUT = ROOT / "artifacts" / "wiki2"

corpus = [json.loads(l) for l in open(D / "corpus.jsonl", encoding="utf-8")]
count = collections.Counter(c["title"].strip() for c in corpus)
title_of = {}
docs = []
for c in corpus:
    t = c["title"].strip()
    if count[t] > 1:
        t = f"{t} ({c['doc_id']})"
    title_of[c["doc_id"]] = t
    docs.append({"title": t, "text": " ".join(s.strip() for s in c["abstract"]), "doc_id": c["doc_id"]})
assert len({d["title"] for d in docs}) == len(docs)

questions = []
for f, source in [("claims_train.jsonl", "train"), ("claims_dev.jsonl", "dev")]:
    for l in open(D / f, encoding="utf-8"):
        c = json.loads(l)
        ev = c.get("evidence") or {}
        if not ev:
            continue
        labels = collections.Counter(x["label"] for docs_ in ev.values() for x in docs_)
        label = labels.most_common(1)[0][0]
        golds = [title_of[int(k)] for k in ev.keys()]
        questions.append({"_id": f"scifact_{source}_{c['id']}", "question": c["claim"], "answer": label,
                          "type": label, "n_docs": len(golds), "source": source,
                          "supporting_facts": [[t, 0] for t in golds]})
json.dump(docs, open(OUT / "scifact_corpus.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(questions, open(OUT / "scifact_benchmark.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print(f"corpus {len(docs)} abstracts · claims with evidence {len(questions)} "
      f"({collections.Counter(p['type'] for p in questions)}; gold docs per claim {collections.Counter(p['n_docs'] for p in questions)})")
