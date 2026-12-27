"""AtomicRAG baseline, step 1 of 3: export a question set and its corpus to plain JSON.

Run:    PYTHONPATH=src python experiments/baselines/atomicrag_export.py <split>
Input:  the question set and corpus of <split>
Output: artifacts/wiki2/atomicrag_<split>/input_<split>.json (questions and passages)
"""
from __future__ import annotations

import json
import sys

from assertrag.eval.benchmarks import WIKI2_DIR, load_split


def main() -> None:
    split = sys.argv[1]
    questions, corpus = load_split(split)
    folder = WIKI2_DIR / f"atomicrag_{split}"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"input_{split}.json"
    parsed = {
        "split": split,
        "questions": [{"_id": q["_id"], "question": q["question"], "type": q["type"],
                       "supporting_facts": q["supporting_facts"]} for q in questions],
        "corpus": [{"title": c["title"], "base_title": c.get("base_title", c["title"]), "text": c["text"]}
                   for c in corpus],
    }
    output.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
    docs = {f"{c['base_title']}\n{c['text']}" for c in parsed["corpus"]}
    print(f"{split}: {len(questions)} questions, {len(corpus)} passages, {len(docs)} distinct documents "
          f"(title+text collisions: {len(corpus) - len(docs)}) -> {output}")


if __name__ == "__main__":
    main()
