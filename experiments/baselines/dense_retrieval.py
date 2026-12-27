"""Dense retrieval baseline: cosine between question and passage, no LLM.

The encoder is the one of the active setting (environment variable WIKI2_EMB).

Run:    PYTHONPATH=src python experiments/baselines/dense_retrieval.py <split> [<split> ...]
Input:  the question set and corpus of each split (passage embeddings are computed once and cached)
Output: artifacts/wiki2/results_dense_only_<encoder>_<split>.jsonl and aggregates_dense_only_<encoder>_<split>.json
"""
import sys, numpy as np
sys.path.insert(0, "src")
import assertrag.config  # loads .env
from openai import OpenAI
from assertrag.retrieval.fact_graph import EMB_MODEL, DIM_EMB, EMB_SUFFIX, WIKI2_DIR, _load_corpus, encode_texts
from assertrag.eval.benchmarks import load_split, evaluate

client = OpenAI()
label = {"_te3large": "te3large", "_nvembed": "nvembed"}.get(EMB_SUFFIX, "te3small")


def embed(text_list, is_query=False):
    M = np.zeros((len(text_list), DIM_EMB), dtype=np.float32)
    for i in range(0, len(text_list), 512):
        for j, v in enumerate(encode_texts(client, text_list[i:i + 512], is_query=is_query)):
            M[i + j] = v
    return M


for split in sys.argv[1:]:
    questions, corpus = load_split(split)
    fpath = WIKI2_DIR / f"emb_chunks_{split}{EMB_SUFFIX}.npz"
    if fpath.exists():
        d = np.load(fpath, allow_pickle=False); ids = list(d["ids"]); M = d["mat"].astype(np.float32)
        M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    else:
        ids = [c["title"] for c in corpus]
        M = embed([c.get("base_title", c["title"]) + ". " + c["text"] for c in corpus])
        np.savez_compressed(fpath, ids=np.array(ids), mat=M)
        print(f"  [{EMB_MODEL}] {len(ids)} passages embedded -> {fpath.name}")
    qs = [q["question"] for q in questions]
    Q = embed(qs, is_query=True)
    S = Q @ M.T
    rank = {q["question"]: [ids[j] for j in np.argsort(-S[i])[:20]] for i, q in enumerate(questions)}
    a = evaluate(lambda qq, k: rank[qq][:k], questions, run_name=f"dense_only_{label}_{split}")
    print(f"{split:>18} [{EMB_MODEL}] n={a['n']}: R@2 {100*a['recall@2']:.1f}  R@5 {100*a['recall@5']:.1f}  "
          f"FC@2 {100*a['full_chain@2']:.1f}  FC@5 {100*a['full_chain@5']:.1f}  FC@10 {100*a['full_chain@10']:.1f}  R@20 {100*a['recall@20']:.1f}", flush=True)
