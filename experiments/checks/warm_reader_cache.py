"""Fill the reader's cache for one part of the questions (to run the reader in parallel).

Run:    PYTHONPATH=src python experiments/checks/warm_reader_cache.py <run> <qa|verification> <part> <number of parts>
Input:  artifacts/wiki2/results_<run>.jsonl
Output: entries in the reader's cache
"""
import sys, json
sys.path.insert(0, "src")
from assertrag.eval.benchmarks import WIKI2_DIR, load_split
from assertrag.eval.answer_reader import Reader, infer_split

run_name, task, shard, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
questions, corpus = load_split(infer_split(run_name))
text_list = {c["title"]: c["text"] for c in corpus}
rows = {}
for l in open(WIKI2_DIR / f"results_{run_name}.jsonl", encoding="utf-8"):
    if l.strip():
        r = json.loads(l); rows[r["_id"]] = r
L = Reader("openrouter/meta-llama/llama-3.3-70b-instruct", 5, task)
for i, q in enumerate([q for q in questions if q["_id"] in rows]):
    if i % n == shard:
        L.answer_question(q["question"], [(t, text_list.get(t, "")) for t in rows[q["_id"]]["top"][:5]])
print(f"shard {shard}: {L.n_calls} calls", flush=True)
