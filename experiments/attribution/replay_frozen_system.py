"""Replay the frozen system on a question set from the cache of LLM answers, with instrumentation.

Run:    PYTHONPATH=src python experiments/attribution/replay_frozen_system.py <split> <output.json> [n]
Input:  the index of <split> and the cache of LLM answers
Output: <output.json>: for each question, every LLM call (role, input and output tokens, cached or not) and
        three rankings: seed vector alone, full propagation before packing, and after packing.
"""
import sys, json, time, hashlib
import numpy as np
sys.path.insert(0, "src")
import tiktoken
from assertrag.retrieval.frozen_system import FrozenSystem
from assertrag.eval.benchmarks import load_split

split, output = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else None
CAP = 400
enc = tiktoken.encoding_for_model("gpt-4o-mini")

class V4Inst(FrozenSystem):
    _call_role = "?"
    def _begin(self):
        super()._begin(); self._calls = []; self._state = None
    def _llm_json(self, prompt):
        k = hashlib.sha256((self.model_id + "\x00" + prompt).encode()).hexdigest()
        in_cache = self._cache.execute("SELECT 1 FROM llm WHERE k=?", (k,)).fetchone() is not None
        if not in_cache and self.n_calls >= CAP:
            raise RuntimeError(f"cap of {CAP} live calls reached")
        out = super()._llm_json(prompt)
        raw = self._cache.execute("SELECT r FROM llm WHERE k=?", (k,)).fetchone()[0]
        self._calls.append({"call_role": self._call_role, "pt": len(enc.encode(prompt)), "ct": len(enc.encode(raw or "")), "cache": in_cache})
        return out
    def _analyst(self, *a, **kw):
        self._call_role = "analyst" if (kw.get("extra") is None and len(a) < 4) else "replan"
        return super()._analyst(*a, **kw)
    def _repair(self, *a, **kw):
        self._call_role = "repair_hop"; return super()._repair(*a, **kw)
    def _packing(self, *a, **kw):
        self._call_role = "packing"; return super()._packing(*a, **kw)
    def _walk(self, query, qv, sims, approved):
        ttl = super()._walk(query, qv, sims, approved)
        self._state = (qv, sims, list(approved), ttl)
        return ttl

questions, _ = load_split(split)
if n: questions = questions[:n]
r = V4Inst.v4(split=split, model_id="gpt-4o-mini")
chunk_pos = np.array([i for i, nd in enumerate(r.node_list) if nd.startswith("chunk:")])
chunk_names = [r.node_list[i][6:] for i in chunk_pos]
N = len(r.node_list)
def seeds(qv, sims, apr):
    st = sims.copy()
    if apr: st[apr] = 1.0
    pers = r._seeds(None, [qv], st, apr)
    v = np.zeros(N)
    for node, w in pers.items():
        if node in r.idx: v[r.idx[node]] = w
    s = v[chunk_pos]; o = np.argsort(-s, kind="stable")[:20]
    return [chunk_names[j] for j in o]
out = []; t0 = time.time()
for i, q in enumerate(questions):
    final = r.retrieve_titles(q["question"], 20)
    qv, sims, apr, ttl = r._state
    dens = [r.titles[j] for j in np.argsort(-(r.chunk_emb @ qv))[:20]]
    out.append({"_id": q["_id"], "type": q.get("type"), "final": final, "ppr": ttl[:20], "seeds": seeds(qv, sims, apr),
                "dense": dens, "n_approved": len(apr), "rounds": getattr(r, "_rounds", 0), "calls": r._calls})
    if (i + 1) % 50 == 0:
        print(f"{split} {i+1}/{len(questions)} {time.time()-t0:.0f}s live={r.n_calls}", flush=True)
        json.dump({"split": split, "live": r.n_calls, "by_question": out}, open(output, "w"))
json.dump({"split": split, "live": r.n_calls, "seconds": round(time.time() - t0), "by_question": out}, open(output, "w"))
print(f"END {split} n={len(out)} live={r.n_calls} {time.time()-t0:.0f}s", flush=True)
