"""Replay the frozen system from the cache and record by which route each approved fact became a candidate.

Routes of the analyst: among the 40 facts most similar to the question, by the frontier of the linked entities,
or approved in an earlier round. Routes of the repair step: a fact of the anchor's own passage, similarity to
the open slot, or both.

Run:    PYTHONPATH=src python experiments/attribution/replay_fact_routes.py <split> <output.json> [n]
Input:  the index of <split> and the cache of LLM answers
Output: <output.json>: for each approved fact, the step, the route, its source passage and its rank by
        similarity to the question.
"""
import sys, json, time, hashlib
import numpy as np
sys.path.insert(0, "src")
from assertrag.retrieval.frozen_system import FrozenSystem
from assertrag.retrieval.planner import _fold_alias, own_passages, MAX_REPAIR_CANDIDATES, _REPAIR_PROMPT
from assertrag.eval.benchmarks import load_split

split, output = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else None
CAP = 400

class V4Routes(FrozenSystem):
    def _begin(self):
        super()._begin(); self._reg = []; self._n_analyst = 0; self._sims = None
    def _llm_json(self, prompt):
        k = hashlib.sha256((self.model_id + "\x00" + prompt).encode()).hexdigest()
        if self._cache.execute("SELECT 1 FROM llm WHERE k=?", (k,)).fetchone() is None and self.n_calls >= CAP:
            raise RuntimeError(f"cap of {CAP} live calls reached")
        return super()._llm_json(prompt)
    def _passage_of(self, j): return self.assertion_ids[j].rsplit("::", 1)[0]
    def _rank_of(self, j): return int((self._sims > self._sims[j]).sum()) + 1
    def _analyst(self, query, sims, links, extra=()):
        self._sims = sims
        top40 = set(int(j) for j in np.argsort(-sims)[:self.top_cand])
        front = set(int(j) for j in [j for j in self._frontier(links, sims) if j not in top40][:self.extra_frontier])
        out = super()._analyst(query, sims, links, extra=extra)
        self._n_analyst += 1
        step = "analyst" if self._n_analyst == 1 else "replan"
        for j in out[0]:
            j = int(j)
            route = "sim40" if j in top40 else ("frontier" if j in front else "earlier")
            self._reg.append({"step": step, "route": route, "psg": self._passage_of(j), "rank_q": self._rank_of(j), "j": j})
        return out
    def _repair(self, slots, approved, links):
        if not slots:
            return []
        vecs = self._embed_texts([h["query"] for h in slots])
        anchors = [h["anchor"] for h in slots if h["anchor"]]
        anchor_eid = dict(zip(anchors, self._link_texts(anchors))) if anchors else {}
        new_ones = []
        for h, v in zip(slots, vecs):
            eids = [anchor_eid[h["anchor"]]] if h["anchor"] and anchor_eid.get(h["anchor"]) else []
            with_anchor = bool(eids)
            if not eids:
                hp = _fold_alias(h["query"])
                for eid in links:
                    ent = self.entries.get(eid, {})
                    names = [ent.get("name", "")] + list(ent.get("alias", []))
                    if any(_fold_alias(x) and _fold_alias(x) in hp for x in names):
                        eids.append(eid)
            structural = []
            for eid in eids:
                own_set = []
                for pp in own_passages(self.entries.get(eid)):
                    own_set += self._assertions_by_passage.get(pp, [])
                structural += own_set[:12]
            cos_top = [int(j) for j in np.argsort(-(self.assertion_emb @ v))[:8]]
            cand = [j for j in dict.fromkeys(structural + cos_top) if j not in set(approved)][:MAX_REPAIR_CANDIDATES]
            if not cand:
                continue
            lines = "\n".join(f"{i}: [{self.assertion_ids[j].rsplit('::', 1)[0]}] "
                               f"{self.g.nodes[self.assertion_ids[j]].get('descr','')[:120]}" for i, j in enumerate(cand))
            d = self._llm_json(f"{_REPAIR_PROMPT}\nMissing slot: {h['query']}\nFacts:\n{lines}")
            sel = [cand[int(i)] for i in d.get("selected", []) if str(i).isdigit() and int(i) < len(cand)][:2]
            se, sc = set(structural), set(cos_top)
            for j in sel:
                route = "both_routes" if (j in se and j in sc) else ("structural" if j in se else "cosine")
                self._reg.append({"step": "repair_step", "route": route, "psg": self._passage_of(j), "rank_q": self._rank_of(j), "j": int(j),
                                  "anchor": with_anchor, "n_structural": len(se), "round_no": getattr(self, "_rounds", 0)})
            new_ones += sel
        return list(dict.fromkeys(new_ones))

questions, _ = load_split(split)
if n: questions = questions[:n]
r = V4Routes.v4(split=split, model_id="gpt-4o-mini")
out = []; t0 = time.time()
for i, q in enumerate(questions):
    final = r.retrieve_titles(q["question"], 20)
    out.append({"_id": q["_id"], "type": q.get("type"), "final": final, "reg": r._reg})
    if (i + 1) % 100 == 0:
        print(f"{split} {i+1}/{len(questions)} {time.time()-t0:.0f}s live={r.n_calls}", flush=True)
json.dump({"split": split, "live": r.n_calls, "seconds": round(time.time() - t0), "by_question": out}, open(output, "w"))
print(f"END {split} n={len(out)} live={r.n_calls} {time.time()-t0:.0f}s", flush=True)
