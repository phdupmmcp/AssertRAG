"""Replay the frozen system from the cache and record by which routes each gold passage can enter the ranking.

Same as replay_fact_routes.py, plus the routes of each gold passage: a fact of that passage was approved; it is the
own passage of an entity of an approved fact, or of an entity linked from the question; a seeded entity
mentions it; it holds a fact about a seeded entity.

Run:    PYTHONPATH=src python experiments/attribution/replay_passage_routes.py <split> <output.json> [n]
Input:  the index of <split>, the cache of LLM answers and supplementary_archive/gold/
Output: <output.json>: approved facts and, for each gold passage, its routes.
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
        super()._begin(); self._reg = []; self._n_analyst = 0; self._sims = None; self._links0 = []
    def _link_mentions(self, query):
        e = super()._link_mentions(query); self._links0 = list(e); return e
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
import pathlib
SUPN = {"benchmark": "2wiki_test", "hotpot_benchmark": "hotpotqa_test", "musique_benchmark": "musique_test", "hover_benchmark": "hover_test"}[split]
GOLD = {json.loads(l)["_id"]: json.loads(l)["gold_passages"] for l in open(pathlib.Path("supplementary_archive/gold") / f"{SUPN}.jsonl", encoding="utf-8")}
ACSC = r.A.tocsc()
AJ = {a: j for j, a in enumerate(r.assertion_ids)}
out = []; t0 = time.time()
for i, q in enumerate(questions):
    final = r.retrieve_titles(q["question"], 20)
    ent_of = {}                                   # entity seeded by an approved fact -> first fact that names it
    for x in r._reg:
        for e in r.assertion_ents[x["j"]]:
            ent_of.setdefault(e, x)
    lnk0, lnk = set(r._links0), set(r._current_links)
    seeded = set(ent_of) | lnk
    own_of = lambda ents: {pp for e in ents for pp in own_passages(r.entries.get(e))}
    pp_fact = {}
    for e, x in ent_of.items():
        for pp in own_passages(r.entries.get(e)):
            pp_fact.setdefault(pp, x)
    pp0, pp1 = own_of(lnk0), own_of(lnk)
    routes = []
    for g in q["gold"] if "gold" in q else GOLD[q["_id"]]:
        d = {"psg": g}
        regs = [x for x in r._reg if x["psg"] == g]
        if regs: d["own"] = [regs[0]["step"], regs[0]["route"], regs[0]["rank_q"]]
        if g in pp_fact: d["ent_fact"] = [pp_fact[g]["step"], pp_fact[g]["route"], pp_fact[g]["rank_q"]]
        if g in pp0: d["ent_link0"] = True
        if g in pp1: d["ent_link"] = True
        node = f"chunk:{g}"
        if node in r.idx:
            ent_in = [r.node_list[i] for i in ACSC[:, r.idx[node]].indices]
            if any(u in seeded for u in ent_in): d["mention"] = True
            for u in ent_in:
                if u in AJ and any(e in seeded for e in r.assertion_ents[AJ[u]]):
                    d["fact_about"] = True; break
        routes.append(d)
    out.append({"_id": q["_id"], "type": q.get("type"), "final": final, "reg": r._reg, "routes": routes})
    if (i + 1) % 100 == 0:
        print(f"{split} {i+1}/{len(questions)} {time.time()-t0:.0f}s live={r.n_calls}", flush=True)
json.dump({"split": split, "live": r.n_calls, "seconds": round(time.time() - t0), "by_question": out}, open(output, "w"))
print(f"END {split} n={len(out)} live={r.n_calls} {time.time()-t0:.0f}s", flush=True)
