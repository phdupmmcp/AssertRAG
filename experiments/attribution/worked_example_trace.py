"""Trace of the worked example of the paper (a HotpotQA probe question): the fact chosen, the entities
seeded and the channels that carry mass to the gold passage. From the cache.

Run:    PYTHONPATH=src python experiments/attribution/worked_example_trace.py
Input:  the index of hotpot_probe and the cache of LLM answers
Output: printed trace
"""
import sys, json, numpy as np
sys.path.insert(0, "src")
import scipy.sparse as sp
from assertrag.retrieval.planner import Planner
from assertrag.eval.benchmarks import load_split
Q, _ = load_split("hotpot_probe")
q = next(x for x in Q if x["_id"] == "5a7bf8825542990527d55436")
print("QUESTION:", q["question"]); print("GOLD:", [t for t, _ in q["supporting_facts"]], "| answer:", q.get("answer"))
r = Planner.v4(split="hotpot_probe", model_id="gpt-4o-mini", use_packing=False)
est = {}; reg = []
p0, a0, s0 = r._walk, r._analyst, r._repair
def walk(query, qv, sims, apr):
    t = p0(query, qv, sims, apr); est["x"] = (qv, sims, list(apr)); return t
def analyst(*a, **kw):
    out = a0(*a, **kw); reg.append(("analyst", out)); return out
def repair_hop(slots, apr, lnk):
    out = s0(slots, apr, lnk); reg.append(("repair_hop", slots, out)); return out
r._walk, r._analyst, r._repair = walk, analyst, repair_hop
top = r.retrieve_titles(q["question"], 20)
print("\nLIVE CALLS:", r.n_calls)
for e in reg:
    if e[0] == "analyst":
        sel, slots, links, plan = e[1]
        print("\nANALYST plan:", plan); print("  slots:", slots)
        print("  links:", [(x, r.entries.get(x, {}).get("name")) for x in links])
        for j in sel: print(f"  SELECTED a{j}: [{r.assertion_ids[j]}] {r.assertion_txt[j] if hasattr(r,'assertion_txt') else ''}")
    else:
        print("\nREPAIR slots:", e[1])
        for j in e[2]: print(f"  APPROVED a{j}: [{r.assertion_ids[j]}] {r.assertion_txt[j] if hasattr(r,'assertion_txt') else ''}")
qv, sims, apr = est["x"]
st = sims.copy(); st[apr] = 1.0
pers = r._seeds(None, [qv], st, apr)
n = len(r.node_list); v = np.zeros(n)
for node, w in pers.items():
    if node in r.idx: v[r.idx[node]] = w
tot = v.sum(); v /= tot
print("\nSEEDS (not passages; raw weight):")
for node, w in sorted(pers.items(), key=lambda x: -x[1]):
    if not node.startswith("chunk:") : print(f"  {w:.3f}  {node}  -> {r.entries.get(node, {}).get('name', '')}")
print("PASSAGES with seed > dense floor (raw > 0.06):", [(nd[6:], round(w, 3)) for nd, w in sorted(pers.items(), key=lambda x: -x[1]) if nd.startswith("chunk:") and w > 0.06])
d = r.damping
mult = np.ones(n); mult[r.assertion_pos] = 0.25 + 0.75 * np.clip(st, 0, 1)
A = r.A.multiply(mult[None, :]).tocsr()
row_sums = np.asarray(A.sum(axis=1)).ravel()
P = (sp.diags(np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)) @ A).tocsc()
c1 = d * (P.T @ v); c2 = d * (P.T @ c1)
ch = np.array([i for i, nd in enumerate(r.node_list) if nd.startswith("chunk:")]); node_names = [r.node_list[i][6:] for i in ch]
def rank_of(vec, t): 
    o = np.argsort(-vec[ch], kind="stable"); return [node_names[j] for j in o].index(t) + 1
for g in dict.fromkeys(t for t, _ in q["supporting_facts"]):
    t = r.idx["chunk:" + g]
    print(f"\nGOLD PASSAGE «{g}»: seed {v[t]:.5f} (rank {rank_of(v, g)}), +mentions {c1[t]:.5f}, +facts {c2[t]:.5f}, total {v[t]+c1[t]+c2[t]:.5f} (rank {rank_of(v+c1+c2, g)})")
    col = P[:, t].tocoo()
    for u, w in sorted(zip(col.row, col.data), key=lambda x: -v[x[0]] * x[1]):
        if v[u] > 0: print(f"    mention channel: {r.node_list[u]} ({r.entries.get(r.node_list[u], {}).get('name','')}) v={v[u]:.4f} P={w:.4f} adds {d*v[u]*w:.5f}")
    for a, w in zip(col.row, col.data):
        if c1[a] > 0 and r.node_list[a] not in pers:
            ca = P[:, a].tocoo()
            for u, w2 in zip(ca.row, ca.data):
                if v[u] > 0: print(f"    fact channel: {r.node_list[u]} ({r.entries.get(r.node_list[u], {}).get('name','')}) -> {r.node_list[a]} -> passage; adds {d*d*v[u]*w2*w:.5f}")
print("\nTOP-10, seeds alone:", [node_names[j] for j in np.argsort(-v[ch], kind='stable')[:10]])
print("TOP-10, propagation:", top[:10])
