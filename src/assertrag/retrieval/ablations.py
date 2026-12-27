"""Ablations of the frozen system, as a subclass.

  no_mentions       an entity named by the analyst counts only if the question or a shown fact names it
  no_own_passage  no direct mass on the own passage of each seeded entity
  mu_one             no modulation of the propagation by the question

Use:    PlannerAblation(split=..., model_id=..., no_mentions=True)
"""
from __future__ import annotations

import numpy as np

from .planner import Planner, _ANALYST_PROMPT, MAX_SLOTS
from .fact_graph import _fold_alias


class PlannerAblation(Planner):
    def __init__(self, *a, no_mentions: bool = False, no_own_passage: bool = False,
                 mu_one: bool = False, **kw):
        super().__init__(*a, **kw)
        self.no_mentions, self.no_own_passage, self.mu_one = no_mentions, no_own_passage, mu_one
        self.filtered: dict[str, dict] = {}       # question -> counters
        self._current_question = None

    # --- analyst (as in the base class, plus the filter)
    def _analyst(self, query: str, sims: np.ndarray, links: list[str],
                  extra: list[int] = ()) -> tuple[list[int], list[dict], list[str], list[str]]:
        top40 = list(np.argsort(-sims)[:40])
        seen = set(top40)
        order = top40 + [j for j in self._frontier(links, sims) if j not in seen][:20]
        seen = set(order)
        order += [j for j in extra if j not in seen]
        lines = "\n".join(f"{i}: {self.g.nodes[self.assertion_ids[j]].get('descr','')[:130]}"
                           for i, j in enumerate(order))
        d = self._llm_json(f"{_ANALYST_PROMPT}\nQuestion: {query}\nFacts:\n{lines}")
        plan = [p for p in d.get("plan", []) if isinstance(p, str)]
        n_plan = len(plan) or 4
        sel = [int(order[int(i)]) for i in d.get("selected", [])
               if str(i).lstrip("-").isdigit() and 0 <= int(i) < len(order)]
        sel = list(dict.fromkeys(sel))[:min(8, max(2, n_plan))]
        canon = [(m.get("canonical") or m.get("text") or "").strip()
                 for m in d.get("mentions", []) if isinstance(m, dict)]
        canon = [c for c in canon if c]
        # --- filter: keep only names the analyst was shown
        allowed = None
        if self.no_mentions:
            # text the analyst saw: the question and the sentences of the shown facts
            allowed = " || ".join([_fold_alias(query)] +
                                    [_fold_alias(self.g.nodes[self.assertion_ids[j]].get("descr", ""))
                                     for j in order])
            tally = self.filtered.setdefault(self._current_question or query,
                                             {"mention_count": 0, "filtered": 0, "anchors": 0, "null_anchors": 0})
            tally["mention_count"] += len(canon)
            canon_ok = [c for c in canon if _fold_alias(c) and _fold_alias(c) in allowed]
            tally["filtered"] += len(canon) - len(canon_ok)
            canon = canon_ok
        new_ones = list(links)
        for eid in (self._link_texts(canon) if canon else []):
            if eid and eid not in new_ones:
                new_ones.append(eid)
        slots = []
        for h in d.get("unfilled", [])[:MAX_SLOTS]:
            if isinstance(h, dict) and str(h.get("query", "")).strip():
                anchor = h.get("anchor")
                anchor = str(anchor).strip() if isinstance(anchor, str) and anchor.strip() else None
                if anchor and allowed is not None:
                    tally["anchors"] += 1
                    if not (_fold_alias(anchor) and _fold_alias(anchor) in allowed):
                        tally["null_anchors"] += 1
                        anchor = None
                slots.append({"query": str(h["query"]).strip(), "anchor": anchor})
            elif isinstance(h, str) and h.strip():
                slots.append({"query": h.strip(), "anchor": None})
        return sel, slots, new_ones, plan

    # --- seeding without the own-passage term
    def _seeds(self, query, qvecs, sims, approved=None):
        if not self.no_own_passage:
            return super()._seeds(query, qvecs, sims, approved)
        pers: dict[str, float] = {}
        if approved is not None:
            wgts, count = {}, {}
            for j in approved:
                for ent in self.assertion_ents[j]:
                    wgts[ent] = wgts.get(ent, 0.0) + float(np.clip(sims[j], 0, 1))
                    count[ent] = count.get(ent, 0) + 1
            pers.update({e: wgts[e] / count[e] for e in wgts})
        else:
            norm = (sims - sims.min()) / (sims.max() - sims.min() + 1e-9)
            wgts, count = {}, {}
            for j in np.argsort(-sims)[:15]:
                for ent in self.assertion_ents[j]:
                    f = self.freq_ent.get(ent, 1) or 1
                    wgts[ent] = wgts.get(ent, 0.0) + float(norm[j]) / f
                    count[ent] = count.get(ent, 0) + 1
            for ent in wgts:
                wgts[ent] /= count[ent]
            pers.update(dict(sorted(wgts.items(), key=lambda x: -x[1])[:5]))
        if self.passage_weight > 0:
            s = self.chunk_emb @ qvecs[0]
            top = np.argsort(-s)[:self.dense_top_n] if 0 < self.dense_top_n < len(s) else np.arange(len(s))
            mm = (s[top] - s[top].min()) / (s[top].max() - s[top].min() + 1e-9)
            for t, m in zip(top, mm):
                node = f"chunk:{self.titles[int(t)]}"
                if node in self.idx:
                    pers[node] = pers.get(node, 0.0) + self.passage_weight * float(m)
        for v in qvecs:
            se = self.ent_emb @ v
            for j in np.argsort(-se)[:2]:
                node = self.ent_ids[int(j)]
                if node in self.idx:
                    pers[node] = pers.get(node, 0.0) + self.eps
        if self.canonical:
            for eid in self._current_links:
                pers[eid] = max(pers.get(eid, 0.0), self.link_weight)
            # omitted: no direct mass on the own passage
        return pers

    # --- propagation with mu = 1
    def _ppr(self, pers, sims):
        if not self.mu_one:
            return super()._ppr(pers, sims)
        return super()._ppr(pers, np.ones_like(sims))

    def retrieve_titles(self, query: str, k: int = 20) -> list[str]:
        self._current_question = query
        return super().retrieve_titles(query, k)
