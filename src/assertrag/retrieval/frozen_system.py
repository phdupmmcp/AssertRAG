"""Call counting and the frozen system.

  FrozenSystem       the system of the paper, with a counter of LLM calls per question
  CountedControl  the no-graph control, with the same counter
  PlannerV5, NoGraphControlPerSlot   experimental variants (analyst per open slot)

Use:    r = FrozenSystem.v4(split=<split>, model_id="gpt-4o-mini"); r.retrieve_titles(question, k)
"""
from __future__ import annotations

import re

import numpy as np

from .planner import Planner, _REPAIR_PROMPT, MAX_REPAIR_CANDIDATES, MAX_SLOTS
from .no_graph_control import NoGraphControl
from .fact_graph import _fold_alias, classify_type, own_passages


class _CallCounter:
    """Count every LLM call per question, cached or not."""
    def _llm_json(self, prompt: str) -> dict:
        self.calls_this_question = getattr(self, "calls_this_question", 0) + 1
        return super()._llm_json(prompt)

    def _begin(self) -> None:
        self.calls_this_question = 0
        if not hasattr(self, "calls_per_question"):
            self.calls_per_question = {}

    def _finish(self, query: str) -> None:
        self.calls_per_question[query] = self.calls_this_question


def _slot_text(h: dict) -> str:
    q = h["query"]
    if h.get("anchor") and "[" in q:
        return re.sub(r"\[[^\]]*\]", h["anchor"], q)
    return q


def _cache_key(h: dict) -> tuple[str, str]:
    return (h["query"].strip().lower(), (h.get("anchor") or "").strip().lower())


class FrozenSystem(_CallCounter, Planner):
    def retrieve_titles(self, query: str, k: int = 20) -> list[str]:
        self._begin(); out = super().retrieve_titles(query, k); self._finish(query); return out


class PlannerV5(_CallCounter, Planner):
    def __init__(self, *a, analyst_per_slot: bool = False, **kw):
        super().__init__(*a, **kw)
        self.analyst_per_slot = analyst_per_slot

    def _slot_candidates(self, eids: list[str], sims_h: np.ndarray, exclude: set[int]) -> list[int]:
        structural = list(self._frontier(eids, sims_h, by_ent=40))
        for eid in eids:
            for pp in own_passages(self.entries.get(eid)):
                structural += self._assertions_by_passage.get(pp, [])
        cos_top = [int(j) for j in np.argsort(-sims_h)[:12]]
        cand = [j for j in dict.fromkeys(structural + cos_top) if j not in exclude]
        cand.sort(key=lambda j: -float(sims_h[j]))
        return cand[:MAX_REPAIR_CANDIDATES]

    def _repair(self, slots: list[dict], approved: list[int], links: list[str]) -> list[int]:
        if not slots:
            return []
        text_list = [_slot_text(h) for h in slots]
        vecs = self._embed_texts(text_list)
        anchors = [h["anchor"] for h in slots if h["anchor"]]
        anchor_eid = dict(zip(anchors, self._link_texts(anchors))) if anchors else {}
        new_ones: list[int] = []
        for h, t, v in zip(slots, text_list, vecs):
            sims_h = self.assertion_emb @ v
            eids = [anchor_eid[h["anchor"]]] if h["anchor"] and anchor_eid.get(h["anchor"]) else []
            if not eids:
                hp = _fold_alias(h["query"])
                for eid in links:
                    ent = self.entries.get(eid, {})
                    names = [ent.get("name", "")] + list(ent.get("alias", []))
                    if any(_fold_alias(n) and _fold_alias(n) in hp for n in names):
                        eids.append(eid)
            for eid in eids:
                if eid not in links:
                    links.append(eid)
            if self.analyst_per_slot:
                link_order = eids + [e for e in links if e not in eids]
                sel, slots_h, lnk, _ = self._analyst(t, sims_h, link_order, extra=approved + new_ones)
                for e in lnk:
                    if e not in links:
                        links.append(e)
                new_ones += [j for j in sel if j not in approved and j not in new_ones]
                self._new_slots += slots_h
            else:
                cand = self._slot_candidates(eids, sims_h, set(approved) | set(new_ones))
                if not cand:
                    continue
                lines = "\n".join(
                    f"{i}: [{self.assertion_ids[j].rsplit('::', 1)[0]}] "
                    f"{self.g.nodes[self.assertion_ids[j]].get('descr', '')[:120]}"
                    for i, j in enumerate(cand))
                d = self._llm_json(f"{_REPAIR_PROMPT}\nMissing slot: {t}\nFacts:\n{lines}")
                new_ones += [cand[int(i)] for i in d.get("selected", [])
                           if str(i).isdigit() and int(i) < len(cand)][:2]
        return list(dict.fromkeys(new_ones))

    def retrieve_titles(self, query: str, k: int = 20) -> list[str]:
        self._begin()
        links = self._link_mentions(query)
        qv = self._qvecs(query, "lite")[0]
        sims = self.assertion_emb @ qv
        approved, slots, links, plan = self._analyst(query, sims, links)
        self._last_plan, self._current_links = plan, links
        titles = self._walk(query, qv, sims, approved)
        self._rounds = 0
        seen: set = set()
        while self.use_repair and slots and self._rounds < self.max_rounds:
            self._rounds += 1
            searchable = [h for h in slots if (h["anchor"] or "[" not in h["query"]) and _cache_key(h) not in seen]
            if not searchable:
                break
            seen |= {_cache_key(h) for h in searchable}
            self._new_slots = []
            extra = [j for j in self._repair(searchable, approved, links) if j not in approved]
            if extra:
                approved = approved + extra
                titles = self._walk(query, qv, sims, approved)
            pending = [h for h in slots if h not in searchable]
            new_h = [h for h in self._new_slots if _cache_key(h) not in seen][:MAX_SLOTS]
            if pending and self._rounds < self.max_rounds:
                sel2, slots2, links, plan2 = self._analyst(query, sims, links, extra=approved)
                plan = plan2 or plan
                self._last_plan, self._current_links = plan, links
                new_ones = [j for j in sel2 if j not in approved]
                if new_ones:
                    approved = approved + new_ones
                    titles = self._walk(query, qv, sims, approved)
                slots = slots2 + new_h
            else:
                slots = new_h
            if not extra and not new_h:
                break
        if self.use_packing and (self.packing_on_comparison or classify_type(query) != "comparison"):
            titles = self._packing(query, "; ".join(plan) if plan else query, titles)
        self._finish(query)
        return titles[:k]


class CountedControl(_CallCounter, NoGraphControl):
    def retrieve_titles(self, query: str, k: int = 20) -> list[str]:
        self._begin(); out = super().retrieve_titles(query, k); self._finish(query); return out


class NoGraphControlPerSlot(_CallCounter, NoGraphControl):
    """No-graph control with an analyst per open slot."""
    def _repair(self, slots: list[dict], approved: list[int]) -> list[int]:
        if not slots:
            return []
        text_list = [_slot_text(h) for h in slots]
        vecs = self._embed(text_list)
        new_ones: list[int] = []
        for h, t, v in zip(slots, text_list, vecs):
            sims_h = self.chunk_emb @ v
            forced = self._titles_of(h["anchor"]) if h["anchor"] else []
            for j in forced:
                if j not in self._current_anchors:
                    self._current_anchors.append(j)
            sel, slots_h, anchors_h, _ = self._analyst(t, sims_h, forced, extra=approved + new_ones)
            for j in anchors_h:
                if j not in self._current_anchors:
                    self._current_anchors.append(j)
            new_ones += [j for j in sel if j not in approved and j not in new_ones]
            self._new_slots += slots_h
        return list(dict.fromkeys(new_ones))

    def retrieve_titles(self, query: str, k: int = 20) -> list[str]:
        self._begin()
        qv = self._embed([query])[0]
        sims = self.chunk_emb @ qv
        forced = self._link_question(query)
        approved, slots, anchors, plan = self._analyst(query, sims, forced)
        self._last_plan = plan
        self._current_anchors = list(anchors)
        titles = self._order(sims, approved, self._current_anchors)
        self._rounds = 0
        seen: set = set()
        while self.use_repair and slots and self._rounds < self.max_rounds:
            self._rounds += 1
            searchable = [h for h in slots if (h["anchor"] or "[" not in h["query"]) and _cache_key(h) not in seen]
            if not searchable:
                break
            seen |= {_cache_key(h) for h in searchable}
            self._new_slots = []
            extra = [j for j in self._repair(searchable, approved) if j not in approved]
            if extra:
                approved = approved + extra
            titles = self._order(sims, approved, self._current_anchors)
            pending = [h for h in slots if h not in searchable]
            new_h = [h for h in self._new_slots if _cache_key(h) not in seen][:MAX_SLOTS]
            if pending and self._rounds < self.max_rounds:
                sel2, slots2, anchors2, plan2 = self._analyst(query, sims, self._current_anchors, extra=approved)
                self._current_anchors = list(dict.fromkeys(self._current_anchors + list(anchors2)))
                plan = plan2 or plan
                self._last_plan = plan
                new_ones = [j for j in sel2 if j not in approved]
                if new_ones:
                    approved = approved + new_ones
                    titles = self._order(sims, approved, self._current_anchors)
                slots = slots2 + new_h
            else:
                slots = new_h
            if not extra and not new_h:
                break
        if self.use_packing:
            titles = self._packing(query, "; ".join(plan) if plan else query, titles)
        self._finish(query)
        return titles[:k]
