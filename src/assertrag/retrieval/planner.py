"""The planner of AssertRAG: analyst, repair and packing.

Three kinds of LLM call:
  1. Analyst (always): sees the question and the candidate facts (the 40 most similar plus the frontier of the
     linked entities); returns the mentions, the plan of the chain as typed slots, the facts that fill them,
     and the open slots with their anchor.
  2. Repair (only if a slot is open and its anchor is known): the slot is embedded, its candidate facts come
     from the own passage of the anchor and by similarity, a small filter selects them and seeding is redone.
     If a slot stays open, the analyst re-plans with the new facts in view (bounded number of rounds).
  3. Packing: from the first twelve passages of the propagation, choose the five that together cover the plan.
     The first two of the propagation are always kept.

Every call is cached by model and prompt.

Use:    r = Planner.v4(split=<split>, model_id="gpt-4o-mini"); r.retrieve_titles(question, k)
Input:  the index of <split> in artifacts/wiki2/
Output: a ranked list of passage titles
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3

import numpy as np
from openai import OpenAI

from .fact_graph import own_passages
from .fact_graph import (FactGraphRetriever, WIKI2_DIR, _fold_alias,
                           classify_type, _load_corpus)

_ANALYST_PROMPT = """You are the retrieval analyst of a multi-hop question answering system.

Given a question and a numbered list of candidate facts extracted from the corpus, reply with STRICT JSON:

{"mentions": [{"text": "...", "canonical": "<the exact Wikipedia article title form>"}],
 "plan":     ["<slot 1, e.g. 'director of film A -> X'>", "<slot 2, e.g. 'date of death of X'>", ...],
 "selected": [<indices of facts that fill a slot>],
 "unfilled": [{"query": "<slot with NO selected fact, phrased as a retrieval query>",
               "anchor": "<the known entity the slot is about, exactly as named in a fact or in the question; null if the slot is about a still-unknown [X]>"}]}

Rules:
- The PLAN lists every fact needed to answer, as slots, INCLUDING intermediate hops.
- SELECT every candidate fact that fills a slot (up to 8). A fact naming the director/performer/
  father is essential even if it carries no date.
- If a role in the question (performer, director, founder...) has SEVERAL candidate entities in
  the facts, select them ALL. Never use your own knowledge to choose among them or to skip a hop.
- In the plan, write an entity name ONLY if a candidate fact states it; otherwise use [X].
  NEVER fill a slot from your own world knowledge, and never select a fact about an entity that
  no candidate fact connects to the question.
- "unfilled" lists slots no candidate fact covers. "anchor" is the known entity the slot asks
  about (the film, the person...); a slot about a still-unknown [X] has anchor null.

Example 1
Question: Which film has the director who died first, Convoy Buddies or Tip Toes?
Facts: 0: Convoy Buddies is a 1975 Italian comedy film.  1: Convoy Buddies was directed by Giuliano Carnimeo.  2: Tip Toes is a 1927 British silent comedy film.  3: Tip Toes was directed by Herbert Wilcox.  4: Herbert Wilcox died on 15 May 1977.  5: Dorothy Gish starred in Tip Toes.
{"mentions": [{"text": "Convoy Buddies", "canonical": "Convoy Buddies"}, {"text": "Tip Toes", "canonical": "Tip Toes"}],
 "plan": ["director of Convoy Buddies -> Giuliano Carnimeo", "date of death of Giuliano Carnimeo", "director of Tip Toes -> Herbert Wilcox", "date of death of Herbert Wilcox"],
 "selected": [1, 3, 4],
 "unfilled": [{"query": "date of death of Giuliano Carnimeo", "anchor": "Giuliano Carnimeo"}]}

Example 2
Question: Who is the mother of the director of film Zoolander 2?
Facts: 0: Zoolander 2 is a 2016 American comedy film.  1: Zoolander 2 stars Owen Wilson.  2: Ben Stiller is the son of Jerry Stiller and Anne Meara.  3: Zoolander is a 2001 film directed by Ben Stiller.
{"mentions": [{"text": "Zoolander 2", "canonical": "Zoolander 2"}],
 "plan": ["director of Zoolander 2 -> [X]", "mother of [X]"],
 "selected": [],
 "unfilled": [{"query": "director of Zoolander 2", "anchor": "Zoolander 2"}, {"query": "mother of [X]", "anchor": null}]}
"""

# in-context examples: 'v4' = the two of the paper; 'alt' = two development questions drawn at random (seed 19)
_V4_EXAMPLES = _ANALYST_PROMPT[_ANALYST_PROMPT.index("Example 1\n"):]
_ALT_EXAMPLES = """Example 1
Question: Which film has the director died first, Hit Parade Of 1943 or Mr. Reeder In Room 13?
Facts: 0: Hit Parade of 1943 is a 1943 American musical film.  1: Hit Parade of 1943 was directed by Albert S. Rogell.  2: Mr. Reeder in Room 13 is a 1938 British crime film.  3: Mr. Reeder in Room 13 was directed by Norman Lee.  4: Norman Lee died on 2 June 1964.  5: Sally Gray starred in Mr. Reeder in Room 13.
{"mentions": [{"text": "Hit Parade Of 1943", "canonical": "Hit Parade of 1943"}, {"text": "Mr. Reeder In Room 13", "canonical": "Mr. Reeder in Room 13"}],
 "plan": ["director of Hit Parade of 1943 -> Albert S. Rogell", "date of death of Albert S. Rogell", "director of Mr. Reeder in Room 13 -> Norman Lee", "date of death of Norman Lee"],
 "selected": [1, 3, 4],
 "unfilled": [{"query": "date of death of Albert S. Rogell", "anchor": "Albert S. Rogell"}]}

Example 2
Question: Who is the mother of the director of film Bad Company (1995 Film)?
Facts: 0: Bad Company is a 1995 American neo-noir thriller film.  1: Bad Company stars Ellen Barkin and Laurence Fishburne.  2: Damian Harris is the son of Richard Harris and Elizabeth Rees-Williams.  3: The Rachel Papers is a 1989 film directed by Damian Harris.
{"mentions": [{"text": "Bad Company (1995 Film)", "canonical": "Bad Company (1995 film)"}],
 "plan": ["director of Bad Company (1995 film) -> [X]", "mother of [X]"],
 "selected": [],
 "unfilled": [{"query": "director of Bad Company (1995 film)", "anchor": "Bad Company (1995 film)"}, {"query": "mother of [X]", "anchor": null}]}
"""
_ANALYST_PROMPT_ALT = _ANALYST_PROMPT.replace(_V4_EXAMPLES, _ALT_EXAMPLES)
assert _ANALYST_PROMPT_ALT != _ANALYST_PROMPT and "Zoolander" not in _ANALYST_PROMPT_ALT

_PACKING_PROMPT = """Pick the SET of 5 passages (by index) that TOGETHER cover every slot of the plan
(all hops of the chain). Prefer chain completeness over individual similarity.
Reply STRICT JSON: {"selected": [<5 indices>]}
"""

_REPAIR_PROMPT = """Select the facts (by index) that fill this missing slot of the plan. Each fact shows
[the article it comes from]: a fact from the article about the slot's entity DOES refer to it even
if the fact uses a different or original-language title for the same work. If none fills the slot,
reply with an empty list. STRICT JSON: {"selected": [<indices>]}
"""

MAX_SLOTS = 4          # open slots considered per round
MAX_REPAIR_CANDIDATES = 16     # candidate facts per slot


class Planner(FactGraphRetriever):
    """The planner over the fact graph; the switches turn each step on or off."""

    def __init__(self, split: str = "probe", model_id: str = "gpt-4o-mini",
                 use_packing: bool = True, use_repair: bool = True,
                 memory: str = "", linker: str = "v3",
                 packing_on_comparison: bool = True, max_rounds: int = 3,
                 exemplars: str = "v4",
                 top_cand: int = 40, extra_frontier: int = 20):
        super().__init__(split=split, variant="judge", mode="parity", canonical=True,
                         memory=memory, linker=linker)
        self.model_id = model_id
        self.exemplars = exemplars
        self._analyst_prompt_text = _ANALYST_PROMPT_ALT if exemplars == "alt" else _ANALYST_PROMPT
        self.use_packing, self.use_repair = use_packing, use_repair
        self.top_cand, self.extra_frontier = top_cand, extra_frontier
        self.packing_on_comparison, self.max_rounds = packing_on_comparison, max_rounds
        self.text_list = {c["title"]: c["text"] for c in _load_corpus(split)}
        self._assertions_by_passage: dict[str, list[int]] = {}
        for j, a in enumerate(self.assertion_ids):
            self._assertions_by_passage.setdefault(a.rsplit("::", 1)[0], []).append(j)
        self._cache = sqlite3.connect(WIKI2_DIR / "plan_cache.sqlite", timeout=120)
        self._cache.execute("CREATE TABLE IF NOT EXISTS llm (k TEXT PRIMARY KEY, r TEXT)")
        self._api_clients: dict[str, tuple[OpenAI, str]] = {}
        self.n_calls = 0

    @classmethod
    def v4(cls, split: str = "probe", model_id: str = "deepseek-chat", **kw) -> "Planner":
        """The configuration of the paper."""
        kw.setdefault("memory", "_v4"); kw.setdefault("linker", "l2")
        return cls(split=split, model_id=model_id, **kw)

    # --- LLM

    def _client_for(self, model_id: str) -> tuple[OpenAI, str]:
        if model_id not in self._api_clients:
            if model_id.startswith("deepseek"):
                cli = OpenAI(base_url="https://api.deepseek.com",
                             api_key=os.environ["DEEPSEEK_API_KEY"])
                self._api_clients[model_id] = (cli, model_id)
            elif model_id.startswith("groq/"):
                cli = OpenAI(base_url="https://api.groq.com/openai/v1",
                             api_key=os.environ["GROQ_API_KEY"])
                self._api_clients[model_id] = (cli, model_id.split("/", 1)[1])
            else:
                self._api_clients[model_id] = (self.client, model_id)
        return self._api_clients[model_id]

    def _llm_json(self, prompt: str) -> dict:
        k = hashlib.sha256((self.model_id + "\x00" + prompt).encode()).hexdigest()
        record = self._cache.execute("SELECT r FROM llm WHERE k=?", (k,)).fetchone()
        if record:
            raw = record[0]
        else:
            self.n_calls += 1
            cli, model_name = self._client_for(self.model_id)
            try:
                r = cli.chat.completions.create(
                    model=model_name, temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": prompt}])
                raw = r.choices[0].message.content
            except Exception:
                # some providers fail JSON mode: retry without it and extract {...}
                r = cli.chat.completions.create(
                    model=model_name, temperature=0.0,
                    messages=[{"role": "user", "content":
                               prompt + "\nRespond ONLY with the JSON object."}])
                passage_text = r.choices[0].message.content or ""
                i, f = passage_text.find("{"), passage_text.rfind("}")
                raw = passage_text[i:f + 1] if 0 <= i < f else "{}"
            self._cache.execute("INSERT OR REPLACE INTO llm VALUES (?,?)", (k, raw))
            self._cache.commit()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    # --- call 1: analyst

    def _analyst(self, query: str, sims: np.ndarray, links: list[str],
                  extra: list[int] = ()) -> tuple[list[int], list[dict], list[str], list[str]]:
        """Analyst call; returns (approved facts, open slots, links, plan)."""
        top40 = list(np.argsort(-sims)[:self.top_cand])            # pool by cosine (default 40)
        seen = set(top40)
        order = top40 + [j for j in self._frontier(links, sims) if j not in seen][:self.extra_frontier]
        seen = set(order)
        order += [j for j in extra if j not in seen]
        lines = "\n".join(f"{i}: {self.g.nodes[self.assertion_ids[j]].get('descr','')[:130]}"
                           for i, j in enumerate(order))
        d = self._llm_json(f"{self._analyst_prompt_text}\nQuestion: {query}\nFacts:\n{lines}")
        plan = [p for p in d.get("plan", []) if isinstance(p, str)]
        n_plan = len(plan) or 4
        sel = [int(order[int(i)]) for i in d.get("selected", [])
               if str(i).lstrip("-").isdigit() and 0 <= int(i) < len(order)]
        sel = list(dict.fromkeys(sel))[:min(8, max(2, n_plan))]
        canon = [(m.get("canonical") or m.get("text") or "").strip()
                 for m in d.get("mentions", []) if isinstance(m, dict)]
        canon = [c for c in canon if c]
        new_ones = list(links)
        for eid in (self._link_texts(canon) if canon else []):
            if eid and eid not in new_ones:
                new_ones.append(eid)
        slots = []
        for h in d.get("unfilled", [])[:MAX_SLOTS]:
            if isinstance(h, dict) and str(h.get("query", "")).strip():
                anchor = h.get("anchor")
                slots.append({"query": str(h["query"]).strip(),
                               "anchor": str(anchor).strip() if isinstance(anchor, str) and anchor.strip() else None})
            elif isinstance(h, str) and h.strip():
                slots.append({"query": h.strip(), "anchor": None})
        return sel, slots, new_ones, plan

    # --- call 2: repair

    def _repair(self, slots: list[dict], approved: list[int],
               links: list[str]) -> list[int]:
        """Repair call: candidate facts for each open slot and their selection."""
        if not slots:
            return []
        vecs = self._embed_texts([h["query"] for h in slots])
        anchors = [h["anchor"] for h in slots if h["anchor"]]
        anchor_eid = dict(zip(anchors, self._link_texts(anchors))) if anchors else {}
        new_ones: list[int] = []
        for h, v in zip(slots, vecs):
            eids = [anchor_eid[h["anchor"]]] if h["anchor"] and anchor_eid.get(h["anchor"]) else []
            if not eids:                                    # fallback: name in the slot
                hp = _fold_alias(h["query"])
                for eid in links:
                    ent = self.entries.get(eid, {})
                    names = [ent.get("name", "")] + list(ent.get("alias", []))
                    if any(_fold_alias(n) and _fold_alias(n) in hp for n in names):
                        eids.append(eid)
            structural: list[int] = []
            for eid in eids:
                own_set: list[int] = []
                for pp in own_passages(self.entries.get(eid)):
                    own_set += self._assertions_by_passage.get(pp, [])
                structural += own_set[:12]
            cos_top = [int(j) for j in np.argsort(-(self.assertion_emb @ v))[:8]]
            cand = [j for j in dict.fromkeys(structural + cos_top)
                    if j not in set(approved)][:MAX_REPAIR_CANDIDATES]
            if not cand:
                continue
            lines = "\n".join(
                f"{i}: [{self.assertion_ids[j].rsplit('::', 1)[0]}] "
                f"{self.g.nodes[self.assertion_ids[j]].get('descr','')[:120]}"
                for i, j in enumerate(cand))
            d = self._llm_json(f"{_REPAIR_PROMPT}\nMissing slot: {h['query']}\nFacts:\n{lines}")
            new_ones += [cand[int(i)] for i in d.get("selected", [])
                       if str(i).isdigit() and int(i) < len(cand)][:2]
        return list(dict.fromkeys(new_ones))

    # --- call 3: packing

    def _packing(self, query: str, plan_txt: str, titles: list[str]) -> list[str]:
        lines = "\n".join(f"{i}: [{t}] {self.text_list.get(t,'')[:140]}"
                           for i, t in enumerate(titles[:12]))
        d = self._llm_json(f"{_PACKING_PROMPT}\nQuestion: {query}\nPlan: {plan_txt}\n"
                           f"Passages:\n{lines}")
        idx = [int(i) for i in d.get("selected", [])
               if str(i).isdigit() and int(i) < min(12, len(titles))]
        chosen = [titles[i] for i in idx]
        # guard: the first two passages of the propagation are always kept
        for t in titles[:2]:
            if t not in chosen:
                chosen.insert(0, t)
        # fill up to 5 in propagation order; append the rest for R@10/R@20
        for t in titles:
            if len(chosen) >= 5:
                break
            if t not in chosen:
                chosen.append(t)
        return chosen[:5] + [t for t in titles if t not in chosen[:5]]

    # --- flow

    def _walk(self, query: str, qv: np.ndarray, sims: np.ndarray,
               approved: list[int]) -> list[str]:
        stilde = sims.copy()
        if approved:
            stilde[approved] = 1.0
        pers = self._seeds(query, [qv], stilde, approved)
        p = self._ppr(pers, stilde)
        return [self.node_list[i][6:] for i in np.argsort(-p)
                if self.node_list[i].startswith("chunk:")][:60]

    def retrieve_titles(self, query: str, k: int = 20) -> list[str]:
        links0 = self._link_mentions(query)
        qv = self._qvecs(query, "lite")[0]
        sims = self.assertion_emb @ qv
        approved, slots, links, plan = self._analyst(query, sims, links0)
        self._last_plan, self._current_links = plan, links
        titles = self._walk(query, qv, sims, approved)
        self._rounds = 0
        while self.use_repair and slots and self._rounds < self.max_rounds:
            self._rounds += 1
            searchable = [h for h in slots if h["anchor"] or "[" not in h["query"]]
            if not searchable:
                break
            extra = [j for j in self._repair(searchable, approved, links) if j not in approved]
            if not extra:
                break
            approved = approved + extra
            titles = self._walk(query, qv, sims, approved)
            pending = [h for h in slots if h not in searchable]     # with a wildcard [X]
            if not pending or self._rounds >= self.max_rounds:
                break
            # re-plan with the new facts in view
            sel2, slots, links, plan2 = self._analyst(query, sims, links, extra=approved)
            new_ones = [j for j in sel2 if j not in approved]
            self._last_plan, self._current_links = plan2 or plan, links
            plan = plan2 or plan
            if new_ones:
                approved = approved + new_ones
                titles = self._walk(query, qv, sims, approved)
        if self.use_packing and (self.packing_on_comparison or
                                   classify_type(query) != "comparison"):
            titles = self._packing(query, "; ".join(plan) if plan else query, titles)
        return titles[:k]
