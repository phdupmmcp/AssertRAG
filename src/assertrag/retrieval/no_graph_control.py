"""No-graph control: the same planner over dense passage retrieval.

It keeps every LLM step (analyst, repair with re-planning, packing; same prompts, same limits, same model) and
removes extraction, entity memory, graph and propagation. Passages take the place of facts: the analyst reads
the first twenty dense passages, repair searches the open slot by cosine over passages, and the final order is
selected passages first, then by cosine.

Use:    r = NoGraphControl(split=<split>, model_id="gpt-4o-mini"); r.retrieve_titles(question, k)
Input:  the passage embeddings of <split> (emb_chunks_<split>.npz)
Output: a ranked list of passage titles
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3

import numpy as np
from openai import OpenAI

from .fact_graph import (WIKI2_DIR, EMB_MODEL, DIM_EMB, EMB_SUFFIX, encode_texts, _fold_alias,
                           _fold_with_disamb, _load_corpus, entity_spans)
from .planner import _PACKING_PROMPT, MAX_SLOTS

ANALYST_TOP = 20        # passages the analyst reads (same character budget as 40 facts)
ANALYST_CHARS = 260
REPAIR_TOP = 8            # passages by cosine with the slot
REPAIR_CHARS = 320
MAX_REPAIR_CANDIDATES = 12

_ANALYST_PROMPT_P = """You are the retrieval analyst of a multi-hop question answering system.

Given a question and a numbered list of candidate passages (title in brackets, then the beginning of the text) retrieved from the corpus, reply with STRICT JSON:

{"mentions": [{"text": "...", "canonical": "<the exact Wikipedia article title form>"}],
 "plan":     ["<slot 1, e.g. 'director of film A -> X'>", "<slot 2, e.g. 'date of death of X'>", ...],
 "selected": [<indices of passages that fill a slot>],
 "unfilled": [{"query": "<slot with NO selected passage, phrased as a retrieval query>",
               "anchor": "<the known entity the slot is about, exactly as named in a passage or in the question; null if the slot is about a still-unknown [X]>"}]}

Rules:
- The PLAN lists every fact needed to answer, as slots, INCLUDING intermediate hops.
- SELECT every candidate passage that fills a slot (up to 8). A passage naming the director/performer/
  father is essential even if it carries no date.
- If a role in the question (performer, director, founder...) has SEVERAL candidate entities in
  the passages, select them ALL. Never use your own knowledge to choose among them or to skip a hop.
- In the plan, write an entity name ONLY if a candidate passage states it; otherwise use [X].
  NEVER fill a slot from your own world knowledge, and never select a passage about an entity that
  no candidate passage connects to the question.
- "unfilled" lists slots no candidate passage covers. "anchor" is the known entity the slot asks
  about (the film, the person...); a slot about a still-unknown [X] has anchor null.

Example 1
Question: Which film has the director who died first, Convoy Buddies or Tip Toes?
Passages: 0: [Convoy Buddies] Convoy Buddies is a 1975 Italian comedy film directed by Giuliano Carnimeo.  1: [Tip Toes] Tip Toes is a 1927 British silent comedy film directed by Herbert Wilcox and starring Dorothy Gish.  2: [Herbert Wilcox] Herbert Wilcox (19 April 1890 - 15 May 1977) was a British film producer and director.  3: [Dorothy Gish] Dorothy Gish was an American actress of the silent era.
{"mentions": [{"text": "Convoy Buddies", "canonical": "Convoy Buddies"}, {"text": "Tip Toes", "canonical": "Tip Toes"}],
 "plan": ["director of Convoy Buddies -> Giuliano Carnimeo", "date of death of Giuliano Carnimeo", "director of Tip Toes -> Herbert Wilcox", "date of death of Herbert Wilcox"],
 "selected": [0, 1, 2],
 "unfilled": [{"query": "date of death of Giuliano Carnimeo", "anchor": "Giuliano Carnimeo"}]}

Example 2
Question: Who is the mother of the director of film Zoolander 2?
Passages: 0: [Zoolander 2] Zoolander 2 is a 2016 American action comedy film. It stars Owen Wilson and Penelope Cruz.  1: [Ben Stiller] Benjamin Edward Meara Stiller is an American actor, the son of comedians Jerry Stiller and Anne Meara.  2: [Zoolander] Zoolander is a 2001 American comedy film directed by Ben Stiller.
{"mentions": [{"text": "Zoolander 2", "canonical": "Zoolander 2"}],
 "plan": ["director of Zoolander 2 -> [X]", "mother of [X]"],
 "selected": [],
 "unfilled": [{"query": "director of Zoolander 2", "anchor": "Zoolander 2"}, {"query": "mother of [X]", "anchor": null}]}
"""

_REPAIR_PROMPT_P = """Select the passages (by index) that fill this missing slot of the plan. Each passage shows
[its title]: the passage about the slot's entity DOES refer to it even if it uses a different or
original-language title for the same work. If none fills the slot, reply with an empty list.
STRICT JSON: {"selected": [<indices>]}
"""


class NoGraphControl:
    def __init__(self, split: str = "probe", model_id: str = "gpt-4o-mini", titles: bool = True,
                 use_packing: bool = True, use_repair: bool = True, max_rounds: int = 3,
                 replan_without_extra: bool = False, anchor_chars_replan: int = 700):
        """Load the passages and their embeddings; titles=True also indexes passage titles."""
        self.split, self.model_id, self.titles = split, model_id, titles
        self.replan_without_extra, self.anchor_chars_replan = replan_without_extra, anchor_chars_replan
        self.use_packing, self.use_repair, self.max_rounds = use_packing, use_repair, max_rounds
        self.client = OpenAI()
        corpus = _load_corpus(split)
        self.title_list = [c["title"] for c in corpus]
        self.text_list = {c["title"]: c["text"] for c in corpus}
        fpath = WIKI2_DIR / f"emb_chunks_{split}{EMB_SUFFIX}.npz"
        if fpath.exists():
            d = np.load(fpath, allow_pickle=False)
            assert list(d["ids"]) == self.title_list, "emb_chunks not aligned with the corpus"
            self.chunk_emb = d["mat"]
        else:
            text_list = [c.get("base_title", c["title"]) + ". " + c["text"] for c in corpus]
            mat = np.zeros((len(text_list), DIM_EMB), dtype=np.float32)
            for i in range(0, len(text_list), 512):
                for j, v in enumerate(self._embed(text_list[i:i + 512])):
                    mat[i + j] = v
            np.savez_compressed(fpath, ids=np.array(self.title_list), mat=mat)
            self.chunk_emb = mat
        # title index
        self.title_idx: dict[str, list[int]] = {}
        self.title_disamb_idx: dict[str, list[int]] = {}
        for i, t in enumerate(self.title_list):
            self.title_idx.setdefault(_fold_alias(t), []).append(i)
            if "(" in t:
                self.title_disamb_idx.setdefault(_fold_with_disamb(t), []).append(i)
        self._cache = sqlite3.connect(WIKI2_DIR / "plan_cache.sqlite", timeout=120)
        self._cache.execute("CREATE TABLE IF NOT EXISTS llm (k TEXT PRIMARY KEY, r TEXT)")
        self._api_clients: dict[str, tuple[OpenAI, str]] = {}
        self.n_calls = 0

    # --- helpers

    def _embed(self, text_list: list[str], is_query: bool = False) -> list[np.ndarray]:
        return encode_texts(self.client, text_list, is_query=is_query)

    def _client_for(self, model_id: str) -> tuple[OpenAI, str]:
        if model_id not in self._api_clients:
            if model_id.startswith("deepseek"):
                self._api_clients[model_id] = (OpenAI(base_url="https://api.deepseek.com",
                                                api_key=os.environ["DEEPSEEK_API_KEY"]), model_id)
            elif model_id.startswith("groq/"):
                self._api_clients[model_id] = (OpenAI(base_url="https://api.groq.com/openai/v1",
                                                api_key=os.environ["GROQ_API_KEY"]), model_id.split("/", 1)[1])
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
                r = cli.chat.completions.create(model=model_name, temperature=0.0,
                                                response_format={"type": "json_object"},
                                                messages=[{"role": "user", "content": prompt}])
                raw = r.choices[0].message.content
            except Exception:
                r = cli.chat.completions.create(model=model_name, temperature=0.0,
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

    def _titles_of(self, passage_text: str) -> list[int]:
        """Passages whose title matches a text."""
        if not self.titles or not passage_text.strip():
            return []
        if "(" in passage_text:
            ids = self.title_disamb_idx.get(_fold_with_disamb(passage_text))
            if ids:
                return ids
        for form in ([passage_text] + ([passage_text.split("(")[0]] if "(" in passage_text else [])):
            ids = self.title_idx.get(_fold_alias(form))
            if ids:
                return ids[:3]
        return []

    def _link_question(self, query: str) -> list[int]:
        """Mentions of the question matched to passage titles."""
        out = []
        for span in entity_spans(query):
            ids = self._titles_of(span)
            if not ids and re.search(r"\s(and|or|&)\s", span):
                for p in re.split(r"\s(?:and|or|&)\s", span):
                    ids += self._titles_of(p.strip())
            out += ids
        return list(dict.fromkeys(out))

    def _line(self, i: int, n_chars: int) -> str:
        t = self.title_list[i]
        return f"[{t}] {self.text_list.get(t, '')[:n_chars]}"

    # --- calls

    def _analyst(self, query: str, sims: np.ndarray, forced: list[int],
                  extra: list[int] = (), anchor_chars: int = ANALYST_CHARS) -> tuple[list[int], list[dict], list[int], list[str]]:
        top = [int(j) for j in np.argsort(-sims)[:ANALYST_TOP]]
        order = list(dict.fromkeys(forced + top + list(extra)))
        anchored = set(forced) | set(extra)
        lines = "\n".join(f"{i}: {self._line(j, anchor_chars if j in anchored else ANALYST_CHARS)}"
                            for i, j in enumerate(order))
        d = self._llm_json(f"{_ANALYST_PROMPT_P}\nQuestion: {query}\nPassages:\n{lines}")
        plan = [p for p in d.get("plan", []) if isinstance(p, str)]
        n_plan = len(plan) or 4
        sel = [order[int(i)] for i in d.get("selected", [])
               if str(i).lstrip("-").isdigit() and 0 <= int(i) < len(order)]
        sel = list(dict.fromkeys(sel))[:min(8, max(2, n_plan))]
        anchors = list(forced)
        for m in d.get("mentions", []):
            if isinstance(m, dict):
                for j in self._titles_of((m.get("canonical") or m.get("text") or "").strip()):
                    if j not in anchors:
                        anchors.append(j)
        slots = []
        for h in d.get("unfilled", [])[:MAX_SLOTS]:
            if isinstance(h, dict) and str(h.get("query", "")).strip():
                a = h.get("anchor")
                slots.append({"query": str(h["query"]).strip(),
                               "anchor": str(a).strip() if isinstance(a, str) and a.strip() else None})
            elif isinstance(h, str) and h.strip():
                slots.append({"query": h.strip(), "anchor": None})
        return sel, slots, anchors, plan

    def _repair(self, slots: list[dict], approved: list[int]) -> list[int]:
        if not slots:
            return []
        vecs = self._embed([h["query"] for h in slots], is_query=True)
        new_ones: list[int] = []
        for h, v in zip(slots, vecs):
            structural = self._titles_of(h["anchor"]) if h["anchor"] else []
            cos_top = [int(j) for j in np.argsort(-(self.chunk_emb @ v))[:REPAIR_TOP]]
            cand = [j for j in dict.fromkeys(structural + cos_top) if j not in set(approved)][:MAX_REPAIR_CANDIDATES]
            if not cand:
                continue
            lines = "\n".join(f"{i}: {self._line(j, REPAIR_CHARS)}" for i, j in enumerate(cand))
            d = self._llm_json(f"{_REPAIR_PROMPT_P}\nMissing slot: {h['query']}\nPassages:\n{lines}")
            new_ones += [cand[int(i)] for i in d.get("selected", [])
                       if str(i).isdigit() and int(i) < len(cand)][:2]
        return list(dict.fromkeys(new_ones))

    def _packing(self, query: str, plan_txt: str, titles: list[str]) -> list[str]:
        lines = "\n".join(f"{i}: [{t}] {self.text_list.get(t, '')[:140]}" for i, t in enumerate(titles[:12]))
        d = self._llm_json(f"{_PACKING_PROMPT}\nQuestion: {query}\nPlan: {plan_txt}\nPassages:\n{lines}")
        idx = [int(i) for i in d.get("selected", []) if str(i).isdigit() and int(i) < min(12, len(titles))]
        chosen = [titles[i] for i in idx]
        for t in titles[:2]:
            if t not in chosen:
                chosen.insert(0, t)
        for t in titles:
            if len(chosen) >= 5:
                break
            if t not in chosen:
                chosen.append(t)
        return chosen[:5] + [t for t in titles if t not in chosen[:5]]

    # --- flow

    def _order(self, sims: np.ndarray, approved: list[int], anchors: list[int]) -> list[str]:
        """Final order: selected passages, then anchor passages, then the rest by cosine."""
        head = list(dict.fromkeys(approved + anchors))
        rest = [int(j) for j in np.argsort(-sims) if int(j) not in set(head)]
        return [self.title_list[j] for j in (head + rest)[:60]]

    def retrieve_titles(self, query: str, k: int = 20) -> list[str]:
        qv = self._embed([query], is_query=True)[0]
        sims = self.chunk_emb @ qv
        forced = self._link_question(query)
        approved, slots, anchors, plan = self._analyst(query, sims, forced)
        self._last_plan = plan
        titles = self._order(sims, approved, anchors)
        self._rounds = 0
        while self.use_repair and slots and self._rounds < self.max_rounds:
            self._rounds += 1
            searchable = [h for h in slots if h["anchor"] or "[" not in h["query"]]
            if not searchable:
                break
            extra = [j for j in self._repair(searchable, approved) if j not in approved]
            if extra:
                approved = approved + extra
                titles = self._order(sims, approved, anchors)
            elif not self.replan_without_extra:
                break
            pending = [h for h in slots if h not in searchable]
            if not pending or self._rounds >= self.max_rounds:
                break
            sel2, slots, anchors, plan2 = self._analyst(
                query, sims, anchors, extra=approved,
                anchor_chars=self.anchor_chars_replan if self.replan_without_extra else ANALYST_CHARS)
            plan = plan2 or plan; self._last_plan = plan
            new_ones = [j for j in sel2 if j not in approved]
            if new_ones:
                approved = approved + new_ones
                titles = self._order(sims, approved, anchors)
        if self.use_packing:
            titles = self._packing(query, "; ".join(plan) if plan else query, titles)
        return titles[:k]
