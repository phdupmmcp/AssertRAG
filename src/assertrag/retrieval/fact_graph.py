"""Index access, seeding and propagation (personalized PageRank) over the fact graph.

Seeds: entities of the selected facts, all passages by dense score, weak anchors, and entities linked from the
question with direct mass on their own passage. Variants of fact selection: 'lite' (similarity, no LLM),
'decomposition' (LLM sub-questions) and 'judge' (HippoRAG 2-style LLM filter).

Use:    r = FactGraphRetriever(split=<split>, variant="lite"); r.retrieve_titles(question, k)
Input:  the graph, the entity memory and the embeddings of <split> in artifacts/wiki2/
Output: a ranked list of passage titles
"""
from __future__ import annotations

import json

import networkx as nx
import numpy as np
from openai import OpenAI

from ..config import ARTIFACTS_DIR

WIKI2_DIR = ARTIFACTS_DIR / "wiki2"
import os as _os
# encoder of the setting (WIKI2_EMB): small (default), large, or nvembed (local NV-Embed-v2); each has its own caches
_EMB_PROFILE = _os.environ.get("WIKI2_EMB", "small").lower()
EMB_MODEL = {"large": "text-embedding-3-large", "nvembed": "nvidia/NV-Embed-v2"}.get(_EMB_PROFILE, "text-embedding-3-small")
DIM_EMB = {"large": 3072, "nvembed": 4096}.get(_EMB_PROFILE, 1536)
EMB_SUFFIX = {"large": "_te3large", "nvembed": "_nvembed"}.get(_EMB_PROFILE, "")


def encode_texts(client, text_list, is_query: bool = False) -> list:
    """L2-normalized vectors of the texts, with the encoder of the active setting."""
    text_list = list(text_list)
    if not text_list:
        return []
    if _EMB_PROFILE == "nvembed":
        from .local_encoder import embed
        return list(embed(text_list, is_query=is_query))
    r = client.embeddings.create(input=text_list, model=EMB_MODEL)
    out = []
    for dat in r.data:
        v = np.array(dat.embedding, dtype=np.float32)
        out.append(v / max(np.linalg.norm(v), 1e-9))
    return out
LLM_MODEL = "gpt-4o-mini"
_INVERT = ("HAS_INTERVENTION", "HAS_OUTCOME")


def _load_corpus(split: str) -> list[dict]:
    from ..eval.benchmarks import corpus_file, disambiguate_titles
    return disambiguate_titles(json.loads(corpus_file(split).read_text(encoding="utf-8")))


def own_passages(ent: dict | None) -> list[str]:
    """Own passages of an entry of the memory."""
    if not ent:
        return []
    pps = ent.get("own_passages") or ([ent["own_passage"]] if ent.get("own_passage") else [])
    return list(dict.fromkeys(p for p in pps if p))


_ROLE_WORDS = (r"(director|screenwriter|performer|composer|producer|editor|star|"
        r"cast member|author|writer)")

_QUESTION_WORDS = {"who", "what", "which", "when", "where", "why", "how", "are", "do",
             "does", "is", "was", "were", "did", "has", "have", "both", "film",
             "films", "movie", "movies", "song", "songs", "album", "albums",
             "book", "books", "novel", "novels", "the", "a", "an"}
_CONNECTORS = {"of", "the", "de", "von", "van", "and", "&", "la", "le", "du",
               "der", "di", "y", "for", "in", "on", "to", "del", "da", "el"}


def _fold_alias(s: str) -> str:
    import re
    s = re.sub(r"\(.*?\)", " ", s.lower())
    return " ".join(re.findall(r"[a-z0-9]+", s))


def _fold_with_disamb(s: str) -> str:
    """Fold a name keeping the text in parentheses."""
    import re
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def entity_spans(qtext: str) -> list[str]:
    """Candidate mentions of a question: runs of capitalized words."""
    import re
    spans, current = [], []
    for tok in qtext.strip().rstrip("?").split():
        clean = tok.strip(",;:.\"'")
        base = re.sub(r"['’][sS]$", "", clean).strip("()")
        if base and (base[0].isupper() or base[0].isdigit()) and base.lower() not in _QUESTION_WORDS:
            current.append(clean)
        elif current and base.lower() in _CONNECTORS:
            current.append(clean)
        else:
            if current:
                spans.append(current)
            current = []
    if current:
        spans.append(current)
    out = []
    for s in spans:
        while s and s[-1].lower() in _CONNECTORS:
            s.pop()
        if s:
            # the possessive is dropped only at the end of the span
            s[-1] = re.sub(r"['’][sS]$", "", s[-1])
            out.append(" ".join(s))
    return out


def classify_type(qtext: str) -> str:
    """Question type by lexical rules (used only as a label)."""
    import re
    q = qtext.lower()
    two_way = bool(re.search(r"\b(or|both)\b", q))
    if two_way and re.search(_ROLE_WORDS, q) and \
            re.search(r"\b(film|movie|book|novel|song|album)s?\b", q):
        return "bridge_comparison"
    if re.search(r"\b(are both|do both|were both|which .{0,60}(first|earlier|"
                 r"later|more|older|younger|longer)|same (country|nationality|"
                 r"year|place))\b", q) or " or " in q:
        return "comparison"
    if re.search(r"\b(grand(father|mother|parent|son|daughter)|in-law|great-|"
                 r"uncle|aunt|sibling|maternal|paternal)\b", q):
        return "inference"
    return "compositional"


class FactGraphRetriever:
    """Retriever over the fact graph: seeding and propagation."""

    def __init__(self, split: str = "probe", variant: str = "lite",
                 mode: str = "balanced", flat: bool = False,
                 canonical: bool = False, link_weight: float = 0.5,
                 memory: str = "", linker: str = "v3",
                 graph_suffix: str = "", assertions_suffix: str = ""):
        """Load the graph, the memory and the embeddings of a split."""
        self.split, self.variant, self.canonical = split, variant, canonical
        self.link_weight, self.memory, self.linker = link_weight, memory, linker
        # graph_suffix: variant of the fragmented graph; assertions_suffix: another extraction
        self.graph_suffix, self.assertions_suffix = graph_suffix, assertions_suffix
        sfx = ("_canon" + memory if canonical else graph_suffix) + ("_flat" if flat else "")
        self.g = nx.read_graphml(WIKI2_DIR / f"graph_{split}{sfx}.graphml")
        self.client = OpenAI()
        self.entries: dict[str, dict] = {}
        self.alias_idx: dict[str, str] = {}          # folded alias -> first entry
        self.alias_multi: dict[str, list[str]] = {}  # folded alias -> all entries
        self.alias_disamb: dict[str, list[str]] = {} # alias with its parentheses -> entries
        self.alias_list = None
        if canonical:
            for e in json.loads((WIKI2_DIR / f"entities_{split}{memory}.json").read_text(encoding="utf-8")):
                self.entries[e["id"]] = e
                for al in e["alias"] + [e["name"]]:
                    pl = _fold_alias(al)
                    if not pl:
                        continue
                    self.alias_idx.setdefault(pl, e["id"])
                    lst = self.alias_multi.setdefault(pl, [])
                    if e["id"] not in lst:
                        lst.append(e["id"])
                    if "(" in al:                        # form with a disambiguator
                        lst2 = self.alias_disamb.setdefault(_fold_with_disamb(al), [])
                        if e["id"] not in lst2:
                            lst2.append(e["id"])
        if mode == "graph":
            self.passage_weight, self.dense_top_n, self.damping, self.eps = 0.0, 0, 0.85, 1.0
        elif mode == "parity":
            # HippoRAG 2's published defaults: passage weight 0.05, damping 0.5, all passages seeded
            self.passage_weight, self.dense_top_n, self.damping, self.eps = 0.05, 0, 0.5, 0.05
        else:
            self.passage_weight, self.dense_top_n, self.damping, self.eps = 0.015, 100, 0.7, 0.05
        self._prepare(split, flat)

    # --- setup

    def _prepare(self, split: str, flat: bool) -> None:
        import scipy.sparse as sp
        # directed search graph
        gb = nx.DiGraph()
        gb.add_nodes_from(self.g.nodes(data=True))
        for u, v, d in self.g.edges(data=True):
            t = d.get("relation_type", "")
            if t == "SYNONYM_OF":
                gb.add_edge(u, v, weight=1.0)
                gb.add_edge(v, u, weight=1.0)
            elif t in _INVERT:
                gb.add_edge(v, u, weight=1.0)      # entity -> assertion
            else:
                gb.add_edge(u, v, weight=1.0)      # assertion or entity -> passage
        self.node_list = list(gb.nodes())
        self.idx = {n: i for i, n in enumerate(self.node_list)}
        rows, cols, parsed = [], [], []
        for u, v, d in gb.edges(data=True):
            rows.append(self.idx[u]); cols.append(self.idx[v]); parsed.append(d["weight"])
        n = len(self.node_list)
        self.A = sp.csr_matrix((parsed, (rows, cols)), shape=(n, n))

        assertions_file = WIKI2_DIR / f"emb_assertions_{split}{self.assertions_suffix}{EMB_SUFFIX}.npz"
        if not assertions_file.exists() and EMB_SUFFIX:
            ids_a = [nd for nd in self.node_list if self.g.nodes[nd].get("kind") == "Assertion"]
            self._save_emb(assertions_file, ids_a, [self.g.nodes[a].get("descr", "") or a for a in ids_a])
        d = np.load(assertions_file, allow_pickle=False)
        row_of = {a: i for i, a in enumerate(d["ids"])}
        pos, emb = [], []
        for nd in self.node_list:
            if self.g.nodes[nd].get("kind") == "Assertion" and nd in row_of:
                pos.append(self.idx[nd]); emb.append(row_of[nd])
        self.assertion_pos = np.array(pos)
        self.assertion_emb = d["mat"][np.array(emb)] if pos else None
        self.assertion_ids = [self.node_list[i] for i in pos]
        self.assertion_ents = [[v for _, v, dd in self.g.out_edges(self.node_list[i], data=True)
                           if dd.get("relation_type") in _INVERT] for i in pos]

        entities_file = (WIKI2_DIR / f"emb_cards_{split}{self.memory}{EMB_SUFFIX}.npz" if self.canonical
                    else WIKI2_DIR / f"emb_entities_{split}{self.assertions_suffix}{EMB_SUFFIX}.npz")
        if not entities_file.exists() and EMB_SUFFIX and self.canonical:
            ents = list(self.entries.values())
            self._save_emb(entities_file, [e["id"] for e in ents],
                              [f"{e['name']} ({', '.join(e.get('alias', [])[:4])}) — {(e.get('descr') or '')[:300]}"
                               for e in ents])
        de = np.load(entities_file, allow_pickle=False)
        self.ent_ids = list(de["ids"]); self.ent_emb = de["mat"]
        self.ent_pos = {e: i for i, e in enumerate(self.ent_ids)}
        self.assertion_idx = {a: i for i, a in enumerate(self.assertion_ids)}

        self.freq_ent: dict[str, int] = {}
        for u, _, dd in self.g.edges(data=True):
            if dd.get("relation_type") == "MENTIONED_IN":
                self.freq_ent[u] = self.freq_ent.get(u, 0) + 1

        # passage embeddings (cached) for dense seeding
        corpus = _load_corpus(split)
        self.titles = [c["title"] for c in corpus]
        fpath = WIKI2_DIR / f"emb_chunks_{split}{EMB_SUFFIX}.npz"
        if fpath.exists():
            dc = np.load(fpath, allow_pickle=False)
            self.chunk_emb = dc["mat"]
        else:
            text_list = [c.get("base_title", c["title"]) + ". " + c["text"] for c in corpus]
            mat = np.zeros((len(text_list), DIM_EMB), dtype=np.float32)
            for i in range(0, len(text_list), 512):
                for j, v in enumerate(self._embed_texts(text_list[i:i + 512])):
                    mat[i + j] = v
            np.savez_compressed(fpath, ids=np.array(self.titles), mat=mat)
            self.chunk_emb = mat

    # --- seeds

    def _effective_variant(self, query: str) -> str:
        """Variant of fact selection used for a question."""
        if self.variant != "router":
            return self.variant
        return "decomposition" if classify_type(query) == "comparison" else "judge"

    def _qvecs(self, query: str, variant: str) -> list[np.ndarray]:
        """Question vector or vectors, by variant."""
        entries = [query]
        if variant == "decomposition":
            r = self.client.chat.completions.create(
                model=LLM_MODEL, temperature=0.0,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content":
                           'Decompose this multi-hop question into its single-hop '
                           'sub-queries (2 to 4), each a short standalone phrase; use '
                           '[X] for the unknown bridge entity. JSON: {"subqueries": [...]}. '
                           f"Question: {query}"}])
            try:
                subs = json.loads(r.choices[0].message.content).get("subqueries", [])
                entries += [s for s in subs if isinstance(s, str) and s.strip()]
            except json.JSONDecodeError:
                pass
        return encode_texts(self.client, entries, is_query=True)

    def _assertion_sims(self, query: str, qvecs: list[np.ndarray],
                         variant: str) -> tuple[np.ndarray, list[int] | None]:
        """Similarity of each assertion to the question and, with the filter, the facts it approves."""
        sims = np.max(np.stack([self.assertion_emb @ v for v in qvecs]), axis=0)
        approved = None
        if variant == "judge":
            extra = self._frontier(self._current_links, sims) if self.canonical else None
            approved = self._filter_facts(query, sims, extra=extra)
            if approved:
                mult = sims.copy()
                mult[approved] = 1.0
                sims = mult
        return sims, approved

    # examples in the style of HippoRAG 2's filter: keep intermediate hops and all bridge candidates
    _FILTER_DEMOS = """Example 1
Question: When is the director of film The Ancestor's birthday?
Facts:
0: Jean-Jacques Annaud was born on 1 October 1943.
1: Tsui Hark was born on 15 February 1950.
2: The Ancestor was directed by Guido Brignone.
3: Benh Zeitlin was born on 14 October 1982.
Selected: [2]
(The director facts about OTHER films are useless; keep the bridge fact even though the birthday itself is not listed.)

Example 2
Question: Who is the child of the performer of song Always On My Mind?
Facts:
0: Always On My Mind was recorded by Brenda Lee.
1: Always On My Mind became a hit for Willie Nelson.
2: Always On My Mind was written by Wayne Carson.
3: Elvis Presley recorded Always On My Mind in 1972.
Selected: [0, 1, 3]
(Several artists could be "the performer": keep ALL performer candidates; never use outside knowledge to pick one. The writer is not a performer.)

Example 3
Question: Are Imperial River (Florida) and Amaradia (Dolj) both located in the same country?
Facts:
0: Imperial River is located in Florida, United States.
1: Amaradia flows through Ro ia de Amaradia.
2: Imperial River may refer to South America.
Selected: [0, 1]
"""

    # --- linker

    _CARD_THRESHOLD = 0.80
    _DICE_THRESHOLD = 0.80
    _NAME_THRESHOLD = 0.85

    def _embed_texts(self, text_list: list[str]) -> list[np.ndarray]:
        """Embed documents with the encoder of the active setting."""
        return encode_texts(self.client, text_list, is_query=False)

    def _save_emb(self, fpath, ids: list[str], text_list: list[str]) -> None:
        """Embed texts in batches and save them to a cache file."""
        mat = np.zeros((len(text_list), DIM_EMB), dtype=np.float32)
        for i in range(0, len(text_list), 512):
            for j, v in enumerate(self._embed_texts([t if t.strip() else "-" for t in text_list[i:i + 512]])):
                mat[i + j] = v
        np.savez_compressed(fpath, ids=np.array(ids), mat=mat)
        print(f"  [{EMB_MODEL}] {len(ids)} texts embedded -> {fpath.name}")

    @staticmethod
    def _trigrams(s: str) -> set[str]:
        s = f" {s} "
        return {s[i:i + 3] for i in range(len(s) - 2)}

    def _prepare_aliases(self) -> None:
        """Build the alias index of the linker: folded aliases, trigrams and name embeddings."""
        if self.alias_list is not None:
            return
        self.alias_list = sorted(self.alias_multi)
        self.alias_tri = [self._trigrams(a) for a in self.alias_list]
        self.alias_len = np.array([len(t) for t in self.alias_tri], dtype=np.float32)
        self.tri_idx: dict[str, list[int]] = {}
        for i, tri in enumerate(self.alias_tri):
            for t in tri:
                self.tri_idx.setdefault(t, []).append(i)
        fpath = WIKI2_DIR / f"emb_alias_{self.split}{self.memory}{EMB_SUFFIX}.npz"
        if fpath.exists():
            d = np.load(fpath, allow_pickle=False)
            if len(d["ids"]) == len(self.alias_list) and all(
                    a == b for a, b in zip(d["ids"], self.alias_list)):
                self.alias_emb = d["mat"]
                return
        mat = np.zeros((len(self.alias_list), DIM_EMB), dtype=np.float32)
        for i in range(0, len(self.alias_list), 512):
            for j, v in enumerate(self._embed_texts(self.alias_list[i:i + 512])):
                mat[i + j] = v
        np.savez_compressed(fpath, ids=np.array(self.alias_list), mat=mat)
        self.alias_emb = mat

    def _dice_candidates(self, folded_text: str, n: int = 5) -> list[tuple[int, float]]:
        """Aliases with the highest trigram Dice coefficient with the text."""
        tri = self._trigrams(folded_text)
        count: dict[int, int] = {}
        for t in tri:
            for i in self.tri_idx.get(t, ()):
                count[i] = count.get(i, 0) + 1
        if not count:
            return []
        idx = np.fromiter(count.keys(), dtype=np.int64)
        inter = np.fromiter(count.values(), dtype=np.float32)
        dice = 2 * inter / (len(tri) + self.alias_len[idx])
        order = np.argsort(-dice)[:n]
        return [(int(idx[o]), float(dice[o])) for o in order]

    def _exact(self, passage_text: str) -> list[str]:
        """Linker, step 1: exact alias after folding."""
        if "(" in passage_text and self.linker != "v3":
            ids = [e for e in self.alias_disamb.get(_fold_with_disamb(passage_text), ()) if e in self.idx]
            if ids:
                return ids
        forms = [passage_text] + ([passage_text.split("(")[0]] if "(" in passage_text else [])
        for form in forms:
            pl = _fold_alias(form)
            if not pl:
                continue
            if self.linker == "v3":
                eid = self.alias_idx.get(pl)
                if eid and eid in self.idx:
                    return [eid]
            else:
                ids = [e for e in self.alias_multi.get(pl, ()) if e in self.idx]
                if ids:
                    return ids
        return []

    def _break_tie(self, cands: list[str], v: np.ndarray) -> str:
        """Among entries with the same alias, the one whose card is closest to the text."""
        with_pos = [(e, self.ent_pos[e]) for e in cands if e in self.ent_pos]
        if not with_pos:
            return cands[0]
        s = self.ent_emb[[p for _, p in with_pos]] @ v
        return with_pos[int(np.argmax(s))][0]

    def _step2_name(self, passage_text: str, v: np.ndarray) -> str | None:
        """Linker, step 2: name to name, by trigram Dice and, failing that, by name cosine."""
        self._prepare_aliases()
        pl = _fold_alias(passage_text)
        if not pl:
            return None
        points: dict[str, float] = {}
        for i, dice in self._dice_candidates(pl):
            if dice >= self._DICE_THRESHOLD:
                for e in self.alias_multi[self.alias_list[i]]:
                    points[e] = max(points.get(e, 0.0), dice)
        points = {e: p for e, p in points.items() if e in self.idx}
        if not points:
            sc = self.alias_emb @ v
            for i in np.argsort(-sc)[:5]:
                if sc[i] >= self._NAME_THRESHOLD:
                    for e in self.alias_multi[self.alias_list[int(i)]]:
                        points[e] = max(points.get(e, 0.0), float(sc[i]))
            points = {e: p for e, p in points.items() if e in self.idx}
        if not points:
            return None
        best = max(points.values())
        tie = [e for e, p in points.items() if p >= best - 0.02]
        return tie[0] if len(tie) == 1 else self._break_tie(tie, v)

    def _link_texts(self, text_list: list[str]) -> list[str | None]:
        """Link each text to an entry of the memory."""
        out: list[str | None] = [None] * len(text_list)
        pending = []
        for k, passage_text in enumerate(text_list):
            cands = self._exact(passage_text)
            if len(cands) == 1:
                out[k] = cands[0]
            elif passage_text.strip():
                pending.append((k, cands))
        if not pending:
            return out
        entries = [text_list[k] if self.linker == "v3" else (_fold_alias(text_list[k]) or text_list[k])
                    for k, _ in pending]
        for (k, cands), v in zip(pending, self._embed_texts(entries)):
            if len(cands) > 1:
                out[k] = self._break_tie(cands, v)
            elif self.linker == "l2":
                out[k] = self._step2_name(text_list[k], v)
            else:
                sc = self.ent_emb @ v
                j = int(np.argmax(sc))
                if sc[j] >= self._CARD_THRESHOLD and self.ent_ids[j] in self.idx:
                    out[k] = self.ent_ids[j]
        return out

    def _link_mentions(self, query: str) -> list[str]:
        """Link the mentions of the question to entries of the memory."""
        if not self.canonical:
            return []
        import re
        spans = []
        for span in entity_spans(query):
            # 'A and B' / 'A or B': if the whole is not an alias, try the parts
            if not self._exact(span) and re.search(r"\s(and|or|&)\s", span):
                spans.extend(p.strip() for p in re.split(r"\s(?:and|or|&)\s", span) if p.strip())
            else:
                spans.append(span)
        return list(dict.fromkeys(e for e in self._link_texts(spans) if e))

    def _frontier(self, linked: list[str], sims: np.ndarray, by_ent: int = 15) -> list[int]:
        """Assertions attached to the linked entities, the ones closest to the question."""
        out = []
        for eid in linked:
            assertion_list = [self.assertion_idx[u] for u, _, d in self.g.in_edges(eid, data=True)
                     if d.get("relation_type") in _INVERT and u in self.assertion_idx]
            assertion_list.sort(key=lambda j: -sims[j])
            out.extend(assertion_list[:by_ent])
        return out

    def _filter_facts(self, query: str, sims: np.ndarray,
                        top_k: int = 40, max_sel: int = 4,
                        extra: list[int] | None = None) -> list[int]:
        """HippoRAG 2-style LLM filter: select up to max_sel of the candidate facts."""
        order = list(np.argsort(-sims)[:top_k])
        if extra:
            seen = set(order)
            order += [j for j in extra if j not in seen][:20]
        order = np.array(order)
        lines = "\n".join(f"{i}: {self.g.nodes[self.assertion_ids[j]].get('descr', '')[:160]}"
                           for i, j in enumerate(order))
        r = self.client.chat.completions.create(
            model=LLM_MODEL, temperature=0.0,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content":
                       "You filter facts for a question-answering system over a knowledge "
                       f"graph. Select up to {max_sel} facts from the numbered list that help "
                       "answer the question, INCLUDING intermediate-hop facts (e.g. the film's "
                       "director when the question asks about that director's family). If a "
                       "role in the question (performer, director, founder...) has several "
                       "candidate entities in the facts, keep them all — do NOT use your own "
                       "knowledge to choose. If no fact is relevant, return an empty list.\n\n"
                       f"{self._FILTER_DEMOS}\n"
                       'Reply with JSON: {"selected": [<indices>]}\n\n'
                       f"Question: {query}\nFacts:\n{lines}"}])
        try:
            sel = json.loads(r.choices[0].message.content).get("selected", [])
            return [int(order[int(i)]) for i in sel
                    if str(i).isdigit() and int(i) < len(order)][:max_sel]
        except (json.JSONDecodeError, ValueError, TypeError):
            return []

    def _seeds(self, query: str, qvecs, sims,
                  approved: list[int] | None = None) -> dict[str, float]:
        pers: dict[str, float] = {}
        # a) seeds from facts
        if approved is not None:
            # with the filter: only entities of approved facts are seeded; none approved -> dense seeding decides
            wgts, count = {}, {}
            for j in approved:
                for ent in self.assertion_ents[j]:
                    wgts[ent] = wgts.get(ent, 0.0) + float(np.clip(sims[j], 0, 1))
                    count[ent] = count.get(ent, 0) + 1
            pers.update({e: wgts[e] / count[e] for e in wgts})
        else:
            # without the filter: the 15 facts closest by cosine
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
        # b) dense seeding: all passage nodes, by normalized dense score times the passage weight
        if self.passage_weight > 0:
            s = self.chunk_emb @ qvecs[0]
            if 0 < self.dense_top_n < len(s):
                top = np.argsort(-s)[:self.dense_top_n]
            else:
                top = np.arange(len(s))
            mm = (s[top] - s[top].min()) / (s[top].max() - s[top].min() + 1e-9)
            for t, m in zip(top, mm):
                node = f"chunk:{self.titles[int(t)]}"
                if node in self.idx:
                    pers[node] = pers.get(node, 0.0) + self.passage_weight * float(m)
        # c) weak anchors: the 2 entities closest to each question vector
        for v in qvecs:
            se = self.ent_emb @ v
            for j in np.argsort(-se)[:2]:
                node = self.ent_ids[int(j)]
                if node in self.idx:
                    pers[node] = pers.get(node, 0.0) + self.eps
        # d) entities linked from the question, and direct mass on the own passage of every seeded entity
        if self.canonical:
            for eid in self._current_links:
                pers[eid] = max(pers.get(eid, 0.0), self.link_weight)
            for eid, w in list(pers.items()):
                pps = own_passages(self.entries.get(eid))
                # several own passages: the mass is split equally
                for pp in pps:
                    node = f"chunk:{pp}"
                    if node in self.idx:
                        pers[node] = pers.get(node, 0.0) + self.link_weight * w / len(pps)
        return pers

    # --- propagation (PPR)

    def _ppr(self, pers: dict[str, float], sims: np.ndarray) -> np.ndarray:
        import scipy.sparse as sp
        n = len(self.node_list)
        v = np.zeros(n)
        for node, wgt in pers.items():
            if node in self.idx:
                v[self.idx[node]] = wgt
        if v.sum() == 0:
            return v
        v /= v.sum()
        mult = np.ones(n)
        if len(self.assertion_pos):
            mult[self.assertion_pos] = 0.25 + 0.75 * np.clip(sims, 0.0, 1.0)
        A = self.A.multiply(mult[None, :]).tocsr()
        outputs = np.asarray(A.sum(axis=1)).ravel()
        P = sp.diags(np.divide(1.0, outputs, out=np.zeros_like(outputs),
                               where=outputs > 0)) @ A
        dangling = outputs == 0
        p = v.copy()
        for _ in range(80):
            p_new = self.damping * (P.T @ p + p[dangling].sum() * v) \
                + (1 - self.damping) * v
            if np.abs(p_new - p).sum() < 1e-9:
                return p_new
            p = p_new
        return p

    def retrieve_titles(self, query: str, k: int = 20) -> list[str]:
        variant = self._effective_variant(query)
        self._current_links = self._link_mentions(query)
        qvecs = self._qvecs(query, variant)
        sims, approved = self._assertion_sims(query, qvecs, variant)
        pers = self._seeds(query, qvecs, sims, approved)
        p = self._ppr(pers, sims)
        order = np.argsort(-p)
        titles = []
        for i in order:
            if p[i] <= 0:
                break
            node = self.node_list[i]
            if node.startswith("chunk:"):
                titles.append(node[len("chunk:"):])
                if len(titles) >= k:
                    break
        return titles
