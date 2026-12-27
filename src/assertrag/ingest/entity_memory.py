"""Canonical entity memory, built once from the corpus alone (never from the gold).

Steps:
  1. One card per mention (entity and passage): name and the sentences of its assertions, embedded.
  2. Candidate pairs: similar cards with compatible names and no clash of birth or death dates.
  3. Decision: same base name merges directly, unless a form carries a disambiguator in parentheses;
     ambiguous pairs go to the LLM, which sees both cards. Every merge is recorded with its origin.
  4. One entry per group: name, aliases, merged description, passages.

Run:    python -m assertrag.ingest.entity_memory --split <split> --ver _v4
Input:  artifacts/wiki2/openie_<split>.jsonl
Output: artifacts/wiki2/entities_<split><ver>.json (entries), entities_map_<split><ver>.json (mention to entry),
        entities_merges_<split><ver>.jsonl (merges) and emb_cards_<split><ver>.npz (embeddings)
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict

import numpy as np
from openai import OpenAI

from ..config import ARTIFACTS_DIR

WIKI2_DIR = ARTIFACTS_DIR / "wiki2"
EMB_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
CANDIDATE_THRESHOLD = 0.75      # card cosine to be a candidate
AUTO_THRESHOLD = 0.92      # card cosine to merge without the LLM
NAME_THRESHOLD = 0.80    # name cosine that waives the common token
NEIGHBOURS = 15            # neighbours per card
LLM_BATCH = 8            # pairs per LLM call
_GENERIC = {"the", "and", "of", "de", "la", "el", "von", "van", "der", "di",
              "film", "song", "duke", "king", "prince", "princess", "count"}

# origins of a merge: who decided that two cards are the same entity
SOURCES = ("auto_name", "auto_near", "synthetic_title",
            "judge_neighbours", "judge_title_mention", "judge_title_tie")


def _fold(s: str) -> str:
    return " ".join(s.lower().split())


def _content_tokens(name: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", re.sub(r"\(.*?\)", " ", name.lower()))
    return {t for t in toks if len(t) > 2 and t not in _GENERIC}


def _disambiguator(form: str) -> str:
    """Text in parentheses of a title or form."""
    m = re.search(r"\(([^)]*)\)", form)
    return _fold(m.group(1)) if m else ""


def _years(assertions: list[dict], entity_folded: str, rel: str) -> set[str]:
    out = set()
    for a in assertions:
        if a["base_relation"] == rel and _fold(a["subj_text"]) == entity_folded:
            m = re.search(r"\b(1\d{3}|20\d{2})\b", a["obj_text"])
            if m:
                out.add(m.group(1))
    return out


def _embed(client: OpenAI, text_list: list[str]) -> np.ndarray:
    text_list = [t if t.strip() else "(no text)" for t in text_list]   # the API rejects empty strings
    mat = np.zeros((len(text_list), 1536), dtype=np.float32)
    for i in range(0, len(text_list), 512):
        r = client.embeddings.create(input=text_list[i:i + 512], model=EMB_MODEL)
        for j, d in enumerate(r.data):
            mat[i + j] = d.embedding
        if (i // 512) % 10 == 0:
            print(f"  emb {min(i + 512, len(text_list))}/{len(text_list)}")
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)


# --- step 1: cards

def _best_subject(cards: list[dict], idx: list[int], t: int) -> tuple[int | None, bool]:
    """Mention of the passage most likely to be the subject of the article; returns (best, tie)."""
    toks_t = _content_tokens(cards[t]["form"])
    scored = []
    for i in idx:
        if i == t or cards[i]["is_title"]:
            continue
        sol = len(toks_t & _content_tokens(cards[i]["form"]))
        if sol >= 1 and _compatible_dates(cards[t], cards[i]):
            scored.append(((sol, len(cards[i]["desc"])), -i))
    if not scored:
        return None, False
    scored.sort(reverse=True)
    tie = len(scored) > 1 and scored[1][0][0] == scored[0][0][0]
    return -scored[0][1], tie


def cards_by_mention(docs: list[dict], inherit_dates: bool = True) -> list[dict]:
    """One card per (passage, entity); the passage title is also recorded as a mention."""
    cards = []
    for d in docs:
        title = d["chunk_id"]
        # unique passage identifier ('Title [k]' when a title repeats); the mention uses the original title
        title_txt = re.sub(r" \[\d+\]$", "", title)
        base = re.sub(r"\(.*?\)", " ", title_txt).strip() or title_txt.strip()
        entities = list(d["entities"])
        folded_forms = {_fold(e) for e in entities}
        synthetic = _fold(base) not in folded_forms and _fold(title_txt) not in folded_forms
        if synthetic:
            entities.append(base)                 # synthetic mention = title
        begin = len(cards)
        for form in entities:
            folded = _fold(form)
            sentences = [a["relation_description"] for a in d["assertions"]
                      if folded in _fold(a["relation_description"]) or
                      folded in (_fold(a["subj_text"]), _fold(a["obj_text"]))]
            desc = " ".join(dict.fromkeys(f for f in sentences if f))[:400]
            is_title = _fold(title_txt) == folded or _fold(base) == folded
            cards.append({
                "ckey": f"{title}||{folded}", "form": form, "folded": folded,
                "passage": title, "is_title": is_title,
                "synthetic": bool(synthetic and is_title),
                "disamb": _disambiguator(title_txt) if is_title else _disambiguator(form),
                "desc": desc,
                "born": _years(d["assertions"], folded, "DATE_OF_BIRTH"),
                "died": _years(d["assertions"], folded, "DATE_OF_DEATH"),
                "inherited_dates": False,
            })
        if inherit_dates:
            idx = list(range(begin, len(cards)))
            ttl = [i for i in idx if cards[i]["is_title"]]
            if ttl and not cards[ttl[0]]["born"] and not cards[ttl[0]]["died"]:
                best, tie = _best_subject(cards, idx, ttl[0])
                if best is not None and not tie and \
                        (cards[best]["born"] or cards[best]["died"]):
                    cards[ttl[0]]["born"] = set(cards[best]["born"])
                    cards[ttl[0]]["died"] = set(cards[best]["died"])
                    cards[ttl[0]]["inherited_dates"] = True
    return cards


def _card_text(f: dict) -> str:
    return f"{f['form']} — {f['desc']}" if f["desc"] else f["form"]


def merge_titles(cards: list[dict]) -> list[tuple[int, int, str]]:
    """Propose merging the title mention of each passage with its subject."""
    by_passage: dict[str, list[int]] = defaultdict(list)
    for i, f in enumerate(cards):
        by_passage[f["passage"]].append(i)
    props = []
    for passage, idx in by_passage.items():
        ttl = [i for i in idx if cards[i]["is_title"]]
        if not ttl:
            continue
        t = ttl[0]
        best, tie = _best_subject(cards, idx, t)
        if best is None:
            continue
        if cards[t]["synthetic"]:
            case = "synthetic_title_tie" if tie else "synthetic_title"
        else:
            case = "title_mention"
        props.append((t, best, case))
    return props


# --- steps 2-3: groups

_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b|\b([ivx]+)\b(?=[ ,.)]|$)")


def _ordinals(name: str) -> set[str]:
    """Ordinals of noble or regnal names ('4th', 'II'); if they differ, the people differ."""
    return {a or b for a, b in _ORDINAL.findall(name.lower())}


def _base_name(form: str) -> str:
    return _fold(re.sub(r"\(.*?\)", " ", form))


def _compatible_dates(a: dict, b: dict) -> bool:
    if a["born"] and b["born"] and a["born"].isdisjoint(b["born"]):
        return False
    if a["died"] and b["died"] and a["died"].isdisjoint(b["died"]):
        return False
    oa, ob = _ordinals(a["form"]), _ordinals(b["form"])
    return not (oa and ob and oa != ob)


def _classify_pair(a: dict, b: dict, card_cos: float, name_cos: float,
                    legacy: bool = False) -> str | None:
    """Decide a candidate pair: merge directly, send to the LLM, or drop."""
    if not _compatible_dates(a, b):
        return None
    da, db = a.get("disamb", ""), b.get("disamb", "")
    different_disamb = (not legacy) and bool(da or db) and da != db
    if _base_name(a["form"]) == _base_name(b["form"]):
        if different_disamb:
            return "llm"                                # homonym with a disambiguator
        return "auto_name"                            # same name
    if name_cos >= 0.90 and card_cos >= 0.70:
        if different_disamb:
            return "llm"
        return "auto_near"                              # nearly the same name and similar context
    if name_cos >= NAME_THRESHOLD:
        return "llm"                                    # name variant
    if card_cos >= CANDIDATE_THRESHOLD and len(_content_tokens(a["form"]) & _content_tokens(b["form"])) >= 1:
        return "llm"                                    # similar context and a common token
    return None


class _UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def _adjudicate(client: OpenAI, con: sqlite3.Connection,
               pairs: list[tuple[int, int]], cards: list[dict]) -> set[tuple[int, int]]:
    """Ask the LLM whether the pairs are the same entity; cached by pair."""
    si: set[tuple[int, int]] = set()
    pending = []
    for i, j in pairs:
        k = f"{cards[i]['ckey']}##{cards[j]['ckey']}"
        record = con.execute("SELECT r FROM adj WHERE k=?", (k,)).fetchone()
        if record:
            if record[0] == "1":
                si.add((i, j))
        else:
            pending.append((i, j, k))
    print(f"  LLM adjudication: {len(pairs) - len(pending)} cached, {len(pending)} new")
    for b0 in range(0, len(pending), LLM_BATCH):
        batch = pending[b0:b0 + LLM_BATCH]
        lines = "\n".join(
            f"{n}. A: \"{_card_text(cards[i])[:220]}\" (from article '{cards[i]['passage']}')\n"
            f"   B: \"{_card_text(cards[j])[:220]}\" (from article '{cards[j]['passage']}')"
            for n, (i, j, _) in enumerate(batch))
        try:
            r = client.chat.completions.create(
                model=LLM_MODEL, temperature=0.0,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content":
                           "For each pair, decide whether A and B refer to the SAME real-world "
                           "entity (same person/work/place), judging by names, dates, roles and "
                           "context. Be strict: relatives, successors or namesakes (father/son, "
                           "4th vs 5th Baron, Agnes vs Albert of the same house), remakes of a "
                           "film, or different people sharing a surname are NOT the same. "
                           "A short form and a full form of one name (\"H. P. Lovecraft\" / "
                           "\"Howard Phillips Lovecraft\") ARE the same. "
                           'Reply JSON: {"same": {"<n>": true/false, ...}}\n\n' + lines}])
            res = json.loads(r.choices[0].message.content).get("same", {})
        except Exception:
            res = {}
        for n, (i, j, k) in enumerate(batch):
            v = bool(res.get(str(n), False))
            con.execute("INSERT OR REPLACE INTO adj VALUES (?,?)", (k, "1" if v else "0"))
            if v:
                si.add((i, j))
        con.commit()
        if (b0 // LLM_BATCH) % 50 == 0:
            print(f"  adjudicated {min(b0 + LLM_BATCH, len(pending))}/{len(pending)}")
    return si


def build_graph(split: str, ver: str = "", legacy: bool = False,
              no_embeddings: bool = False) -> None:
    """Build the memory of a split and write its files."""
    docs = [json.loads(l) for l in open(WIKI2_DIR / f"openie_{split}.jsonl", encoding="utf-8")]
    client = OpenAI()
    cards = cards_by_mention(docs, inherit_dates=not legacy)
    n_inherited = sum(1 for f in cards if f["inherited_dates"])
    print(f"{split}{ver}: {len(cards)} entity mentions in {len(docs)} passages"
          f"{' (legacy)' if legacy else f'; title cards with inherited dates: {n_inherited}'}")

    # embeddings of cards and of names (cached)
    cards_file = WIKI2_DIR / f"emb_mentions_{split}.npz"
    if cards_file.exists() and len(np.load(cards_file)["ids"]) == len(cards):
        d = np.load(cards_file); F, N = d["F"], d["N"]
    else:
        F = _embed(client, [_card_text(f) for f in cards])
        N = _embed(client, [f["form"] for f in cards])
        np.savez_compressed(cards_file, ids=np.array([f["ckey"] for f in cards]), F=F, N=N)

    # candidates by two channels: neighbours by name and by card
    uf = _UF(len(cards))
    merges: list[tuple[int, int, str]] = []      # origin of the merge
    ambiguous: dict[tuple[int, int], str] = {}
    for i0 in range(0, len(cards), 2000):
        block_f = F[i0:i0 + 2000] @ F.T
        block_n = N[i0:i0 + 2000] @ N.T
        for bi in range(block_f.shape[0]):
            i = i0 + bi
            row_f, row_n = block_f[bi], block_n[bi]
            cand = set(np.argpartition(-row_f, NEIGHBOURS + 1)[:NEIGHBOURS + 1].tolist())
            cand |= set(np.argpartition(-row_n, NEIGHBOURS + 1)[:NEIGHBOURS + 1].tolist())
            for j in cand:
                if j <= i or cards[i]["passage"] == cards[j]["passage"]:
                    continue                        # same page: another entity
                cf, cn = float(row_f[j]), float(row_n[j])
                if cn < NAME_THRESHOLD and cf < CANDIDATE_THRESHOLD:
                    continue
                verdict = _classify_pair(cards[i], cards[j], cf, cn, legacy=legacy)
                if verdict in ("auto_name", "auto_near"):
                    uf.union(i, j); merges.append((i, j, verdict))
                elif verdict == "llm":
                    ambiguous.setdefault((i, j), "judge_neighbours")
    n_auto = len(merges)
    n_titles = 0
    for t, m, case in merge_titles(cards):
        pair = (min(t, m), max(t, m))
        if legacy or case == "synthetic_title":
            uf.union(t, m); merges.append((pair[0], pair[1], case)); n_titles += 1
        else:
            ambiguous.setdefault(pair, "judge_" + case)
    print(f"  automatic merges: {n_auto} | direct title->subject: {n_titles} | "
          f"pairs for the judge: {len(ambiguous)} "
          f"({dict(Counter(ambiguous.values()))})")

    WIKI2_DIR.mkdir(exist_ok=True)
    con = sqlite3.connect(WIKI2_DIR / "entities_cache.sqlite", timeout=120)
    con.execute("CREATE TABLE IF NOT EXISTS adj (k TEXT PRIMARY KEY, r TEXT)")
    accepted = _adjudicate(client, con, sorted(ambiguous), cards)
    for i, j in sorted(accepted):
        uf.union(i, j); merges.append((i, j, ambiguous[(i, j)]))
    print(f"  merges by source: {dict(Counter(o for _, _, o in merges))}")

    # canonical entries
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(cards)):
        groups[uf.find(i)].append(i)
    group_source: dict[int, Counter] = defaultdict(Counter)
    for i, j, o in merges:
        group_source[uf.find(i)][o] += 1
    entries, mapping, used_ids = [], {}, set()
    for gid, members in groups.items():
        fs = [cards[i] for i in members]
        titles = [f for f in fs if f["is_title"]]
        canon = (titles[0]["form"] if titles else
                 max((f["form"] for f in fs), key=lambda s: sum(1 for f in fs if f["form"] == s)))
        alias = sorted({f["form"] for f in fs} | ({re.sub(r" \[\d+\]$", "", f["passage"]) for f in titles}))
        desc = " ".join(dict.fromkeys(fr for f in fs for fr in f["desc"].split(". ") if fr))[:600]
        eid = f"can:{_fold(canon)}"
        if eid in used_ids:                           # name clash: suffix
            eid = f"{eid}#{len(entries)}"
        used_ids.add(eid)
        entries.append({"id": eid, "name": canon, "alias": alias, "descr": desc,
                         "passages": sorted({f["passage"] for f in fs}),
                         "own_passage": titles[0]["passage"] if titles else None,
                         # all passages whose title is the entity
                         "own_passages": list(dict.fromkeys(f["passage"] for f in titles)),
                         "n_mentions": len(fs),
                         "sources": dict(group_source.get(gid, {}))})
        for f in fs:
            mapping[f["ckey"]] = eid
    print(f"  canonical entries: {len(entries)} (de {len(cards)} mentions; "
          f"{sum(1 for e in entries if e['n_mentions'] > 1)} with >1 mention)")

    json.dump(entries, open(WIKI2_DIR / f"entities_{split}{ver}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(mapping, open(WIKI2_DIR / f"entities_map_{split}{ver}.json", "w", encoding="utf-8"),
              ensure_ascii=False)
    with open(WIKI2_DIR / f"entities_merges_{split}{ver}.jsonl", "w", encoding="utf-8") as f:
        for i, j, o in merges:
            f.write(json.dumps({"a": cards[i]["ckey"], "b": cards[j]["ckey"], "source": o},
                               ensure_ascii=False) + "\n")
    if not no_embeddings:
        Fc = _embed(client, [f"{e['name']} ({', '.join(e['alias'][:4])}) — {e['descr'][:300]}"
                               for e in entries])
        np.savez_compressed(WIKI2_DIR / f"emb_cards_{split}{ver}.npz",
                            ids=np.array([e["id"] for e in entries]), mat=Fc)
    print(f"OK entities_{split}{ver}.json / entities_map_{split}{ver}.json / "
          f"entities_merges_{split}{ver}.jsonl"
          f"{'' if no_embeddings else f' / emb_cards_{split}{ver}.npz'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", required=True,
                    help="benchmark, probe, hotpot_benchmark, hotpot_probe, musique_*")
    ap.add_argument("--ver", default="", help="version suffix of the artifacts (e.g. _v4)")
    ap.add_argument("--legacy", action="store_true", help="v3 logic (kept for reference)")
    ap.add_argument("--no-embeddings", action="store_true")
    args = ap.parse_args()
    build_graph(args.split, ver=args.ver, legacy=args.legacy, no_embeddings=args.no_embeddings)


if __name__ == "__main__":
    main()
