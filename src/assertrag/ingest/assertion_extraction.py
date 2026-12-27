"""Assertion extraction: one LLM call per passage.

Each assertion has subject, relation, object, qualifiers and a self-contained sentence, which is what is
embedded later. Calls are cached, so running again costs nothing.

Run:    python -m assertrag.ingest.assertion_extraction --split <split> [--first-n N]
        python -m assertrag.ingest.assertion_extraction --coverage
Input:  the corpus of <split>
Output: artifacts/wiki2/openie_<split>.jsonl, one line per passage: chunk_id, entities, assertions
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from ..config import ARTIFACTS_DIR

WIKI2_DIR = ARTIFACTS_DIR / "wiki2"
CACHE_PATH = WIKI2_DIR / "openie_cache.sqlite"
MODEL = "gpt-4o-mini"
PROMPT_VERSION = "v1"
THREADS = 8

_PROMPT = """You extract facts from encyclopedia passages to build a knowledge graph.

Return STRICT JSON only: {"entities": [...], "assertions": [...]}

- "entities": every named entity mentioned in the passage (people, creative works, places, organizations). Use the fullest name form the passage gives.
- "assertions": one item per atomic fact stated in the passage:
  {"subject": "<entity>",
   "relation": "<short UPPER_SNAKE relation, e.g. DIRECTED, MOTHER_OF, FATHER_OF, SPOUSE_OF, DATE_OF_BIRTH, DATE_OF_DEATH, PLACE_OF_BIRTH, NATIONALITY, OCCUPATION, RELEASE_DATE, BASED_ON, FOUNDED, MEMBER_OF>",
   "object": "<entity or literal value (date, place, occupation)>",
   "qualifiers": {"date": "...", "place": "..."},
   "sentence": "<ONE self-contained sentence stating the fact, full names, no pronouns>"}

Rules:
- Extract ALL facts: family relations, birth/death dates and places, creator/work links, release/publication dates, nationality, occupation, positions held.
- Dates and places attached to a fact go BOTH in the object/qualifiers and spelled out in the sentence.
- Omit "qualifiers" keys that are empty. No commentary, JSON only."""


# --- cache

def _open_cache() -> sqlite3.Connection:
    WIKI2_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(CACHE_PATH, check_same_thread=False)
    con.execute("CREATE TABLE IF NOT EXISTS openie ("
                "ckey TEXT PRIMARY KEY, answer TEXT)")
    con.commit()
    return con


def _cache_key(title: str) -> str:
    return f"{MODEL}|{PROMPT_VERSION}|{title}"


# --- extraction

def _extract_one(client: OpenAI, con: sqlite3.Connection, lock: threading.Lock,
                 passage: dict) -> dict | None:
    title, passage_text = passage["title"], passage["text"]          # 'title' = unique identifier
    title_txt = passage.get("base_title", title)           # what the extractor sees
    with lock:
        record = con.execute("SELECT answer FROM openie WHERE ckey=?",
                           (_cache_key(title),)).fetchone()
    if record:
        raw = record[0]
    else:
        r = client.chat.completions.create(
            model=MODEL, temperature=0.0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": _PROMPT},
                      {"role": "user", "content": f"Passage title: {title_txt}\n\n{passage_text}"}])
        raw = r.choices[0].message.content
        with lock:
            con.execute("INSERT OR REPLACE INTO openie VALUES (?,?)",
                        (_cache_key(title), raw))
            con.commit()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"chunk_id": title, "entities": [], "assertions": [],
                "error": "invalid_json"}
    assertions = []
    for i, a in enumerate(parsed.get("assertions", [])):
        if not isinstance(a, dict):
            continue
        assertions.append({
            "assertion_id": f"{title}::a{i}",
            "subj_text": str(a.get("subject", "")),
            "base_relation": str(a.get("relation", "")),
            "obj_text": str(a.get("object", "")),
            "quals": a.get("qualifiers") or {},
            "relation_description": str(a.get("sentence", "")),
        })
    entities = [str(e) for e in parsed.get("entities", []) if e]
    return {"chunk_id": title, "entities": entities, "assertions": assertions}


def extract(split: str, first_n: int | None = None) -> None:
    from ..eval.benchmarks import corpus_file, disambiguate_titles
    corpus = disambiguate_titles(json.loads(corpus_file(split).read_text(encoding="utf-8")))
    if first_n:
        corpus = corpus[:first_n]
    client, con, lock = OpenAI(), _open_cache(), threading.Lock()
    output = WIKI2_DIR / f"openie_{split}.jsonl"
    results: dict[str, dict] = {}
    errors = 0
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        pending_futures = {pool.submit(_extract_one, client, con, lock, p): p["title"]
                   for p in corpus}
        for n, fut in enumerate(as_completed(pending_futures), 1):
            res = fut.result()
            if res:
                results[res["chunk_id"]] = res
                errors += 1 if res.get("error") else 0
            if n % 200 == 0 or n == len(corpus):
                print(f"  {n}/{len(corpus)} passages (json errors: {errors})")
    # stable order = corpus order
    with open(output, "w", encoding="utf-8") as f:
        for p in corpus:
            if p["title"] in results:
                f.write(json.dumps(results[p["title"]], ensure_ascii=False) + "\n")
    n_assertions = sum(len(r["assertions"]) for r in results.values())
    n_ent = sum(len(r["entities"]) for r in results.values())
    print(f"OK {output}: {len(results)} passages, {n_assertions} assertions, "
          f"{n_ent} entity mentions, {errors} json errors")


# --- coverage

def _norm(s: str) -> str:
    import re
    s = re.sub(r"\(.*?\)", " ", s.lower())
    return re.sub(r"[^0-9a-zñáéíóúü]+", " ", s).strip()


def _matches(entity_norm: str, text_tokens: set[str]) -> bool:
    """Match two strings by token overlap (60% or more)."""
    toks = entity_norm.split()
    if not toks:
        return False
    present = sum(1 for t in toks if t in text_tokens)
    return present / len(toks) >= 0.6


def probe_coverage() -> None:
    """Share of gold triples of the probe captured by the extracted assertions."""
    questions = json.loads((WIKI2_DIR / "probe_questions.json").read_text(encoding="utf-8"))
    extraction = {}
    with open(WIKI2_DIR / "openie_probe.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            extraction[d["chunk_id"]] = d
    tot = strict = loose = 0
    question_ok = 0
    no_extraction = set()
    by_type: dict[str, list[int]] = {}
    for q in questions:
        gold_answers = {t for t, _ in q["supporting_facts"]}
        docs = [extraction[t] for t in gold_answers if t in extraction]
        no_extraction |= {t for t in gold_answers if t not in extraction}
        assertion_tokens = [set(_norm(" ".join([a["subj_text"], a["obj_text"],
                                           a["relation_description"],
                                           json.dumps(a["quals"])])).split())
                       for d in docs for a in d["assertions"]]
        all_tokens = set().union(*assertion_tokens) if assertion_tokens else set()
        all_tokens |= {t for d in docs for e in d["entities"]
                        for t in _norm(e).split()}
        q_ok = True
        for subj, _rel, obj in q.get("evidences", []):
            tot += 1
            ns, no = _norm(subj), _norm(obj)
            e = any(_matches(ns, t) and _matches(no, t) for t in assertion_tokens)
            l = _matches(ns, all_tokens) and _matches(no, all_tokens)
            strict += e
            loose += l
            q_ok &= e
        question_ok += q_ok
        by_type.setdefault(q["type"], []).append(q_ok)
    print(f"Gold triples: {tot} | strict (same assertion): {100*strict/tot:.1f}% "
          f"| loose (in the set): {100*loose/tot:.1f}%")
    print(f"Questions with ALL their triples (strict): {100*question_ok/len(questions):.1f}%")
    for kind, vals in sorted(by_type.items()):
        print(f"  {kind:18s} complete questions: {100*sum(vals)/len(vals):5.1f}%")
    if no_extraction:
        print(f"WARNING: {len(no_extraction)} gold passages without extraction")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", help="benchmark, probe, hotpot_benchmark, hotpot_probe, musique_*")
    ap.add_argument("--first-n", type=int, help="only the first N passages")
    ap.add_argument("--coverage", action="store_true",
                    help="coverage against the gold triples of the probe")
    args = ap.parse_args()
    if args.split:
        extract(args.split, first_n=args.first_n)
    if args.coverage:
        probe_coverage()


if __name__ == "__main__":
    main()
