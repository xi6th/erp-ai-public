"""Knowledge search: the ERP's reference knowledge, retrieved when a question needs it (the agents' RAG).

What is searched is knowledge about how the ERP works, never its figures (those always come from the site's live tools):

* `dictionary`: every DocType's fields (name, label, type), its module and its child tables (agent/erp/dictionary.json);
* `app_facts`: how a DocType is named, what it links to, which roles may use it, which values a select field allows, and what each installed
  app ships (reports, whitelisted methods, scheduled jobs, document events), extracted from the apps' own files (agent/erp/app_facts.json);
* `wikipedia`: general business and accounting concepts, only when asked for, from the FTS5 index of article openings (WIKI_INDEX).

The first two are indexed once, in memory, with SQLite FTS5 (BM25 ranking, DocType names weighted above their bodies). Every result names its
source so the answer can cite it. The standard DocTypes only: a site's own custom fields come from the live schema tools.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

from ..tool import Args, Def, P, Server, ToolError, choice, integer, string
from . import app_facts
from .dictionary import PATH as DICTIONARY_PATH
from .dictionary import STOP, _stem, _words

SOURCES = ("all", "dictionary", "app_facts", "wikipedia")
LABELS = {"dictionary": "ERPNext data dictionary", "app_facts": "App facts (extracted from the installed apps)", "wikipedia": "Wikipedia (CC BY-SA)"}
MAX_TEXT = 900
MAX_FIELDS = 40
DEFAULT_WIKI = Path(__file__).resolve().parents[2] / "data" / "wikipedia" / "wiki_index.db"
APP_SECTIONS = (("", "overview", ""), ("reports", "reports", "reports"), ("api", "API methods", "api"), ("sched", "scheduled jobs", "schedule"),
                ("events", "document events", "events"))  # (key in the facts, label, a word that makes app_facts._app pick it)
# One fixed statement: the source filter is two bound values (a single source is given twice), so no SQL is ever built from text.
_ERP_SQL = ("SELECT source, title, text, bm25(docs, 8.0, 1.0, 0.0, 0.0) FROM docs WHERE docs MATCH ? AND source IN (?, ?) "
            "ORDER BY bm25(docs, 8.0, 1.0, 0.0, 0.0) LIMIT ?")
_LOCK = threading.Lock()
_DB: sqlite3.Connection | None = None


@dataclass(frozen=True)
class Passage:
    source: str
    title: str
    text: str
    score: float = 0.0

    def to_json(self) -> dict:
        return {"source": LABELS.get(self.source, self.source), "title": self.title, "text": self.text}


def _clip(text: str, n: int = MAX_TEXT) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text.strip())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


# --------------------------------------------------------------------------- the passages


def _dictionary_passages() -> list[tuple[str, str, str, str]]:
    if not DICTIONARY_PATH.exists():
        return []
    out = []
    for name, d in json.loads(DICTIONARY_PATH.read_text("utf-8")).items():
        fields = d.get("f") or []
        shown = ", ".join(f'`{f[0]}` "{f[1]}" ({f[2]})' for f in fields[:MAX_FIELDS])
        more = f" and {len(fields) - MAX_FIELDS} more" if len(fields) > MAX_FIELDS else ""
        kind = "a child table" if d.get("c") else "a DocType"
        child = f" Child tables: {', '.join(d['t'])}." if d.get("t") else ""
        text = f"**{name}** is {kind} of the {d.get('m', '')} module. Fields: {shown}{more}.{child}"
        body = " ".join(f"{f[0].replace('_', ' ')} {f[1]}" for f in fields) + " " + " ".join(d.get("t") or [])
        out.append(("dictionary", name, body, _clip(text)))
    return out


def _app_fact_passages() -> list[tuple[str, str, str, str]]:
    if not app_facts.PATH.exists():
        return []
    data = app_facts.facts()
    out = []
    for name, d in data["doctypes"].items():
        parts = [app_facts._naming(name, d)]
        if d.get("links"):
            targets = sorted(set(d["links"].values()))
            parts.append(f"It links to: {', '.join(targets[:15])}" + (" and others." if len(targets) > 15 else "."))
        if d.get("perms"):
            parts.append("Roles: " + "; ".join(f"{r} ({', '.join(x)})" for r, x in list(d["perms"].items())[:8]) + ".")
        for field, options in list((d.get("sel") or {}).items())[:6]:
            parts.append(f"`{field}` can be: {', '.join(options[:12])}.")
        body = " ".join(parts) + " " + " ".join(d.get("links", {})) + " " + " ".join(d.get("perms", {}))
        out.append(("app_facts", name, body, _clip("\n".join(parts))))
    for app_id, a in data["apps"].items():
        title = a.get("title") or app_id
        for key, label, word in APP_SECTIONS:
            if key and not a.get(key):
                continue
            text = app_facts._app(app_id, word)
            out.append(("app_facts", f"{title} app: {label}", f"{title} {app_id} {label} {text}", _clip(text)))
    return out


def _database() -> sqlite3.Connection:
    global _DB
    with _LOCK:
        if _DB is None:
            db = sqlite3.connect(":memory:", check_same_thread=False)
            db.execute("CREATE VIRTUAL TABLE docs USING fts5(title, body, source UNINDEXED, text UNINDEXED, tokenize='porter unicode61')")
            rows = _dictionary_passages() + _app_fact_passages()
            db.executemany("INSERT INTO docs (title, body, source, text) VALUES (?, ?, ?, ?)", [(t, b, s, x) for s, t, b, x in rows])
            db.commit()
            _DB = db
        return _DB


def reset() -> None:
    """Drop the in-memory index (the next search rebuilds it): for tests and after the extracted files change."""
    global _DB
    with _LOCK:
        _DB = None


# --------------------------------------------------------------------------- search


def _terms(query: str) -> list[str]:
    seen: list[str] = []
    for w in _words(query):
        s = _stem(w)
        if len(s) > 1 and w not in STOP and s not in seen:
            seen.append(s)
    return seen[:8]


def _erp_search(terms: list[str], sources: tuple[str, ...], limit: int, query: str = "") -> list[Passage]:
    db = _database()
    named = query.lower()
    pair = (sources[0], sources[-1])
    quoted = ['"' + t.replace('"', "") + '"' for t in terms]
    found: dict[tuple[str, str], Passage] = {}
    for query in (" AND ".join(quoted), " OR ".join(quoted)):  # every word first; any word to fill the list
        try:
            rows = db.execute(_ERP_SQL, (query, *pair, max(40, limit * 8))).fetchall()  # a pool, so a named DocType is not cut before it is ranked
        except sqlite3.Error:
            rows = []
        for source, title, text, score in rows:
            found.setdefault((source, title), Passage(source, title, text, -float(score)))
        if len(found) >= limit * 3:
            break
    # A DocType or app named in the question outranks passages that only mention its words.
    return sorted(found.values(), key=lambda p: -(p.score + (100.0 if p.title.lower() in named else 0.0)))[:limit]


def _wiki_path() -> Path:
    return Path(os.environ.get("WIKI_INDEX") or DEFAULT_WIKI)


def _wiki_search(terms: list[str], limit: int) -> list[Passage]:
    """Article titles that hold every search word (the title column is what the FTS index answers fast), shortest title first."""
    path = _wiki_path()
    if not terms or not path.exists():
        return []
    match = "title:(" + " AND ".join('"' + t.replace('"', "") + '"' for t in terms) + ")"
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)
        try:
            rows = db.execute("SELECT title, snippet FROM articles WHERE articles MATCH ? LIMIT 200", (match,)).fetchall()
        finally:
            db.close()
    except sqlite3.Error:
        return []
    rows.sort(key=lambda r: (len(r[0]), r[0]))
    return [Passage("wikipedia", t, _clip(s or ""), 0.0) for t, s in rows[:limit] if s]


def search(query: str, source: str = "all", limit: int = 5) -> list[Passage]:
    """The best passages for `query`, each carrying its source. Empty when nothing matches."""
    terms = _terms(query)
    if not terms:
        return []
    limit = max(1, min(int(limit), 10))
    if source == "wikipedia":
        return _wiki_search(terms, limit)
    sources = ("dictionary", "app_facts") if source == "all" else (source,)
    return _erp_search(terms, sources, limit, query)


# --------------------------------------------------------------------------- the tool


def knowledge() -> Server:
    def knowledge_search(a: Args):
        query = a.str("query").strip()
        source = a.str("source", "all")
        if source not in SOURCES:
            raise ToolError(f"source must be one of: {', '.join(SOURCES)}.")
        if not _terms(query):
            raise ToolError("Give the words to look for, for example the DocType or the app you are asking about.")
        found = search(query, source, a.int("limit", 5))
        if not found:
            note = "Nothing matched. Try the DocType's own name or a single key word."
            if source == "wikipedia":
                note = "Nothing matched in Wikipedia" + ("" if _wiki_path().exists() else " (the Wikipedia index is not available on this server)") + "."
            return {"query": query, "results": [], "note": note}
        return {"query": query, "count": len(found), "results": [p.to_json() for p in found],
                "note": "Reference knowledge, not figures: take figures from the live tools. Cite the source of what you use."}

    return Server(
        name="erp-knowledge",
        instructions="Reference knowledge about how the ERP works: DocType fields, naming, links, roles, select values, and what each installed app ships. Not for figures.",
        tools=(
            Def("knowledge_search",
                "Search how the ERP works: a DocType's fields, labels and types, how it is named, what it links to, which roles can use it, which values a field allows, "
                "or what an app ships (reports, API methods, scheduled jobs, events). Set source to wikipedia for a general business or accounting concept. "
                "Returns passages with their source. It never holds figures or records: use the live tools for those.",
                knowledge_search,
                input=(P("query", string().at_least(2).at_most(200).describe("The DocType, app or concept, in a few words")),
                       P("source", choice(*SOURCES).opt().describe("all (default) searches the dictionary and the app facts")),
                       P("limit", integer().at_least(1).at_most(10).opt().describe("How many passages (default 5)")))),
        ),
    )
