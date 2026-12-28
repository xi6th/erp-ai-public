"""No-model answers about how the apps and DocTypes work, from agent/erp/app_facts.json (build_app_facts.py): what a DocType links to, who may use it,
how it is named and whether it can be submitted, which values a Select field takes, and what an app does, hooks, schedules, exposes and reports.
Each answer is written in code from the extracted definitions, so it is exact; a question it cannot place returns None.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

from .dictionary import _stem, _words, doctypes_in

PATH = Path(__file__).with_name("app_facts.json")
LINKS = re.compile(r"\b(links?|linked|point(s|ed)? to|refers? to|connected to|related to|what does .* link)\b", re.I)
PERMS = re.compile(r"\b(who can|which roles?|what roles?|permissions?|allowed to|access to|who may|who is allowed)\b", re.I)
NAMING = re.compile(r"\b(naming series|how is .* (named|numbered)|numbering|autoname|submittable|can (it )?be submitted|is .* submittable|lifecycle|controller)\b", re.I)
VALUES = re.compile(r"\b(which values|what values|possible values|options? (for|of)|allowed values|statuses|choices)\b", re.I)
APP = re.compile(r"\b(apps?|application)\b", re.I)
APP_ASK = {"reports": re.compile(r"\breports?\b", re.I), "api": re.compile(r"\b(api|endpoints?|methods?|whitelisted)\b", re.I),
           "sched": re.compile(r"\b(schedul\w*|cron|jobs?|daily|hourly|weekly)\b", re.I), "events": re.compile(r"\b(hooks?|events?|triggers?)\b", re.I)}
_FIELD = re.compile(r"`([a-z][a-z0-9_]*)`|\bfield ([a-z][a-z0-9_]+)\b")


def enabled() -> bool:
    return os.environ.get("AGENT_SCHEMA_HINTS", "1") != "0" and PATH.exists()


@lru_cache(maxsize=1)
def facts() -> dict:
    return json.loads(PATH.read_text("utf-8"))


def _list(items, n=14) -> str:
    items = list(items)
    return ", ".join(items[:n]) + (f" and {len(items) - n} more" if len(items) > n else "")


def _app_in(task: str) -> str | None:
    """The app the task names, by its title or folder name, when the task says 'app'."""
    if not APP.search(task):
        return None
    low = " " + " ".join(_words(task)) + " "
    best = None
    for app, a in facts()["apps"].items():
        for name in {app.replace("_", " "), " ".join(_words(a["title"]))}:
            if name and f" {name} " in low and (best is None or len(name) > best[0]):
                best = (len(name), app)
    return best[1] if best else None


def _links(name: str, d: dict, field: str = "") -> str:
    links = d.get("links", {})
    if field and field in links:
        return f"On **{name}**, `{field}` links to **{links[field]}**."
    if not links and not d.get("dyn"):
        return f"**{name}** has no Link fields."
    by: dict[str, list[str]] = {}
    for f, t in links.items():
        by.setdefault(t, []).append(f"`{f}`")
    lines = [f"- **{t}**: {', '.join(fs)}" for t, fs in sorted(by.items())]
    lines += [f"- chosen by another field: `{f}` (by `{o}`)" for f, o in d.get("dyn", {}).items()]
    return f"**{name}** points to {len(by)} other DocType{'s' if len(by) != 1 else ''}:\n" + "\n".join(lines)


def _perms(name: str, d: dict) -> str:
    p = d.get("perms")
    if not p:
        return f"**{name}** defines no role permissions of its own (child tables follow their parent)."
    rows = ["| Role | Rights |", "|---|---|", *(f"| {r} | {', '.join(x)} |" for r, x in p.items())]
    return f"Roles with access to **{name}**:\n\n" + "\n".join(rows)


def _naming(name: str, d: dict) -> str:
    n = d.get("naming", "")
    how = "by a naming series" if n.startswith("naming_series") else f"by `{n}`" if n else "by hand or by its own rule"
    bits = [f"**{name}** is {'a child table' if d['child'] else 'a single document' if d['single'] else 'a document'} of the `{d['app']}` app ({d['m']} module), named {how}."]
    bits.append("It can be submitted: a submitted document is locked until it is cancelled or amended." if d["sub"] else "It is not submittable.")
    if d.get("title"):
        bits.append(f"Its title field is `{d['title']}`.")
    if d.get("life"):
        bits.append("Its controller defines: " + ", ".join(f"`{m}`" for m in d["life"]) + ".")
    return " ".join(bits)


def _values(name: str, d: dict, field: str) -> str | None:
    sel = d.get("sel", {})
    if field and field in sel:
        return f"On **{name}**, `{field}` can be: {', '.join(sel[field])}."
    if sel and not field:
        return f"Select fields of **{name}**:\n" + "\n".join(f"- `{f}`: {', '.join(o)}" for f, o in list(sel.items())[:20])
    return None


def _app(app: str, task: str) -> str:
    a = facts()["apps"][app]
    title = a["title"]
    for key, rx in APP_ASK.items():
        if rx.search(task) and a.get(key):
            if key == "reports":
                return f"The `{app}` app ships {len(a['reports'])} reports:\n" + "\n".join(
                    f"- {r['name']}" + (f" ({r['type']}" + (f" on {r['ref']}" if r["ref"] else "") + ")" if r["type"] else "") for r in a["reports"][:30])
            if key == "api":
                return f"The `{app}` app exposes {len(a['api'])} whitelisted methods:\n" + "\n".join(
                    f"- `{m['path']}`" + (f" ({', '.join(m['args'])})" if m["args"] else "") + (f": {m['doc']}" if m["doc"] else "") for m in a["api"][:25])
            if key == "sched":
                return f"The `{app}` app schedules:\n" + "\n".join(f"- {f}: {_list(m if isinstance(m, list) else [str(m)], 10)}" for f, m in a["sched"].items() if m)
            if key == "events":
                return f"The `{app}` app hooks these document events:\n" + "\n".join(
                    f"- {dt}: " + "; ".join(f"{e} runs {', '.join(m) if isinstance(m, list) else m}" for e, m in evs.items()) for dt, evs in list(a["events"].items())[:14] if isinstance(evs, dict))
    count = sum(1 for d in facts()["doctypes"].values() if d["app"] == app)
    about = a["about"].rstrip(".")
    return f"**{title}** (the `{app}` app)" + (f" is {about}." if about else " is installed on the bench.") + f" It defines {count} DocTypes" + (
        f", exposes {len(a['api'])} API methods" if a.get("api") else "") + (f" and ships {len(a['reports'])} reports." if a.get("reports") else ".")


def app_answer(task: str) -> tuple[str, str] | None:
    """("schema", markdown) for a question about how a DocType or an app works, else None."""
    if not enabled() or not task:
        return None
    app = _app_in(task)
    if app:
        return "schema", _app(app, task)
    d = facts()["doctypes"]
    found = [n for n in doctypes_in(task, "") if n in d]
    if not found:
        return None
    name = found[0]
    m = _FIELD.search(task)
    field = (m.group(1) or m.group(2)) if m else ""
    if VALUES.search(task):
        got = _values(name, d[name], field)
        if got:
            return "schema", got
    if LINKS.search(task):
        return "schema", _links(name, d[name], field)
    if PERMS.search(task):
        return "schema", _perms(name, d[name])
    if NAMING.search(task):
        return "schema", _naming(name, d[name])
    return None
