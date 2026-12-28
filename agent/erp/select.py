"""Offers a specialist only the tools that fit the request (a few of its twenty), chosen by word overlap in code.

The accounts agent carries about 2,400 tokens of tool definitions, and the model reads them all before it writes a word: on this CPU that
is most of a request's time. The request names what it wants ("who owes us", "unpaid invoices"), so the tools whose names and descriptions
share those words are offered and the rest are left out. When nothing matches clearly, or the request is a create, the full list is
safer than a guess. `recall` measures how often the right tool survives the cut (tests/test_erp_select.py holds it above 97%).
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

from .dictionary import STOP, _stem, _words

LIMIT = 9
RELATIVE = 0.25
CONFIDENT = 0.5  # a best score below this means the request is not clear: offer everything  # a tool within this share of the best score stays
# Words people use that a tool's name and description do not: what they ask for -> the tool's own words.
ALIASES = {
    "owe": "receivable payable aging party statement", "owed": "receivable payable aging party statement", "owes": "receivable payable aging party statement", "debtor": "receivable aging", "creditor": "payable aging",
    "unpaid": "invoices outstanding aging", "overdue": "aging invoices outstanding", "behind": "aging outstanding", "bill": "invoice payable",
    "worth": "value", "valuable": "value", "ranked": "top", "biggest": "top", "best": "top", "largest": "top", "staff": "employees headcount department",
    "team": "department headcount", "headcount": "employees department", "late": "overdue", "running": "work orders open", "prospects": "leads opportunities",
    "machines": "assets", "equipment": "assets", "production": "work orders manufacturing", "ship": "deliver open orders", "receipts": "payments received",
    "cash": "cash bank position", "money": "cash payments", "tax": "tax summary vat", "vat": "tax summary", "books": "trial balance", "balanced": "trial balance",
    "monthly": "trend months", "spend": "top purchases suppliers", "spent": "top purchases suppliers", "income": "profit loss", "statement": "profit loss party statement", "earn": "profit", "making": "profit",
    "forecast": "cash forecast", "project": "cash forecast", "runway": "cash forecast", "remind": "send payment reminders", "reminder": "send payment reminders", "reminders": "send payment reminders", "chase": "send payment reminders overdue",
    "runout": "stock runout", "reorder": "stock runout", "shortage": "stock runout", "slow": "late payers", "payers": "late payers", "why": "explain change", "changed": "explain change", "export": "export", "download": "export", "excel": "export", "pdf": "export",
    "submit": "submit document", "cancel": "cancel document", "approve": "approve document", "reject": "approve document", "convert": "convert document", "bulk": "bulk update documents", "transfer": "stock transfer", "leave": "leave application", "claim": "expense claim", "journal": "journal entry",
    "financial": "balance sheet", "position": "balance sheet cash", "customers": "customer", "vendors": "supplier", "vendor": "supplier", "po": "purchase orders", "pos": "purchase orders", "quote": "quotations", "quotes": "quotations",
}
# Period and filler words say when, not what.
WHEN = frozenset("last this next year week quarter today yesterday current previous ago past days day years so far until since between during".split())
WORDS = Path(__file__).with_name("tool_words.json")  # word stem -> {tool: count}, learned from the training questions (build_tool_words.py)
CREATE = re.compile(r"\b(create|make|add|raise|record|new|register|book|save|put)\b", re.I)


@lru_cache(maxsize=1)
def _learned() -> dict[str, dict[str, int]]:
    return json.loads(WORDS.read_text()) if WORDS.exists() else {}


def key(word: str) -> str:
    """A word reduced to what it shares with its relatives: 'profitable' and 'profit' meet at 'profit'."""
    return _stem(word)[:6]


_PERIOD = re.compile(r"\b(last|this|next|previous|current|past|so far this|each|every) (day|week|month|quarter|year)s?\b", re.I)


def _stems(text: str) -> list[str]:
    return [key(w) for w in _words(text) if w not in STOP]


def _vocab(defs: list[dict]) -> list[tuple[dict, dict[str, float]]]:
    """Per tool: stem -> weight (a word in the tool's name counts three times a word in its description)."""
    out = []
    for d in defs:
        f = d["function"]
        weights: dict[str, float] = {}
        for s in _stems(f["name"].split("__", 1)[-1]):
            weights[s] = weights.get(s, 0) + 3
        for s in _stems(f.get("description", "")):
            weights[s] = weights.get(s, 0) + 1
        out.append((d, weights))
    return out


def select_tools(defs: list[dict], request: str, always: tuple[str, ...] = ("accounts__list_companies",)) -> list[dict]:
    """The tool definitions worth offering for `request`, in their original order; all of them when the choice is not clear."""
    if len(defs) <= LIMIT or CREATE.search(request or ""):
        return defs
    vocab = _vocab(defs)
    df: dict[str, int] = {}
    for _, w in vocab:
        for s in w:
            df[s] = df.get(s, 0) + 1
    asked: list[str] = []
    for w in _words(_PERIOD.sub(" ", request or "")):
        if w in STOP or w in WHEN:
            continue
        asked.append(key(w))
        asked += _stems(ALIASES.get(w) or ALIASES.get(_stem(w)) or "")
    learned = _learned()
    lexical = [sum(w.get(s, 0) * math.log(1 + len(vocab) / df[s]) for s in set(asked) if s in w) for _, w in vocab]
    top = max(lexical, default=0) or 1.0
    scores = []
    for (d, _), lex in zip(vocab, lexical):
        name = d["function"]["name"]
        seen = [learned[s] for s in set(asked) if s in learned]
        # P(tool | word) summed over the request's words that the training questions used
        known = sum(c.get(name, 0) / sum(c.values()) for c in seen) / max(len(seen), 1) if seen else 0.0
        scores.append(lex / top + 2.0 * known)
    best = max(scores, default=0)
    if best < CONFIDENT:
        return defs
    keep = {i for i, sc in sorted(enumerate(scores), key=lambda t: -t[1])[:LIMIT] if sc >= best * RELATIVE}
    keep |= {i for i, (d, _) in enumerate(vocab) if d["function"]["name"] in always}
    keep -= {i for i in keep if "__create_" in vocab[i][0]["function"]["name"]}  # no create intent here: never offer a write
    return [d for i, (d, _) in enumerate(vocab) if i in keep] or defs


def recall(cases: list[tuple[str, list[dict], str]]) -> float:
    """Share of (request, the agent's tool defs, the tool that was right) cases where the right tool is still offered."""
    hit = sum(1 for req, defs, tool in cases if tool in {d["function"]["name"] for d in select_tools(defs, req)})
    return hit / max(len(cases), 1)
