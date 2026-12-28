"""Checks a model-written answer against the tool results it was written from, in code (a millisecond, no model call).

A small model sometimes swaps a name for a number or invents a total. The tools' results are the only source of figures, so a
figure in the answer that is in none of them (and is not a sum or difference of two of them, which a total or a gap may be)
is not backed by anything. `ungrounded` names those figures and any document number the tools never returned.
"""
from __future__ import annotations

import re

_NUMBER = re.compile(r"(?<![\w.#,])-?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?")  # a leading minus is part of the figure; compared by size
_DOC_ID = re.compile(r"\b[A-Z]{2,6}(?:-[A-Za-z]+)*-\d{4}-\d{3,6}\b")
_LINK = re.compile(r"\]\([^)]*\)")
MAX_EVIDENCE_NUMBERS = 300  # pair sums are quadratic: a long ledger is not worth checking exhaustively


def _numbers(text: str) -> list[tuple[float, bool]]:
    """(value, written with decimals) for every figure in `text`."""
    return [(float(m.group(1).replace(",", "") + (m.group(2) or "")), bool(m.group(2))) for m in _NUMBER.finditer(text)]


def ungrounded(reply: str, evidence: list[str], question: str = "") -> list[str]:
    """The figures and document numbers in `reply` that none of the `evidence` texts support (at most five)."""
    reply = _LINK.sub("]", reply)
    pool = "\n".join(evidence)
    bad: list[str] = [i for i in dict.fromkeys(_DOC_ID.findall(reply)) if i not in pool and i not in question]
    have = [v for v, _ in _numbers(pool)] + [v for v, _ in _numbers(question)]
    have = list(dict.fromkeys(have))[:MAX_EVIDENCE_NUMBERS]
    derived = {round(a + b, 2) for i, a in enumerate(have) for b in have[i:]} | {round(abs(a - b), 2) for i, a in enumerate(have) for b in have[i + 1:]}
    for m in _NUMBER.finditer(_DOC_ID.sub("", reply)):
        value = float((m.group(1).replace(",", "")) + (m.group(2) or ""))
        if value < 100 or 1990 <= value <= 2100 and not m.group(2):
            continue  # a small count or a year: said too often in ordinary words to check
        tol = 0.06 if m.group(2) else 0.51
        if any(abs(value - h) <= tol for h in have) or any(abs(value - d) <= tol for d in derived):
            continue
        bad.append(m.group(0))
    return list(dict.fromkeys(bad))[:5]
