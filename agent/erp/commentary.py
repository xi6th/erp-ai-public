"""The human part of an answer that is otherwise a table.

`render.finalize` words a tool result in code, so the figures are exact but the reply reads like a report export. This adds two or three
sentences above the table, written by the model at a livelier temperature: what stands out, a direct answer to what was asked, and one
follow-up it could do next. The table underneath is still the code-written one, and the sentences are checked against it
(verify.ungrounded): a figure the data does not support drops the sentences, never the table. Any failure leaves the plain answer.
"""
from __future__ import annotations

import os
import re

from ..client import ChatClient

TEMPERATURE = 0.7
MAX_DATA = 3500
MAX_CHARS = 700
UNSEEN = ("address", "notes", "duplicate", "missing", "incomplete", "inconsistent", "unusual", "typo", "error", "outlier", "anomal", "suspicious")  # claims about data quality
WRITES = re.compile(r"(create|submit|cancel|delete|update|amend|reconcile|post)_", re.I)

SYSTEM = (
    "You are the voice of an ERP assistant, talking to a colleague. A tool has returned figures, and they are shown to the user as a table "
    "right under your words. Write only the part that goes ABOVE the table.\n"
    "- Two or three short sentences, warm and direct, like a sharp finance colleague, not a report.\n"
    "- First answer what the user actually asked, in plain words (a question like 'is this everything?' gets a yes/no and the scope: the "
    "period and the companies the data covers).\n"
    "- Then point out what stands out: the biggest or smallest item, a concentration in one name, something odd. Name it.\n"
    "- Say only what can be read straight off the data: a count, the largest or smallest, a share, a name. Use only numbers, names and dates that appear in it, "
    "copied exactly with their currency. Never do your own arithmetic, never guess a cause.\n"
    "- Never comment on the quality, format or completeness of the data (addresses, notes, duplicates, missing values, 'unusual' entries): you cannot see that.\n"
    "- The first line of the data already states the headline figure: do not repeat it, and do not restate the table.\n"
    "- End with one specific follow-up you can do next, as a short question.\n"
    "- Plain text only: no table, no heading, no bullet list. Answer in the language the user wrote in."
)


def _creative(turn):
    """The same model server at a higher temperature (the tool-calling turns stay at 0.2)."""
    base = getattr(turn, "__self__", None)
    if not isinstance(base, ChatClient):
        return turn
    c = ChatClient(base.base_url, base.model, base.api_key, base.timeout, TEMPERATURE)
    c.should_stop = base.should_stop
    return c.turn


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^\s*(above the table|intro)\s*:\s*", "", text, flags=re.I)
    if len(text) > MAX_CHARS:
        cut = text[:MAX_CHARS]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        text = cut[: end + 1] if end > 120 else ""
    return text.strip()


def commentary(turn, task: str, table: str, evidence: list[str]) -> str | None:
    """Sentences to put above `table`, or None when there are none worth showing."""
    if os.environ.get("AGENT_COMMENTARY", "1") == "0" or not task.strip():
        return None
    from .verify import ungrounded

    system = SYSTEM + ("\n\n/no_think" if os.environ.get("AGENT_NO_THINK") == "1" else "")
    user = f"The user asked: {task.strip()[:600]}\n\nThe data (shown as a table below your words):\n{table[:MAX_DATA]}"
    res = _creative(turn)([{"role": "system", "content": system}, {"role": "user", "content": user}], [], None)
    if res.status != 200 or res.tool_calls:
        return None
    text = _clean(res.content)
    if not text or "|" in text or "\n#" in text or ungrounded(text, [table, *evidence], task):
        return None
    pool = "\n".join([table, *evidence, task]).lower()
    if any(w in text.lower() and w not in pool for w in UNSEEN):
        return None
    return text
