"""The service's copy of one site's structure (DocType -> module, child/single/custom, field count), pushed by the site.

It holds names and counts only. The site stays the source of truth: every tool still reads the live schema there.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def _file(state_dir: Path) -> Path:
    return state_dir / "structure.json"


def load(state_dir: Path) -> dict:
    try:
        data = json.loads(_file(state_dir).read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save(state_dir: Path, fingerprint: str, doctypes: dict) -> bool:
    """Store the map; True when it differs from the one held before."""
    if load(state_dir).get("fingerprint") == fingerprint:
        return False
    state_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=state_dir, prefix=".structure-")
    with os.fdopen(fd, "w") as f:
        json.dump({"fingerprint": fingerprint, "doctypes": doctypes}, f)
    os.replace(tmp, _file(state_dir))
    return True


# Frappe module name -> the specialist that covers it. A DocType in any other module is left to the model.
MODULE_AGENT = {"Accounts": "accounts", "Selling": "selling", "Buying": "buying", "Stock": "stock", "HR": "hr", "Projects": "projects", "CRM": "crm"}


def _norm(text: str) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in text.lower()).split())


def doctype_in(task: str, doctypes: dict) -> tuple[str, str] | None:
    """(DocType, specialist id) for the longest site DocType named as whole words in the task, when that DocType belongs to a module a specialist covers.

    Child tables and singles are skipped. Only names and modules are used: the map's row counts never answer a question, because an answer must pass the
    asking user's permissions on the site, and a count read from here would not."""
    padded = f" {_norm(task)} "
    best: tuple[str, str] | None = None
    for name, info in doctypes.items():
        agent = MODULE_AGENT.get(info.get("module", ""))
        if not agent or info.get("child") or info.get("single"):
            continue
        key = _norm(name)
        if f" {key} " in padded or f" {key}s " in padded:
            if best is None or len(name) > len(best[0]):
                best = (name, agent)
    return best
