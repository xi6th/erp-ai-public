"""One API token per ERP site.

A site proves who it is with its own bearer token, so one site's token can be revoked without touching the others,
and the service knows which site a request, a tool answer and a memory belong to. Tokens are stored only as hashes
(`sites.json` in the agent state directory), so a copy of the file reveals no usable token; the token itself is
shown once, when it is created.

    python -m agent.sites add erp.localhost       create (or rotate) the token for a site and print it once
    python -m agent.sites list                    sites and when their tokens were made
    python -m agent.sites revoke erp.localhost    stop accepting a site's token

Site ids are the site's host name (lowercase letters, digits, dots, dashes). The older shared AGENT_API_TOKEN keeps
working as the site "default" so existing callers do not break; remove it from the environment to retire it.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
from pathlib import Path

SITE_ID = re.compile(r"^[a-z0-9]([a-z0-9.-]{0,98}[a-z0-9])?$")
TOKEN_PREFIX = "erpai_"
LEGACY_SITE = "default"
_LOCK = threading.Lock()


def state_dir() -> Path:
    from .tools import Context

    return Context.default().state_dir


def _file() -> Path:
    return state_dir() / "sites.json"


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _load() -> dict[str, dict]:
    try:
        data = json.loads(_file().read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(data: dict[str, dict]) -> None:
    path = _file()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".sites-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def valid_id(site: str) -> bool:
    return bool(SITE_ID.match(site or ""))


def add(site: str) -> str:
    """Create the site's token (replacing an earlier one) and return it. It is not recoverable afterwards."""
    if not valid_id(site):
        raise ValueError("A site id is a host name: lowercase letters, digits, dots and dashes.")
    if site == LEGACY_SITE:
        raise ValueError(f"'{LEGACY_SITE}' is reserved for the shared AGENT_API_TOKEN.")
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    with _LOCK:
        data = _load()
        data[site] = {"hash": _hash(token), "created": int(time.time())}
        _save(data)
    return token


def revoke(site: str) -> bool:
    with _LOCK:
        data = _load()
        if site not in data:
            return False
        del data[site]
        _save(data)
    return True


def listing() -> list[dict]:
    return [{"site": s, "created": v.get("created", 0)} for s, v in sorted(_load().items())]


def lookup(token: str) -> str | None:
    """The site a token belongs to, or None. Compares every stored hash in constant time."""
    if not token:
        return None
    given = _hash(token)
    found = None
    for site, v in _load().items():
        if hmac.compare_digest(given, str(v.get("hash", ""))):
            found = site
    return found


def any_configured() -> bool:
    return bool(_load())


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else ""
    try:
        if cmd == "add" and len(argv) == 2:
            token = add(argv[1].strip().lower())
            print(f"Token for {argv[1]} (shown once; paste it into ERPAI Settings on that site):\n{token}")
            return 0
        if cmd == "revoke" and len(argv) == 2:
            ok = revoke(argv[1].strip().lower())
            print("Revoked." if ok else "No such site.")
            return 0 if ok else 1
        if cmd == "list" and len(argv) == 1:
            for row in listing():
                print(f"{row['site']}\tcreated {time.strftime('%Y-%m-%d %H:%M', time.localtime(row['created']))}")
            return 0
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
