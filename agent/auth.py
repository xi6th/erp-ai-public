"""One bearer-token rule for every endpoint that spends compute or reads data on behalf of a caller.

AGENT_API_TOKEN set  -> the request needs `Authorization: Bearer <token>`, else 401.
AGENT_API_TOKEN unset -> open. Right for local use and tests; NOT for anything reachable from the internet.

Used by POST /agent (router.py), POST /analyze/excel and /analyze/pdf, and /v1/* (api.py). /health, /ask and
/ask/stream are deliberately left as they were.
"""
from __future__ import annotations

import hmac
import os

from fastapi import Header, HTTPException


def require_token(authorization: str | None = Header(default=None)) -> None:
    token = os.environ.get("AGENT_API_TOKEN", "")
    if not token:
        return
    scheme, _, supplied = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied.strip().encode(), token.encode()):
        raise HTTPException(401, "A valid bearer token is required.", headers={"WWW-Authenticate": "Bearer"})


def require_site(authorization: str | None = Header(default=None)) -> str:
    """The id of the ERP site making this request (POST /agent, /agent/tool_result).

    A per-site token (agent/sites.py) names its site. The shared AGENT_API_TOKEN is still accepted, as the site
    "default". Open (site "default") only when neither a shared token nor any site token is configured: local use.
    """
    from . import sites

    scheme, _, supplied = (authorization or "").partition(" ")
    supplied = supplied.strip() if scheme.lower() == "bearer" else ""
    site = sites.lookup(supplied)
    if site:
        return site
    shared = os.environ.get("AGENT_API_TOKEN", "")
    if shared and supplied and hmac.compare_digest(supplied.encode(), shared.encode()):
        return sites.LEGACY_SITE
    if not shared and not sites.any_configured():
        return sites.LEGACY_SITE
    raise HTTPException(401, "A valid bearer token is required.", headers={"WWW-Authenticate": "Bearer"})
