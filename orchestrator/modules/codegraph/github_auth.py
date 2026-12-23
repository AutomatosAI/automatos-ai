"""Which GitHub token reads a repository for a workspace.

- The workspace's own GitHub App (its ``github_app`` credential), when the repository is on the
  App's host: a token that lasts an hour and reads that one repository.
- Else, for the install's own workspace only (``install_credentials.install_workspace_id``) and only
  for github.com, the install's token: its GitHub App's (``GITHUB_APP_*``) when configured, else the
  personal access token (``GITHUB``).
- Else none, and the repository is read as anyone can read it.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from core.llm.install_credentials import is_install_workspace
from services.native_github import find_workspace_github_app, mint_read_only_clone_token

logger = logging.getLogger(__name__)

GITHUB_HOST = "github.com"

# installation_id -> (token, expiry_epoch). Installation tokens last ~1h; we
# cache with a safety margin and re-mint on miss.
_TOKEN_CACHE: Dict[str, Tuple[str, float]] = {}


async def resolve_github_token(workspace_id: Any, repo_url: str) -> Optional[str]:
    """The token ``workspace_id`` may read ``repo_url`` with, or None. Never raises."""
    token = await _workspace_app_token(workspace_id, repo_url)
    if token:
        return token
    if (urlparse(repo_url).hostname or "").lower() == GITHUB_HOST and is_install_workspace(workspace_id):
        return await _install_token()
    return None


async def _workspace_app_token(workspace_id: Any, repo_url: str) -> Optional[str]:
    """A read token for ``repo_url`` from the workspace's own GitHub App; None when it has no App, the
    App is for another host, or GitHub gives none."""
    from core.database.database import SessionLocal

    db = SessionLocal()  # its own: minting commits an audit row
    try:
        found = await asyncio.to_thread(find_workspace_github_app, db, workspace_id)
        if found is None:
            return None
        credential, fields = found
        return await mint_read_only_clone_token(db, credential, fields, repo_url=repo_url, workspace_id=workspace_id)
    except Exception:
        logger.exception("The workspace's GitHub App gave no token for this repository")
        return None
    finally:
        db.close()


async def _install_token() -> Optional[str]:
    """The install's own token: a GitHub App installation token when the App is configured, else the
    personal access token. Never raises."""
    from config import Config
    cfg = Config()
    app_id = getattr(cfg, "GITHUB_APP_ID", "") or ""
    private_key = getattr(cfg, "GITHUB_APP_PRIVATE_KEY", "") or ""
    installation_id = getattr(cfg, "GITHUB_APP_INSTALLATION_ID", "") or ""
    pat = cfg.GITHUB_PAT or None

    if not (app_id and private_key and installation_id):
        return pat

    try:
        token = await _installation_token(app_id, private_key, installation_id)
        return token or pat
    except Exception as exc:  # noqa: BLE001 — any failure falls back to PAT
        logger.warning("GitHub App token mint failed (%s) — using PAT", exc)
        return pat


async def _installation_token(
    app_id: str, private_key: str, installation_id: str
) -> Optional[str]:
    cached = _TOKEN_CACHE.get(installation_id)
    if cached and cached[1] - 60 > time.time():
        return cached[0]

    import httpx
    from core.credentials.drivers.github_app import build_app_jwt

    app_jwt = build_app_jwt(app_id, private_key, ttl_seconds=540)
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.post(
            f"https://api.github.com/app/installations/{installation_id}/access_tokens",
            headers={
                "Authorization": f"Bearer {app_jwt}",
                "Accept": "application/vnd.github+json",
            },
        )
        resp.raise_for_status()
        data = resp.json()

    token = data.get("token")
    if token:
        # Cache ~50 minutes regardless of the (later) GitHub expiry.
        _TOKEN_CACHE[installation_id] = (token, time.time() + 3000)
    return token
