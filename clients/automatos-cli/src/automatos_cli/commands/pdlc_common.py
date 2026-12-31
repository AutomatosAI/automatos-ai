"""Shared human-auth client, input validators, and render helpers for ``automatos pdlc`` (PRD-321)."""
from __future__ import annotations

import os
import re
import uuid
from typing import Any, List, Optional, Tuple

from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import emit_data
from automatos_cli.rest_client import HumanApiClient
from automatos_cli.session import resolve_human_connection

_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_UUID_CANONICAL_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def human_client(ctx: AppContext) -> HumanApiClient:
    """Build a human-authenticated ``HumanApiClient`` (never accepting ``ak_srv_`` server keys)."""
    environ = ctx.env if ctx.env is not None else os.environ
    conn = resolve_human_connection(
        url_flag=ctx.url,
        profile_flag=ctx.profile,
        timeout_flag=ctx.timeout,
        allow_insecure_http_flag=ctx.allow_insecure_http,
        config_path=ctx.config_path,
        env=environ,
    )
    if conn.session_token:
        ctx.active_secret = conn.session_token
    return HumanApiClient(
        conn.base_url,
        conn.session_token,
        workspace_id=conn.workspace_id,
        timeout=conn.timeout,
        allow_insecure_http=conn.allow_insecure_http,
        verbose=ctx.verbose,
        transport=ctx.transport,
    )


def validate_uuid(raw: str, label: str) -> str:
    """Strictly validate a UUID argument (rejecting path traversal or non-UUID strings)."""
    cleaned = (raw or "").strip()
    if not cleaned or not _UUID_CANONICAL_RE.fullmatch(cleaned):
        raise ConfigError(f"Invalid {label} '{raw}': expected a canonical UUID (xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx).")
    try:
        return str(uuid.UUID(cleaned))
    except ValueError as exc:
        raise ConfigError(f"Invalid {label} '{raw}': expected a valid UUID.") from exc


def validate_digest(raw: str) -> str:
    """Strictly validate an OCI SHA-256 artifact digest (``^sha256:[0-9a-f]{64}$``)."""
    cleaned = (raw or "").strip()
    if not _DIGEST_RE.fullmatch(cleaned):
        raise ConfigError(f"Invalid digest '{raw}': expected sha256:<64 lowercase hex characters>.")
    return cleaned


def validate_commit_sha(raw: str) -> str:
    """Strictly validate a full 40-character lowercase hexadecimal Git commit SHA."""
    cleaned = (raw or "").strip()
    if not _COMMIT_SHA_RE.fullmatch(cleaned):
        raise ConfigError(f"Invalid commit SHA '{raw}': expected 40 lowercase hex characters.")
    return cleaned


def validate_repo_slug(raw: str) -> str:
    """Strictly validate a GitHub repository slug (``owner/repo`` without traversal)."""
    cleaned = (raw or "").strip()
    if not cleaned or ".." in cleaned or not _REPO_SLUG_RE.fullmatch(cleaned):
        raise ConfigError(f"Invalid repository '{raw}': expected 'owner/repo'.")
    owner, name = cleaned.split("/", 1)
    if owner in (".", "..") or name in (".", ".."):
        raise ConfigError(f"Invalid repository '{raw}': expected 'owner/repo'.")
    return cleaned


def short_digest(digest: Optional[str]) -> str:
    """Format an image digest concisely for terminal tables."""
    if not digest:
        return "-"
    return f"{digest[:19]}…" if len(digest) > 22 else digest


def emit_kv_table(ctx: AppContext, data: Any) -> None:
    """Emit a flat mapping as a FIELD/VALUE table or raw JSON."""
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    rows: List[Tuple[Any, Any]] = [(k, v) for k, v in data.items()]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


def emit_change_proof(ctx: AppContext, data: Any) -> None:
    """Emit a unified Change Proof record as a compact summary table or full JSON."""
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    words = data.get("in_words") if isinstance(data.get("in_words"), dict) else {}
    risk = data.get("risk") if isinstance(data.get("risk"), dict) else {}
    check = data.get("check") if isinstance(data.get("check"), dict) else {}
    gh = data.get("github_check") if isinstance(data.get("github_check"), dict) else {}
    releases = data.get("releases") if isinstance(data.get("releases"), list) else []
    incidents = data.get("incidents") if isinstance(data.get("incidents"), list) else []
    rows = [
        ("run_id", data.get("run_id")),
        ("what", words.get("what")),
        ("verdict", words.get("headline")),
        ("why", words.get("why")),
        ("workflow_kind", data.get("workflow_kind")),
        ("state", data.get("state")),
        ("outcome", data.get("outcome")),
        ("repo", data.get("repo")),
        ("pull", data.get("pull")),
        ("commit", data.get("commit")),
        ("branch", data.get("branch")),
        ("pr_url", data.get("pr_url")),
        ("risk_tier", risk.get("tier")),
        ("check_outcome", check.get("outcome")),
        ("github_check_posted", gh.get("posted")),
        ("releases", len(releases)),
        ("incidents", len(incidents)),
    ]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


__all__ = [
    "emit_change_proof",
    "emit_kv_table",
    "human_client",
    "short_digest",
    "validate_commit_sha",
    "validate_digest",
    "validate_repo_slug",
    "validate_uuid",
]
