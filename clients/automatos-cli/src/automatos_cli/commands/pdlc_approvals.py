"""``automatos pdlc approval-policy`` & ``github-link`` commands (PRD-321/PRD-322)."""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import emit_kv_table, human_client
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import emit_data

_POLICIES = ("separate", "separate_when_sensitive", "flexible")
_GH_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _validate_github_login(raw: str) -> str:
    cleaned = (raw or "").strip().lstrip("@")
    if not cleaned or "--" in cleaned or not _GH_LOGIN_RE.fullmatch(cleaned):
        safe_raw = _CTRL_RE.sub("", raw or "")[:64]
        raise ConfigError(
            f"Invalid GitHub login '{safe_raw}': expected 1-39 alphanumeric characters or single hyphens."
        )
    return cleaned


def _emit_github_link(ctx: AppContext, data: Any) -> None:
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    link = data.get("link") if isinstance(data.get("link"), dict) else {}
    rows = [
        ("linked", data.get("linked")),
        ("github_login", link.get("github_login") or "-"),
        ("github_user_id", link.get("github_user_id") if link.get("github_user_id") is not None else "-"),
        ("verified_at", link.get("verified_at") or "-"),
        ("created_at", link.get("created_at") or "-"),
    ]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@click.group("approval-policy", help="Read or update the workspace PDLC approval policy (human auth).")
def approval_policy_group() -> None:
    pass


@approval_policy_group.command("get", help="Show the active workspace PDLC approval policy and rules.")
@common_options
@click.pass_obj
def approval_policy_get(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/approval-policy")
    emit_kv_table(ctx, data)


@approval_policy_group.command("set", help="Update the workspace PDLC approval policy (workspace admin only).")
@common_options
@click.argument("policy", type=click.Choice(_POLICIES, case_sensitive=False))
@click.pass_obj
def approval_policy_set(ctx: AppContext, policy: str) -> None:
    with human_client(ctx) as client:
        data = client.request_json("PUT", "/api/v1/pdlc/approval-policy", json_body={"policy": policy.lower()})
    emit_kv_table(ctx, data)


@click.group("github-link", help="Inspect or manage your own GitHub username link for PDLC approvals (human auth).")
def github_link_group() -> None:
    pass


@github_link_group.command("get", help="Show your linked GitHub login in the active workspace.")
@common_options
@click.pass_obj
def github_link_get(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/github-link")
    _emit_github_link(ctx, data)


@github_link_group.command("set", help="Link or update your own GitHub login in the active workspace.")
@common_options
@click.argument("github_login")
@click.option("--github-user-id", type=click.IntRange(min=1), default=None, help="Optional numeric GitHub user ID.")
@click.pass_obj
def github_link_set(ctx: AppContext, github_login: str, github_user_id: Optional[int]) -> None:
    body: Dict[str, Any] = {"github_login": _validate_github_login(github_login)}
    if github_user_id is not None:
        body["github_user_id"] = github_user_id
    with human_client(ctx) as client:
        data = client.request_json("PUT", "/api/v1/pdlc/github-link", json_body=body)
    _emit_github_link(ctx, data)


@github_link_group.command("delete", help="Remove your linked GitHub login from the active workspace.")
@common_options
@click.pass_obj
def github_link_delete(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        data = client.request_json("DELETE", "/api/v1/pdlc/github-link")
    emit_kv_table(ctx, data)


__all__ = ["approval_policy_group", "github_link_group"]
