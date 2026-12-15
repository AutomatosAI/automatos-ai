"""``automatos alerts`` — human-authenticated workspace alert history commands (PRD-309 Wave 4)."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import click

from automatos_cli.commands.options import common_options
from automatos_cli.context import AppContext
from automatos_cli.output import emit_data
from automatos_cli.rest_client import HumanApiClient
from automatos_cli.session import resolve_human_connection


def _human_client(ctx: AppContext) -> HumanApiClient:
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


@click.group(help="Inspect workspace threshold and infrastructure alerts (human auth).")
def alerts_group() -> None:
    pass


@alerts_group.command("list", help="List workspace-scoped firing or resolved alerts.")
@common_options
@click.option("--status", "status_filter", default=None, type=click.Choice(["firing", "resolved"]), help="Filter by status.")
@click.option(
    "--severity",
    default=None,
    type=click.Choice(["critical", "warning", "warn", "info"]),
    help="Filter by severity.",
)
@click.option("--limit", type=click.IntRange(1, 200), default=50, show_default=True, help="Maximum alerts to return.")
@click.pass_obj
def alerts_list(
    ctx: AppContext,
    status_filter: Optional[str],
    severity: Optional[str],
    limit: int,
) -> None:
    params: Dict[str, Any] = {"limit": limit}
    if status_filter:
        params["status"] = status_filter
    if severity:
        params["severity"] = severity
    with _human_client(ctx) as client:
        data = client.request_json("GET", "/api/workspaces/current/alerts", params=params)
    items: List[Dict[str, Any]] = list(data.get("alerts") or []) if isinstance(data, dict) else []
    rows = [
        (a.get("id"), a.get("alertname"), a.get("status"), a.get("severity"), a.get("service") or "-", a.get("starts_at") or "-")
        for a in items
    ]
    emit_data(data, ctx.output_mode, table_headers=("ID", "ALERT", "STATUS", "SEVERITY", "SERVICE", "STARTED"), table_rows=rows)


__all__ = ["alerts_group"]
