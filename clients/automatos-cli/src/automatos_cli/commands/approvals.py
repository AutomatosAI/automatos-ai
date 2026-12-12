"""``automatos approvals`` commands: list, get, wait (PRD-302 US-302-06, D7)."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.context import AppContext
from automatos_cli.output import OutputMode, emit_data, emit_tool_result
from automatos_cli.waiting import (
    DEFAULT_WAIT_INTERVAL,
    DEFAULT_WAIT_TIMEOUT,
    emit_wait_outcome,
    ensure_can_wait,
    validate_wait_options,
    wait_for_approval,
)

STATUS_CHOICES = click.Choice(
    ["pending", "approved", "denied", "expired", "revoked", "all"], case_sensitive=False,
)


def _approval_rows(data: Any) -> Tuple[Tuple[str, ...], list[Tuple[Any, ...]]]:
    items = data.get("approvals", []) if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
    rows = [
        (a.get("id", ""), a.get("status", ""), a.get("action", ""), a.get("yours", ""), a.get("asked_at", ""))
        for a in items if isinstance(a, Mapping)
    ]
    return ("ID", "STATUS", "ACTION", "YOURS", "ASKED_AT"), rows


@click.group("approvals", help="Inspect and wait on human-in-the-loop approvals (read/wait only).")
def approvals_group() -> None:
    pass


@approvals_group.command("list", help="List workspace approvals (newest first).")
@common_options
@click.option("--status", type=STATUS_CHOICES, default=None, help="Filter by approval status.")
@click.option("--mine", is_flag=True, help="Show only approvals raised by this server key.")
@click.option("--limit", type=click.IntRange(1, 50), default=None, help="Maximum approvals to return (1-50).")
@click.pass_obj
def approvals_list(ctx: AppContext, status: Optional[str], mine: bool, limit: Optional[int]) -> None:
    params: dict[str, Any] = {}
    if status is not None:
        params["status"] = status.lower()
    if mine:
        params["mine"] = True
    if limit is not None:
        params["limit"] = limit
    with ctx.make_client() as client:
        res = client.call_tool("list_approvals", params, allow_truncated=ctx.output_mode == OutputMode.RAW)
    if ctx.output_mode == OutputMode.TABLE:
        headers, rows = _approval_rows(res.data)
        emit_data(res.data, ctx.output_mode, table_headers=headers, table_rows=rows)
        return
    emit_tool_result(res, ctx.output_mode)


@approvals_group.command("get", help="Read one approval and its outcome (if raised by this key).")
@common_options
@click.argument("approval_id", type=click.IntRange(min=1))
@click.pass_obj
def approvals_get(ctx: AppContext, approval_id: int) -> None:
    allow_trunc = ctx.output_mode == OutputMode.RAW
    with ctx.make_client() as client:
        res = client.call_tool("get_approval", {"approval_id": approval_id}, allow_truncated=allow_trunc)
    emit_tool_result(res, ctx.output_mode)


@approvals_group.command(
    "wait",
    help=(
        "Poll an approval until decided in Studio and its outcome is recorded "
        "(note: READS_THAT_WAIT actions return the approval summary, not file text)."
    ),
)
@common_options
@click.argument("approval_id", type=click.IntRange(min=1))
@click.option(
    "--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT, show_default=True,
    help="Total seconds to wait for a decision (note: --timeout sets per-request HTTP timeout).",
)
@click.option(
    "--interval", "--wait-interval", "interval", type=float, default=DEFAULT_WAIT_INTERVAL, show_default=True,
    help="Initial poll interval in seconds.",
)
@click.pass_obj
def approvals_wait(ctx: AppContext, approval_id: int, wait_timeout: float, interval: float) -> None:
    validate_wait_options(wait_timeout, interval)
    with ctx.make_client() as client:
        ensure_can_wait(client)
        view, raw_rpc, code, note = wait_for_approval(
            client, approval_id, timeout=wait_timeout, interval=interval,
        )
    emit_wait_outcome(view, raw_rpc, code, note, ctx.output_mode, secret=ctx.active_secret)


__all__ = ["approvals_group"]
