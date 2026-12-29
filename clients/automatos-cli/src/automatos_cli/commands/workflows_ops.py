"""PRD-324 Wave 3 (US-304): ``automatos workflows triggers`` and ``signals`` CLI commands."""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Mapping, Optional

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import human_client, validate_uuid
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import OutputMode, emit_data
from automatos_cli.params import load_json_object


def _require_non_empty(value: str, option: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise ConfigError(f"{option} cannot be empty.")
    return cleaned


def _emit_quiet_lines(values: List[str]) -> None:
    if values:
        click.echo("\n".join(values))


@click.group(name="triggers", help="Inspect automated workflow triggers across definitions.")
@common_options
def triggers_group() -> None:
    pass


@triggers_group.command("list", help="List workflow triggers and their current status.")
@common_options
@click.pass_obj
def triggers_list_cmd(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        resp = client.request_json("GET", "/api/workflow-definitions/triggers")
    items = resp.get("triggers") if isinstance(resp, Mapping) and isinstance(resp.get("triggers"), list) else []
    triggers = [t for t in items if isinstance(t, Mapping)]
    if ctx.output_mode == OutputMode.QUIET:
        ids = [str(t.get("definition_id") or t.get("name")) for t in triggers if t.get("definition_id") or t.get("name")]
        _emit_quiet_lines(ids)
        return
    rows = [
        (
            t.get("definition_id"),
            t.get("name"),
            t.get("sort"),
            bool(t.get("on")),
            t.get("source") or "-",
            t.get("event_type") or "-",
            t.get("problem") or "-",
        )
        for t in triggers
    ]
    emit_data(
        {"triggers": items},
        ctx.output_mode,
        raw_payload=resp,
        table_headers=("DEFINITION_ID", "NAME", "SORT", "ON", "SOURCE", "EVENT_TYPE", "PROBLEM"),
        table_rows=rows,
    )


@click.group(name="signals", help="Inspect signal waiters and send workflow signals.")
@common_options
def signals_group() -> None:
    pass


@signals_group.command("list", help="List workflow signal waiters.")
@click.option("--run-id", "run_id", default=None, help="Filter waiters by workflow run UUID.")
@click.option("--event", "event_type", default=None, help="Filter waiters by event type.")
@click.option("--status", "status", default=None, help="Filter waiters by status.")
@common_options
@click.pass_obj
def signals_list_cmd(
    ctx: AppContext,
    run_id: Optional[str],
    event_type: Optional[str],
    status: Optional[str],
) -> None:
    params: Dict[str, Any] = {}
    if run_id is not None:
        params["run_id"] = validate_uuid(run_id, "run ID")
    if event_type:
        params["event_type"] = _require_non_empty(event_type, "--event")
    if status:
        params["status"] = _require_non_empty(status, "--status")
    with human_client(ctx) as client:
        resp = client.request_json("GET", "/api/workflow-signals/waiters", params=params or None)
    items = resp.get("waiters") if isinstance(resp, Mapping) and isinstance(resp.get("waiters"), list) else []
    waiters = [w for w in items if isinstance(w, Mapping)]
    if ctx.output_mode == OutputMode.QUIET:
        _emit_quiet_lines([str(w["id"]) for w in waiters if w.get("id")])
        return
    rows = [
        (
            w.get("id"),
            w.get("run_id"),
            w.get("step_id"),
            w.get("event_type"),
            w.get("correlation_key"),
            w.get("status"),
            w.get("expires_at"),
        )
        for w in waiters
    ]
    emit_data(
        {"waiters": items},
        ctx.output_mode,
        raw_payload=resp,
        table_headers=("ID", "RUN_ID", "STEP_ID", "EVENT_TYPE", "KEY", "STATUS", "EXPIRES_AT"),
        table_rows=rows,
    )


@signals_group.command("send", help="Send a signal to wake a waiting workflow step or buffer it.")
@click.option("--event", "event_type", required=True, help="Signal event type.")
@click.option("--key", "correlation_key", required=True, help="Correlation key matching a waiter.")
@click.option("--payload", "payload_spec", default=None, help="Optional JSON object payload (inline, @file, or '-').")
@click.option("--source", "source", default=None, help="Optional signal source identifier.")
@common_options
@click.pass_obj
def signals_send_cmd(
    ctx: AppContext,
    event_type: str,
    correlation_key: str,
    payload_spec: Optional[str],
    source: Optional[str],
) -> None:
    body: Dict[str, Any] = {
        "event_type": _require_non_empty(event_type, "--event"),
        "correlation_key": _require_non_empty(correlation_key, "--key"),
    }
    if payload_spec is not None:
        body["payload"] = load_json_object(payload_spec, sys.stdin, option="--payload")
    if source is not None:
        body["source"] = _require_non_empty(source, "--source")
    with human_client(ctx) as client:
        resp = client.request_json("POST", "/api/workflow-signals/send", json_body=body)
    data = dict(resp) if isinstance(resp, Mapping) else {}
    if ctx.output_mode == OutputMode.QUIET:
        if data.get("run_id"):
            click.echo(str(data["run_id"]))
        return
    rows = [(k, v) for k, v in data.items()]
    emit_data(data, ctx.output_mode, raw_payload=resp, table_headers=("FIELD", "VALUE"), table_rows=rows)


__all__ = ["signals_group", "triggers_group"]
