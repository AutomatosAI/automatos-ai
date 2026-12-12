"""Universal action discovery and execution commands: ``find``, ``actions``, ``call`` (PRD-302 US-302-03)."""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.context import AppContext
from automatos_cli.errors import ActionError
from automatos_cli.exit_codes import ExitCode
from automatos_cli.output import OutputMode, emit_data, emit_tool_result, emit_waiting
from automatos_cli.params import parse_call_params


def _tool_kind(tool: Mapping[str, Any]) -> str:
    ann = tool.get("annotations") or {}
    if ann.get("destructiveHint"):
        return "destructive"
    if ann.get("readOnlyHint"):
        return "read"
    return "write"


def _first_line(text: Optional[str]) -> str:
    lines = (text or "").splitlines()
    return lines[0] if lines else ""


def _matches_category(name: str, category: str) -> bool:
    lowered = name.lower()
    return lowered.startswith(category) or lowered.startswith(f"platform_{category}")


def _filter_tools(
    tools: List[Dict[str, Any]], *, read_only: bool, category: Optional[str],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    cat = (category or "").strip().lower()
    for tool in tools:
        if read_only and _tool_kind(tool) != "read":
            continue
        name = str(tool.get("name") or "")
        if cat and not _matches_category(name, cat):
            continue
        out.append(tool)
    return out


def _describe_rows(match: Mapping[str, Any]) -> List[Tuple[str, str, str, str]]:
    schema = match.get("inputSchema") or {}
    props = schema.get("properties") or {}
    req = set(schema.get("required") or ())
    return [
        (k, str(v.get("type") or "any"), "yes" if k in req else "no", str(v.get("description") or ""))
        for k, v in props.items() if isinstance(v, Mapping)
    ]


@click.command("find", help="Search all actions this server key may call.")
@common_options
@click.argument("query")
@click.option("--limit", type=click.IntRange(1, 25), default=None, help="Maximum matches to return (1–25).")
@click.pass_obj
def find_cmd(ctx: AppContext, query: str, limit: Optional[int]) -> None:
    allow_trunc = ctx.output_mode == OutputMode.RAW
    with ctx.make_client() as client:
        res = client.find_action(query, limit=limit, allow_truncated=allow_trunc)
    if ctx.output_mode == OutputMode.TABLE and isinstance(res.data, Mapping):
        matches = res.data.get("matches") or []
        rows = [
            (m.get("action", ""), m.get("description", ""), ",".join((m.get("params") or {}).get("required") or []))
            for m in matches if isinstance(m, Mapping)
        ]
        emit_data(res.data, ctx.output_mode, table_headers=("ACTION", "DESCRIPTION", "REQUIRED"), table_rows=rows)
        return
    emit_tool_result(res, ctx.output_mode)


@click.group("actions", help="Inspect actions callable by the active server key.")
def actions_group() -> None:
    pass


@actions_group.command("list", help="List every action and route tool callable by this key.")
@common_options
@click.option("--read-only", is_flag=True, help="Show only read-only actions.")
@click.option("--category", default=None, help="Filter by action name or platform_<prefix>.")
@click.pass_obj
def actions_list(ctx: AppContext, read_only: bool, category: Optional[str]) -> None:
    with ctx.make_client() as client:
        tools = _filter_tools(client.list_tools(all_tools=True), read_only=read_only, category=category)
    rows = [(t.get("name", ""), _tool_kind(t), _first_line(t.get("description"))) for t in tools]
    emit_data(tools, ctx.output_mode, table_headers=("ACTION", "KIND", "DESCRIPTION"), table_rows=rows)


@actions_group.command("describe", help="Show the full JSON Schema and description for one action.")
@common_options
@click.argument("action")
@click.pass_obj
def actions_describe(ctx: AppContext, action: str) -> None:
    with ctx.make_client() as client:
        tools = client.list_tools(all_tools=True)
    match = next((t for t in tools if t.get("name") == action), None)
    if match is None:
        raise ActionError(f"Action '{action}' is not available to this server key.")
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"{match['name']} ({_tool_kind(match)})")
        if match.get("description"):
            click.echo(f"{match['description']}\n")
        emit_data(
            match, ctx.output_mode,
            table_headers=("PARAM", "TYPE", "REQUIRED", "DESCRIPTION"),
            table_rows=_describe_rows(match),
        )
        return
    emit_data(match, ctx.output_mode)


@click.command("call", help="Execute any offered Automatos action or route tool by name.")
@common_options
@click.argument("action")
@click.option("-p", "--param", "params", multiple=True, help="Parameter as key=value or key:=<json> (repeatable).")
@click.option("--input", "input_spec", default=None, help="JSON object payload, @file.json, or '-' for stdin.")
@click.pass_obj
def call_cmd(ctx: AppContext, action: str, params: Tuple[str, ...], input_spec: Optional[str]) -> None:
    parsed = parse_call_params(params, input_spec, stdin=sys.stdin)
    allow_trunc = ctx.output_mode == OutputMode.RAW
    default_timeout = 120.0 if action == "chat_with_agent" else 30.0
    with ctx.make_client(default_timeout=default_timeout) as client:
        res = client.run_action(action, parsed, allow_truncated=allow_trunc)
    if res.waiting is not None:
        emit_waiting(res.waiting, ctx.output_mode, raw_rpc=res.raw_rpc)
        raise SystemExit(int(ExitCode.WAITING_APPROVAL))
    emit_tool_result(res, ctx.output_mode)


__all__ = ["actions_group", "call_cmd", "find_cmd"]
