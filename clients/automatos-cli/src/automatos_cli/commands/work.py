"""``automatos agents``, ``playbooks``, and ``missions`` curated commands (PRD-302 US-302-08)."""
from __future__ import annotations

import sys
from typing import Any, Dict, Mapping, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.context import AppContext
from automatos_cli.params import parse_call_params
from automatos_cli.waiting import DEFAULT_WAIT_INTERVAL, DEFAULT_WAIT_TIMEOUT, run_and_emit


def _drop_none(raw: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in raw.items() if v is not None}


def _id_or_name(ref: str, id_key: str, name_key: str) -> Dict[str, Any]:
    return {id_key: int(ref)} if (ref.isascii() and ref.isdigit()) else {name_key: ref}


def _agent_rows(data: Any) -> Tuple[Tuple[str, ...], list[Tuple[Any, ...]]]:
    items = data.get("agents", []) if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
    rows = [
        (a.get("id", ""), a.get("name", ""), a.get("type", ""), a.get("status", ""), a.get("runtime", ""))
        for a in items if isinstance(a, Mapping)
    ]
    return ("ID", "NAME", "TYPE", "STATUS", "RUNTIME"), rows


def _playbook_rows(data: Any) -> Tuple[Tuple[str, ...], list[Tuple[Any, ...]]]:
    items = data.get("playbooks", []) if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
    rows = [(p.get("id", ""), p.get("name", ""), p.get("status", "")) for p in items if isinstance(p, Mapping)]
    return ("ID", "NAME", "STATUS"), rows


def _mission_rows(data: Any) -> Tuple[Tuple[str, ...], list[Tuple[Any, ...]]]:
    items = data.get("missions", []) if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
    rows = [(m.get("id", ""), m.get("state", ""), m.get("goal", "")) for m in items if isinstance(m, Mapping)]
    return ("ID", "STATE", "GOAL"), rows


@click.group("agents", help="Inspect workspace agents and fleet status.")
def agents_group() -> None:
    pass


@agents_group.command("list", help="List workspace agents.")
@common_options
@click.option("--status", "status_filter", default=None, help="Filter by agent status.")
@click.option("--model-state", default=None, help="Filter by model state.")
@click.pass_obj
def agents_list(ctx: AppContext, status_filter: Optional[str], model_state: Optional[str]) -> None:
    params = _drop_none({"status_filter": status_filter, "model_state": model_state})
    run_and_emit(ctx, "platform_list_agents", params, table_renderer=_agent_rows)


@agents_group.command("get", help="Get details for one agent by numeric id or name.")
@common_options
@click.argument("agent_ref")
@click.option(
    "--include", "includes", multiple=True,
    type=click.Choice(["persona", "plugins"], case_sensitive=False),
    help="Extra sections to include (repeatable: persona, plugins).",
)
@click.pass_obj
def agents_get(ctx: AppContext, agent_ref: str, includes: Tuple[str, ...]) -> None:
    params = _drop_none({
        **_id_or_name(agent_ref, "agent_id", "agent_name"),
        "include": [s.lower() for s in includes] if includes else None,
    })
    run_and_emit(ctx, "platform_get_agent", params)


@agents_group.command("status", help="Show workspace agent fleet status.")
@common_options
@click.pass_obj
def agents_status(ctx: AppContext) -> None:
    run_and_emit(ctx, "platform_fleet_status", {})


@click.group("playbooks", help="Inspect and execute workspace Playbooks.")
def playbooks_group() -> None:
    pass


@playbooks_group.command("list", help="List workspace Playbooks.")
@common_options
@click.option("--status", "status_filter", default=None, help="Filter by status.")
@click.option("--search", default=None, help="Search query.")
@click.option("--limit", type=int, default=None, help="Maximum Playbooks to return.")
@click.option("--offset", type=int, default=None, help="Pagination offset.")
@click.pass_obj
def playbooks_list(
    ctx: AppContext, status_filter: Optional[str], search: Optional[str], limit: Optional[int], offset: Optional[int],
) -> None:
    params = _drop_none({"status_filter": status_filter, "search": search, "limit": limit, "offset": offset})
    run_and_emit(ctx, "platform_list_playbooks", params, table_renderer=_playbook_rows)


@playbooks_group.command("get", help="Get details for one Playbook by id or name.")
@common_options
@click.argument("playbook_ref")
@click.pass_obj
def playbooks_get(ctx: AppContext, playbook_ref: str) -> None:
    run_and_emit(ctx, "platform_get_playbook", _id_or_name(playbook_ref, "playbook_id", "playbook_name"))


@playbooks_group.command("run", help="Execute a Playbook by id or name.")
@common_options
@click.argument("playbook_ref")
@click.option("-p", "--param", "params", multiple=True, help="Input param as key=value or key:=<json>.")
@click.option("--input", "input_spec", default=None, help="JSON object for input_data, @file.json, or '-'.")
@click.option("--wait", is_flag=True, help="Wait if approval is required.")
@click.option("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT, show_default=True)
@click.option("--wait-interval", "--interval", "wait_interval", type=float, default=DEFAULT_WAIT_INTERVAL, show_default=True)
@click.pass_obj
def playbooks_run(
    ctx: AppContext,
    playbook_ref: str,
    params: Tuple[str, ...],
    input_spec: Optional[str],
    wait: bool,
    wait_timeout: float,
    wait_interval: float,
) -> None:
    call_args: Dict[str, Any] = _id_or_name(playbook_ref, "playbook_id", "playbook_name")
    input_data = parse_call_params(params, input_spec, stdin=sys.stdin)
    if input_data:
        call_args["input_data"] = input_data
    run_and_emit(
        ctx, "platform_execute_playbook", call_args, wait=wait, wait_timeout=wait_timeout, wait_interval=wait_interval,
    )


@click.group("missions", help="Inspect and start workspace Missions.")
def missions_group() -> None:
    pass


@missions_group.command("list", help="List workspace Missions.")
@common_options
@click.option("--state", default=None, help="Filter by Mission state.")
@click.option("--limit", type=int, default=None, help="Maximum Missions to return.")
@click.pass_obj
def missions_list(ctx: AppContext, state: Optional[str], limit: Optional[int]) -> None:
    run_and_emit(ctx, "platform_list_missions", _drop_none({"state": state, "limit": limit}), table_renderer=_mission_rows)


@missions_group.command("get", help="Get details for one Mission.")
@common_options
@click.argument("mission_id")
@click.option("--include-cost", is_flag=True, help="Include cost breakdown.")
@click.pass_obj
def missions_get(ctx: AppContext, mission_id: str, include_cost: bool) -> None:
    params: Dict[str, Any] = {"mission_id": mission_id}
    if include_cost:
        params["include_cost"] = True
    run_and_emit(ctx, "platform_get_mission", params)


@missions_group.command("create", help="Create a new Mission.")
@common_options
@click.option("--goal", required=True, help="Mission goal statement.")
@click.option("--tag", "tags", multiple=True, help="Tag to attach (repeatable).")
@click.option("--wait", is_flag=True, help="Wait if approval is required.")
@click.option("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT, show_default=True)
@click.option("--wait-interval", "--interval", "wait_interval", type=float, default=DEFAULT_WAIT_INTERVAL, show_default=True)
@click.pass_obj
def missions_create(
    ctx: AppContext,
    goal: str,
    tags: Tuple[str, ...],
    wait: bool,
    wait_timeout: float,
    wait_interval: float,
) -> None:
    params = _drop_none({"goal": goal, "tags": list(tags) if tags else None})
    run_and_emit(ctx, "platform_create_mission", params, wait=wait, wait_timeout=wait_timeout, wait_interval=wait_interval)


__all__ = ["agents_group", "missions_group", "playbooks_group"]
