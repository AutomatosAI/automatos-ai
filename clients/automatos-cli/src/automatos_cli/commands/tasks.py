"""``automatos tasks`` curated board commands (PRD-302 US-302-08)."""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.waiting import DEFAULT_WAIT_INTERVAL, DEFAULT_WAIT_TIMEOUT, run_and_emit


# The server's own default for a key's snapshot. It is sent on every call, so an older server, whose
# default lists more open tickets than one reply holds, answers a snapshot that fits as well.
SNAPSHOT_DEFAULT_LIMIT = 50


def _drop_none(raw: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in raw.items() if v is not None}


def _task_rows(data: Any) -> Tuple[Tuple[str, ...], list[Tuple[Any, ...]]]:
    items = data.get("tasks", []) if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
    rows = [
        (
            t.get("number") or t.get("id", ""),
            t.get("status", ""),
            t.get("priority", ""),
            t.get("title", ""),
            t.get("assigned_agent_name") or "",
        )
        for t in items if isinstance(t, Mapping)
    ]
    return ("TASK", "STATUS", "PRIORITY", "TITLE", "AGENT"), rows


@click.group("tasks", help="Read and manage board tasks.")
def tasks_group() -> None:
    pass


@tasks_group.command("snapshot", help="Show a summary snapshot of the board.")
@common_options
@click.option("--limit", type=int, default=SNAPSHOT_DEFAULT_LIMIT, show_default=True,
              help="Open tickets to list, most recently updated first (at most 200).")
@click.pass_obj
def tasks_snapshot(ctx: AppContext, limit: int) -> None:
    run_and_emit(ctx, "platform_board_snapshot", {"limit": limit})


@tasks_group.command("list", help="List board tasks with optional filters.")
@common_options
@click.option("--status", default=None, help="Filter by status.")
@click.option("--priority", default=None, help="Filter by priority.")
@click.option("--agent", "assigned_agent_name", default=None, help="Filter by assigned agent name.")
@click.option("--search", default=None, help="Search title/description text.")
@click.option("--limit", type=int, default=None, help="Maximum tasks to return.")
@click.option("--offset", type=int, default=None, help="Pagination offset.")
@click.pass_obj
def tasks_list(
    ctx: AppContext,
    status: Optional[str],
    priority: Optional[str],
    assigned_agent_name: Optional[str],
    search: Optional[str],
    limit: Optional[int],
    offset: Optional[int],
) -> None:
    params = _drop_none({
        "status": status, "priority": priority, "assigned_agent_name": assigned_agent_name,
        "search": search, "limit": limit, "offset": offset,
    })
    run_and_emit(ctx, "platform_list_tasks", params, table_renderer=_task_rows)


@tasks_group.command("get", help="Get full details of one board task.")
@common_options
@click.argument("task_id")
@click.pass_obj
def tasks_get(ctx: AppContext, task_id: str) -> None:
    run_and_emit(ctx, "platform_get_task", {"task_id": task_id})


@tasks_group.command("create", help="Create a new board task.")
@common_options
@click.option("--title", required=True, help="Task title.")
@click.option("--description", required=True, help="Detailed task description.")
@click.option("--priority", default=None, help="Task priority.")
@click.option("--agent", "assigned_agent_name", default=None, help="Assign to agent by name.")
@click.option("--agent-id", type=int, default=None, help="Assign to agent by numeric id.")
@click.option("--tag", "tags", multiple=True, help="Tag to attach (repeatable).")
@click.option("--status", default=None, help="Initial status.")
@click.option("--wait", is_flag=True, help="Wait if approval is required.")
@click.option("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT, show_default=True)
@click.option("--wait-interval", "--interval", "wait_interval", type=float, default=DEFAULT_WAIT_INTERVAL, show_default=True)
@click.pass_obj
def tasks_create(
    ctx: AppContext,
    title: str,
    description: str,
    priority: Optional[str],
    assigned_agent_name: Optional[str],
    agent_id: Optional[int],
    tags: Tuple[str, ...],
    status: Optional[str],
    wait: bool,
    wait_timeout: float,
    wait_interval: float,
) -> None:
    params = _drop_none({
        "title": title, "description": description, "priority": priority,
        "assigned_agent_name": assigned_agent_name, "agent_id": agent_id,
        "tags": list(tags) if tags else None, "status": status,
    })
    run_and_emit(ctx, "platform_create_task", params, wait=wait, wait_timeout=wait_timeout, wait_interval=wait_interval)


@tasks_group.command("update", help="Update fields on an existing board task.")
@common_options
@click.argument("task_id")
@click.option("--title", default=None, help="New title.")
@click.option("--description", default=None, help="New description.")
@click.option("--priority", default=None, help="New priority.")
@click.option("--status", default=None, help="New status.")
@click.option("--note", default=None, help="Work note.")
@click.option("--blocked-reason", default=None, help="Reason task is blocked.")
@click.option("--agent", "agent_name", default=None, help="Assign agent by name.")
@click.option("--agent-id", type=int, default=None, help="Assign agent by id.")
@click.option("--tag", "tags", multiple=True, help="Replace tags (repeatable).")
@click.option("--wait", is_flag=True, help="Wait if approval is required.")
@click.option("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT, show_default=True)
@click.option("--wait-interval", "--interval", "wait_interval", type=float, default=DEFAULT_WAIT_INTERVAL, show_default=True)
@click.pass_obj
def tasks_update(
    ctx: AppContext,
    task_id: str,
    title: Optional[str],
    description: Optional[str],
    priority: Optional[str],
    status: Optional[str],
    note: Optional[str],
    blocked_reason: Optional[str],
    agent_name: Optional[str],
    agent_id: Optional[int],
    tags: Tuple[str, ...],
    wait: bool,
    wait_timeout: float,
    wait_interval: float,
) -> None:
    params = _drop_none({
        "task_id": task_id, "title": title, "description": description, "priority": priority,
        "status": status, "note": note, "blocked_reason": blocked_reason,
        "agent_name": agent_name, "agent_id": agent_id, "tags": list(tags) if tags else None,
    })
    run_and_emit(ctx, "platform_update_task", params, wait=wait, wait_timeout=wait_timeout, wait_interval=wait_interval)


@tasks_group.command("move", help="Change a board task's status.")
@common_options
@click.argument("task_id")
@click.option("--status", required=True, help="Target status.")
@click.option("--note", default=None, help="Optional status note.")
@click.option("--blocked-reason", default=None, help="Blocked reason if moving to blocked.")
@click.option("--wait", is_flag=True, help="Wait if approval is required.")
@click.option("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT, show_default=True)
@click.option("--wait-interval", "--interval", "wait_interval", type=float, default=DEFAULT_WAIT_INTERVAL, show_default=True)
@click.pass_obj
def tasks_move(
    ctx: AppContext,
    task_id: str,
    status: str,
    note: Optional[str],
    blocked_reason: Optional[str],
    wait: bool,
    wait_timeout: float,
    wait_interval: float,
) -> None:
    params = _drop_none({"task_id": task_id, "status": status, "note": note, "blocked_reason": blocked_reason})
    run_and_emit(
        ctx, "platform_update_task_status", params, wait=wait, wait_timeout=wait_timeout, wait_interval=wait_interval,
    )


@tasks_group.command("assign", help="Assign a board task to an agent.")
@common_options
@click.argument("task_id")
@click.option("--agent", "agent_name", default=None, help="Agent name.")
@click.option("--agent-id", type=int, default=None, help="Agent numeric id.")
@click.option("--wait", is_flag=True, help="Wait if approval is required.")
@click.option("--wait-timeout", type=float, default=DEFAULT_WAIT_TIMEOUT, show_default=True)
@click.option("--wait-interval", "--interval", "wait_interval", type=float, default=DEFAULT_WAIT_INTERVAL, show_default=True)
@click.pass_obj
def tasks_assign(
    ctx: AppContext,
    task_id: str,
    agent_name: Optional[str],
    agent_id: Optional[int],
    wait: bool,
    wait_timeout: float,
    wait_interval: float,
) -> None:
    if agent_name is None and agent_id is None:
        raise ConfigError("Provide --agent or --agent-id.")
    params = _drop_none({"task_id": task_id, "agent_name": agent_name, "agent_id": agent_id})
    run_and_emit(ctx, "platform_assign_task", params, wait=wait, wait_timeout=wait_timeout, wait_interval=wait_interval)


__all__ = ["tasks_group"]
