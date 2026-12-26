"""``automatos pdlc releases`` and ``automatos pdlc incidents`` commands (PRD-321 Wave 3B)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import human_client, short_digest, validate_uuid
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import OutputMode, emit_data

RELEASE_STATUSES = (
    "pending",
    "verifying",
    "awaiting_approval",
    "releasing",
    "released",
    "watching",
    "failed",
    "rolled_back",
)


def _require_single_incident_target(
    room_id: Optional[str],
    task_id: Optional[int],
) -> Tuple[Optional[str], Optional[int]]:
    if (room_id is None) == (task_id is None):
        raise ConfigError("Specify exactly one of --room-id or --task-id.")
    clean_room = validate_uuid(room_id, "room_id") if room_id is not None else None
    return clean_room, task_id


def _emit_release_summary(ctx: AppContext, data: Any) -> None:
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    incidents = data.get("incidents") if isinstance(data.get("incidents"), list) else []
    rows = [
        ("id", data.get("id")),
        ("app_id", data.get("app_id")),
        ("app_name", data.get("app_name")),
        ("repository", data.get("repository")),
        ("status", data.get("status")),
        ("commit_sha", data.get("commit_sha")),
        ("image_digest", data.get("image_digest")),
        ("image_ref", data.get("image_ref")),
        ("provenance_verified", data.get("provenance_verified")),
        ("source_run_id", data.get("source_run_id")),
        ("release_run_id", data.get("release_run_id")),
        ("change_proposal_id", data.get("change_proposal_id")),
        ("rollback_proposal_id", data.get("rollback_proposal_id")),
        ("released_at", data.get("released_at")),
        ("rolled_back_at", data.get("rolled_back_at")),
        ("incidents", len(incidents)),
    ]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@click.group("releases", help="Inspect PDLC signed releases and link rollback proposals (human auth).")
def releases_group() -> None:
    pass


@releases_group.command("list", help="List workspace PDLC releases.")
@common_options
@click.option("--app-id", default=None, help="Filter releases by PDLC app UUID.")
@click.option("--source-run-id", default=None, help="Filter releases by source Change Proof run UUID.")
@click.option("--status", "release_status", default=None, type=click.Choice(RELEASE_STATUSES), help="Filter by release status.")
@click.option("--limit", type=click.IntRange(1, 100), default=20, show_default=True, help="Maximum releases to return.")
@click.option("--offset", type=click.IntRange(min=0), default=0, show_default=True, help="Pagination offset.")
@click.pass_obj
def releases_list(
    ctx: AppContext,
    app_id: Optional[str],
    source_run_id: Optional[str],
    release_status: Optional[str],
    limit: int,
    offset: int,
) -> None:
    params: Dict[str, Any] = {"limit": limit, "offset": offset}
    if app_id is not None:
        params["app_id"] = validate_uuid(app_id, "app_id")
    if source_run_id is not None:
        params["source_run_id"] = validate_uuid(source_run_id, "source_run_id")
    if release_status is not None:
        params["status"] = release_status
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/releases", params=params)
    items: List[Dict[str, Any]] = list(data.get("items") or []) if isinstance(data, dict) else []
    rows = [
        (
            r.get("id"),
            r.get("app_name") or r.get("app_id") or "-",
            r.get("status") or "-",
            short_digest(r.get("image_digest")),
            r.get("provenance_verified"),
            r.get("released_at") or "-",
        )
        for r in items
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("ID", "APP", "STATUS", "DIGEST", "VERIFIED", "RELEASED_AT"),
        table_rows=rows,
    )


@releases_group.command("get", help="Fetch one PDLC release with live proposal/rollback state.")
@common_options
@click.argument("release_id")
@click.pass_obj
def releases_get(ctx: AppContext, release_id: str) -> None:
    clean_id = validate_uuid(release_id, "release_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/releases/{clean_id}")
    _emit_release_summary(ctx, data)


@releases_group.command("rollback", help="Link a workspace rollback ChangeProposal to a PDLC release.")
@common_options
@click.argument("release_id")
@click.option("--proposal-id", required=True, help="Rollback ChangeProposal UUID.")
@click.pass_obj
def releases_rollback(ctx: AppContext, release_id: str, proposal_id: str) -> None:
    clean_release = validate_uuid(release_id, "release_id")
    clean_proposal = validate_uuid(proposal_id, "proposal_id")
    with human_client(ctx) as client:
        data = client.request_json(
            "POST",
            f"/api/v1/pdlc/releases/{clean_release}/rollback",
            json_body={"rollback_proposal_id": clean_proposal},
        )
    _emit_release_summary(ctx, data)


@click.group("incidents", help="Inspect after-release incident context and manage release incident links (human auth).")
def incidents_group() -> None:
    pass


@incidents_group.command("context", help="Fetch 'What changed?' Change Proof context for an incident room or ticket.")
@common_options
@click.option("--room-id", default=None, help="Incident room UUID.")
@click.option("--task-id", type=click.IntRange(min=1), default=None, help="Incident board ticket ID.")
@click.pass_obj
def incidents_context(ctx: AppContext, room_id: Optional[str], task_id: Optional[int]) -> None:
    clean_room, clean_task = _require_single_incident_target(room_id, task_id)
    params: Dict[str, Any] = {"room_id": clean_room} if clean_room is not None else {"task_id": clean_task}
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/incidents/context", params=params)
    items: List[Dict[str, Any]] = list(data.get("items") or []) if isinstance(data, dict) else []
    if ctx.output_mode == OutputMode.QUIET:
        emit_data(
            [str(i["link_id"]) for i in items if isinstance(i, dict) and i.get("link_id") is not None],
            ctx.output_mode,
        )
        return
    rows = [
        (
            i.get("link_id"),
            i.get("release_id"),
            i.get("app_name") or i.get("app_id") or "-",
            i.get("release_status") or "-",
            i.get("link_kind") or "-",
            i.get("match_reason") or "-",
        )
        for i in items
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("LINK_ID", "RELEASE_ID", "APP", "STATUS", "KIND", "REASON"),
        table_rows=rows,
    )


@incidents_group.command("link", help="Explicitly link an incident room or ticket to a PDLC release.")
@common_options
@click.argument("release_id")
@click.option("--room-id", default=None, help="Incident room UUID.")
@click.option("--task-id", type=click.IntRange(min=1), default=None, help="Incident board ticket ID.")
@click.option("--reason", default=None, help="Optional reason describing why this incident matches the release.")
@click.pass_obj
def incidents_link(
    ctx: AppContext,
    release_id: str,
    room_id: Optional[str],
    task_id: Optional[int],
    reason: Optional[str],
) -> None:
    clean_release = validate_uuid(release_id, "release_id")
    clean_room, clean_task = _require_single_incident_target(room_id, task_id)
    body: Dict[str, Any] = (
        {"incident_room_id": clean_room} if clean_room is not None else {"incident_task_id": clean_task}
    )
    if reason is not None and reason.strip():
        body["match_reason"] = reason.strip()
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/releases/{clean_release}/incidents", json_body=body)
    link = data.get("link") if isinstance(data, dict) and isinstance(data.get("link"), dict) else {}
    rows = [
        ("created", data.get("created") if isinstance(data, dict) else None),
        ("link_id", link.get("link_id")),
        ("release_id", clean_release),
        ("link_kind", link.get("link_kind")),
        ("match_reason", link.get("match_reason")),
    ]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@incidents_group.command("unlink", help="Remove an incident link from a PDLC release.")
@common_options
@click.argument("release_id")
@click.argument("link_id")
@click.pass_obj
def incidents_unlink(ctx: AppContext, release_id: str, link_id: str) -> None:
    clean_release = validate_uuid(release_id, "release_id")
    clean_link = validate_uuid(link_id, "link_id")
    with human_client(ctx) as client:
        data = client.request_json("DELETE", f"/api/v1/pdlc/releases/{clean_release}/incidents/{clean_link}")
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Unlinked incident {clean_link} from release {clean_release}.")
        return
    emit_data(data or {"deleted": True, "release_id": clean_release, "link_id": clean_link}, ctx.output_mode)


__all__ = ["RELEASE_STATUSES", "incidents_group", "releases_group"]
