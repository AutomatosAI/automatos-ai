"""PRD-328 Wave 1 & Wave 2: ``automatos trajectory`` CLI commands (HumanApiClient)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import click

from ..context import AppContext
from ..errors import ActionError, ConfigError
from ..output import emit_data
from .pdlc_common import human_client, validate_uuid

_SOURCE_ROUTES = {
    "mission": "/api/missions/{id}/trajectory.atif.jsonl",
    "workflow": "/api/workflow-runs/{id}/trajectory.atif.jsonl",
    "pdlc-change": "/api/v1/pdlc/changes/{id}/trajectory.atif.jsonl",
}


@click.group(
    name="trajectory",
    help="Export, import, and inspect ATIF v2.0 execution trajectories.",
)
def trajectories_group() -> None:
    pass


@trajectories_group.command("export", help="Export a mission, workflow run, or PDLC change as ATIF v2.0 JSONL.")
@click.argument("kind", type=click.Choice(["mission", "workflow", "pdlc-change"], case_sensitive=False))
@click.argument("run_id")
@click.option("--out", "out_path", type=click.Path(dir_okay=False, path_type=Path), default=None, help="Write JSONL to file instead of stdout.")
@click.option("--include-pii", is_flag=True, default=False, help="Request unredacted PII (requires workspace:manage human session).")
@click.pass_obj
def export_trajectory_cmd(
    ctx: AppContext,
    kind: str,
    run_id: str,
    out_path: Optional[Path],
    include_pii: bool,
) -> None:
    safe_id = validate_uuid(run_id, label=f"{kind} id")
    template = _SOURCE_ROUTES.get(kind.lower())
    if not template:
        raise ConfigError(f"Unsupported trajectory source kind: {kind}")
    path = template.format(id=safe_id)
    params = {"redact_pii": "false" if include_pii else "true"}
    with human_client(ctx) as client:
        text, headers = client.request_text("GET", path, params=params)

    sha256 = headers.get("x-atif-sha256", "")
    computed = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if sha256 and sha256 != computed:
        raise ActionError(f"Trajectory SHA-256 mismatch: header={sha256[:12]} computed={computed[:12]}")
    sha256 = sha256 or computed
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        emit_data(
            {
                "kind": kind.lower(),
                "id": safe_id,
                "path": str(out_path),
                "bytes": len(text.encode("utf-8")),
                "sha256": sha256,
                "pii_redacted": not include_pii,
            },
            ctx.output_mode,
        )
        return
    click.echo(text, nl=False)


@trajectories_group.command("import", help="Import an external CLI, OTel, or ATIF v2.0 transcript into the workspace.")
@click.argument("file_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--format", "fmt", default=None, help="Optional source format override (claude-code, antigravity-cli, codex, cursor-cli, otel, atif, atif-e).")
@click.option("--title", default=None, help="Optional human-readable title.")
@click.pass_obj
def import_trajectory_cmd(
    ctx: AppContext,
    file_path: Path,
    fmt: Optional[str],
    title: Optional[str],
) -> None:
    raw_bytes = file_path.read_bytes()
    params = {}
    if fmt:
        params["format"] = fmt
    if title:
        params["title"] = title
    with human_client(ctx) as client:
        data = client.request_bytes_json(
            "POST",
            "/api/v1/trajectories/import",
            content=raw_bytes,
            params=params or None,
        )
    emit_data(data, ctx.output_mode)


@trajectories_group.command("list", help="List persisted & imported ATIF v2.0 trajectories in the workspace.")
@click.option("--status", "trajectory_status", default=None, help="Filter by status (completed, crashed, imported, failed).")
@click.option("--runtime", "source_runtime", default=None, help="Filter by source runtime (automatos, claude-code, antigravity-cli, otel, ...).")
@click.option("--limit", default=20, type=int, help="Maximum trajectories to return.")
@click.pass_obj
def list_trajectories_cmd(
    ctx: AppContext,
    trajectory_status: Optional[str],
    source_runtime: Optional[str],
    limit: int,
) -> None:
    params = {"limit": limit}
    if trajectory_status:
        params["status"] = trajectory_status
    if source_runtime:
        params["source_runtime"] = source_runtime
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/trajectories", params=params)
    items = data.get("items") if isinstance(data, dict) else []
    rows = [
        (it.get("id"), it.get("source_runtime"), it.get("status"), it.get("action_count"), it.get("failed_action_count"), it.get("title"))
        for it in (items or [])
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("ID", "RUNTIME", "STATUS", "ACTIONS", "FAILED", "TITLE"),
        table_rows=rows,
    )


__all__ = ["trajectories_group"]
