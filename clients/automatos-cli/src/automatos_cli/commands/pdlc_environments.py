"""``automatos pdlc envs`` and ``automatos pdlc timeline`` commands (PRD-326 Wave 1, US-105)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import (
    emit_kv_table,
    human_client,
    short_digest,
    validate_commit_sha,
    validate_digest,
    validate_uuid,
)
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import emit_data

_ENV_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_ENV_PRESETS = ("three_stage_k8s", "single_stage")


def _validate_env_name(raw: str) -> str:
    cleaned = (raw or "").strip().lower()
    if not cleaned or not _ENV_NAME_RE.fullmatch(cleaned):
        raise ConfigError(
            f"Invalid env_name '{raw}': expected 1-32 lowercase letters, digits, hyphens, or underscores."
        )
    return cleaned


def _emit_environments(ctx: AppContext, data: Any) -> None:
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    raw_envs = data.get("environments")
    envs: List[Dict[str, Any]] = [e for e in raw_envs if isinstance(e, dict)] if isinstance(raw_envs, list) else []
    rows = [
        (
            e.get("env_name") or "-",
            e.get("stage_order"),
            e.get("namespace") or "-",
            e.get("guardrail_mode") or "-",
            "yes" if e.get("require_human_approval") else "no",
            e.get("replicas"),
            e.get("deploy_bridge_mode") or data.get("deploy_bridge_mode") or "-",
            short_digest(e.get("last_deployed_digest")),
        )
        for e in envs
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("ENV", "STAGE", "NAMESPACE", "GUARDRAIL", "APPROVAL", "REPLICAS", "BRIDGE", "DIGEST"),
        table_rows=rows,
    )


@click.group("envs", help="Inspect, configure presets, and promote PDLC app environments (human auth).")
def envs_group() -> None:
    pass


@envs_group.command("list", help="List ordered environments (dev/stg/prod) for a connected PDLC app.")
@common_options
@click.argument("app_id")
@click.pass_obj
def envs_list(ctx: AppContext, app_id: str) -> None:
    clean_id = validate_uuid(app_id, "app_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/apps/{clean_id}/environments")
    _emit_environments(ctx, data)


@envs_group.command("apply-preset", help="Apply a built-in environment promotion preset to a PDLC app.")
@common_options
@click.argument("app_id")
@click.option(
    "--preset",
    type=click.Choice(_ENV_PRESETS, case_sensitive=False),
    default="three_stage_k8s",
    show_default=True,
    help="Built-in environment preset to apply.",
)
@click.pass_obj
def envs_apply_preset(ctx: AppContext, app_id: str, preset: str) -> None:
    clean_id = validate_uuid(app_id, "app_id")
    with human_client(ctx) as client:
        data = client.request_json(
            "POST",
            f"/api/v1/pdlc/apps/{clean_id}/environments/apply-preset",
            json_body={"preset": preset.lower()},
        )
    _emit_environments(ctx, data)


@envs_group.command("promote", help="Promote an attested container image digest to a PDLC app environment.")
@common_options
@click.argument("app_id")
@click.argument("env_name")
@click.option("--image-digest", required=True, help="Attested OCI SHA-256 image digest (sha256:<64 hex>).")
@click.option("--commit-sha", required=True, help="40-character lowercase Git commit SHA.")
@click.option("--source-run-id", default=None, help="Optional Change Proof workflow run UUID.")
@click.option("--release-id", default=None, help="Optional PDLC release UUID.")
@click.option("--blueprint-id", default=None, help="Optional Automation Blueprint UUID.")
@click.option("--approval-grant-id", type=click.IntRange(min=1), default=None, help="ApprovalGrant ID for gated envs.")
@click.pass_obj
def envs_promote(
    ctx: AppContext,
    app_id: str,
    env_name: str,
    image_digest: str,
    commit_sha: str,
    source_run_id: Optional[str],
    release_id: Optional[str],
    blueprint_id: Optional[str],
    approval_grant_id: Optional[int],
) -> None:
    clean_app_id = validate_uuid(app_id, "app_id")
    clean_env = _validate_env_name(env_name)
    body: Dict[str, Any] = {
        "image_digest": validate_digest(image_digest),
        "commit_sha": validate_commit_sha(commit_sha),
    }
    if source_run_id is not None:
        body["source_run_id"] = validate_uuid(source_run_id, "source_run_id")
    if release_id is not None:
        body["release_id"] = validate_uuid(release_id, "release_id")
    if blueprint_id is not None:
        body["blueprint_id"] = validate_uuid(blueprint_id, "blueprint_id")
    if approval_grant_id is not None:
        body["approval_grant_id"] = approval_grant_id
    with human_client(ctx) as client:
        data = client.request_json(
            "POST",
            f"/api/v1/pdlc/apps/{clean_app_id}/environments/{clean_env}/promote",
            json_body=body,
        )
    emit_kv_table(ctx, data)


@click.command("timeline", help="Show the unified live Change Timeline (change_timeline@1) for a PDLC run.")
@common_options
@click.argument("run_id")
@click.pass_obj
def timeline_command(ctx: AppContext, run_id: str) -> None:
    clean_run_id = validate_uuid(run_id, "run_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/changes/{clean_run_id}/timeline")
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    raw_stages = data.get("stages")
    stages: List[Dict[str, Any]] = [s for s in raw_stages if isinstance(s, dict)] if isinstance(raw_stages, list) else []
    rows = [
        (
            s.get("key") or "-",
            s.get("label") or "-",
            s.get("status") or "-",
            s.get("environment") or "-",
            s.get("ref") or "-",
        )
        for s in stages
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("KEY", "STAGE", "STATUS", "ENV", "REF"),
        table_rows=rows,
    )


__all__ = ["envs_group", "timeline_command"]
