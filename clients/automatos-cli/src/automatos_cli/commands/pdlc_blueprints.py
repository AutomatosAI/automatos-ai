"""``automatos pdlc blueprint`` commands (PRD-326 Wave 2A, US-203)."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import (
    human_client,
    short_digest,
    validate_commit_sha,
    validate_digest,
    validate_uuid,
)
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import emit_data

_WEBHOOK_PROFILES = ("ddef_hmac", "shopify_hmac", "standard_webhooks")
_SECRET_DELIVERY_MODES = ("external_secrets", "sealed_secrets", "cluster_agent")


def _clean_items(values: Iterable[str]) -> List[str]:
    """Flatten repeatable CLI options (supporting comma-separated entries) into trimmed non-empty strings."""
    out: List[str] = []
    for raw in values:
        for piece in str(raw).split(","):
            item = piece.strip()
            if item and item not in out:
                out.append(item)
    return out


def _require_non_empty(value: str, label: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise ConfigError(f"{label} must not be empty.")
    return cleaned


def _emit_blueprint_detail(ctx: AppContext, data: Any) -> None:
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    bp = data.get("blueprint") if isinstance(data.get("blueprint"), dict) else data
    card = data.get("approval_card") if isinstance(data.get("approval_card"), dict) else {}
    rows: List[Tuple[str, Any]] = [
        ("blueprint_id", bp.get("id") or card.get("blueprint_id") or "-"),
        ("app_id", bp.get("app_id") or card.get("app_id") or "-"),
        ("status", bp.get("status") or card.get("status") or "-"),
        ("trigger_event", bp.get("trigger_event") or card.get("trigger_event") or "-"),
        ("webhook_profile", bp.get("webhook_profile") or card.get("webhook_profile") or "-"),
        ("connector_action", bp.get("connector_action") or card.get("connector_action") or "-"),
        ("required_scope_tier", card.get("required_scope_tier") or "-"),
        ("connection_ready", card.get("connection_ready") if "connection_ready" in card else "-"),
        ("llm_tokens_at_runtime", card.get("llm_tokens_at_runtime") if "llm_tokens_at_runtime" in card else 0),
        ("stg_verified", card.get("stg_verified") if "stg_verified" in card else "-"),
        ("prod_namespace", card.get("prod_namespace") or "-"),
        ("prod_replicas", card.get("prod_replicas") or "-"),
        ("image_digest", short_digest(card.get("image_digest"))),
        ("approval_grant_id", data.get("approval_grant_id") or bp.get("prod_approval_grant_id") or card.get("approval_grant_id") or "-"),
    ]
    if data.get("stg_workflow_id"):
        rows.append(("stg_workflow_id", data.get("stg_workflow_id")))
    if data.get("prod_workflow_id"):
        rows.append(("prod_workflow_id", data.get("prod_workflow_id")))
    if data.get("secret_fingerprint_sha256"):
        rows.append(("secret_fingerprint_sha256", short_digest(data.get("secret_fingerprint_sha256"))))
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@click.group("blueprint", help="Compose, inspect, stage, and approve PDLC Automation Blueprints (human auth).")
def blueprint_group() -> None:
    pass


@blueprint_group.command("compose", help="Compose an automation_blueprint@1 linking app spec and companion workflow.")
@common_options
@click.option("--app-id", required=True, help="Connected PDLC app UUID.")
@click.option("--spec-id", required=True, help="Locked living_spec@1 deliverable UUID.")
@click.option("--trigger-event", required=True, help="Domain event name triggering the companion workflow.")
@click.option("--connector-action", required=True, help="Deterministic connector action (e.g. composio.gmail.gmail_send_email).")
@click.option(
    "--webhook-profile",
    type=click.Choice(_WEBHOOK_PROFILES, case_sensitive=False),
    default="ddef_hmac",
    show_default=True,
    help="Webhook authentication profile.",
)
@click.option("--allowlist", "allowlist", multiple=True, help="Staging allowlist entry (repeatable).")
@click.option("--redact-field", "redact_fields", multiple=True, help="PII field name to redact (repeatable).")
@click.option(
    "--secret-delivery",
    type=click.Choice(_SECRET_DELIVERY_MODES, case_sensitive=False),
    default="external_secrets",
    show_default=True,
    help="Zero-plaintext secret delivery mode.",
)
@click.option("--source-run-id", default=None, help="Optional Change Proof workflow run UUID.")
@click.pass_obj
def blueprint_compose(
    ctx: AppContext,
    app_id: str,
    spec_id: str,
    trigger_event: str,
    connector_action: str,
    webhook_profile: str,
    allowlist: Tuple[str, ...],
    redact_fields: Tuple[str, ...],
    secret_delivery: str,
    source_run_id: Optional[str],
) -> None:
    body: Dict[str, Any] = {
        "app_id": validate_uuid(app_id, "app_id"),
        "spec_deliverable_id": validate_uuid(spec_id, "spec_id"),
        "trigger_event": _require_non_empty(trigger_event, "trigger_event"),
        "webhook_profile": webhook_profile.lower(),
        "connector_action": _require_non_empty(connector_action, "connector_action"),
        "secret_delivery_mode": secret_delivery.lower(),
    }
    cleaned_allowlist = _clean_items(allowlist)
    if cleaned_allowlist:
        body["allowlist"] = cleaned_allowlist
    cleaned_redact = _clean_items(redact_fields)
    if cleaned_redact:
        body["redact_fields"] = cleaned_redact
    if source_run_id is not None:
        body["source_run_id"] = validate_uuid(source_run_id, "source_run_id")
    with human_client(ctx) as client:
        data = client.request_json("POST", "/api/v1/pdlc/blueprints/compose", json_body=body)
    _emit_blueprint_detail(ctx, data)


@blueprint_group.command("show", help="Inspect an Automation Blueprint and its unified blueprint_approval@1 card.")
@common_options
@click.argument("blueprint_id")
@click.pass_obj
def blueprint_show(ctx: AppContext, blueprint_id: str) -> None:
    clean_id = validate_uuid(blueprint_id, "blueprint_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/blueprints/{clean_id}")
    _emit_blueprint_detail(ctx, data)


@blueprint_group.command("stage", help="Confirm staging preview and activate the staging companion workflow.")
@common_options
@click.argument("blueprint_id")
@click.option("--confirm", is_flag=True, default=False, help="Explicitly confirm the rendered staging configuration.")
@click.option("--connector-action", required=True, help="Confirmed connector action for staging.")
@click.option(
    "--webhook-profile",
    type=click.Choice(_WEBHOOK_PROFILES, case_sensitive=False),
    required=True,
    help="Confirmed webhook profile for staging.",
)
@click.option("--allowlist", "allowlist", multiple=True, help="Confirmed staging allowlist entry (repeatable).")
@click.option("--redact-field", "redact_fields", multiple=True, help="Confirmed PII field to redact (repeatable).")
@click.pass_obj
def blueprint_stage(
    ctx: AppContext,
    blueprint_id: str,
    confirm: bool,
    connector_action: str,
    webhook_profile: str,
    allowlist: Tuple[str, ...],
    redact_fields: Tuple[str, ...],
) -> None:
    if not confirm:
        raise ConfigError(
            "Pass --confirm after reviewing the staging connector action, webhook profile, allowlist, and redact fields."
        )
    clean_id = validate_uuid(blueprint_id, "blueprint_id")
    body: Dict[str, Any] = {
        "confirmed": True,
        "confirmed_connector_action": _require_non_empty(connector_action, "connector_action"),
        "confirmed_allowlist": _clean_items(allowlist),
        "confirmed_redact_fields": _clean_items(redact_fields),
        "confirmed_webhook_profile": webhook_profile.lower(),
    }
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/blueprints/{clean_id}/stage", json_body=body)
    _emit_blueprint_detail(ctx, data)


@blueprint_group.command("approve-prod", help="Approve an Automation Blueprint for production, mint secret, and promote.")
@common_options
@click.argument("blueprint_id")
@click.option("--image-digest", required=True, help="Attested OCI SHA-256 image digest (sha256:<64 hex>).")
@click.option("--commit-sha", required=True, help="40-character lowercase Git commit SHA.")
@click.option("--source-run-id", required=True, help="Verified Change Proof workflow run UUID.")
@click.option("--approval-grant-id", type=click.IntRange(min=1), default=None, help="Optional existing ApprovalGrant ID.")
@click.pass_obj
def blueprint_approve_prod(
    ctx: AppContext,
    blueprint_id: str,
    image_digest: str,
    commit_sha: str,
    source_run_id: str,
    approval_grant_id: Optional[int],
) -> None:
    clean_id = validate_uuid(blueprint_id, "blueprint_id")
    body: Dict[str, Any] = {
        "image_digest": validate_digest(image_digest),
        "commit_sha": validate_commit_sha(commit_sha),
        "source_run_id": validate_uuid(source_run_id, "source_run_id"),
        "confirm_approve": True,
    }
    if approval_grant_id is not None:
        body["approval_grant_id"] = approval_grant_id
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/blueprints/{clean_id}/approve-prod", json_body=body)
    _emit_blueprint_detail(ctx, data)


__all__ = ["blueprint_group"]
