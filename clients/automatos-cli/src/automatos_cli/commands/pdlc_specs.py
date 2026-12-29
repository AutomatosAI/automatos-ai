"""``automatos pdlc spec`` and ``automatos pdlc context-packet`` commands (PRD-325 Wave 1)."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import human_client, validate_uuid
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import OutputMode, emit_data

_RISK_TIERS = ("routine", "standard", "sensitive")
_TICKET_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _require_text(raw: str, label: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned:
        raise ConfigError(f"{label} must not be empty.")
    return cleaned


def _parse_ticket_id(raw: str) -> Union[int, str]:
    cleaned = _require_text(raw, "ticket_id")
    if cleaned.isdigit():
        value = int(cleaned)
        if value < 1:
            raise ConfigError(f"Invalid ticket_id '{raw}': expected a positive integer or identifier.")
        return value
    if ".." in cleaned or not _TICKET_SLUG_RE.fullmatch(cleaned):
        raise ConfigError(f"Invalid ticket_id '{raw}': expected a positive integer or safe identifier.")
    return cleaned


def _parse_item_list(values: Tuple[str, ...], label: str) -> List[Any]:
    parsed: List[Any] = []
    for raw in values:
        cleaned = _require_text(raw, label)
        if cleaned.startswith(("{", "[")):
            try:
                obj = json.loads(cleaned)
            except json.JSONDecodeError as exc:
                raise ConfigError(f"Invalid JSON for {label}: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise ConfigError(f"Invalid {label}: JSON value must be an object.")
            parsed.append(obj)
        else:
            parsed.append(cleaned)
    return parsed


def _parse_touched_files(raw: str) -> List[str]:
    parts = [p.strip() for p in (raw or "").split(",") if p.strip()]
    if not parts:
        raise ConfigError("--touched-files must include at least one relative file path.")
    for path in parts:
        if path.startswith("/") or ".." in path.split("/") or ".." in path.split("\\"):
            raise ConfigError(f"Invalid touched file path '{path}': expected a relative repo path.")
    return parts


def _short_sha(value: Any) -> str:
    if isinstance(value, str) and value:
        return value[:12]
    return "-"


def _emit_living_spec(ctx: AppContext, data: Any) -> None:
    if not isinstance(data, dict) or ctx.output_mode != OutputMode.TABLE:
        emit_data(data, ctx.output_mode)
        return
    reqs = data.get("requirements") if isinstance(data.get("requirements"), list) else []
    acs = data.get("acceptance_criteria") if isinstance(data.get("acceptance_criteria"), list) else []
    trace = data.get("traceability") if isinstance(data.get("traceability"), dict) else {}
    rows = [
        ("spec_id", data.get("spec_id") or "-"),
        ("deliverable_id", data.get("deliverable_id") or "-"),
        ("version", data.get("version")),
        ("ceremony_tier", data.get("ceremony_tier") or "-"),
        ("risk_tier", data.get("risk_tier") or "-"),
        ("digest_sha256", _short_sha(data.get("digest_sha256"))),
        ("l0_bypass", data.get("l0_bypass", False)),
        ("requirements", len(reqs)),
        ("acceptance_criteria", len(acs)),
        ("traceability_ok", trace.get("ok") if "ok" in trace else "-"),
    ]
    emit_data(data, OutputMode.TABLE, table_headers=("FIELD", "VALUE"), table_rows=rows)


def _emit_context_packet(ctx: AppContext, data: Any) -> None:
    if not isinstance(data, dict) or ctx.output_mode != OutputMode.TABLE:
        emit_data(data, ctx.output_mode)
        return
    included = data.get("included") if isinstance(data.get("included"), list) else []
    truncated = data.get("truncated") if isinstance(data.get("truncated"), list) else []
    excluded = data.get("excluded") if isinstance(data.get("excluded"), list) else []
    rows = [
        ("packet_sha256", _short_sha(data.get("packet_sha256"))),
        ("total_tokens", data.get("total_tokens")),
        ("token_budget", data.get("token_budget")),
        ("tokenizer", data.get("tokenizer") or "-"),
        ("included_count", data.get("included_count", len(included))),
        ("truncated_count", data.get("truncated_count", len(truncated))),
        ("excluded_count", data.get("excluded_count", len(excluded))),
    ]
    emit_data(data, OutputMode.TABLE, table_headers=("FIELD", "VALUE"), table_rows=rows)
    tiers = data.get("budget_by_tier")
    if isinstance(tiers, dict) and tiers:
        click.echo()
        tier_rows = [(str(k), v) for k, v in tiers.items()]
        emit_data(tiers, OutputMode.TABLE, table_headers=("TIER", "TOKENS"), table_rows=tier_rows)


@click.group("spec", help="Compile, inspect, amend, or L0-bypass PRD-325 Living Specs (human auth).")
def spec_group() -> None:
    pass


@spec_group.command("compile", help="Compile a PRD-306 interview card into a canonical living_spec@1 Deliverable.")
@common_options
@click.option("--message-id", required=True, help="Interview message UUID containing the locked card.")
@click.option("--card-id", required=True, help="Interview card ID (e.g. gm_a1b2c3d4).")
@click.option("--app-id", default=None, help="Optional connected PDLC app UUID.")
@click.option("--ticket-id", default=None, help="Optional ticket ID linked to the interview.")
@click.option("--commit-to-repo", is_flag=True, help="Opt in to committing the sanitized spec to the PR branch.")
@click.pass_obj
def spec_compile(
    ctx: AppContext,
    message_id: str,
    card_id: str,
    app_id: Optional[str],
    ticket_id: Optional[str],
    commit_to_repo: bool,
) -> None:
    payload: Dict[str, Any] = {
        "message_id": validate_uuid(message_id, "message_id"),
        "card_id": _require_text(card_id, "card_id"),
        "commit_to_repo": commit_to_repo,
    }
    if app_id is not None:
        payload["app_id"] = validate_uuid(app_id, "app_id")
    if ticket_id is not None:
        payload["ticket_id"] = _parse_ticket_id(ticket_id)
    with human_client(ctx) as client:
        data = client.request_json("POST", "/api/v1/pdlc/specs/compile", json_body=payload)
    _emit_living_spec(ctx, data)


@spec_group.command("show", help="Fetch and display a compiled Living Spec by Deliverable UUID.")
@common_options
@click.argument("deliverable_id")
@click.pass_obj
def spec_show(ctx: AppContext, deliverable_id: str) -> None:
    clean_id = validate_uuid(deliverable_id, "deliverable_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/specs/{clean_id}")
    _emit_living_spec(ctx, data)


@spec_group.command("amend", help="Amend a Living Spec monotonically with a reason and optional additions.")
@common_options
@click.argument("deliverable_id")
@click.option("--reason", required=True, help="Reason for amending the Living Spec.")
@click.option("--risk-tier", type=click.Choice(_RISK_TIERS, case_sensitive=False), default=None,
              help="Optional upward-only risk tier escalation.")
@click.option("--add-req", "add_reqs", multiple=True, help="Requirement statement or JSON object (repeatable).")
@click.option("--add-ac", "add_acs", multiple=True, help="Acceptance criterion statement or JSON object (repeatable).")
@click.pass_obj
def spec_amend(
    ctx: AppContext,
    deliverable_id: str,
    reason: str,
    risk_tier: Optional[str],
    add_reqs: Tuple[str, ...],
    add_acs: Tuple[str, ...],
) -> None:
    clean_id = validate_uuid(deliverable_id, "deliverable_id")
    payload: Dict[str, Any] = {"reason": _require_text(reason, "reason")}
    if risk_tier is not None:
        payload["risk_tier"] = risk_tier.lower()
    if add_reqs:
        payload["add_requirements"] = _parse_item_list(add_reqs, "add_req")
    if add_acs:
        payload["add_acceptance_criteria"] = _parse_item_list(add_acs, "add_ac")
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/specs/{clean_id}/amend", json_body=payload)
    _emit_living_spec(ctx, data)


@spec_group.command("l0-bypass", help="Create a fail-closed L0 micro-fix bypass spec without an interview.")
@common_options
@click.option("--ticket-id", required=True, help="Ticket ID for the micro-fix.")
@click.option("--summary", required=True, help="Explicit reason/summary for bypassing an interview.")
@click.option("--files-count", required=True, type=click.IntRange(min=0), help="Estimated changed files count.")
@click.option("--lines-count", required=True, type=click.IntRange(min=0), help="Estimated changed lines count.")
@click.option(
    "--risk-tier",
    type=click.Choice(_RISK_TIERS, case_sensitive=False),
    default="routine",
    show_default=True,
    help="Risk tier (L0 bypass only allows 'routine'; higher tiers fail closed).",
)
@click.pass_obj
def spec_l0_bypass(
    ctx: AppContext,
    ticket_id: str,
    summary: str,
    files_count: int,
    lines_count: int,
    risk_tier: str,
) -> None:
    payload: Dict[str, Any] = {
        "ticket_id": _parse_ticket_id(ticket_id),
        "summary": _require_text(summary, "summary"),
        "files_count": files_count,
        "lines_count": lines_count,
        "risk_tier": risk_tier.lower(),
    }
    with human_client(ctx) as client:
        data = client.request_json("POST", "/api/v1/pdlc/specs/l0-bypass", json_body=payload)
    _emit_living_spec(ctx, data)


@click.group("context-packet", help="Preview Progressive-Disclosure Context Packets (human auth).")
def context_packet_group() -> None:
    pass


@context_packet_group.command("preview", help="Preview a budgeted Context Packet and manifest for touched files.")
@common_options
@click.option("--app-id", required=True, help="Connected PDLC app UUID.")
@click.option("--touched-files", required=True, help="Comma-separated list of relative file paths (f1,f2).")
@click.option("--spec-id", default=None, help="Optional Living Spec ID to slice into Tier 1.")
@click.option("--budget-tokens", type=click.IntRange(2000, 64000), default=12000, show_default=True,
              help="Hard cl100k_base token budget (2000-64000).")
@click.pass_obj
def context_packet_preview(
    ctx: AppContext,
    app_id: str,
    touched_files: str,
    spec_id: Optional[str],
    budget_tokens: int,
) -> None:
    payload: Dict[str, Any] = {
        "app_id": validate_uuid(app_id, "app_id"),
        "touched_files": _parse_touched_files(touched_files),
        "budget_tokens": budget_tokens,
    }
    if spec_id is not None:
        payload["spec_id"] = _require_text(spec_id, "spec_id")
    with human_client(ctx) as client:
        data = client.request_json("POST", "/api/v1/pdlc/context-packets/preview", json_body=payload)
    _emit_context_packet(ctx, data)


__all__ = ["context_packet_group", "spec_group"]
