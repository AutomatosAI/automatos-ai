"""``automatos pdlc targets`` commands (PRD-327 Wave 1, US-105)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import human_client
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import emit_data

_PROVIDER_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_TARGET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$")
_KIND_CHOICES = ("cloud_hosting", "cluster_agent")


def _validate_provider(raw: str) -> str:
    cleaned = (raw or "").strip().lower()
    if not cleaned or ".." in cleaned or not _PROVIDER_RE.fullmatch(cleaned):
        raise ConfigError(
            f"Invalid --provider '{raw}': expected lowercase provider identifier (letters, digits, '_', '-', '.')."
        )
    return cleaned


def _validate_target_id(raw: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned or ".." in cleaned or not _TARGET_ID_RE.fullmatch(cleaned):
        raise ConfigError(
            f"Invalid target_id '{raw}': expected a valid deploy target identifier."
        )
    return cleaned


@click.group(
    "targets",
    help="List and probe PDLC deploy targets, the Hosting page (Cloud Hosting and Kubernetes Cluster Agents).",
)
def targets_group() -> None:
    pass


@targets_group.command("list", help="List unified PDLC deploy targets in the active workspace.")
@common_options
@click.option(
    "--provider",
    default=None,
    help="Filter by provider ID (e.g. google_firebase_hosting, aws_amplify_hosting, kubernetes_cluster_agent).",
)
@click.option(
    "--kind",
    type=click.Choice(_KIND_CHOICES, case_sensitive=False),
    default=None,
    help="Filter by deploy target kind (cloud_hosting or cluster_agent).",
)
@click.pass_obj
def targets_list(ctx: AppContext, provider: Optional[str], kind: Optional[str]) -> None:
    params: Dict[str, str] = {}
    if provider is not None:
        params["provider"] = _validate_provider(provider)
    if kind is not None:
        params["kind"] = kind.lower()

    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/deploy-targets", params=params or None)

    raw_items = data.get("targets") if isinstance(data, dict) else None
    items: List[Dict[str, Any]] = [t for t in raw_items if isinstance(t, dict)] if isinstance(raw_items, list) else []
    rows = [
        (
            t.get("id") or "-",
            t.get("name") or "-",
            t.get("provider") or "-",
            t.get("kind") or "-",
            t.get("status") or "-",
            t.get("region_or_location") or "-",
            t.get("url_or_endpoint") or "-",
        )
        for t in items
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("ID", "NAME", "PROVIDER", "KIND", "STATUS", "LOCATION", "ENDPOINT"),
        table_rows=rows,
    )


@targets_group.command("probe", help="Run a live connectivity probe against a PDLC deploy target.")
@common_options
@click.argument("target_id")
@click.pass_obj
def targets_probe(ctx: AppContext, target_id: str) -> None:
    clean_id = _validate_target_id(target_id)
    encoded_id = quote(clean_id, safe=":")
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/deploy-targets/{encoded_id}/probe", json_body={})
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    rows: List[Tuple[str, Any]] = [
        ("target_id", data.get("target_id") or clean_id),
        ("provider", data.get("provider") or "-"),
        ("kind", data.get("kind") or "-"),
        ("ok", data.get("ok")),
        ("status", data.get("status") or "-"),
        ("message", data.get("message") or "-"),
    ]
    details = data.get("details")
    if isinstance(details, dict) and details:
        rows.append(("details", details))
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


__all__ = ["targets_group"]
