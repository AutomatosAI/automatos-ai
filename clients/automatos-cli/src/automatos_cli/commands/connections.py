"""``automatos connections`` — human-authenticated unified connections registry CLI (PRD-322)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import emit_kv_table, human_client
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import emit_data

_FILTER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PROVIDER_KINDS = ("automatos_native", "composio", "mcp", "openapi")


def _clean_filter(raw: Optional[str], label: str) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if not _FILTER_RE.fullmatch(cleaned):
        raise ConfigError(
            f"Invalid {label}: expected 1-64 ASCII letters, digits, underscores, or hyphens."
        )
    return cleaned


def _format_capabilities(raw: Any) -> str:
    if not isinstance(raw, list):
        return "-"
    parts = [str(c) for c in raw if isinstance(c, str) and c.strip()]
    return ", ".join(parts) or "-"


@click.group("connections", help="Inspect workspace external connections and deploy targets (human auth).")
def connections_group() -> None:
    pass


@connections_group.command("list", help="List non-LLM external connections across all silos in the active workspace.")
@common_options
@click.option("--category", default=None, help="Filter by domain category (e.g. git_and_code, observability, cloud_and_sandboxes).")
@click.option("--capability", default=None, help="Filter by capability (e.g. actions, data_source, deploy_target, sandbox).")
@click.option(
    "--provider",
    type=click.Choice(_PROVIDER_KINDS, case_sensitive=False),
    default=None,
    help="Filter by provider kind (automatos_native, composio, mcp, openapi).",
)
@click.pass_obj
def connections_list(
    ctx: AppContext,
    category: Optional[str],
    capability: Optional[str],
    provider: Optional[str],
) -> None:
    params: Dict[str, str] = {}
    for key, val in (
        ("category", _clean_filter(category, "category")),
        ("capability", _clean_filter(capability, "capability")),
        ("provider", provider.lower() if provider else None),
    ):
        if val is not None:
            params[key] = val
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/connections", params=params or None)
    raw_items = data.get("connections") if isinstance(data, dict) else None
    items: List[Dict[str, Any]] = [i for i in raw_items if isinstance(i, dict)] if isinstance(raw_items, list) else []
    rows = [
        (
            item.get("id") or "-",
            item.get("display_name") or item.get("name") or "-",
            item.get("domain_category") or "-",
            item.get("provider_kind") or "-",
            _format_capabilities(item.get("capabilities")),
            item.get("status") or "-",
            item.get("source_silo") or "-",
        )
        for item in items
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("ID", "NAME", "CATEGORY", "PROVIDER", "CAPABILITIES", "STATUS", "SILO"),
        table_rows=rows,
    )


@connections_group.command("firebase-oauth-status", help="Show whether Google Firebase Hosting OAuth PKCE is enabled.")
@common_options
@click.pass_obj
def firebase_oauth_status(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/connectors/oauth/firebase/status")
    emit_kv_table(ctx, data)


@connections_group.command(
    "sync-composio",
    help="Reconcile ACTIVE Composio dashboard accounts into the workspace connection registry.",
)
@common_options
@click.pass_obj
def sync_composio(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        data = client.request_json("POST", "/api/composio/connections/sync")
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    synced = data.get("synced") if isinstance(data.get("synced"), list) else []
    synced_count = data.get("synced_count") if isinstance(data.get("synced_count"), int) else len(synced)
    rows = [
        ("synced_count", synced_count),
        ("skipped", data.get("skipped", 0)),
        ("total_active", data.get("total_active", len(synced))),
        ("synced_apps", ", ".join(str(item.get("app_name", "")) for item in synced if isinstance(item, dict)) or "-"),
    ]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


__all__ = ["connections_group"]
