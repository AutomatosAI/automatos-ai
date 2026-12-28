"""``automatos connections`` — human-authenticated unified connections registry CLI (PRD-322)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import emit_kv_table, human_client
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import emit_data

_MAX_FILTER_LEN = 64


def _clean_filter(raw: Optional[str], label: str) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if len(cleaned) > _MAX_FILTER_LEN:
        raise ConfigError(f"Invalid {label}: must be at most {_MAX_FILTER_LEN} characters.")
    return cleaned


@click.group("connections", help="Inspect workspace external connections and deploy targets (human auth).")
def connections_group() -> None:
    pass


@connections_group.command("list", help="List non-LLM external connections across all silos in the active workspace.")
@common_options
@click.option("--category", default=None, help="Filter by domain category (e.g. git_and_code, observability, cloud_and_sandboxes).")
@click.option("--capability", default=None, help="Filter by capability (e.g. actions, data_source, deploy_target, sandbox).")
@click.option("--provider", default=None, help="Filter by provider kind (automatos_native, composio, mcp, openapi).")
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
        ("provider", _clean_filter(provider, "provider")),
    ):
        if val is not None:
            params[key] = val
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/connections", params=params or None)
    items: List[Dict[str, Any]] = list(data.get("connections") or []) if isinstance(data, dict) else []
    rows = [
        (
            item.get("id") or "-",
            item.get("display_name") or item.get("name") or "-",
            item.get("domain_category") or "-",
            item.get("provider_kind") or "-",
            ", ".join(item.get("capabilities") or []) or "-",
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


__all__ = ["connections_group"]
