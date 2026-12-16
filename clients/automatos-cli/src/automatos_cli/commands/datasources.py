"""``automatos datasources`` — human-authenticated Telemetry Datasource CRUD & probe commands (PRD-309 Wave 4)."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import click

from automatos_cli.commands.options import common_options
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import OutputMode, emit_data
from automatos_cli.rest_client import HumanApiClient
from automatos_cli.session import resolve_human_connection

AUTH_MODES = ("none", "bearer", "basic", "header", "proxy_token", "cluster_proxy")
_SAFE_DS_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _safe_datasource_id(raw: str) -> str:
    cleaned = (raw or "").strip()
    if not cleaned or cleaned in (".", "..") or ".." in cleaned or not _SAFE_DS_ID_RE.fullmatch(cleaned):
        raise ConfigError(f"Invalid datasource ID '{raw}': must be a plain identifier (no '/', '..', '?', '#', or spaces).")
    return quote(cleaned, safe="")


def _human_client(ctx: AppContext) -> HumanApiClient:
    environ = ctx.env if ctx.env is not None else os.environ
    conn = resolve_human_connection(
        url_flag=ctx.url,
        profile_flag=ctx.profile,
        timeout_flag=ctx.timeout,
        allow_insecure_http_flag=ctx.allow_insecure_http,
        config_path=ctx.config_path,
        env=environ,
    )
    if conn.session_token:
        ctx.active_secret = conn.session_token
    return HumanApiClient(
        conn.base_url,
        conn.session_token,
        workspace_id=conn.workspace_id,
        timeout=conn.timeout,
        allow_insecure_http=conn.allow_insecure_http,
        verbose=ctx.verbose,
        transport=ctx.transport,
    )


@click.group(help="Manage workspace Prometheus and Loki telemetry datasources (human auth).")
def datasources_group() -> None:
    pass


@datasources_group.command("list", help="List configured workspace telemetry datasources.")
@common_options
@click.pass_obj
def datasources_list(ctx: AppContext) -> None:
    with _human_client(ctx) as client:
        data = client.request_json("GET", "/api/dashboards/datasources")
    items: List[Dict[str, Any]] = list(data.get("datasources") or []) if isinstance(data, dict) else []
    rows = [
        (
            d.get("id"),
            d.get("name"),
            d.get("engine"),
            d.get("auth_mode"),
            "on" if d.get("allow_agent_read") is True else "off",
            d.get("credential_name") or d.get("credential_id") or "-",
        )
        for d in items
    ]
    emit_data(items, ctx.output_mode, table_headers=("ID", "NAME", "ENGINE", "AUTH", "AGENT_READ", "CREDENTIAL"), table_rows=rows)


@datasources_group.command("cluster-defaults", help="Inspect locked Enterprise cluster telemetry proxy defaults.")
@common_options
@click.pass_obj
def datasources_cluster_defaults(ctx: AppContext) -> None:
    with _human_client(ctx) as client:
        data = client.request_json("GET", "/api/dashboards/datasources/cluster-defaults")
    rows = [(k, v) for k, v in (data.items() if isinstance(data, dict) else [])]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@datasources_group.command("create", help="Connect a Prometheus or Loki datasource using a Credential Store ID or cluster_proxy.")
@common_options
@click.option("--name", required=True, help="Datasource name.")
@click.option("--engine", required=True, type=click.Choice(["prometheus", "loki"]), help="Telemetry engine.")
@click.option("--base-url", required=True, help="Datasource base URL.")
@click.option("--auth-mode", default="none", show_default=True, type=click.Choice(AUTH_MODES), help="Authentication mode.")
@click.option("--credential-id", type=int, default=None, help="Credential Store ID (required for bearer/basic/header/proxy_token).")
@click.option("--tenant-label", default="namespace", show_default=True, help="Mandatory tenant label key.")
@click.option("--tenant-value", "tenant_values", multiple=True, required=True, help="Allowed tenant label value (repeatable).")
@click.option("--min-interval", type=int, default=None, help="Optional minimum refresh interval in seconds.")
@click.option("--disabled", is_flag=True, help="Create the datasource in disabled state.")
@click.option(
    "--agent-read/--no-agent-read",
    "allow_agent_read",
    default=None,
    help="Allow agents to read query values in chat (D7; omit to use the install's edition default).",
)
@click.pass_obj
def datasources_create(
    ctx: AppContext,
    name: str,
    engine: str,
    base_url: str,
    auth_mode: str,
    credential_id: Optional[int],
    tenant_label: str,
    tenant_values: Tuple[str, ...],
    min_interval: Optional[int],
    disabled: bool,
    allow_agent_read: Optional[bool],
) -> None:
    if auth_mode not in ("none", "cluster_proxy") and credential_id is None:
        raise ConfigError(f"--credential-id is required when --auth-mode is '{auth_mode}'. Create one with 'automatos credentials create' or 'add-vault-ref'.")
    body: Dict[str, Any] = {
        "name": name.strip(),
        "engine": engine,
        "base_url": base_url.strip(),
        "auth_mode": auth_mode,
        "tenant_label": tenant_label.strip(),
        "tenant_values": [v.strip() for v in tenant_values if v.strip()],
        "is_enabled": not disabled,
    }
    if credential_id is not None:
        body["credential_id"] = credential_id
    if min_interval is not None:
        body["min_interval_seconds"] = min_interval
    if allow_agent_read is not None:
        body["allow_agent_read"] = allow_agent_read
    with _human_client(ctx) as client:
        created = client.request_json("POST", "/api/dashboards/datasources", json_body=body)
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Connected datasource '{created.get('name')}' ({created.get('id')}).")
        return
    emit_data(created, ctx.output_mode)


@datasources_group.command("update", help="Update a telemetry datasource.")
@common_options
@click.argument("datasource_id")
@click.option("--name", default=None, help="New datasource name.")
@click.option("--base-url", default=None, help="New base URL.")
@click.option("--auth-mode", default=None, type=click.Choice(AUTH_MODES), help="New authentication mode.")
@click.option("--credential-id", type=int, default=None, help="New Credential Store ID.")
@click.option("--tenant-label", default=None, help="New tenant label key.")
@click.option("--tenant-value", "tenant_values", multiple=True, help="Replace allowed tenant values (repeatable).")
@click.option("--enable/--disable", "enabled", default=None, help="Enable or disable the datasource.")
@click.option(
    "--agent-read/--no-agent-read",
    "allow_agent_read",
    default=None,
    help="Enable or disable agent Q&A query reads in chat (D7).",
)
@click.pass_obj
def datasources_update(
    ctx: AppContext,
    datasource_id: str,
    name: Optional[str],
    base_url: Optional[str],
    auth_mode: Optional[str],
    credential_id: Optional[int],
    tenant_label: Optional[str],
    tenant_values: Tuple[str, ...],
    enabled: Optional[bool],
    allow_agent_read: Optional[bool],
) -> None:
    patch: Dict[str, Any] = {}
    if name is not None:
        patch["name"] = name.strip()
    if base_url is not None:
        patch["base_url"] = base_url.strip()
    if auth_mode is not None:
        patch["auth_mode"] = auth_mode
    if credential_id is not None:
        patch["credential_id"] = credential_id
    if tenant_label is not None:
        patch["tenant_label"] = tenant_label.strip()
    if tenant_values:
        patch["tenant_values"] = [v.strip() for v in tenant_values if v.strip()]
    if enabled is not None:
        patch["is_enabled"] = enabled
    if allow_agent_read is not None:
        patch["allow_agent_read"] = allow_agent_read
    if not patch:
        raise ConfigError("Provide at least one field option to update.")
    safe_id = _safe_datasource_id(datasource_id)
    with _human_client(ctx) as client:
        updated = client.request_json("PATCH", f"/api/dashboards/datasources/{safe_id}", json_body=patch)
    emit_data(updated, ctx.output_mode)


@datasources_group.command("test", help="Run a pinned read-only metadata probe against a datasource.")
@common_options
@click.argument("datasource_id")
@click.pass_obj
def datasources_test(ctx: AppContext, datasource_id: str) -> None:
    safe_id = _safe_datasource_id(datasource_id)
    with _human_client(ctx) as client:
        res = client.request_json("POST", f"/api/dashboards/datasources/{safe_id}/test")
    rows = [(k, v) for k, v in (res.items() if isinstance(res, dict) else [])]
    emit_data(res, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@datasources_group.command("delete", help="Delete a telemetry datasource (use --force to detach dashboard feeds).")
@common_options
@click.argument("datasource_id")
@click.option("--force", is_flag=True, help="Detach dependent dashboard feeds and delete.")
@click.pass_obj
def datasources_delete(ctx: AppContext, datasource_id: str, force: bool) -> None:
    safe_id = _safe_datasource_id(datasource_id)
    with _human_client(ctx) as client:
        res = client.request_json(
            "DELETE",
            f"/api/dashboards/datasources/{safe_id}",
            params={"force": "true"} if force else None,
        )
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Deleted datasource {datasource_id}.")
        return
    emit_data(res, ctx.output_mode)


__all__ = ["datasources_group"]
