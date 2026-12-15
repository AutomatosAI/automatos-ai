"""``automatos credentials`` — human-authenticated Credential Store & Cloud Vault commands (PRD-309 Wave 4)."""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

import click

from automatos_cli.commands.options import common_options
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import OutputMode, emit_data
from automatos_cli.rest_client import HumanApiClient
from automatos_cli.session import resolve_human_connection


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
        timeout=conn.timeout,
        allow_insecure_http=conn.allow_insecure_http,
        verbose=ctx.verbose,
        transport=ctx.transport,
    )


def _resolve_type_id(client: HumanApiClient, cred_type: str) -> int:
    if cred_type.isdigit():
        return int(cred_type)
    types = client.request_json("GET", "/api/credentials/types", params={"active_only": "true"})
    items = types if isinstance(types, list) else (types.get("items") or [])
    for entry in items:
        if isinstance(entry, dict) and str(entry.get("name") or "").lower() == cred_type.strip().lower():
            return int(entry["id"])
    raise ConfigError(f"Credential type '{cred_type}' was not found on this Automatos server.")


def _read_secret_data(secret_stdin: bool, secret_field: str) -> Dict[str, Any]:
    if secret_stdin:
        raw = sys.stdin.read().strip()
    else:
        if not sys.stdin.isatty():
            raise ConfigError(
                "No TTY available for hidden secret prompt; pipe secret JSON or token via --secret-stdin."
            )
        raw = click.prompt(f"Secret value ({secret_field} or JSON object)", hide_input=True, err=True).strip()
    if not raw:
        raise ConfigError("Secret input cannot be empty.")
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise ConfigError(f"Invalid JSON secret payload on stdin: {exc}") from exc
        if not isinstance(parsed, dict) or not parsed:
            raise ConfigError("JSON secret payload must be a non-empty object.")
        return parsed
    return {secret_field: raw}


@click.group(help="Manage workspace credentials and external cloud vault references (human auth).")
def credentials_group() -> None:
    pass


@credentials_group.command("list", help="List workspace credentials (redacted metadata only).")
@common_options
@click.option("--active-only/--all", default=True, help="Show only active credentials (default).")
@click.pass_obj
def credentials_list(ctx: AppContext, active_only: bool) -> None:
    with _human_client(ctx) as client:
        raw = client.request_json("GET", "/api/credentials/", params={"active_only": str(active_only).lower()})
    items: List[Dict[str, Any]] = raw if isinstance(raw, list) else list(raw.get("items") or [])
    rows = [
        (i.get("id"), i.get("name"), i.get("source_kind") or "internal_encrypted", i.get("test_status") or "not_tested")
        for i in items
    ]
    emit_data(items, ctx.output_mode, table_headers=("ID", "NAME", "SOURCE", "STATUS"), table_rows=rows)


@credentials_group.command("get", help="Show redacted metadata for one credential (zero plaintext).")
@common_options
@click.argument("credential_id", type=int)
@click.pass_obj
def credentials_get(ctx: AppContext, credential_id: int) -> None:
    with _human_client(ctx) as client:
        data = client.request_json("GET", f"/api/credentials/{credential_id}")
    rows = [(k, v) for k, v in data.items() if k != "encrypted_data"]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@credentials_group.command("used-by", help="Show integrations and datasources referencing a credential.")
@common_options
@click.argument("credential_id", type=int)
@click.pass_obj
def credentials_used_by(ctx: AppContext, credential_id: int) -> None:
    with _human_client(ctx) as client:
        data = client.request_json("GET", f"/api/credentials/{credential_id}/used-by")
    refs = list(data.get("references") or []) if isinstance(data, dict) else []
    rows = [(r.get("kind"), r.get("id"), r.get("name")) for r in refs]
    emit_data(data, ctx.output_mode, table_headers=("KIND", "ID", "NAME"), table_rows=rows)


@credentials_group.command("test", help="Test a credential or external vault reference.")
@common_options
@click.argument("credential_id", type=int)
@click.pass_obj
def credentials_test(ctx: AppContext, credential_id: int) -> None:
    with _human_client(ctx) as client:
        data = client.request_json("POST", f"/api/credentials/{credential_id}/test")
    rows = [(k, v) for k, v in (data.items() if isinstance(data, dict) else [])]
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


@credentials_group.command("delete", help="Delete a credential (use --force to detach references).")
@common_options
@click.argument("credential_id", type=int)
@click.option("--force", is_flag=True, help="Force deletion even if referenced by integrations.")
@click.pass_obj
def credentials_delete(ctx: AppContext, credential_id: int, force: bool) -> None:
    with _human_client(ctx) as client:
        data = client.request_json(
            "DELETE",
            f"/api/credentials/{credential_id}",
            params={"force": "true"} if force else None,
        )
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Deleted credential #{credential_id}.")
        return
    emit_data(data or {"deleted": True, "id": credential_id}, ctx.output_mode)


@credentials_group.command(
    "create",
    help="Create an encrypted credential (reads secret strictly from --secret-stdin or hidden prompt).",
)
@common_options
@click.option("--name", required=True, help="Credential display name.")
@click.option("--type", "cred_type", required=True, help="Credential type name or numeric ID (e.g. telemetry_bearer_token).")
@click.option("--secret-stdin", is_flag=True, help="Read secret JSON object or raw token from stdin.")
@click.option("--secret-field", default="token", show_default=True, help="Field name when stdin is a single raw value.")
@click.option("--description", default=None, help="Optional description.")
@click.pass_obj
def credentials_create(
    ctx: AppContext,
    name: str,
    cred_type: str,
    secret_stdin: bool,
    secret_field: str,
    description: Optional[str],
) -> None:
    secret_data = _read_secret_data(secret_stdin, secret_field)
    with _human_client(ctx) as client:
        type_id = _resolve_type_id(client, cred_type)
        payload: Dict[str, Any] = {
            "name": name.strip(),
            "credential_type_id": type_id,
            "source_kind": "internal_encrypted",
            "credential_data": secret_data,
        }
        if description:
            payload["description"] = description
        created = client.request_json("POST", "/api/credentials/", json_body=payload)
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Created credential #{created.get('id')} ({created.get('name')}).")
        return
    emit_data(created, ctx.output_mode)


@credentials_group.command(
    "add-vault-ref",
    help="Register an external cloud vault reference (AWS Secrets Manager or Azure Key Vault, zero secret copy).",
)
@common_options
@click.option("--name", required=True, help="Credential display name.")
@click.option("--type", "cred_type", required=True, help="Credential type name or numeric ID.")
@click.option(
    "--source-kind",
    required=True,
    type=click.Choice(["aws_secrets_manager", "azure_key_vault"]),
    help="External cloud secret source.",
)
@click.option("--secret-arn", default=None, help="AWS Secrets Manager secret ARN.")
@click.option("--role-arn", default=None, help="AWS IAM Role ARN to assume (with workspace ExternalId).")
@click.option("--region", default=None, help="Optional AWS region override.")
@click.option("--vault-url", default=None, help="Azure Key Vault HTTPS URL (https://<vault>.vault.azure.net).")
@click.option("--secret-name", default=None, help="Azure Key Vault secret name.")
@click.option("--json-key", default=None, help="Optional JSON key inside a JSON secret.")
@click.pass_obj
def credentials_add_vault_ref(
    ctx: AppContext,
    name: str,
    cred_type: str,
    source_kind: str,
    secret_arn: Optional[str],
    role_arn: Optional[str],
    region: Optional[str],
    vault_url: Optional[str],
    secret_name: Optional[str],
    json_key: Optional[str],
) -> None:
    ext_cfg: Dict[str, Any]
    if source_kind == "aws_secrets_manager":
        if not secret_arn:
            raise ConfigError("--secret-arn is required for --source-kind aws_secrets_manager.")
        ext_cfg = {"secret_arn": secret_arn.strip()}
        if role_arn:
            ext_cfg["role_arn"] = role_arn.strip()
        if region:
            ext_cfg["region"] = region.strip()
    else:
        if not vault_url or not secret_name:
            raise ConfigError("--vault-url and --secret-name are required for --source-kind azure_key_vault.")
        ext_cfg = {"vault_url": vault_url.strip(), "secret_name": secret_name.strip()}
    if json_key:
        ext_cfg["json_key"] = json_key.strip()

    with _human_client(ctx) as client:
        type_id = _resolve_type_id(client, cred_type)
        created = client.request_json(
            "POST",
            "/api/credentials/",
            json_body={
                "name": name.strip(),
                "credential_type_id": type_id,
                "source_kind": source_kind,
                "external_source_config": ext_cfg,
            },
        )
    if ctx.output_mode == OutputMode.TABLE:
        click.echo(f"Registered vault reference #{created.get('id')} ({created.get('name')}, {source_kind}).")
        return
    emit_data(created, ctx.output_mode)


__all__ = ["credentials_group"]
