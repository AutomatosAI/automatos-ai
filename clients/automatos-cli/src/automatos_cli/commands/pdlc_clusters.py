"""``automatos pdlc cluster`` commands (PRD-326 Wave 2B, US-206)."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

import click

from automatos_cli.commands.options import common_options
from automatos_cli.commands.pdlc_common import human_client, validate_uuid
from automatos_cli.commands.pdlc_scorecard import _dump_yaml
from automatos_cli.context import AppContext
from automatos_cli.errors import ConfigError
from automatos_cli.output import OutputMode, emit_data

_CLUSTER_SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_K8S_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]{0,251}[a-z0-9])?$")


def _clean_items(values: Iterable[str]) -> List[str]:
    """Flatten repeatable CLI options (supporting comma-separated values) into unique trimmed strings."""
    out: List[str] = []
    for raw in values:
        for piece in str(raw).split(","):
            item = piece.strip()
            if item and item not in out:
                out.append(item)
    return out


def _require_slug(value: str) -> str:
    cleaned = (value or "").strip().lower()
    if not cleaned or not _CLUSTER_SLUG_RE.fullmatch(cleaned):
        raise ConfigError(
            f"Invalid cluster slug '{value}': expected lowercase DNS label (letters, digits, hyphens)."
        )
    return cleaned


def _require_k8s_names(values: Iterable[str], label: str) -> List[str]:
    items = _clean_items(values)
    if not items:
        raise ConfigError(f"Provide at least one {label}.")
    for item in items:
        if not _K8S_NAME_RE.fullmatch(item):
            raise ConfigError(f"Invalid {label} '{item}': expected valid Kubernetes DNS name.")
    return items


def _validate_control_plane_url(raw: str) -> str:
    cleaned = (raw or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("https", "http") or not parsed.netloc:
        raise ConfigError(f"Invalid --control-plane-url '{raw}': expected https://<host>.")
    if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ConfigError("Control plane URL must use https:// (http:// is allowed only for localhost).")
    return cleaned


def _emit_cluster_summary(ctx: AppContext, data: Any, extra_rows: Tuple[Tuple[str, Any], ...] = ()) -> None:
    if not isinstance(data, dict):
        emit_data(data, ctx.output_mode)
        return
    cluster = data.get("cluster") if isinstance(data.get("cluster"), dict) else data
    rows: List[Tuple[str, Any]] = [
        ("cluster_id", cluster.get("id") or "-"),
        ("name", cluster.get("name") or "-"),
        ("cluster_slug", cluster.get("cluster_slug") or "-"),
        ("status", cluster.get("status") or "-"),
        ("key_id", data.get("key_id") or cluster.get("key_id") or "-"),
        ("allowed_namespaces", ", ".join(cluster.get("allowed_namespaces") or []) or "-"),
        ("managed_secret_names", ", ".join(cluster.get("managed_secret_names") or []) or "-"),
    ]
    if cluster.get("sandbox_namespace"):
        rows.append(("sandbox_namespace", cluster.get("sandbox_namespace")))
    if cluster.get("revoked_at"):
        rows.append(("revoked_at", cluster.get("revoked_at")))
    if "rotation_requested" in data:
        rows.append(("rotation_requested", data.get("rotation_requested")))
    rows.extend(extra_rows)
    emit_data(data, ctx.output_mode, table_headers=("FIELD", "VALUE"), table_rows=rows)


def _emit_bootstrap_result(ctx: AppContext, data: Any) -> None:
    """Emit one-time bootstrap output without routing credential fields through output.emit_data()."""
    if ctx.output_mode in (OutputMode.JSON, OutputMode.RAW):
        click.echo(json.dumps(data, indent=2, default=str, ensure_ascii=False))
        return
    if not isinstance(data, dict):
        click.echo(str(data))
        return
    cluster = data.get("cluster") if isinstance(data.get("cluster"), dict) else {}
    if ctx.output_mode == OutputMode.QUIET:
        cluster_id = cluster.get("id")
        if cluster_id:
            click.echo(str(cluster_id))
        return
    expires_at = data.get("expires_at") or "-"
    safe_summary: Dict[str, Any] = {"cluster": cluster, "expires_at": expires_at}
    _emit_cluster_summary(
        ctx,
        safe_summary,
        (("expires_at", expires_at), ("bootstrap_status", "issued (redacted in table; see command below)")),
    )
    install_cmd = data.get("helm_install_command")
    if isinstance(install_cmd, str) and install_cmd.strip():
        click.echo("")
        click.echo("One-time Helm install command (single-use, expires in 15 minutes):")
        click.echo(install_cmd)


@click.group("cluster", help="Manage outbound PDLC Private Cluster Agents and Helm values (human auth).")
def cluster_group() -> None:
    pass


@cluster_group.command("bootstrap-token", help="Issue a single-use bootstrap token and Helm install snippet.")
@common_options
@click.option("--name", required=True, help="Human-readable cluster display name.")
@click.option("--cluster-slug", required=True, help="Unique DNS-safe cluster slug (e.g. prod-k3s-east).")
@click.option("--namespace", "namespaces", multiple=True, required=True, help="Allowed target namespace (repeatable).")
@click.option(
    "--managed-secret",
    "managed_targets",
    multiple=True,
    required=True,
    help="Allowed automatos-managed Kubernetes Secret name (repeatable).",
)
@click.option("--sandbox-namespace", default=None, help="Optional isolated namespace for ephemeral sandbox checks.")
@click.option("--capability", "capabilities", multiple=True, help="Optional cluster capability flag (repeatable).")
@click.pass_obj
def cluster_bootstrap_token(
    ctx: AppContext,
    name: str,
    cluster_slug: str,
    namespaces: Tuple[str, ...],
    managed_targets: Tuple[str, ...],
    sandbox_namespace: Optional[str],
    capabilities: Tuple[str, ...],
) -> None:
    clean_name = (name or "").strip()
    if not clean_name:
        raise ConfigError("--name must not be empty.")
    body: Dict[str, Any] = {
        "name": clean_name,
        "cluster_slug": _require_slug(cluster_slug),
        "allowed_namespaces": _require_k8s_names(namespaces, "namespace"),
        "managed_secret_names": _require_k8s_names(managed_targets, "managed resource name"),
    }
    if sandbox_namespace is not None:
        body["sandbox_namespace"] = _require_k8s_names([sandbox_namespace], "sandbox namespace")[0]
    cleaned_caps = _clean_items(capabilities)
    if cleaned_caps:
        body["capabilities"] = cleaned_caps
    with human_client(ctx) as client:
        data = client.request_json("POST", "/api/v1/pdlc/clusters/bootstrap-token", json_body=body)
    _emit_bootstrap_result(ctx, data)


@cluster_group.command("list", help="List registered outbound PDLC Cluster Agents in the active workspace.")
@common_options
@click.pass_obj
def cluster_list(ctx: AppContext) -> None:
    with human_client(ctx) as client:
        data = client.request_json("GET", "/api/v1/pdlc/clusters")
    raw_items = data.get("clusters") if isinstance(data, dict) else None
    items: List[Dict[str, Any]] = [c for c in raw_items if isinstance(c, dict)] if isinstance(raw_items, list) else []
    rows = [
        (
            c.get("id") or "-",
            c.get("name") or "-",
            c.get("cluster_slug") or "-",
            c.get("status") or "-",
            c.get("key_id") or "-",
            ",".join(c.get("allowed_namespaces") or []) or "-",
            c.get("last_heartbeat_at") or "-",
        )
        for c in items
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("ID", "NAME", "SLUG", "STATUS", "KEY_ID", "NAMESPACES", "LAST_HEARTBEAT"),
        table_rows=rows,
    )


@cluster_group.command("jobs", help="List recent signed jobs dispatched to a Cluster Agent.")
@common_options
@click.argument("cluster_id")
@click.pass_obj
def cluster_jobs(ctx: AppContext, cluster_id: str) -> None:
    clean_id = validate_uuid(cluster_id, "cluster_id")
    with human_client(ctx) as client:
        data = client.request_json("GET", f"/api/v1/pdlc/clusters/{clean_id}/jobs")
    raw_jobs = data.get("jobs") if isinstance(data, dict) else None
    jobs: List[Dict[str, Any]] = [j for j in raw_jobs if isinstance(j, dict)] if isinstance(raw_jobs, list) else []
    rows = [
        (
            j.get("id") or "-",
            j.get("job_type") or "-",
            j.get("target_namespace") or "-",
            j.get("status") or "-",
            j.get("key_id") or "-",
            j.get("envelope_purged") if "envelope_purged" in j else "-",
            j.get("completed_at") or j.get("created_at") or "-",
        )
        for j in jobs
    ]
    emit_data(
        data,
        ctx.output_mode,
        table_headers=("JOB_ID", "TYPE", "NAMESPACE", "STATUS", "KEY_ID", "PURGED", "TIMESTAMP"),
        table_rows=rows,
    )


@cluster_group.command("rotate-keys", help="Rotate signing/encryption keys for a Cluster Agent.")
@common_options
@click.argument("cluster_id")
@click.option(
    "--agent-public-key",
    "ed25519_pubkey",
    default=None,
    help="Optional replacement Ed25519 agent public key (base64/PEM).",
)
@click.option(
    "--secret-encryption-public-key",
    "x25519_pubkey",
    default=None,
    help="Optional replacement X25519 sealed-box public key (base64).",
)
@click.pass_obj
def cluster_rotate_keys(
    ctx: AppContext,
    cluster_id: str,
    ed25519_pubkey: Optional[str],
    x25519_pubkey: Optional[str],
) -> None:
    clean_id = validate_uuid(cluster_id, "cluster_id")
    body: Dict[str, Any] = {}
    if ed25519_pubkey is not None and ed25519_pubkey.strip():
        body["agent_public_key_ed25519"] = ed25519_pubkey.strip()
    if x25519_pubkey is not None and x25519_pubkey.strip():
        body["secret_encryption_public_key_x25519"] = x25519_pubkey.strip()
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/clusters/{clean_id}/rotate-keys", json_body=body)
    _emit_cluster_summary(ctx, data)


@cluster_group.command("revoke", help="Immediately revoke a Cluster Agent and invalidate its polling credentials.")
@common_options
@click.argument("cluster_id")
@click.pass_obj
def cluster_revoke(ctx: AppContext, cluster_id: str) -> None:
    clean_id = validate_uuid(cluster_id, "cluster_id")
    with human_client(ctx) as client:
        data = client.request_json("POST", f"/api/v1/pdlc/clusters/{clean_id}/revoke", json_body={})
    _emit_cluster_summary(ctx, data)


@cluster_group.command("helm-values", help="Generate a zero-plaintext-secret values.yaml snippet locally for Helm.")
@common_options
@click.option("--cluster-slug", required=True, help="Unique DNS-safe cluster slug (e.g. prod-k3s-east).")
@click.option("--namespace", "namespaces", multiple=True, required=True, help="Allowed target namespace (repeatable).")
@click.option(
    "--managed-secret",
    "managed_targets",
    multiple=True,
    required=True,
    help="Allowed automatos-managed Kubernetes Secret name (repeatable).",
)
@click.option(
    "--control-plane-url",
    default="https://api.automatos.app",
    show_default=True,
    help="Automatos SaaS or enterprise control plane base URL.",
)
@click.option("--sandbox-namespace", default=None, help="Optional isolated namespace for ephemeral sandbox checks.")
@click.pass_obj
def cluster_helm_values(
    ctx: AppContext,
    cluster_slug: str,
    namespaces: Tuple[str, ...],
    managed_targets: Tuple[str, ...],
    control_plane_url: str,
    sandbox_namespace: Optional[str],
) -> None:
    slug = _require_slug(cluster_slug)
    allowed_ns = _require_k8s_names(namespaces, "namespace")
    target_names = _require_k8s_names(managed_targets, "managed resource name")
    cp_url = _validate_control_plane_url(control_plane_url)
    clean_sandbox = _require_k8s_names([sandbox_namespace], "sandbox namespace")[0] if sandbox_namespace is not None else ""
    values: Dict[str, Any] = {
        "controlPlaneUrl": cp_url,
        "clusterSlug": slug,
        "allowInsecureHttp": False,
        "bootstrapToken": "",
        "existingBootstrapSecret": "",
        "allowedNamespaces": allowed_ns,
        "managedSecretNames": target_names,
        "sandboxNamespace": clean_sandbox,
        "podSecurityContext": {"runAsNonRoot": True},
        "securityContext": {
            "readOnlyRootFilesystem": True,
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
        },
    }
    header = (
        "# Automatos Cluster Agent Helm values (zero plaintext secrets)\n"
        "# Pass single-use token via --set bootstrapToken=<token> or set existingBootstrapSecret\n"
    )
    yaml_text = header + _dump_yaml(values)
    if ctx.output_mode == OutputMode.JSON:
        click.echo(json.dumps({"values": values, "yaml": yaml_text}, indent=2, ensure_ascii=False))
        return
    click.echo(yaml_text)


__all__ = ["cluster_group"]
