"""PRD-309 Wave 1: External secret source validation, schema field helpers & deny-lists.

Supports ``source_kind`` values:
- ``internal_encrypted`` (Fernet-encrypted JSON in ``credentials.encrypted_data``)
- ``aws_secrets_manager`` (non-secret ARN/role reference; zero secret bytes in Postgres)
- ``azure_key_vault`` (non-secret Key Vault URL/secret name; zero secret bytes in Postgres)
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from config import config
from core import editions

SOURCE_INTERNAL = "internal_encrypted"
SOURCE_AWS_SM = "aws_secrets_manager"
SOURCE_AZURE_KV = "azure_key_vault"
VALID_SOURCE_KINDS: FrozenSet[str] = frozenset({
    SOURCE_INTERNAL,
    SOURCE_AWS_SM,
    SOURCE_AZURE_KV,
})

# Built-in immutable platform secret prefixes (ENT-021 D-192) — never overridable via env.
_IMMUTABLE_AWS_DENY_PREFIXES: Tuple[str, ...] = ("atm/", "atm-admin/")

_AWS_REGION_RE = re.compile(r"^[a-z]{2}(?:-[a-z]+)+-\d+$")
_AWS_SECRET_ARN_RE = re.compile(
    r"^arn:aws(?:-[a-z]+)?:secretsmanager:([a-z]{2}(?:-[a-z]+)+-\d+):(\d{12}):secret:([A-Za-z0-9/_+=.@-]+)$"
)
_AWS_ROLE_ARN_RE = re.compile(
    r"^arn:aws(?:-[a-z]+)?:iam::(\d{12}):role/([A-Za-z0-9_+=,.@/-]+)$"
)
_AWS_VERSION_STAGE_RE = re.compile(r"^(?:AWSCURRENT|AWSPREVIOUS|[A-Za-z0-9_-]{1,64})$")
_AZURE_VAULT_URL_RE = re.compile(r"^https://([a-z][a-z0-9-]{1,22}[a-z0-9])\.vault\.azure\.net$")
_AZURE_ARM_VAULT_RE = re.compile(
    r"^/subscriptions/[^/]+/resourcegroups/[^/]+/providers/microsoft\.keyvault/vaults/([a-z][a-z0-9-]{1,22}[a-z0-9])$",
    re.IGNORECASE,
)
_AZURE_SECRET_NAME_RE = re.compile(r"^[0-9a-zA-Z-]{1,127}$")
_AZURE_SECRET_VERSION_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_JSON_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")

_FORBIDDEN_AWS_ROLE_SEGMENTS = ("automatos/", "automatos-bootstrap/")
_FORBIDDEN_AWS_ROLE_PREFIXES = ("atm-", "automatos-")


class ExternalSourceValidationError(ValueError):
    """Raised when an external secret source configuration violates security or schema rules."""


def schema_field_list(schema_definition: Any) -> List[Dict[str, Any]]:
    """Normalize a CredentialType ``schema_definition`` into a list of field dicts."""
    if isinstance(schema_definition, str):
        try:
            schema_definition = json.loads(schema_definition)
        except ValueError:
            return []
    if isinstance(schema_definition, dict) and "properties" in schema_definition:
        required = set(schema_definition.get("required") or [])
        out: List[Dict[str, Any]] = []
        for name, prop in schema_definition["properties"].items():
            if not isinstance(prop, dict):
                continue
            item = dict(prop)
            item["name"] = name
            item["required"] = name in required
            out.append(item)
        return out
    if isinstance(schema_definition, list):
        return [f for f in schema_definition if isinstance(f, dict) and f.get("name")]
    return []


def is_secret_field(field: Dict[str, Any]) -> bool:
    """True when a schema field holds secret material (password / token / key)."""
    if field.get("type") == "password" or field.get("format") == "password":
        return True
    type_opts = field.get("typeOptions")
    if isinstance(type_opts, dict) and bool(type_opts.get("password")):
        return True
    return False


def secret_field_names(schema_definition: Any) -> FrozenSet[str]:
    return frozenset(
        str(f["name"]) for f in schema_field_list(schema_definition) if is_secret_field(f)
    )


def plain_field_names(schema_definition: Any) -> FrozenSet[str]:
    return frozenset(
        str(f["name"])
        for f in schema_field_list(schema_definition)
        if not is_secret_field(f) and f.get("type") != "hidden"
    )


def split_plain_and_secret_flags(
    schema_definition: Any,
    data: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[str]]:
    """Return ``(plain_fields, secrets_set)`` — never returning any secret value."""
    if not isinstance(data, dict):
        return {}, []
    secrets = secret_field_names(schema_definition)
    plains = plain_field_names(schema_definition)
    plain_out = {k: v for k, v in data.items() if k in plains}
    secrets_set = sorted(
        k for k in secrets if isinstance(data.get(k), str) and data[k] != ""
    )
    return plain_out, secrets_set


def compute_actor_hash(user_id: Optional[str]) -> Optional[str]:
    """Deterministic pseudonymous HMAC-SHA256 actor hash for GDPR Art. 17 audit retention."""
    if not user_id:
        return None
    salt = (config.CREDENTIAL_ENCRYPTION_KEY or "automatos-audit-salt").encode("utf-8")
    return hmac.new(salt, str(user_id).encode("utf-8"), hashlib.sha256).hexdigest()


def _denied_aws_prefixes() -> Tuple[str, ...]:
    extra = [
        p.strip().lstrip("/").lower()
        for p in (config.EXTERNAL_VAULT_DENY_AWS_PREFIXES or "").split(",")
        if p.strip()
    ]
    return tuple(dict.fromkeys((*_IMMUTABLE_AWS_DENY_PREFIXES, *extra)))


def _canonical_azure_vault_host(entry: str) -> Optional[str]:
    raw = (entry or "").strip().rstrip("/")
    if not raw:
        return None
    arm = _AZURE_ARM_VAULT_RE.match(raw)
    if arm:
        return f"{arm.group(1).lower()}.vault.azure.net"
    low = raw.lower()
    if low.startswith("https://"):
        low = low[len("https://"):]
    if low.endswith(".vault.azure.net") and "/" not in low:
        return low
    return None


def _denied_azure_vault_hosts() -> FrozenSet[str]:
    hosts: List[str] = []
    for item in (config.EXTERNAL_VAULT_DENY_AZURE_VAULTS or "").split(","):
        host = _canonical_azure_vault_host(item)
        if host:
            hosts.append(host)
    return frozenset(hosts)


def _validate_plain_fields(
    raw_plain: Any,
    schema_definition: Any,
    secrets: FrozenSet[str],
    plains: FrozenSet[str],
) -> Dict[str, str]:
    if not isinstance(raw_plain, dict):
        raise ExternalSourceValidationError("external_source_config.plain_fields must be a JSON object")
    schema_fields = schema_field_list(schema_definition)
    clean_plain: Dict[str, str] = {}
    for k, v in raw_plain.items():
        if k in secrets:
            raise ExternalSourceValidationError(
                f"Secret field '{k}' cannot be stored in external_source_config.plain_fields"
            )
        if schema_fields and k not in plains:
            raise ExternalSourceValidationError(
                f"Unknown non-secret field '{k}' in external_source_config.plain_fields"
            )
        clean_plain[str(k)] = "" if v is None else str(v)
    for field in schema_fields:
        name = field.get("name")
        if (
            name
            and name not in secrets
            and field.get("required")
            and "default" not in field
            and not clean_plain.get(name, "").strip()
        ):
            raise ExternalSourceValidationError(
                f"Required non-secret field '{name}' must be provided in external_source_config.plain_fields"
            )
    return clean_plain


def _validate_field_map(raw_map: Any, secrets: FrozenSet[str]) -> Optional[Dict[str, str]]:
    if raw_map is None:
        return None
    if not isinstance(raw_map, dict) or not raw_map:
        raise ExternalSourceValidationError("external_source_config.field_map must be a non-empty object")
    clean_map: Dict[str, str] = {}
    for field_name, remote_key in raw_map.items():
        if field_name not in secrets:
            raise ExternalSourceValidationError(
                f"field_map target '{field_name}' is not a secret field of this credential type"
            )
        rk = str(remote_key).strip()
        if not _JSON_KEY_RE.match(rk):
            raise ExternalSourceValidationError(f"field_map key '{rk}' is invalid")
        clean_map[str(field_name)] = rk
    return clean_map


def _validate_plain_and_mapping(
    cfg: Dict[str, Any],
    schema_definition: Any,
) -> Tuple[Dict[str, str], Optional[Dict[str, str]], Optional[str]]:
    secrets = secret_field_names(schema_definition)
    plains = plain_field_names(schema_definition)
    clean_plain = _validate_plain_fields(cfg.get("plain_fields") or {}, schema_definition, secrets, plains)
    json_key = cfg.get("json_key")
    if json_key is not None:
        json_key = str(json_key).strip()
        if not _JSON_KEY_RE.match(json_key):
            raise ExternalSourceValidationError("external_source_config.json_key is invalid")
    clean_map = _validate_field_map(cfg.get("field_map"), secrets)
    return clean_plain, clean_map, json_key


def _validate_aws_role_arn(role_arn: str) -> str:
    role_arn = role_arn.strip()
    m = _AWS_ROLE_ARN_RE.match(role_arn)
    if not m:
        raise ExternalSourceValidationError("role_arn must be a valid AWS IAM role ARN")
    pod_role = (config.AWS_ROLE_ARN or "").strip()
    if pod_role and role_arn.lower() == pod_role.lower():
        raise ExternalSourceValidationError("role_arn cannot target the Automatos orchestrator pod IAM role")
    role_path_and_name = m.group(2)
    low = role_path_and_name.lower()
    if any(f"/{seg}" in f"/{low}" for seg in _FORBIDDEN_AWS_ROLE_SEGMENTS):
        raise ExternalSourceValidationError("role_arn cannot target an Automatos platform IAM role path")
    leaf = low.rsplit("/", 1)[-1]
    if any(leaf.startswith(pref) for pref in _FORBIDDEN_AWS_ROLE_PREFIXES):
        raise ExternalSourceValidationError("role_arn cannot target an Automatos platform IAM role")
    return role_arn


def _parse_aws_secret_arn(cfg: Dict[str, Any]) -> Tuple[str, str]:
    secret_arn = str(cfg.get("secret_arn") or "").strip()
    m = _AWS_SECRET_ARN_RE.match(secret_arn)
    if not m:
        raise ExternalSourceValidationError(
            "secret_arn must be a valid AWS Secrets Manager ARN (arn:aws:secretsmanager:<region>:<acct>:secret:<name>)"
        )
    arn_region, secret_name = m.group(1), m.group(3)
    region = str(cfg.get("region") or arn_region).strip()
    if not _AWS_REGION_RE.match(region):
        raise ExternalSourceValidationError("region must be a valid AWS region identifier")
    if region != arn_region:
        raise ExternalSourceValidationError(
            f"region ({region}) must match the region in secret_arn ({arn_region})"
        )
    normalized_name = secret_name.lstrip("/").lower()
    for prefix in _denied_aws_prefixes():
        if normalized_name.startswith(prefix):
            raise ExternalSourceValidationError(
                f"secret_arn targets a platform-reserved prefix ({prefix}) and is refused"
            )
    return secret_arn, region


def _optional_aws_version_stage(cfg: Dict[str, Any]) -> Optional[str]:
    raw = cfg.get("version_stage")
    if raw is None or not str(raw).strip():
        return None
    stage = str(raw).strip()
    if not _AWS_VERSION_STAGE_RE.match(stage):
        raise ExternalSourceValidationError("version_stage has an invalid format")
    return stage


def validate_aws_secrets_manager_config(
    cfg: Dict[str, Any],
    schema_definition: Any,
) -> Dict[str, Any]:
    secret_arn, region = _parse_aws_secret_arn(cfg)
    role_arn_raw = cfg.get("role_arn")
    role_arn: Optional[str] = None
    if role_arn_raw is not None and str(role_arn_raw).strip():
        role_arn = _validate_aws_role_arn(str(role_arn_raw))
    elif editions.current().multi_person:
        raise ExternalSourceValidationError(
            "role_arn is required for aws_secrets_manager on multi-person / Enterprise / SaaS installs"
        )
    version_stage = _optional_aws_version_stage(cfg)
    plain_fields, field_map, json_key = _validate_plain_and_mapping(cfg, schema_definition)
    out: Dict[str, Any] = {"secret_arn": secret_arn, "region": region, "plain_fields": plain_fields}
    for k, v in (("role_arn", role_arn), ("version_stage", version_stage), ("json_key", json_key), ("field_map", field_map)):
        if v:
            out[k] = v
    return out


def _rule_matches_azure_target(rule: Any, vault_host: str, secret_name: str) -> bool:
    if isinstance(rule, str):
        return _canonical_azure_vault_host(rule) == vault_host
    if isinstance(rule, dict):
        allowed_host = _canonical_azure_vault_host(str(rule.get("vault_url") or ""))
        prefix = str(rule.get("secret_prefix") or "")
        return allowed_host == vault_host and (not prefix or secret_name.lower().startswith(prefix.lower()))
    return False


def _check_azure_workspace_allowlist(workspace_id: Any, vault_host: str, secret_name: str) -> None:
    if not editions.current().multi_person:
        return
    raw = config.EXTERNAL_VAULT_AZURE_WORKSPACE_ALLOWLIST
    if not raw:
        raise ExternalSourceValidationError(
            "azure_key_vault requires EXTERNAL_VAULT_AZURE_WORKSPACE_ALLOWLIST on multi-workspace installs"
        )
    try:
        mapping = json.loads(raw)
    except ValueError as exc:
        raise ExternalSourceValidationError("EXTERNAL_VAULT_AZURE_WORKSPACE_ALLOWLIST is not valid JSON") from exc
    if not isinstance(mapping, dict):
        raise ExternalSourceValidationError("EXTERNAL_VAULT_AZURE_WORKSPACE_ALLOWLIST must be a JSON object")
    rules = mapping.get(str(workspace_id))
    if not isinstance(rules, list) or not rules:
        raise ExternalSourceValidationError("This workspace is not authorized to reference Azure Key Vault secrets")
    if not any(_rule_matches_azure_target(rule, vault_host, secret_name) for rule in rules):
        raise ExternalSourceValidationError(
            "Requested Azure Key Vault or secret name is outside this workspace's allowlist"
        )


def _optional_azure_secret_version(cfg: Dict[str, Any]) -> Optional[str]:
    raw = cfg.get("secret_version")
    if raw is None or not str(raw).strip():
        return None
    ver = str(raw).strip()
    if not _AZURE_SECRET_VERSION_RE.match(ver):
        raise ExternalSourceValidationError("secret_version must be a 32-character hex version ID")
    return ver


def validate_azure_key_vault_config(
    cfg: Dict[str, Any],
    schema_definition: Any,
    *,
    workspace_id: Any,
) -> Dict[str, Any]:
    if editions.current().hosts_automatos_cloud:
        raise ExternalSourceValidationError(
            "azure_key_vault external secret sources are not supported on Automatos Cloud SaaS"
        )
    if cfg.get("managed_identity_client_id"):
        raise ExternalSourceValidationError(
            "managed_identity_client_id cannot be supplied by workspace callers; pod Workload Identity is platform-bound"
        )
    vault_url = str(cfg.get("vault_url") or "").strip().rstrip("/").lower()
    m = _AZURE_VAULT_URL_RE.match(vault_url)
    if not m:
        raise ExternalSourceValidationError(
            "vault_url must be a valid Azure Key Vault HTTPS URL (https://<name>.vault.azure.net)"
        )
    vault_host = f"{m.group(1)}.vault.azure.net"
    if vault_host in _denied_azure_vault_hosts():
        raise ExternalSourceValidationError("vault_url targets a platform-reserved Key Vault and is refused")
    secret_name = str(cfg.get("secret_name") or "").strip()
    if not _AZURE_SECRET_NAME_RE.match(secret_name):
        raise ExternalSourceValidationError(
            "secret_name must match Azure Key Vault naming rules (^[0-9a-zA-Z-]{1,127}$)"
        )
    secret_version = _optional_azure_secret_version(cfg)
    _check_azure_workspace_allowlist(workspace_id, vault_host, secret_name)
    plain_fields, field_map, json_key = _validate_plain_and_mapping(cfg, schema_definition)
    out: Dict[str, Any] = {"vault_url": vault_url, "secret_name": secret_name, "plain_fields": plain_fields}
    for k, v in (("secret_version", secret_version), ("json_key", json_key), ("field_map", field_map)):
        if v:
            out[k] = v
    return out


def validate_external_source_config(
    source_kind: str,
    cfg: Optional[Dict[str, Any]],
    schema_definition: Any,
    *,
    workspace_id: Any,
) -> Dict[str, Any]:
    """Validate and canonicalize ``external_source_config`` for a non-internal ``source_kind``."""
    if source_kind not in VALID_SOURCE_KINDS or source_kind == SOURCE_INTERNAL:
        raise ExternalSourceValidationError(f"Unsupported external source_kind: {source_kind!r}")
    if not isinstance(cfg, dict):
        raise ExternalSourceValidationError("external_source_config is required for external secret sources")
    if editions.current().multi_person and workspace_id is None:
        raise ExternalSourceValidationError("workspace_id is required for external secret sources")
    if source_kind == SOURCE_AWS_SM:
        return validate_aws_secrets_manager_config(cfg, schema_definition)
    return validate_azure_key_vault_config(cfg, schema_definition, workspace_id=workspace_id)


def _parse_json_object(payload: str, reason: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(payload)
    except ValueError as exc:
        raise ExternalSourceValidationError(f"Remote secret is not valid JSON required by {reason}") from exc
    if not isinstance(parsed, dict):
        raise ExternalSourceValidationError(f"Remote secret JSON must be an object for {reason}")
    return parsed


def _apply_field_map(payload: str, field_map: Dict[str, str], result: Dict[str, Any]) -> Dict[str, Any]:
    parsed = _parse_json_object(payload, "field_map")
    for target_field, remote_key in field_map.items():
        if remote_key not in parsed or parsed[remote_key] is None:
            raise ExternalSourceValidationError(f"Remote secret JSON is missing key '{remote_key}'")
        result[target_field] = str(parsed[remote_key])
    return result


def map_remote_secret_to_fields(
    payload: str,
    cfg: Dict[str, Any],
    schema_definition: Any,
) -> Dict[str, Any]:
    """Map a fetched remote payload string (raw or JSON) + ``plain_fields`` into credential dict."""
    result: Dict[str, Any] = dict(cfg.get("plain_fields") or {})
    secrets = sorted(secret_field_names(schema_definition))
    if cfg.get("field_map"):
        return _apply_field_map(payload, cfg["field_map"], result)

    json_key = cfg.get("json_key")
    if json_key:
        parsed = _parse_json_object(payload, f"json_key '{json_key}'")
        if json_key not in parsed or parsed[json_key] is None:
            raise ExternalSourceValidationError(f"Remote secret JSON is missing key '{json_key}'")
        value = str(parsed[json_key])
    else:
        try:
            parsed = json.loads(payload)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and parsed.get("type") == "service_account" and "private_key" in parsed and "service_account_json" in secrets:
            result["service_account_json"] = payload
            result.setdefault("auth_mode", "service_account")
            return result
        if isinstance(parsed, dict) and any(k in parsed for k in secrets):
            for k in secrets:
                if parsed.get(k) is not None:
                    result[k] = str(parsed[k])
            return result
        value = payload

    result[secrets[0] if secrets else "value"] = value
    return result


def secret_names_for_external_config(cfg: Optional[Dict[str, Any]], schema_definition: Any) -> List[str]:
    """Return the secret field names supplied by an external secret reference (for UI display)."""
    if not isinstance(cfg, dict):
        return []
    field_map = cfg.get("field_map")
    if isinstance(field_map, dict) and field_map:
        return sorted(str(k) for k in field_map.keys())
    return sorted(secret_field_names(schema_definition))


_PII_AUDIT_KEYS = frozenset({
    "email", "user_email", "ip", "ip_address", "user_name", "username", "actor_email", "user_id",
})


def _scrub_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _scrub_value(v) for k, v in value.items() if str(k).lower() not in _PII_AUDIT_KEYS}
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    return value


def scrub_audit_metadata(meta: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Recursively strip PII-bearing keys from ``credential_audit_logs.metadata`` during GDPR Art. 17 purge."""
    if not isinstance(meta, dict):
        return meta
    return _scrub_value(meta)
