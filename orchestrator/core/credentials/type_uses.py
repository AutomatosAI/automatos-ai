"""PRD-318 US-303 (D3) — one server map of which credential types something actually reads.

The credential seed holds 425 active types. Roughly 365 of them are never read by any
feature. We NEVER deactivate or delete those types (so any saved credential of all 425
types can still be opened, edited, and deleted); instead, ``GET /api/credentials/types``
annotates each type with ``use_group``, ``use_group_label``, and ``offer_in_add`` so the
Settings -> Credentials Add screen offers only the types that work here, grouped by use:

* ``connectors`` — Custom connectors (``generic_api``, ``http_basic_auth``, ``github_app``)
* ``databases`` — Databases (``postgres_credentials``, ``postgres``, ``mysql_credentials``, ``mySql``)
* ``telemetry`` — Telemetry datasources (``telemetry_bearer_token``, ``telemetry_basic_auth``, ``telemetry_custom_header``)
* ``ssh`` — SSH (``ssh_credentials``, ``sshPassword``, ``sftp``)
* ``shops_and_social`` — Shops and social (``shopifyAccessTokenApi``, ``shopifyOAuth2Api``, ``linkedInCommunityManagementOAuth2Api``)
* ``models`` — AI models (install keys) — offered ONLY when this workspace is the install's
  own workspace (``core.llm.install_credentials.install_workspace_id()``).
* ``mcp`` — For an MCP server (remaining types whose schema carries ``api_key``,
  ``access_token``, or ``username`` + ``password``).

Explicitly excluded from Add (until a screen/feature uses them):
* ``oauth2_app_connection`` (PRD-318 §7: server half exists, no screen signs it in yet)
* ``mtls_client_cert`` and ``aws_iam_workload_identity`` (used by nothing today)
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, FrozenSet, Optional, Set, Tuple

from core.llm.install_credentials import install_workspace_id

USE_GROUPS: Tuple[Tuple[str, str], ...] = (
    ("connectors", "Custom connectors"),
    ("databases", "Databases"),
    ("telemetry", "Telemetry datasources"),
    ("ssh", "SSH"),
    ("shops_and_social", "Shops and social"),
    ("models", "AI models (install keys)"),
    ("mcp", "For an MCP server"),
)
USE_GROUP_LABELS: Dict[str, str] = dict(USE_GROUPS)

CONNECTOR_TYPES: FrozenSet[str] = frozenset({
    "generic_api",
    "http_basic_auth",
    "github_app",
})
DATABASE_TYPES: FrozenSet[str] = frozenset({
    "postgres_credentials",
    "postgres",
    "mysql_credentials",
    "mySql",
})
TELEMETRY_TYPES: FrozenSet[str] = frozenset({
    "telemetry_bearer_token",
    "telemetry_basic_auth",
    "telemetry_custom_header",
})
SSH_TYPES: FrozenSet[str] = frozenset({
    "ssh_credentials",
    "sshPassword",
    "sftp",
})
SHOPS_AND_SOCIAL_TYPES: FrozenSet[str] = frozenset({
    "shopifyAccessTokenApi",
    "shopifyOAuth2Api",
    "linkedInCommunityManagementOAuth2Api",
})
MODEL_TYPES: FrozenSet[str] = frozenset({
    "openai_api",
    "anthropic_api",
    "huggingface_api",
    "aws_bedrock_api",
    "xai_api",
})

# Types with backend/driver code but no end-to-end UI or consumer yet (PRD-318 §7, US-303.4),
# plus app types that belong in Tools & Integrations / Channels rather than the MCP fallback.
UNOFFERED_EXPLICIT: FrozenSet[str] = frozenset({
    "oauth2_app_connection",
    "mtls_client_cert",
    "aws_iam_workload_identity",
    "slack_api",
})

EXPLICIT_TYPE_TO_GROUP: Dict[str, str] = {
    **{name: "connectors" for name in CONNECTOR_TYPES},
    **{name: "databases" for name in DATABASE_TYPES},
    **{name: "telemetry" for name in TELEMETRY_TYPES},
    **{name: "ssh" for name in SSH_TYPES},
    **{name: "shops_and_social" for name in SHOPS_AND_SOCIAL_TYPES},
    **{name: "models" for name in MODEL_TYPES},
}

# Fields that the SSH tool (``exec_shell._resolve_stored_ssh_credential``) reads.
SSH_REQUIRED_HOST_FIELDS: FrozenSet[str] = frozenset({"host", "username"})
SSH_AUTH_FIELDS: FrozenSet[str] = frozenset({"password", "private_key", "privateKey"})


def schema_field_names(schema_definition: Any) -> Set[str]:
    """Extract top-level field names from any CredentialType ``schema_definition`` shape."""
    raw = schema_definition
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return set()
    if isinstance(raw, dict):
        props = raw.get("properties")
        return {str(k) for k in props} if isinstance(props, dict) else set()
    if isinstance(raw, list):
        names: Set[str] = set()
        for item in raw:
            if isinstance(item, dict) and item.get("name"):
                names.add(str(item["name"]))
        return names
    return set()


def is_mcp_sendable(schema_definition: Any) -> bool:
    """Whether a credential type has fields an MCP server bearer/basic auth call can send."""
    fields = schema_field_names(schema_definition)
    return bool(fields & {"api_key", "access_token"}) or {"username", "password"} <= fields


def workspace_reads_model_keys(workspace_id: Optional[uuid.UUID]) -> bool:
    """True only when ``workspace_id`` is the install's own workspace where model keys are read."""
    if workspace_id is None:
        return False
    install_ws = install_workspace_id()
    return install_ws is not None and str(workspace_id) == str(install_ws)


def use_group_for_type(
    type_name: str,
    schema_definition: Any,
    *,
    include_model_keys: bool = False,
) -> Optional[Tuple[str, str]]:
    """Return ``(group_key, group_label)`` if ``type_name`` should be offered in Add, else ``None``."""
    name = (type_name or "").strip()
    if not name or name in UNOFFERED_EXPLICIT:
        return None
    explicit = EXPLICIT_TYPE_TO_GROUP.get(name)
    if explicit is not None:
        if explicit == "models" and not include_model_keys:
            return None
        return explicit, USE_GROUP_LABELS[explicit]
    if is_mcp_sendable(schema_definition):
        return "mcp", USE_GROUP_LABELS["mcp"]
    return None
