"""Workspace MCP-Out server registry and agent tool offering seam (PRD-295 Wave 2 · S2.1/S2.2).

Stored in ``workspace_tool_config`` with ``tool_id = "mcp:<slug>"`` (no new table required):
- Enforces fail-closed explicit ``allow_tools`` allowlist (empty = 0 tools offered) and ``max_tools <= 30``
- Keeps the admin's ``read_only_tools`` ("Only reads"): pinned tools that run without approval even when
  the server marks none of its tools ``readOnlyHint`` (``policy.classify_mcp_tool`` rule 2)
- Sanitizes remote tool names (``^[A-Za-z0-9_-]{1,64}$``), descriptions (<=1000 chars), and
  input schemas (``type == "object"``, <=16 KB JSON)
- Preserves dual-grant agent ceiling (``server.agents`` ∩ ``agent.configuration.mcp_servers``)
- Exposes OpenAI tool schemas named ``mcp_<server>_<tool>`` via ``offers_mcp_tools``
"""

from __future__ import annotations

import functools
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse
from uuid import UUID

from modules.tools.mcp_out.client import strip_icons
from modules.tools.mcp_out.policy import classify_mcp_tool

logger = logging.getLogger(__name__)

TOOL_ID_PREFIX = "mcp:"
AGENT_CONFIG_KEY = "mcp_servers"
SERVER_NAME_RE = re.compile(r"^[a-z][a-z0-9]{1,19}$")
FULL_MCP_NAME_RE = re.compile(r"^mcp_([a-z][a-z0-9]{1,19})_([A-Za-z0-9_-]{1,39})$")
MAX_TOOLS_CAP = 30
MAX_AGENTS_PER_SERVER = 50
MAX_DESCRIPTION_CHARS = 1000
MAX_SCHEMA_BYTES = 16_384

Schemas = List[Dict[str, Any]]


class McpConfigError(ValueError):
    """Raised when an MCP-Out server configuration is invalid."""


@dataclass(frozen=True)
class InstalledMcpServer:
    """One workspace-registered remote/in-VPC MCP server."""

    name: str
    display_name: str
    endpoint_url: str
    credential_id: Optional[int]
    allow_tools: Tuple[str, ...]
    max_tools: int
    trust_read_only_hints: bool
    agents: Tuple[int, ...]
    cached_tools: Tuple[Dict[str, Any], ...]
    read_only_tools: Tuple[str, ...] = ()


def _uuid(val: Any) -> UUID:
    return val if isinstance(val, UUID) else UUID(str(val))


def tool_id_for(server_name: str) -> str:
    return f"{TOOL_ID_PREFIX}{server_name}"


def full_mcp_tool_name(server_name: str, remote_tool_name: str) -> str:
    """Build an OpenAI/Anthropic-safe tool name ``mcp_<server>_<tool>`` (<=64 chars, ``[A-Za-z0-9_-]``)."""
    prefix = f"mcp_{server_name}_"
    budget = max(1, min(39, 64 - len(prefix)))
    safe_tool = re.sub(r"[^A-Za-z0-9_-]", "_", str(remote_tool_name or "")).strip("_")[:budget] or "tool"
    return f"{prefix}{safe_tool}"


def split_mcp_tool_name(name: Any) -> Optional[Tuple[str, str]]:
    if not isinstance(name, str) or len(name) > 64:
        return None
    match = FULL_MCP_NAME_RE.fullmatch(name)
    return (match.group(1), match.group(2)) if match else None


def validate_server_name(name: str) -> str:
    cleaned = (name or "").strip().lower()
    if not SERVER_NAME_RE.fullmatch(cleaned):
        raise McpConfigError("MCP server name must be 2-20 lowercase letters/digits starting with a letter.")
    return cleaned


def _sanitize_tool_meta(raw: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    cleaned = strip_icons(dict(raw))
    name = str(cleaned.get("name") or "").strip()
    if not name or len(name) > 128:
        return None
    cleaned["name"] = name
    cleaned["description"] = str(cleaned.get("description") or name)[:MAX_DESCRIPTION_CHARS]
    schema = cleaned.get("inputSchema")
    if isinstance(schema, Mapping) and schema.get("type") == "object":
        try:
            encoded = json.dumps(schema, ensure_ascii=False).encode("utf-8")
            cleaned["inputSchema"] = dict(schema) if len(encoded) <= MAX_SCHEMA_BYTES else {"type": "object", "properties": {}}
        except (TypeError, ValueError):
            cleaned["inputSchema"] = {"type": "object", "properties": {}}
    else:
        cleaned["inputSchema"] = {"type": "object", "properties": {}}
    return cleaned


def _tool_names(raw: Any) -> Tuple[str, ...]:
    """The non-empty, stripped tool names in ``raw``, in order, without repeats."""
    return tuple(dict.fromkeys(str(t).strip() for t in (raw or ()) if str(t).strip()))


def _row_to_server(row: Any) -> Optional[InstalledMcpServer]:
    tid = str(getattr(row, "tool_id", "") or "")
    if not tid.startswith(TOOL_ID_PREFIX):
        return None
    name = tid[len(TOOL_ID_PREFIX):]
    cfg = row.configuration if isinstance(row.configuration, Mapping) else {}
    endpoint = str(cfg.get("endpoint_url") or "").strip()
    if not endpoint.startswith("https://"):
        return None
    allow = _tool_names(cfg.get("allow_tools"))
    read_only = tuple(t for t in _tool_names(cfg.get("read_only_tools")) if t in allow)
    max_tools = max(1, min(int(cfg.get("max_tools") or MAX_TOOLS_CAP), MAX_TOOLS_CAP))
    agents = tuple(sorted({int(a) for a in (cfg.get("agents") or ()) if isinstance(a, int) and not isinstance(a, bool)}))
    cached = (row.cached_metadata or {}).get("tools") if isinstance(row.cached_metadata, Mapping) else []
    sanitized = [_sanitize_tool_meta(t) for t in (cached or ()) if isinstance(t, Mapping)]
    tools = tuple(t for t in sanitized if t is not None)
    return InstalledMcpServer(
        name=name,
        display_name=str(row.display_name or name),
        endpoint_url=endpoint,
        credential_id=row.credential_id,
        allow_tools=allow,
        max_tools=max_tools,
        trust_read_only_hints=bool(cfg.get("trust_read_only_hints", False)),
        agents=agents,
        cached_tools=tools,
        read_only_tools=read_only,
    )


def classify_server_tool(server: InstalledMcpServer, tool_meta: Mapping[str, Any]) -> Tuple[str, bool]:
    """``(permission_level, requires_confirmation)`` for one of ``server``'s tools, with the admin's
    trust switch, pinned tools and "Only reads" list (``policy.classify_mcp_tool``)."""
    return classify_mcp_tool(
        tool_meta,
        trust_read_only_hints=server.trust_read_only_hints,
        admin_reviewed_allow_tools=server.allow_tools,
        admin_read_only_tools=server.read_only_tools,
    )


def admin_marked_read(server: InstalledMcpServer, tool_meta: Mapping[str, Any]) -> bool:
    """A workspace admin ticked this tool "Only reads" on ``server`` and the policy answers it is a read
    that runs without asking a person (so never a tool the server marks ``destructiveHint``). A read only
    by the server's own ``readOnlyHint`` does not count: this is the admin's word alone, the one rule a
    server key's turn (PRD-299) may run an MCP tool by (``runner``)."""
    name = str(tool_meta.get("name") or "").strip()
    return bool(name) and name in server.read_only_tools and classify_server_tool(server, tool_meta) == ("read", False)


def effective_tools_for_server(server: InstalledMcpServer) -> List[Dict[str, Any]]:
    """Fail-closed allowlist filter: empty ``allow_tools`` offers zero tools until admin pins them."""
    if not server.allow_tools:
        return []
    allow = set(server.allow_tools)
    filtered = [t for t in server.cached_tools if str(t.get("name") or "") in allow]
    return filtered[: min(server.max_tools, MAX_TOOLS_CAP)]


def installed_mcp_servers(
    db: Any,
    workspace_id: Any,
    names: Optional[Iterable[str]] = None,
) -> List[InstalledMcpServer]:
    from core.models.tool_assignments import WorkspaceToolConfig

    query = db.query(WorkspaceToolConfig).filter(
        WorkspaceToolConfig.workspace_id == _uuid(workspace_id),
        WorkspaceToolConfig.tool_id.like(f"{TOOL_ID_PREFIX}%"),
        WorkspaceToolConfig.enabled.is_(True),
    )
    if names is not None:
        query = query.filter(WorkspaceToolConfig.tool_id.in_([tool_id_for(n) for n in names]))
    rows = query.order_by(WorkspaceToolConfig.tool_id, WorkspaceToolConfig.id).all()
    out = [_row_to_server(r) for r in rows]
    return [s for s in out if s is not None]


def _validate_bound_credential(db: Any, workspace_id: Any, credential_id: Optional[int], endpoint_url: str) -> None:
    if credential_id is None:
        return
    from core.credentials.external_sources import SOURCE_INTERNAL
    from core.credentials.resolver import resolve_credential_row_sync
    from core.models.credentials import Credential

    cred = db.query(Credential).filter(Credential.id == int(credential_id)).first()
    if cred is None or str(getattr(cred, "workspace_id", "")) != str(workspace_id) or not cred.is_active:
        raise McpConfigError("That credential is not one of this workspace's active credentials.")
    source_kind = getattr(cred, "source_kind", None) or SOURCE_INTERNAL
    if source_kind != SOURCE_INTERNAL:
        fields = dict((getattr(cred, "external_source_config", None) or {}).get("plain_fields") or {})
    else:
        try:
            fields = resolve_credential_row_sync(db, cred, service_name="mcp_out_validate")
        except Exception:  # noqa: BLE001
            raise McpConfigError("The selected credential could not be decrypted.") from None
    base_url = str(fields.get("base_url") or "").strip()
    if base_url:
        cred_host = (urlparse(base_url).hostname or "").lower()
        ep_host = (urlparse(endpoint_url).hostname or "").lower()
        if cred_host and ep_host and cred_host != ep_host:
            raise McpConfigError(
                f"Credential base_url host '{cred_host}' does not match MCP endpoint host '{ep_host}'."
            )


def _checked_read_only_tools(allow: Tuple[str, ...], read_only_tools: Sequence[str]) -> Tuple[str, ...]:
    """The admin's "Only reads" list, refused when it is too long or names a tool that is not pinned:
    marking a tool that is not offered would mean nothing, and is most likely a typo."""
    read_only = _tool_names(read_only_tools)
    if len(read_only) > MAX_TOOLS_CAP:
        raise McpConfigError(f"At most {MAX_TOOLS_CAP} tools may be marked as only reading.")
    unpinned = [t for t in read_only if t not in allow]
    if unpinned:
        raise McpConfigError(
            "Only pinned tools can be marked as only reading; not pinned: " + ", ".join(unpinned) + "."
        )
    return read_only


def _checked_endpoint_and_limits(endpoint_url: str, max_tools: int, agent_ids: Sequence[int]) -> str:
    """The server's endpoint URL, stripped, once it and the tool and agent limits are valid."""
    url = (endpoint_url or "").strip()
    parsed_url = urlparse(url)
    if parsed_url.scheme.lower() != "https" or not parsed_url.hostname:
        raise McpConfigError("MCP server endpoint_url must be a valid https:// URL.")
    if not (1 <= int(max_tools) <= MAX_TOOLS_CAP):
        raise McpConfigError(f"max_tools must be between 1 and {MAX_TOOLS_CAP}.")
    if len(agent_ids) > MAX_AGENTS_PER_SERVER:
        raise McpConfigError(f"At most {MAX_AGENTS_PER_SERVER} agents may be assigned per MCP server.")
    return url


def _stored_row(db: Any, ws_uuid: UUID, tid: str) -> Any:
    """The workspace's stored row for ``tid``, or None."""
    from core.models.tool_assignments import WorkspaceToolConfig

    return (
        db.query(WorkspaceToolConfig)
        .filter(WorkspaceToolConfig.workspace_id == ws_uuid, WorkspaceToolConfig.tool_id == tid)
        .first()
    )


def _new_row(db: Any, ws_uuid: UUID, tid: str, display_name: str) -> Any:
    """A new row for ``tid``, added to the session."""
    from core.models.tool_assignments import WorkspaceToolConfig

    row = WorkspaceToolConfig(workspace_id=ws_uuid, tool_id=tid, display_name=display_name)
    db.add(row)
    return row


def _stored_agent_ids(row: Any) -> Tuple[int, ...]:
    """The agents a stored server row names (none for a new row)."""
    cfg = row.configuration if isinstance(getattr(row, "configuration", None), Mapping) else {}
    return tuple(a for a in (cfg.get("agents") or ()) if isinstance(a, int) and not isinstance(a, bool))


def install_mcp_server(
    db: Any,
    workspace_id: Any,
    *,
    name: str,
    display_name: str,
    endpoint_url: str,
    credential_id: Optional[int] = None,
    allow_tools: Sequence[str] = (),
    max_tools: int = MAX_TOOLS_CAP,
    trust_read_only_hints: bool = False,
    agent_ids: Sequence[int] = (),
    read_only_tools: Sequence[str] = (),
) -> InstalledMcpServer:
    """Register or update a workspace MCP-Out server; ``read_only_tools`` must name pinned ``allow_tools``.
    The server's agent list sets both sides of the dual grant (``agent_grants``): each listed agent, which
    must be one of this workspace's, is given the server's name, and an agent dropped from the list loses
    it, in the same transaction as the server's row."""
    from modules.tools.mcp_out.agent_grants import checked_workspace_agents, grant_server_to_agents

    slug = validate_server_name(name)
    allow = _tool_names(allow_tools)
    read_only = _checked_read_only_tools(allow, read_only_tools)
    url = _checked_endpoint_and_limits(endpoint_url, max_tools, agent_ids)
    _validate_bound_credential(db, workspace_id, credential_id, url)
    agent_set = {int(a) for a in agent_ids if isinstance(a, int) and not isinstance(a, bool)}
    ws_uuid, tid = _uuid(workspace_id), tool_id_for(slug)
    stored = _stored_row(db, ws_uuid, tid)
    previous_agents = _stored_agent_ids(stored) if stored is not None else ()
    agents = checked_workspace_agents(db, workspace_id, agent_set, already=previous_agents)
    row = stored if stored is not None else _new_row(db, ws_uuid, tid, display_name or slug)
    row.display_name = (display_name or slug).strip()[:120]
    row.enabled = True
    row.credential_id = int(credential_id) if credential_id is not None else None
    row.configuration = {
        "endpoint_url": url,
        "allow_tools": list(allow),
        "read_only_tools": list(read_only),
        "max_tools": int(max_tools),
        "trust_read_only_hints": bool(trust_read_only_hints),
        "agents": sorted(agents),
    }
    if not isinstance(row.cached_metadata, dict):
        row.cached_metadata = {"tools": []}
    grant_server_to_agents(db, workspace_id, slug, agents, previous_agents)
    db.commit()
    parsed = _row_to_server(row)
    assert parsed is not None
    return parsed


def update_cached_tools(db: Any, workspace_id: Any, server_name: str, tools: Sequence[Mapping[str, Any]]) -> InstalledMcpServer:
    from core.models.tool_assignments import WorkspaceToolConfig

    slug = validate_server_name(server_name)
    row = (
        db.query(WorkspaceToolConfig)
        .filter(
            WorkspaceToolConfig.workspace_id == _uuid(workspace_id),
            WorkspaceToolConfig.tool_id == tool_id_for(slug),
        )
        .first()
    )
    if row is None:
        raise McpConfigError(f"MCP server '{slug}' is not registered in this workspace.")
    cleaned = [sanitized for t in tools if isinstance(t, Mapping) and (sanitized := _sanitize_tool_meta(t)) is not None]
    row.cached_metadata = {"tools": cleaned}
    db.commit()
    parsed = _row_to_server(row)
    assert parsed is not None
    return parsed


def remove_mcp_server(db: Any, workspace_id: Any, server_name: str) -> bool:
    """Remove a workspace MCP-Out server and take its name off every agent of the workspace that lists it,
    in one transaction."""
    from core.models.tool_assignments import WorkspaceToolConfig
    from modules.tools.mcp_out.agent_grants import revoke_server_from_agents

    slug = validate_server_name(server_name)
    removed = (
        db.query(WorkspaceToolConfig)
        .filter(
            WorkspaceToolConfig.workspace_id == _uuid(workspace_id),
            WorkspaceToolConfig.tool_id == tool_id_for(slug),
        )
        .delete(synchronize_session=False)
    )
    if removed:
        revoke_server_from_agents(db, workspace_id, slug)
    db.commit()
    return bool(removed)


def granted_mcp_servers(db: Any, agent_id: Any, workspace_id: Any) -> Tuple[str, ...]:
    """Dual-grant agent side: server names listed in ``agent.configuration.mcp_servers``."""
    from core.models import Agent

    if agent_id is None or workspace_id is None:
        return ()
    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    if agent is None or str(getattr(agent, "workspace_id", "")) != str(workspace_id):
        return ()
    cfg = agent.configuration if isinstance(agent.configuration, Mapping) else {}
    raw = cfg.get(AGENT_CONFIG_KEY)
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(str(n).strip().lower() for n in raw if isinstance(n, str) and SERVER_NAME_RE.fullmatch(n.strip().lower())))


def mcp_tool_schema(server: InstalledMcpServer, tool_meta: Mapping[str, Any]) -> Dict[str, Any]:
    """The OpenAI tool schema for one of ``server``'s tools, its risk noted in the description."""
    perm, req_conf = classify_server_tool(server, tool_meta)
    full_name = full_mcp_tool_name(server.name, str(tool_meta["name"]))
    schema = tool_meta.get("inputSchema")
    params = dict(schema) if isinstance(schema, Mapping) else {"type": "object", "properties": {}}
    desc = str(tool_meta.get("description") or tool_meta["name"])[:MAX_DESCRIPTION_CHARS]
    note = f" [{perm}{' · approval required' if req_conf else ''}]"
    return {
        "type": "function",
        "function": {
            "name": full_name,
            "description": f"{desc}{note}",
            "parameters": params,
        },
    }


def with_mcp_tools(tools: Schemas, db: Any, agent_id: Any, workspace_id: Any) -> Schemas:
    """Append dual-granted workspace MCP-Out tool schemas without duplicating existing names."""
    if db is None or agent_id is None or workspace_id is None:
        return tools
    try:
        names = granted_mcp_servers(db, agent_id, workspace_id)
        if not names:
            return tools
        taken = {
            (t.get("function") or {}).get("name")
            for t in tools
            if isinstance(t, Mapping)
        }
        added: Schemas = []
        for server in installed_mcp_servers(db, workspace_id, names):
            if int(agent_id) not in server.agents:
                continue
            for meta in effective_tools_for_server(server):
                schema = mcp_tool_schema(server, meta)
                fname = schema["function"]["name"]
                if fname not in taken:
                    taken.add(fname)
                    added.append(schema)
        return [*tools, *added]
    except Exception:  # noqa: BLE001 — never break a turn because MCP metadata could not be read
        logger.exception("[mcp-out] failed to load MCP tools for agent %s", agent_id)
        return tools


def offers_mcp_tools(core: Callable[..., Schemas]) -> Callable[..., Schemas]:
    """Wrap ``tool_router._get_tools_for_agent_core`` to offer dual-granted MCP-Out tools."""

    @functools.wraps(core)
    def wrapped(**kwargs: Any) -> Schemas:
        return with_mcp_tools(
            core(**kwargs),
            kwargs.get("session_used"),
            kwargs.get("agent_id"),
            kwargs.get("workspace_id"),
        )

    return wrapped
