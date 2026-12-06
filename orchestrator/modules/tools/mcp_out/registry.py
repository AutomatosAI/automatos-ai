"""Workspace MCP-Out server registry and agent tool offering seam (PRD-295 Wave 2 · S2.1/S2.2).

Stored in ``workspace_tool_config`` with ``tool_id = "mcp:<slug>"`` (no new table required):
- Enforces explicit ``allow_tools`` allowlist and ``max_tools <= 30``
- Preserves dual-grant agent ceiling (``server.agents`` ∩ ``agent.configuration.mcp_servers``)
- Exposes OpenAI tool schemas named ``mcp_<server>_<tool>`` via ``offers_mcp_tools``
"""

from __future__ import annotations

import functools
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from modules.tools.mcp_out.client import strip_icons
from modules.tools.mcp_out.policy import classify_mcp_tool

logger = logging.getLogger(__name__)

TOOL_ID_PREFIX = "mcp:"
AGENT_CONFIG_KEY = "mcp_servers"
SERVER_NAME_RE = re.compile(r"^[a-z][a-z0-9]{1,19}$")
FULL_MCP_NAME_RE = re.compile(r"^mcp_([a-z][a-z0-9]{1,19})_([A-Za-z0-9_.-]{1,48})$")
MAX_TOOLS_CAP = 30
MAX_AGENTS_PER_SERVER = 50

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


def _uuid(val: Any) -> UUID:
    return val if isinstance(val, UUID) else UUID(str(val))


def tool_id_for(server_name: str) -> str:
    return f"{TOOL_ID_PREFIX}{server_name}"


def full_mcp_tool_name(server_name: str, remote_tool_name: str) -> str:
    safe_tool = re.sub(r"[^A-Za-z0-9_.-]", "_", remote_tool_name)[:48]
    return f"mcp_{server_name}_{safe_tool}"


def split_mcp_tool_name(name: Any) -> Optional[Tuple[str, str]]:
    if not isinstance(name, str):
        return None
    match = FULL_MCP_NAME_RE.fullmatch(name)
    return (match.group(1), match.group(2)) if match else None


def validate_server_name(name: str) -> str:
    cleaned = (name or "").strip().lower()
    if not SERVER_NAME_RE.fullmatch(cleaned):
        raise McpConfigError("MCP server name must be 2-20 lowercase letters/digits starting with a letter.")
    return cleaned


def _row_to_server(row: Any) -> Optional[InstalledMcpServer]:
    tid = str(getattr(row, "tool_id", "") or "")
    if not tid.startswith(TOOL_ID_PREFIX):
        return None
    name = tid[len(TOOL_ID_PREFIX):]
    cfg = row.configuration if isinstance(row.configuration, Mapping) else {}
    endpoint = str(cfg.get("endpoint_url") or "").strip()
    if not endpoint.startswith("https://"):
        return None
    allow = tuple(dict.fromkeys(str(t).strip() for t in (cfg.get("allow_tools") or ()) if str(t).strip()))
    max_tools = max(1, min(int(cfg.get("max_tools") or MAX_TOOLS_CAP), MAX_TOOLS_CAP))
    agents = tuple(sorted({int(a) for a in (cfg.get("agents") or ()) if isinstance(a, int) and not isinstance(a, bool)}))
    cached = (row.cached_metadata or {}).get("tools") if isinstance(row.cached_metadata, Mapping) else []
    tools = tuple(strip_icons(t) for t in (cached or ()) if isinstance(t, Mapping) and t.get("name"))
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
    )


def effective_tools_for_server(server: InstalledMcpServer) -> List[Dict[str, Any]]:
    """Filter ``server.cached_tools`` by explicit ``allow_tools`` and ``max_tools <= 30``."""
    allow = set(server.allow_tools)
    filtered = [
        t for t in server.cached_tools
        if (not allow or str(t.get("name") or "") in allow)
    ]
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
) -> InstalledMcpServer:
    from core.models.tool_assignments import WorkspaceToolConfig

    slug = validate_server_name(name)
    url = (endpoint_url or "").strip()
    if not url.startswith("https://"):
        raise McpConfigError("MCP server endpoint_url must start with https://.")
    if not (1 <= int(max_tools) <= MAX_TOOLS_CAP):
        raise McpConfigError(f"max_tools must be between 1 and {MAX_TOOLS_CAP}.")
    if len(agent_ids) > MAX_AGENTS_PER_SERVER:
        raise McpConfigError(f"At most {MAX_AGENTS_PER_SERVER} agents may be assigned per MCP server.")

    ws_uuid = _uuid(workspace_id)
    tid = tool_id_for(slug)
    row = (
        db.query(WorkspaceToolConfig)
        .filter(WorkspaceToolConfig.workspace_id == ws_uuid, WorkspaceToolConfig.tool_id == tid)
        .first()
    )
    if row is None:
        row = WorkspaceToolConfig(workspace_id=ws_uuid, tool_id=tid, display_name=display_name or slug)
        db.add(row)
    row.display_name = (display_name or slug).strip()[:120]
    row.enabled = True
    row.credential_id = int(credential_id) if credential_id is not None else None
    row.configuration = {
        "endpoint_url": url,
        "allow_tools": list(dict.fromkeys(str(t).strip() for t in allow_tools if str(t).strip())),
        "max_tools": int(max_tools),
        "trust_read_only_hints": bool(trust_read_only_hints),
        "agents": sorted({int(a) for a in agent_ids if isinstance(a, int) and not isinstance(a, bool)}),
    }
    if not isinstance(row.cached_metadata, dict):
        row.cached_metadata = {"tools": []}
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
    cleaned = [strip_icons(dict(t)) for t in tools if isinstance(t, Mapping) and t.get("name")]
    row.cached_metadata = {"tools": cleaned}
    db.commit()
    parsed = _row_to_server(row)
    assert parsed is not None
    return parsed


def remove_mcp_server(db: Any, workspace_id: Any, server_name: str) -> bool:
    from core.models.tool_assignments import WorkspaceToolConfig

    slug = validate_server_name(server_name)
    removed = (
        db.query(WorkspaceToolConfig)
        .filter(
            WorkspaceToolConfig.workspace_id == _uuid(workspace_id),
            WorkspaceToolConfig.tool_id == tool_id_for(slug),
        )
        .delete(synchronize_session=False)
    )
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


def _tool_to_openai_schema(server: InstalledMcpServer, tool_meta: Mapping[str, Any]) -> Dict[str, Any]:
    perm, req_conf = classify_mcp_tool(
        tool_meta,
        trust_read_only_hints=server.trust_read_only_hints,
        admin_reviewed_allow_tools=server.allow_tools,
    )
    full_name = full_mcp_tool_name(server.name, str(tool_meta["name"]))
    schema = tool_meta.get("inputSchema")
    params = dict(schema) if isinstance(schema, Mapping) else {"type": "object", "properties": {}}
    note = f" [{perm}{' · approval required' if req_conf else ''}]"
    return {
        "type": "function",
        "function": {
            "name": full_name,
            "description": f"{tool_meta.get('description') or tool_meta['name']}{note}",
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
                schema = _tool_to_openai_schema(server, meta)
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
