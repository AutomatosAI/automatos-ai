"""PRD-318 US-302.5 (D12): Read-only agent-scoped summary of custom connectors and MCP servers.

Accessible to workspace members (including editors) via ``GET /api/agents/{agent_id}/integrations``
while keeping ``/api/partner-packs`` and ``/api/mcp-connectors`` strictly gated on ``workspace:manage``.
Never exposes endpoint URLs, addresses, credentials, or credential IDs — only names and whether each
connector or MCP server reaches this agent.
"""
from __future__ import annotations

from typing import Any, Dict, List
from uuid import UUID


def _connectors_for_agent(db: Any, workspace_id: UUID, agent: Any) -> List[Dict[str, Any]]:
    from modules.tools.partner.offer import module_state_for_pack, packs_named, partner_tools_enabled
    from modules.tools.partner.store import installed_packs, may_use

    if not partner_tools_enabled():
        return []
    agent_packs = set(packs_named(getattr(agent, "configuration", None)))
    items: List[Dict[str, Any]] = []
    for installed in installed_packs(db, workspace_id):
        module_id = getattr(installed, "module_id", None)
        if module_id:
            reaching = module_state_for_pack(db, workspace_id, str(module_id), agent) is not None
        else:
            reaching = may_use(installed, agent.id) and (installed.pack.name in agent_packs)
        items.append({
            "name": installed.pack.name,
            "title": installed.pack.title or installed.pack.name,
            "reaching": bool(reaching),
        })
    items.sort(key=lambda item: (item["title"].lower(), item["name"]))
    return items


def _mcp_servers_for_agent(db: Any, workspace_id: UUID, agent: Any) -> List[Dict[str, Any]]:
    from modules.tools.mcp_out.registry import granted_mcp_servers, installed_mcp_servers

    agent_servers = set(granted_mcp_servers(db, agent.id, workspace_id))
    items: List[Dict[str, Any]] = []
    for server in installed_mcp_servers(db, workspace_id):
        reaching = (int(agent.id) in server.agents) and (server.name.lower() in agent_servers)
        items.append({
            "name": server.name,
            "display_name": server.display_name or server.name,
            "reaching": bool(reaching),
        })
    items.sort(key=lambda item: (item["display_name"].lower(), item["name"]))
    return items


def agent_integrations_summary(db: Any, workspace_id: UUID, agent: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Read-only summary of connectors and MCP servers for one agent (no addresses or credential IDs)."""
    return {
        "connectors": _connectors_for_agent(db, workspace_id, agent),
        "mcp_servers": _mcp_servers_for_agent(db, workspace_id, agent),
    }
