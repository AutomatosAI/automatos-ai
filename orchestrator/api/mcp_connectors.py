"""Workspace MCP-Out server management routes (PRD-295 Wave 2 · S2.2).

- ``GET    /api/mcp-connectors``                list registered workspace MCP servers
- ``PUT    /api/mcp-connectors/{name}``         register or update an MCP server
- ``POST   /api/mcp-connectors/{name}/refresh`` connect via Streamable HTTP, run ``tools/list``,
                                                strip ``icons``, cache schemas, and return risk preview
- ``DELETE /api/mcp-connectors/{name}``         remove an MCP server

All routes require ``workspace:manage`` permission.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from modules.tools.mcp_out.client import MCPClientError, McpClient
from modules.tools.mcp_out.registry import (
    MAX_AGENTS_PER_SERVER,
    MAX_TOOLS_CAP,
    InstalledMcpServer,
    McpConfigError,
    classify_server_tool,
    effective_tools_for_server,
    full_mcp_tool_name,
    install_mcp_server,
    installed_mcp_servers,
    remove_mcp_server,
    update_cached_tools,
)
from modules.tools.mcp_out.runner import _auth_headers_for
from modules.tools.partner.request import PartnerRefusal

router = APIRouter(prefix="/api/mcp-connectors", tags=["mcp-connectors"])
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)


class UpsertMcpServerRequest(BaseModel):
    display_name: str = Field(..., min_length=1, max_length=120)
    endpoint_url: str = Field(..., min_length=8, max_length=500)
    credential_id: Optional[int] = None
    allow_tools: List[str] = Field(default_factory=list, max_length=MAX_TOOLS_CAP)
    max_tools: int = Field(default=MAX_TOOLS_CAP, ge=1, le=MAX_TOOLS_CAP)
    trust_read_only_hints: bool = False
    agents: List[int] = Field(default_factory=list, max_length=MAX_AGENTS_PER_SERVER)
    # "Only reads": pinned tools the admin says change nothing, so they run without asking a person.
    read_only_tools: List[str] = Field(default_factory=list, max_length=MAX_TOOLS_CAP)


def _describe_server(server: InstalledMcpServer) -> Dict[str, Any]:
    effective = effective_tools_for_server(server)
    tools_view = []
    for meta in server.cached_tools:
        perm, req_conf = classify_server_tool(server, meta)
        t_name = str(meta.get("name") or "")
        tools_view.append({
            "name": t_name,
            "full_name": full_mcp_tool_name(server.name, t_name),
            "description": str(meta.get("description") or ""),
            "permission_level": perm,
            "requires_confirmation": req_conf,
            "allowed": bool(server.allow_tools) and (t_name in server.allow_tools),
            "marked_read_only": t_name in server.read_only_tools,
        })
    return {
        "name": server.name,
        "display_name": server.display_name,
        "endpoint_url": server.endpoint_url,
        "credential_id": server.credential_id,
        "allow_tools": list(server.allow_tools),
        "max_tools": server.max_tools,
        "trust_read_only_hints": server.trust_read_only_hints,
        "read_only_tools": list(server.read_only_tools),
        "agents": list(server.agents),
        "discovered_tool_count": len(server.cached_tools),
        "effective_tool_count": len(effective),
        "tools": tools_view,
    }


@router.get("", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def list_mcp_servers(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List workspace MCP-Out servers and their cached icon-stripped tool schemas."""
    return {"servers": [_describe_server(s) for s in installed_mcp_servers(db, ctx.workspace_id)]}


@router.put("/{name}", dependencies=[Depends(require_workspace_permission("workspace:manage")), Depends(STEP_UP)])
def upsert_mcp_server(
    name: str,
    body: UpsertMcpServerRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Register or update a remote/in-VPC Streamable HTTP MCP server."""
    try:
        server = install_mcp_server(
            db,
            ctx.workspace_id,
            name=name,
            display_name=body.display_name,
            endpoint_url=body.endpoint_url,
            credential_id=body.credential_id,
            allow_tools=body.allow_tools,
            max_tools=body.max_tools,
            trust_read_only_hints=body.trust_read_only_hints,
            agent_ids=body.agents,
            read_only_tools=body.read_only_tools,
        )
    except McpConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return _describe_server(server)


@router.post("/{name}/refresh", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def refresh_mcp_server_tools(
    name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Connect to the MCP server, strip ``icons``, cache discovered tools, and return risk preview."""
    found = await asyncio.to_thread(installed_mcp_servers, db, ctx.workspace_id, [name])
    if not found:
        raise HTTPException(status_code=404, detail=f"MCP server '{name}' is not registered in this workspace.")
    server = found[0]
    try:
        headers = await _auth_headers_for(server, ctx.workspace_id, for_admin_refresh=True)
        client = McpClient(server.endpoint_url, headers=headers)
        tools = await client.list_tools()
    except PartnerRefusal as exc:
        raise HTTPException(status_code=exc.status_code or 422, detail=exc.message) from None
    except MCPClientError as exc:
        raise HTTPException(status_code=502, detail=exc.message) from None
    updated = await asyncio.to_thread(update_cached_tools, db, ctx.workspace_id, server.name, tools)
    return _describe_server(updated)


@router.delete("/{name}", dependencies=[Depends(require_workspace_permission("workspace:manage")), Depends(STEP_UP)])
def delete_mcp_server(
    name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Remove an MCP-Out server from the workspace."""
    try:
        removed = remove_mcp_server(db, ctx.workspace_id, name)
    except McpConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if not removed:
        raise HTTPException(status_code=404, detail=f"MCP server '{name}' is not registered in this workspace.")
    return {"removed": name}


__all__ = ["router"]
