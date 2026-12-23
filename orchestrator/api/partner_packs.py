"""Partner packs: custom declarative HTTP connectors installed in a workspace (PRD-275 & PRD-295 S1.3).

- ``GET    /api/partner-packs``                list installed packs (v1 and v2)
- ``GET    /api/partner-packs/catalog``        list bundled starter packs (e.g. github_pdlc_v2)
- ``GET    /api/partner-packs/connections``    list workspace connector credentials with 4-state health
- ``PUT    /api/partner-packs/{name}``         install or replace a pack
- ``DELETE /api/partner-packs/{name}``         remove a pack
- ``POST   /api/partner-packs/{name}/dry-run`` execute ONE read-only operation against an installed pack

All routes require ``workspace:manage`` and return 404 while ``PARTNER_TOOLS_ENABLED`` is off.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from modules.tools.formatting.result_formatter import ToolResultFormatter
from modules.tools.partner import runner as partner_runner
from modules.tools.partner.offer import partner_tools_enabled, taken_names
from modules.tools.partner.pack import PackError, full_tool_name, parse_pack
from modules.tools.partner.store import (
    MAX_AGENTS_PER_PACK,
    SUPPORTED_V2_CREDENTIAL_TYPES,
    InstalledPack,
    install_pack,
    installed_packs,
    remove_pack,
    set_pack_credential,
)

router = APIRouter(prefix="/api/partner-packs", tags=["partner-packs"])

OFF = "Partner tools are off on this server (PARTNER_TOOLS_ENABLED)."
NOT_FOUND, UNPROCESSABLE, BAD_REQUEST = 404, 422, 400
STARTER_PACKS_DIR = Path(__file__).resolve().parents[1] / "modules" / "tools" / "partner" / "packs"
DIRECT_AUTH_CREDENTIAL_TYPES = SUPPORTED_V2_CREDENTIAL_TYPES | frozenset({
    "github_api",
    "mtls_client_cert",
    "aws_iam_workload_identity",
})


class InstallRequest(BaseModel):
    pack: Dict[str, Any]
    credential_id: int
    agents: List[int] = Field(default_factory=list, max_length=MAX_AGENTS_PER_PACK)


class SetCredentialRequest(BaseModel):
    credential_id: int


class DryRunRequest(BaseModel):
    tool: str = Field(..., min_length=1, max_length=64)
    operation: str = Field(..., min_length=1, max_length=64)
    arguments: Dict[str, Any] = Field(default_factory=dict)


def _require_on() -> None:
    if not partner_tools_enabled():
        raise HTTPException(status_code=NOT_FOUND, detail=OFF)


def _described(installed: InstalledPack) -> Dict[str, Any]:
    pack = installed.pack
    return {
        "name": pack.name,
        "title": pack.title,
        "version": pack.version,
        "schema": pack.schema_id,
        "auth_driver": pack.auth_driver or "generic_api",
        "description": pack.description,
        "credential_id": installed.credential_id,
        "agents": list(installed.agents),
        "module_id": getattr(installed, "module_id", None),
        "max_concurrency": pack.max_concurrency,
        "max_calls_per_minute": pack.max_calls_per_minute,
        "tools": [
            {
                "name": full_tool_name(pack.name, tool),
                "description": tool.description,
                "scope": tool.scope,
                "operations": [op.name for op in tool.operations],
            }
            for tool in pack.tools
        ],
        "operation_details": [
            {
                "tool": tool.name,
                "name": op.name,
                "method": op.method,
                "path": op.path,
                "risk": op.effective_risk,
                "requires_confirmation": op.effective_requires_confirmation,
            }
            for tool in pack.tools
            for op in tool.operations
        ],
    }


def _connection_health(cred: Any, credential_type_name: Optional[str] = None) -> str:
    from core.credentials.tester import effective_test_state, is_credential_expired

    if not getattr(cred, "is_active", False):
        return "disabled"
    if is_credential_expired(cred):
        return "expired"
    eff_status, _ = effective_test_state(cred, credential_type_name)
    status = str(eff_status or "").strip().lower()
    if status == "expired":
        return "expired"
    if status == "failed":
        return "failed"
    if status == "passed":
        return "connected"
    return "needs_test"


@router.get("", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def list_partner_packs(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List the workspace's installed partner packs (v1 and v2)."""
    _require_on()
    return {"packs": [_described(installed) for installed in installed_packs(db, ctx.workspace_id)]}


@router.get("/catalog", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def list_starter_packs(
    _ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """List bundled starter packs shipped with Automatos (e.g. github_pdlc_v2)."""
    _require_on()
    starters: List[Dict[str, Any]] = []
    if STARTER_PACKS_DIR.is_dir():
        for path in sorted(STARTER_PACKS_DIR.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                parsed = parse_pack(raw)
                starters.append({
                    "id": path.stem,
                    "name": parsed.name,
                    "title": parsed.title,
                    "version": parsed.version,
                    "schema": parsed.schema_id,
                    "auth_driver": parsed.auth_driver or "generic_api",
                    "description": parsed.description,
                    "pack": raw,
                })
            except (ValueError, PackError):
                continue
    return {"starters": starters}


@router.get("/connections", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def list_connector_connections(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List workspace credentials usable by custom connectors with 4-state health (no secrets)."""
    _require_on()
    if ctx.workspace_id is None:
        raise HTTPException(status_code=BAD_REQUEST, detail="Workspace context required.")
    from core.models.credentials import Credential, CredentialType

    rows = (
        db.query(Credential, CredentialType.name, CredentialType.display_name)
        .join(CredentialType, Credential.credential_type_id == CredentialType.id)
        .filter(
            Credential.workspace_id == ctx.workspace_id,
            CredentialType.name.in_(sorted(DIRECT_AUTH_CREDENTIAL_TYPES)),
        )
        .order_by(Credential.created_at.desc())
        .all()
    )
    from core.credentials.tester import effective_test_state

    connections: List[Dict[str, Any]] = []
    for cred, type_name, display_name in rows:
        eff_status, eff_message = effective_test_state(cred, type_name)
        connections.append({
            "id": cred.id,
            "name": cred.name,
            "driver": type_name,
            "driver_label": display_name,
            "pack_compatible": type_name in SUPPORTED_V2_CREDENTIAL_TYPES,
            "health": _connection_health(cred, type_name),
            "test_status": eff_status,
            "test_message": eff_message,
            "last_tested": cred.last_tested.isoformat() if cred.last_tested else None,
        })
    return {"connections": connections}


@router.put("/{name}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def install_partner_pack(
    name: str,
    body: InstallRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Install or replace a partner pack (v1 or v2). 422 names every validation fault."""
    _require_on()
    try:
        pack = parse_pack(body.pack)
        if pack.name != name:
            raise PackError(f"The pack names itself '{pack.name}'; install it at /api/partner-packs/{pack.name}.")
        clashes = taken_names(db, pack)
        if clashes:
            raise PackError(f"These tool names are already tools of the platform's own: {clashes}.")
        return _described(install_pack(db, ctx.workspace_id, pack, body.credential_id, body.agents))
    except PackError as refused:
        raise HTTPException(status_code=UNPROCESSABLE, detail=str(refused)) from None


@router.patch("/{name}/credential", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def attach_pack_credential(
    name: str,
    body: SetCredentialRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Attach a workspace credential to an installed partner pack (PRD-297 US-202)."""
    _require_on()
    try:
        updated = set_pack_credential(db, ctx.workspace_id, name, body.credential_id)
    except PackError as refused:
        raise HTTPException(status_code=UNPROCESSABLE, detail=str(refused)) from None
    if updated is None:
        raise HTTPException(status_code=NOT_FOUND, detail="No pack of that name is installed in this workspace.")
    return _described(updated)


@router.delete("/{name}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def remove_partner_pack(
    name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Remove an installed partner pack."""
    _require_on()
    if not remove_pack(db, ctx.workspace_id, name):
        raise HTTPException(status_code=NOT_FOUND, detail="No pack of that name is installed in this workspace.")
    return {"removed": name}


@router.post("/{name}/dry-run", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def dry_run_read_operation(
    name: str,
    body: DryRunRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Execute one read-only (GET / risk='read') operation of an installed pack as a live dry-run."""
    _require_on()
    found = await asyncio.to_thread(installed_packs, db, ctx.workspace_id, [name])
    if not found:
        raise HTTPException(status_code=NOT_FOUND, detail="No pack of that name is installed in this workspace.")
    installed = found[0]
    tool = next((t for t in installed.pack.tools if t.name == body.tool or full_tool_name(name, t) == body.tool), None)
    if tool is None:
        raise HTTPException(status_code=NOT_FOUND, detail=f"Tool '{body.tool}' not found in pack '{name}'.")
    op = next((o for o in tool.operations if o.name == body.operation), None)
    if op is None:
        raise HTTPException(status_code=NOT_FOUND, detail=f"Operation '{body.operation}' not found in tool '{tool.name}'.")
    if op.method != "GET" or op.effective_risk != "read":
        raise HTTPException(
            status_code=BAD_REQUEST,
            detail="Dry-run supports read-only GET operations only.",
        )

    resolved = partner_runner.Resolved(
        installed.pack.name,
        tool,
        full_tool_name(installed.pack.name, tool),
        installed.credential_id,
        auth_driver=installed.pack.auth_driver,
        max_concurrency=installed.pack.max_concurrency,
        max_calls_per_minute=installed.pack.max_calls_per_minute,
    )
    args = {**body.arguments, "operation": op.name} if len(tool.operations) > 1 else dict(body.arguments)
    actor_id = str(getattr(getattr(ctx, "user", None), "id", "") or "") or None
    result = await partner_runner.run(
        resolved, args, workspace_id=ctx.workspace_id, agent_id=None, acting_user_id=actor_id,
    )
    return {
        "result": result,
        "fenced_preview": ToolResultFormatter.format_for_llm(result, resolved.name),
    }
