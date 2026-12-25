"""Partner packs: custom declarative HTTP connectors installed in a workspace (PRD-275 & PRD-295 S1.3).

- ``GET    /api/partner-packs``                list installed packs (v1 and v2)
- ``GET    /api/partner-packs/catalog``        list bundled starter packs (e.g. github_pdlc_v2)
- ``GET    /api/partner-packs/connections``    list workspace connector credentials with 4-state health
- ``POST   /api/partner-packs/import-openapi`` parse an OpenAPI 3.x file into operations and a v2 pack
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
from modules.tools.partner.openapi_import import MAX_OPENAPI_BYTES, import_openapi_preview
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
    # Whether any workflow of the workspace may use the pack's checks (PRD-320 US-303). Whoever may edit workflows then reads with it.
    workflows: bool = False


class SetCredentialRequest(BaseModel):
    credential_id: int


class DryRunRequest(BaseModel):
    tool: str = Field(..., min_length=1, max_length=64)
    operation: str = Field(..., min_length=1, max_length=64)
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ImportOpenApiRequest(BaseModel):
    content: str = Field(..., min_length=1)
    pack_name: Optional[str] = Field(default=None, max_length=64)
    title: Optional[str] = Field(default=None, max_length=80)
    version: str = Field(default="1.0.0", max_length=32)
    auth_driver: str = Field(default="generic_api", max_length=64)
    selected_operations: Optional[List[str]] = Field(default=None)


def _require_on() -> None:
    if not partner_tools_enabled():
        raise HTTPException(status_code=NOT_FOUND, detail=OFF)


def _load_pack_context(
    db: Any,
    workspace_id: Any,
    packs: List[InstalledPack],
) -> tuple[Optional[Dict[int, Any]], Optional[Dict[int, str]], Optional[Dict[str, str]]]:
    """Batch-load workspace agents, active credentials, and module display names for ``packs``."""
    if not hasattr(db, "query"):
        return None, None, None
    from core.models import Agent
    from core.models.credentials import Credential
    from core.models.module_host import ModulePackage

    agent_ids = sorted({aid for p in packs for aid in p.agents})
    cred_ids = sorted({int(p.credential_id) for p in packs if p.credential_id is not None})
    module_ids = sorted({str(p.module_id) for p in packs if getattr(p, "module_id", None)})
    agents_by_id: Dict[int, Any] = {}
    if agent_ids:
        rows = db.query(Agent).filter(Agent.workspace_id == workspace_id, Agent.id.in_(agent_ids)).all()
        agents_by_id = {int(a.id): a for a in rows}
    creds_by_id: Dict[int, str] = {}
    if cred_ids:
        crows = (
            db.query(Credential.id, Credential.name)
            .filter(
                Credential.workspace_id == workspace_id,
                Credential.id.in_(cred_ids),
                Credential.is_active.is_(True),
            )
            .all()
        )
        creds_by_id = {int(cid): str(cname) for cid, cname in crows}
    modules_by_id: Dict[str, str] = {}
    if module_ids:
        for pkg in db.query(ModulePackage).filter(ModulePackage.module_id.in_(module_ids)).all():
            manifest = pkg.manifest if isinstance(pkg.manifest, dict) else {}
            modules_by_id[str(pkg.module_id)] = str(manifest.get("name") or pkg.module_id)
    return agents_by_id, creds_by_id, modules_by_id


def _agent_reach_details(
    installed: InstalledPack,
    agents_by_id: Optional[Dict[int, Any]],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from modules.tools.partner.offer import packs_named

    if agents_by_id is None or getattr(installed, "module_id", None):
        return [], []
    agent_details: List[Dict[str, Any]] = []
    not_reaching: List[Dict[str, Any]] = []
    for aid in installed.agents:
        agent = agents_by_id.get(aid)
        if agent is None:
            continue
        reaching = installed.pack.name in packs_named(getattr(agent, "configuration", None))
        entry = {"id": aid, "name": str(agent.name or f"Agent #{aid}"), "reaching": reaching}
        agent_details.append(entry)
        if not reaching:
            not_reaching.append({"id": aid, "name": entry["name"]})
    return agent_details, not_reaching


def _pack_tool_views(pack: Any) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    tools = [
        {
            "name": full_tool_name(pack.name, tool),
            "description": tool.description,
            "scope": tool.scope,
            "operations": [op.name for op in tool.operations],
        }
        for tool in pack.tools
    ]
    operation_details = [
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
    ]
    return tools, operation_details


def _described(
    installed: InstalledPack,
    *,
    agents_by_id: Optional[Dict[int, Any]] = None,
    creds_by_id: Optional[Dict[int, str]] = None,
    modules_by_id: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    pack = installed.pack
    module_id = getattr(installed, "module_id", None)
    cred_id = installed.credential_id
    cred_name = creds_by_id.get(int(cred_id)) if (creds_by_id is not None and cred_id is not None) else None
    credential_missing = cred_id is None or (creds_by_id is not None and cred_name is None)
    agent_details, not_reaching = _agent_reach_details(installed, agents_by_id)
    tools, operation_details = _pack_tool_views(pack)
    module_name = modules_by_id.get(module_id, module_id) if (module_id and modules_by_id is not None) else module_id
    return {
        "name": pack.name,
        "title": pack.title,
        "version": pack.version,
        "schema": pack.schema_id,
        "auth_driver": pack.auth_driver or "generic_api",
        "description": pack.description,
        "credential_id": cred_id,
        "credential_name": cred_name,
        "credential_missing": credential_missing,
        "agents": list(installed.agents),
        "agent_details": agent_details,
        "not_reaching_agents": not_reaching,
        "workflows": installed.workflows,
        "checks": [op.check.title for tool in pack.tools for op in tool.operations if op.check is not None],
        "module_id": module_id,
        "module_name": module_name,
        "pack": pack.as_stored(),
        "max_concurrency": pack.max_concurrency,
        "max_calls_per_minute": pack.max_calls_per_minute,
        "tools": tools,
        "operation_details": operation_details,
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
    packs = installed_packs(db, ctx.workspace_id)
    agents_by_id, creds_by_id, modules_by_id = _load_pack_context(db, ctx.workspace_id, packs)
    return {
        "packs": [
            _described(installed, agents_by_id=agents_by_id, creds_by_id=creds_by_id, modules_by_id=modules_by_id)
            for installed in packs
        ]
    }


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


@router.post("/import-openapi", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def import_openapi_pack(
    body: ImportOpenApiRequest,
    _ctx: RequestContext = Depends(get_request_context_hybrid),
) -> Dict[str, Any]:
    """Parse an OpenAPI 3.x JSON or YAML file into a preview list of operations and a validated v2 pack (PRD-318 US-304).

    Never fetches external URLs or remote ``$ref``s; enforces ``MAX_OPENAPI_BYTES`` and ``yaml.safe_load``.
    """
    _require_on()
    if len(body.content.encode("utf-8")) > MAX_OPENAPI_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"OpenAPI file exceeds the maximum size of {MAX_OPENAPI_BYTES // (1024 * 1024)} MB.",
        )
    try:
        return import_openapi_preview(
            body.content,
            pack_name=body.pack_name,
            title=body.title,
            version=body.version,
            auth_driver=body.auth_driver,
            selected_operations=body.selected_operations,
        )
    except (ValueError, PackError) as refused:
        raise HTTPException(status_code=UNPROCESSABLE, detail=str(refused)) from None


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
        installed = install_pack(db, ctx.workspace_id, pack, body.credential_id, body.agents, workflows=body.workflows)
        agents_by_id, creds_by_id, modules_by_id = _load_pack_context(db, ctx.workspace_id, [installed])
        return _described(installed, agents_by_id=agents_by_id, creds_by_id=creds_by_id, modules_by_id=modules_by_id)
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
    agents_by_id, creds_by_id, modules_by_id = _load_pack_context(db, ctx.workspace_id, [updated])
    return _described(updated, agents_by_id=agents_by_id, creds_by_id=creds_by_id, modules_by_id=modules_by_id)


@router.delete("/{name}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def remove_partner_pack(
    name: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Remove an installed partner pack (refuses module-owned packs with 422)."""
    _require_on()
    try:
        removed = remove_pack(db, ctx.workspace_id, name)
    except PackError as refused:
        raise HTTPException(status_code=UNPROCESSABLE, detail=str(refused)) from None
    if not removed:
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

    resolved = partner_runner.resolved(installed, tool)
    args = {**body.arguments, "operation": op.name} if len(tool.operations) > 1 else dict(body.arguments)
    actor_id = str(getattr(getattr(ctx, "user", None), "id", "") or "") or None
    result = await partner_runner.run(
        resolved, args, workspace_id=ctx.workspace_id, agent_id=None, acting_user_id=actor_id,
    )
    return {
        "result": result,
        "fenced_preview": ToolResultFormatter.format_for_llm(result, resolved.name),
    }
