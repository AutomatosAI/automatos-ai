"""PRD-234 S1a — the CLI host routes (``/api/v1/cli-hosts``).

Two audiences, two guards:

* the **operator** (the local instance's single user) issues pairing codes and
  lists hosts — behind the workspace-admin guard, like every other admin surface;
* the **host** pairs once with a code, then authenticates every call with the
  ``X-CLI-Host-Token`` header (``require_cli_host``) and is confined to the
  workspace its row belongs to.

Every route is behind ``CLI_RUNTIME_ENABLED`` (404 when off): session mode is a
local-edition feature, and the boot gate in ``config.validate_auth_edition``
refuses the flag in saas — so these handlers can never do anything there.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.credentials import get_client_ip
from config import config
from core import editions
from core.auth.dependencies import RequestContext
from core.auth.principal import resolve_user_pk
from core.auth.workspace_admin import require_workspace_admin
from core.auth.workspace_permission import require_workspace_permission, workspace_permission_granted
from core.database.database import get_db
from core.models.cli_hosts import CliHost, CliHostScope, CliHostStatus
from core.security.ip_bucket import ip_rate_bucket
from core.security.rate_limiter import check_rate_limit
from core.workspaces.audit_route import records
from services import cli_host_service as svc
from services import session_uploads as uploads

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/cli-hosts", tags=["cli-hosts"])

HOST_TOKEN_HEADER = "X-CLI-Host-Token"
# #848: pairing attempts share one bucket per instance (``cli_host_pair`` in rate_limiter).
PAIR_RATE_LIMIT_SCOPE = "instance"


def _cli_runtime_active() -> bool:
    return editions.cli_runtime_active(config)


def _is_remote_multi_person() -> bool:
    """True on hosted multi-person remote cli-host mode (never local session mode)."""
    return editions.is_remote_multi_person_cli_host(config)


def _viewer_scope(db: Session, ctx: RequestContext) -> tuple[Optional[int], bool]:
    if not _is_remote_multi_person():
        return None, True
    return resolve_user_pk(db, ctx), workspace_permission_granted(db, ctx, "workspace:manage")


def _require_cli_runtime() -> None:
    if not _cli_runtime_active():
        raise HTTPException(
            status_code=404,
            detail="Session mode / remote CLI host is not enabled on this instance "
                   "(set CLI_RUNTIME_ENABLED=true on local or REMOTE_CLI_HOST_ENABLED=true on SaaS/local).",
        )


async def _require_operator(
    ctx: RequestContext = Depends(require_workspace_permission("playbooks:execute")),
) -> RequestContext:
    """Operator/developer surface: local operator or workspace member with playbooks:execute."""
    _require_cli_runtime()
    return ctx


async def _require_admin_operator(
    ctx: RequestContext = Depends(require_workspace_admin),
) -> RequestContext:
    """Workspace-admin-only surface (settings, shared build boxes)."""
    _require_cli_runtime()
    return ctx


def require_cli_host(
    host_id: UUID, request: Request, db: Session = Depends(get_db)
) -> CliHost:
    """Host surface: the paired host named in the path, proven by its token.

    A plain ``def`` (F105): the token lookup is synchronous, so FastAPI runs it in the
    threadpool. The host polls ``heartbeat`` and ``claim`` continuously, so a lookup on
    the event loop held every other request on the worker each time."""
    _require_cli_runtime()
    token = request.headers.get(HOST_TOKEN_HEADER) or ""
    host = svc.resolve_host_by_token(db, token)
    if host is None or str(host.id) != str(host_id):
        raise HTTPException(status_code=401, detail="invalid or missing CLI host token")
    if _is_remote_multi_person() and not svc.private_host_owner_active(db, host):
        raise HTTPException(
            status_code=403,
            detail="CLI host owner is no longer an active workspace member with execute permission.",
        )
    return host


# ── bodies ───────────────────────────────────────────────────────────────────

class PairingCodeCreate(BaseModel):
    name: Optional[str] = Field(None, max_length=120)
    access_scope: str = Field(CliHostScope.PRIVATE.value, pattern="^(private|workspace_shared)$")


class HostScopeUpdate(BaseModel):
    access_scope: str = Field(..., pattern="^(private|workspace_shared)$")


class PairRequest(BaseModel):
    code: str = Field(..., min_length=4, max_length=32)
    name: Optional[str] = Field(None, max_length=120)
    capabilities: Optional[Dict[str, Any]] = None


class RunningSession(BaseModel):
    task_id: int
    session_id: Optional[str] = None
    attempt: Optional[int] = None


class HeartbeatRequest(BaseModel):
    capabilities: Optional[Dict[str, Any]] = None
    running: List[RunningSession] = Field(default_factory=list)


class ClaimRequest(BaseModel):
    limit: int = Field(1, ge=1, le=svc.MAX_CLAIM_LIMIT)


class EventsRequest(BaseModel):
    events: List[Dict[str, Any]] = Field(default_factory=list)


class TerminalRequest(BaseModel):
    """PRD-239 S7: where the Canvas terminal should open — a ticket's real
    directory, or an agent's working directory; neither = the host's default."""
    task_id: Optional[int] = None
    cwd: Optional[str] = Field(None, max_length=1024)
    # PRD-239: a plain shell in the ticket's folder even when the ticket has a
    # session to launch — the Runtime Canvas's extra terminal tabs.
    shell: bool = False


class SessionRequest(BaseModel):
    """PRD-239 S7 v2: open (or resume) the Runtime Canvas session with a session
    agent in a conversation — one ticket per chat and agent."""
    agent_id: int
    chat_id: str = Field(..., min_length=1, max_length=128)


class SessionModeSettingsRequest(BaseModel):
    """PRD-239 S6c: Settings → Session mode — where tickets run when their agent names no
    folder, and the workspace's default permission mode (either or both)."""
    default_folder: Optional[str] = Field(None, pattern="^(projects|sessions)$")
    permission_mode: Optional[str] = Field(None, pattern="^(manual|edits|plan|auto)$")


class ResultRequest(BaseModel):
    attempt: Optional[int] = None
    # F083: usage_limit — the CLI's plan window closed mid-turn; a pause, not a failure.
    # F015: host_stopped — the host itself stopped while the session ran; not the operator's cancel.
    status: str = Field("success", pattern="^(success|error|cancelled|usage_limit|host_stopped)$")
    result_text: Optional[str] = None
    error: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    files_touched: List[str] = Field(default_factory=list)
    permission_denials: List[Dict[str, Any]] = Field(default_factory=list)
    session_id: Optional[str] = None
    exit_reason: Optional[str] = None
    transcript_path: Optional[str] = None
    resets_at: Optional[str] = None   # F083: when a usage_limit pause ends (host clock, ISO)


# ── operator surface ─────────────────────────────────────────────────────────

@router.get("")
def list_cli_hosts(
    ctx: RequestContext = Depends(_require_operator),
    db: Session = Depends(get_db),
):
    if _is_remote_multi_person():
        caller_uid, is_admin = _viewer_scope(db, ctx)
        return {"hosts": svc.list_hosts(db, ctx.workspace_id, viewer_user_id=caller_uid, is_admin=is_admin)}
    return {"hosts": svc.list_hosts(db, ctx.workspace_id)}


@router.get("/health")
def cli_host_health(
    ctx: RequestContext = Depends(_require_operator),
    db: Session = Depends(get_db),
):
    """PRD-235 W3: is a Claude Code host online for this workspace, since when
    was one last seen, and how many CLI tickets are waiting. The board banner
    reads it; the ticket line says the same thing per ticket."""
    if _is_remote_multi_person():
        caller_uid, is_admin = _viewer_scope(db, ctx)
        return svc.host_health(db, ctx.workspace_id, viewer_user_id=caller_uid, is_admin=is_admin)
    return svc.host_health(db, ctx.workspace_id)


@router.get("/workspace-check")
def workspace_check(
    path: str = Query(..., min_length=1, max_length=1024, description="An agent's working_directory as typed"),
    ctx: RequestContext = Depends(_require_operator),
    db: Session = Depends(get_db),
):
    """PRD-239 S6: what a cli agent's working directory would mean before it is
    saved — valid, browsable in the Canvas (as which root), and inside the
    paired host's allowed directories. Read-only; nothing is written."""
    if _is_remote_multi_person():
        caller_uid, is_admin = _viewer_scope(db, ctx)
        return svc.workspace_check(db, ctx.workspace_id, path, viewer_user_id=caller_uid, is_admin=is_admin)
    return svc.workspace_check(db, ctx.workspace_id, path)


@router.post("/{host_id}/terminal")
@records("cli_host:terminal_opened", "cli_host", id="host_id")
def open_terminal(
    host_id: UUID,
    body: TerminalRequest,
    ctx: RequestContext = Depends(_require_operator),
    db: Session = Depends(get_db),
):
    """PRD-239 S7: mint a single-use grant for the operator's own shell on the
    paired host (served on the host's loopback for the browser on that machine).
    Disabled on multi-tenant hosted editions (zero inbound loopback shells)."""
    if _is_remote_multi_person() or (
        not bool(getattr(config, "CLI_RUNTIME_ENABLED", False)) and not editions.current().operator_is_user
    ):
        raise HTTPException(
            status_code=403,
            detail="Loopback terminal grants are only available on local single-operator installs.",
        )
    host = (
        db.query(CliHost)
        .filter(
            CliHost.id == host_id,
            CliHost.workspace_id == ctx.workspace_id,
            CliHost.status == CliHostStatus.PAIRED.value,
        )
        .first()
    )
    if host is None:
        raise HTTPException(status_code=404, detail="no paired CLI host with that id in this workspace")
    try:
        return svc.mint_terminal_grant(db, host, cwd=body.cwd, task_id=body.task_id, shell=body.shell)
    except LookupError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.get("/settings")
def session_mode_settings(
    ctx: RequestContext = Depends(_require_operator),
    db: Session = Depends(get_db),
):
    """PRD-239 S6c: the session-mode settings and the projects-folder state the
    Settings tab explains (the folder itself is a Docker mount from .env)."""
    if _is_remote_multi_person():
        caller_uid, is_admin = _viewer_scope(db, ctx)
        return svc.session_mode_settings(db, ctx.workspace_id, viewer_user_id=caller_uid, is_admin=is_admin)
    return svc.session_mode_settings(db, ctx.workspace_id)


@router.put("/settings")
def save_session_mode_settings(
    body: SessionModeSettingsRequest,
    ctx: RequestContext = Depends(_require_admin_operator),
    db: Session = Depends(get_db),
):
    try:
        return svc.save_session_mode_settings(
            db, ctx.workspace_id, default_folder=body.default_folder, permission_mode=body.permission_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/sessions")
def open_session(
    body: SessionRequest,
    ctx: RequestContext = Depends(_require_operator),
    db: Session = Depends(get_db),
):
    """PRD-239 S7 v2: the Runtime Canvas. Picking a session agent in a chat (or
    reopening it) gets ONE ticket per chat + agent whose Claude Code session the
    Canvas terminal starts or resumes on the operator's paired host. Nothing is
    dispatched: the human drives the session."""
    from core.models.core import Agent
    from services.board_consent import actor_from_user_id
    from services.cli_ticket_lane import is_cli_agent, open_session_ticket

    if _is_remote_multi_person() or (
        not bool(getattr(config, "CLI_RUNTIME_ENABLED", False)) and not editions.current().operator_is_user
    ):
        raise HTTPException(
            status_code=403,
            detail="Interactive Canvas sessions are only available on local single-operator installs.",
        )

    agent = (
        db.query(Agent)
        .filter(Agent.id == body.agent_id, Agent.workspace_id == ctx.workspace_id)
        .first()
    )
    if agent is None:
        raise HTTPException(status_code=404, detail="no agent with that id in this workspace")
    if not is_cli_agent(db, agent.id):
        raise HTTPException(status_code=422, detail=f"{agent.name} is not a session agent (runtime: cli)")
    host = svc.newest_online_host(db, ctx.workspace_id)
    if host is None:
        raise HTTPException(status_code=409, detail="no CLI host is online — start it with `make cli-host` and try again")
    task, created = open_session_ticket(
        db, workspace_id=ctx.workspace_id, agent=agent, chat_id=body.chat_id, host=host,
        actor=actor_from_user_id(getattr(ctx.user, "id", None)),
    )
    ref = task.runtime_ref if isinstance(task.runtime_ref, dict) else {}
    return {
        "task_id": task.id,
        "host_id": str(host.id),
        "created": created,
        "status": task.status,
        "agent_name": agent.name,
        "cwd": ref.get("cwd"),
        "explorer_root": ref.get("explorer_root"),
    }


@router.post("/pairing-codes")
def create_pairing_code(
    body: PairingCodeCreate,
    ctx: RequestContext = Depends(_require_operator),
    db: Session = Depends(get_db),
):
    """Issue a one-time pairing code. Shown ONCE; expires in ten minutes."""
    if _is_remote_multi_person():
        owner_uid, is_admin = _viewer_scope(db, ctx)
        if body.access_scope == CliHostScope.WORKSPACE_SHARED.value and not is_admin:
            raise HTTPException(
                status_code=403,
                detail="Only a workspace owner or admin can pair a workspace-shared CLI host.",
            )
        if owner_uid is None:
            raise HTTPException(
                status_code=403,
                detail="A signed-in user identity is required to pair a remote CLI host.",
            )
        host, code, expires = svc.create_pairing_code(
            db, ctx.workspace_id, body.name, owner_user_id=owner_uid, access_scope=body.access_scope,
        )
        backend_url = (getattr(config, "API_BASE_URL", None) or getattr(config, "FRONTEND_URL", None) or "https://api.automatos.app").rstrip("/")
        pair_command = f"automatos-cli-host --backend {backend_url} --pair {code}"
    else:
        host, code, expires = svc.create_pairing_code(db, ctx.workspace_id, body.name)
        pair_command = f"make cli-host PAIR={code}"
    return {
        "host_id": str(host.id),
        "code": code,
        "access_scope": getattr(host, "access_scope", CliHostScope.PRIVATE.value),
        "expires_at": expires.isoformat(),
        "pair_command": pair_command,
    }


@router.patch("/{host_id}/scope")
@records("cli_host:scope_updated", "cli_host", id="host_id")
def update_cli_host_scope(
    host_id: UUID,
    body: HostScopeUpdate,
    ctx: RequestContext = Depends(_require_admin_operator),
    db: Session = Depends(get_db),
):
    """Toggle a paired host between private (pairing user only) and workspace_shared headless build box."""
    host = (
        db.query(CliHost)
        .filter(CliHost.id == host_id, CliHost.workspace_id == ctx.workspace_id)
        .first()
    )
    if host is None or host.status == CliHostStatus.REVOKED.value:
        raise HTTPException(status_code=404, detail="no active CLI host with that id in this workspace")
    updated = svc.set_host_scope(db, host, body.access_scope)
    return updated.to_dict()


@router.delete("/{host_id}")
@records("cli_host:revoked", "cli_host", id="host_id")
def revoke_cli_host(
    host_id: UUID,
    ctx: RequestContext = Depends(_require_operator),
    db: Session = Depends(get_db),
):
    """Revoke a CLI host token immediately (host owner or workspace admin)."""
    host = (
        db.query(CliHost)
        .filter(CliHost.id == host_id, CliHost.workspace_id == ctx.workspace_id)
        .first()
    )
    if host is None or host.status == CliHostStatus.REVOKED.value:
        raise HTTPException(status_code=404, detail="no active CLI host with that id in this workspace")
    if _is_remote_multi_person():
        caller_uid, is_admin = _viewer_scope(db, ctx)
        if not is_admin and (caller_uid is None or host.owner_user_id != caller_uid):
            raise HTTPException(status_code=404, detail="no active CLI host with that id in this workspace")
    svc.revoke_host(db, host)
    return {"revoked": True, "host_id": str(host.id)}


# ── host surface ─────────────────────────────────────────────────────────────

@router.post("/pair")
async def pair(body: PairRequest, request: Request, db: Session = Depends(get_db)):
    """Exchange a pairing code for a host token (returned exactly once)."""
    _require_cli_runtime()
    if _is_remote_multi_person():
        await check_rate_limit(ip_rate_bucket(get_client_ip(request), "cli_host_pair_ip"), "cli_host_pair_ip")
    else:
        await check_rate_limit(PAIR_RATE_LIMIT_SCOPE, "cli_host_pair")
    paired = svc.pair_host(db, body.code, body.name, body.capabilities)
    if paired is None:
        raise HTTPException(status_code=401, detail="invalid or expired pairing code")
    host, token = paired
    return {
        "host_id": str(host.id),
        "workspace_id": str(host.workspace_id),
        "token": token,
        "token_header": HOST_TOKEN_HEADER,
    }


@router.post("/{host_id}/heartbeat")
def heartbeat(
    body: HeartbeatRequest,
    host: CliHost = Depends(require_cli_host),
    db: Session = Depends(get_db),
):
    running = [r.model_dump() if hasattr(r, "model_dump") else r.dict() for r in body.running]
    out = svc.record_heartbeat(db, host, body.capabilities, running)
    out.update(svc.contract_fields())  # PRD-235 W3: the host restarts itself when this moves
    return out


@router.post("/{host_id}/claim")
def claim(
    body: ClaimRequest,
    host: CliHost = Depends(require_cli_host),
    db: Session = Depends(get_db),
):
    return svc.claim_for_host(db, host, body.limit)


@router.post("/{host_id}/tasks/{task_id}/events")
async def events(
    task_id: int,
    body: EventsRequest,
    host: CliHost = Depends(require_cli_host),
    db: Session = Depends(get_db),
):
    try:
        return await svc.record_events(db, host, task_id, body.events)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


@router.put("/{host_id}/tasks/{task_id}/files")
async def upload_file(
    task_id: int,
    request: Request,
    path: str = Query(..., min_length=1, max_length=uploads.MAX_UPLOAD_PATH_CHARS),
    host: CliHost = Depends(require_cli_host),
    db: Session = Depends(get_db),
):
    """#848: one file the session left in the ticket's deliverables folder, as the
    raw request body, from a host that shares no folder with this backend."""
    try:
        return await uploads.store_session_file(db, host, task_id, path, request.stream())
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except uploads.SessionUploadRefused as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/{host_id}/tasks/{task_id}/result")
async def result(
    task_id: int,
    body: ResultRequest,
    host: CliHost = Depends(require_cli_host),
    db: Session = Depends(get_db),
):
    payload = body.model_dump() if hasattr(body, "model_dump") else body.dict()
    try:
        return await svc.apply_result(db, host, task_id, payload)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
