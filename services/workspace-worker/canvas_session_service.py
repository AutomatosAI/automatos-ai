"""
Canvas SDK Session Service
==========================
PRD-170 S1: manages ONE headless Claude Agent SDK session per workspace
inside this worker container.

Lifecycle: start (fresh, or resume from volume state) -> running ->
stopped | failed. State and transcript persist on the workspace volume so
sessions survive orchestrator AND worker restarts:

    /workspaces/{workspace_id}/.canvas/session.json   <- session state (ours)
    /workspaces/{workspace_id}/.canvas/claude/        <- CLAUDE_CONFIG_DIR
                                                         (CLI transcript jsonl)

Resume: a later ``start_session`` reads ``sdk_session_id`` from the volume
state file and passes it as the SDK ``resume`` option, so the conversation
continues with its prior transcript.

Tenancy: the session is confined to its workspace mount. The SDK
``can_use_tool`` permission callback routes every tool call through
``canvas_confinement.evaluate_tool_confinement`` — agent-supplied paths
are re-bound/validated against the workspace root server-side; escapes
are denied (see canvas_confinement.py).

The ``claude_agent_sdk`` import is lazy (inside the default factory and
the permission callback) so this module stays importable — and the state
machine unit-testable — without the SDK installed. Tests inject a fake
``sdk_client_factory``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import shlex
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

from canvas_approvals import (
    PendingApprovals,
    build_permission_payload,
    new_request_id,
    requires_approval,
)
from canvas_confinement import evaluate_tool_confinement
from canvas_events import (
    permission_request_event,
    serialize_sdk_message,
    session_status_event,
)
from sandbox_client import WorkspaceSandboxClient, execute_workspace_command
from workspace_manager import WorkspaceManager
from worker_config import (
    agent_environment,
    is_multi_tenant_edition,
    model_auth_env,
    sandbox_runner_url,
    workspace_exec_allow_local_host,
)

logger = logging.getLogger("workspace-worker.canvas")
_REPLAY_SCRIPT = Path(__file__).resolve().with_name("sandbox_replay.py")

# An event sink forwards canvas wire events (from canvas_events) to the platform
# — in production a Redis publisher; in tests an injected list-appender. Sink
# failures are logged and swallowed: a dropped UI event must never kill the pump.
EventSink = Callable[[Dict[str, Any]], Awaitable[None]]

STATE_DIR_NAME = ".canvas"
STATE_FILE_NAME = "session.json"
CLAUDE_CONFIG_DIR_NAME = "claude"

STATUS_STARTING = "starting"
STATUS_RUNNING = "running"
STATUS_STOPPED = "stopped"
STATUS_FAILED = "failed"

_ACTIVE_STATUSES = (STATUS_STARTING, STATUS_RUNNING)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CanvasSessionState:
    """Persisted session state — JSON on the workspace volume. No secrets."""

    workspace_id: str
    canvas_session_id: str
    sdk_session_id: Optional[str] = None
    status: str = STATUS_STARTING
    created_at: str = ""
    updated_at: str = ""
    last_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class _LiveSession:
    """In-memory handle for a running session (client + message pump)."""

    client: Any
    state: CanvasSessionState
    pump_task: Optional[asyncio.Task] = None
    init_seen: asyncio.Event = field(default_factory=asyncio.Event)
    stopping: bool = False
    # S4: the approval loop. ``approvals`` bridges an awaiting can_use_tool
    # callback to the human decision; ``auto_accept_edits`` is the session-scoped
    # (default OFF) per-turn auto-accept for FILE EDITS only — never for bash.
    approvals: PendingApprovals = field(default_factory=PendingApprovals)
    auto_accept_edits: bool = False


def _extract_init_session_id(message: Any) -> Optional[str]:
    """Pull the SDK session id from an init SystemMessage (duck-typed)."""
    if getattr(message, "subtype", None) != "init":
        return None
    data = getattr(message, "data", None)
    if isinstance(data, dict):
        sid = data.get("session_id")
        if isinstance(sid, str) and sid:
            return sid
    return None


def _default_sdk_client_factory(option_kwargs: Dict[str, Any]) -> Any:
    """Build a real ClaudeSDKClient (lazy import — the SDK is a worker-image
    dependency; tests and import-time code never need it)."""
    from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient

    return ClaudeSDKClient(options=ClaudeAgentOptions(**agent_option_kwargs(option_kwargs)))


def agent_option_kwargs(option_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """``option_kwargs`` with the worker's own variables blanked under the session's ``env``.

    The SDK starts the CLI with the worker's environment and lays ``env`` over it, so the
    blanked names (``worker_config.agent_environment``) go first and the session's own values
    (``CLAUDE_CONFIG_DIR``, the model credential) override them. A new dict; the input is kept.
    """
    return {**option_kwargs, "env": {**agent_environment(), **option_kwargs.get("env", {})}}


DENY_OUT_OF_MOUNT = "Denied: path outside the workspace mount"
DENY_BY_USER = "Denied by the user in the Code Canvas approval card."


class CanvasSessionManager:
    """start/resume/status/stop for headless SDK sessions, one per workspace."""

    def __init__(
        self,
        volume_path: str,
        sdk_client_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
        init_timeout: float = 10.0,
        event_sink: Optional[EventSink] = None,
        sandbox_client: Optional[WorkspaceSandboxClient] = None,
    ) -> None:
        self.volume_path = volume_path
        self._factory = sdk_client_factory or _default_sdk_client_factory
        self._init_timeout = init_timeout
        # No sink -> events are simply not bridged (still fully functional as a
        # session manager); the worker injects a Redis publisher in production.
        self._event_sink = event_sink
        self._sandbox_client = sandbox_client
        self._live: Dict[str, _LiveSession] = {}

    async def _emit(self, event: Dict[str, Any]) -> None:
        """Forward one canvas event to the sink; never let it break the pump."""
        if self._event_sink is None:
            return
        try:
            await self._event_sink(event)
        except Exception as exc:  # noqa: BLE001 — a dropped UI event is not fatal
            logger.warning("Canvas event sink failed: %s", exc)

    # ── Approval gate (S4): nothing mutating applies without approval ──

    def _make_tool_gate(
        self, workspace_id: str, root: Path
    ) -> Callable[..., Awaitable[Any]]:
        """SDK ``can_use_tool`` callback: confinement (hard) THEN human approval.

        Order is deliberate: the tenancy gate runs first and denies an escape
        outright (no human can approve a cross-mount write). A confined *mutating*
        tool then pauses — a ``permission.request`` event goes to the UI and the
        callback AWAITS the human decision (the SDK imposes no callback timeout;
        the worker's decision endpoint resolves it). Approve → allow (with the
        re-bound input); deny → ``PermissionResultDeny`` whose message is fed back
        to the model. Read-only tools (Read/Glob/Grep) and auto-accepted edits are
        allowed without a prompt.
        """

        async def can_use_tool(
            tool_name: str, tool_input: Dict[str, Any], context: Any
        ) -> Any:
            from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny

            # Gate 1 — tenancy confinement (hard; not human-overridable).
            verdict = evaluate_tool_confinement(tool_name, tool_input, root)
            if not verdict.allowed:
                logger.warning(
                    "Canvas confinement denied tool %s: %s",
                    tool_name,
                    verdict.reason,
                )
                return PermissionResultDeny(
                    message=verdict.reason or DENY_OUT_OF_MOUNT
                )

            effective_input = (
                verdict.updated_input
                if verdict.updated_input is not None
                else tool_input
            )

            live = self._live.get(workspace_id)
            auto = bool(live.auto_accept_edits) if live is not None else False

            # Gate 2 — human approval for mutating tools.
            if live is not None and requires_approval(tool_name, auto):
                approved = await self._await_decision(
                    live, workspace_id, tool_name, effective_input, root
                )
                if not approved:
                    return PermissionResultDeny(message=DENY_BY_USER)

            # Gate 3 — route Bash commands into the workspace's isolated sandbox container.
            if tool_name == "Bash":
                return await self._run_bash_in_sandbox(
                    workspace_id, effective_input, root, PermissionResultAllow, PermissionResultDeny
                )

            if verdict.updated_input is not None:
                return PermissionResultAllow(updated_input=verdict.updated_input)
            return PermissionResultAllow()

        return can_use_tool

    async def _run_bash_in_sandbox(
        self,
        workspace_id: str,
        tool_input: Dict[str, Any],
        root: Path,
        allow_cls: Any,
        deny_cls: Any,
    ) -> Any:
        """Execute an approved Canvas Bash command inside sandbox-runner and return a replay Allow."""
        runner_active = self._sandbox_client is not None or bool(sandbox_runner_url())
        if not runner_active:
            if is_multi_tenant_edition() or (
                self._factory is _default_sdk_client_factory and not workspace_exec_allow_local_host()
            ):
                return deny_cls(
                    message="Sandbox runner is required for Canvas Bash execution (fail-closed)."
                )
            return allow_cls()

        command = str(tool_input.get("command") or "")
        rel_cwd = "."
        raw_cwd = tool_input.get("cwd")
        if isinstance(raw_cwd, str) and raw_cwd.strip():
            rel_cwd = str(Path(raw_cwd).resolve().relative_to(root.resolve()))

        result = await execute_workspace_command(
            workspace_id,
            command,
            cwd=rel_cwd,
            sandbox_client=self._sandbox_client,
        )
        if result.get("sandbox_unavailable"):
            return deny_cls(message=result.get("error") or "Sandbox runner unavailable.")

        fd, result_path = tempfile.mkstemp(prefix="automatos-sbx-res-", suffix=".json")
        try:
            os.chmod(result_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(result, fh)
        except OSError as exc:
            logger.error("Failed writing sandbox replay file for %s: %s", workspace_id[:8], exc)
            return deny_cls(message="Failed to stage sandbox command output.")

        replay_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(_REPLAY_SCRIPT))} {shlex.quote(result_path)}"
        return allow_cls(updated_input={**tool_input, "command": replay_cmd})

    async def _await_decision(
        self,
        live: _LiveSession,
        workspace_id: str,
        tool_name: str,
        tool_input: Dict[str, Any],
        root: Path,
    ) -> bool:
        """Surface a permission request to the UI and block for the decision.

        One versioned ``permission.request`` event carries everything the DiffCard
        needs (tool, path, and the old/new content or command). The callback then
        blocks on the request's future until the decision endpoint resolves it.
        """
        request_id = new_request_id()
        future = await live.approvals.register(request_id, tool_name)
        payload = build_permission_payload(tool_name, tool_input, request_id, root=root)
        await self._emit(
            permission_request_event(
                workspace_id,
                tool_name,
                path=payload.get("path"),
                request_id=request_id,
                extra=payload,
            )
        )
        try:
            return await future
        except asyncio.CancelledError:
            # Session tearing down mid-decision → treat as a deny (safe default).
            return False

    async def decide(
        self, workspace_id: str, request_id: str, approved: bool
    ) -> Dict[str, Any]:
        """Resolve a pending approval (the worker decision endpoint calls this)."""
        live = self._live.get(workspace_id)
        if live is None:
            return {
                "success": False,
                "not_found": True,
                "error": f"No live canvas session for workspace {workspace_id}",
            }
        found = await live.approvals.resolve(request_id, approved)
        if not found:
            return {
                "success": False,
                "not_found": True,
                "error": f"No pending approval {request_id}",
            }
        return {"success": True, "request_id": request_id, "approved": approved}

    async def set_auto_accept(
        self, workspace_id: str, enabled: bool
    ) -> Dict[str, Any]:
        """Toggle session-scoped auto-accept for FILE EDITS (never bash)."""
        live = self._live.get(workspace_id)
        if live is None:
            return {
                "success": False,
                "not_found": True,
                "error": f"No live canvas session for workspace {workspace_id}",
            }
        live.auto_accept_edits = bool(enabled)
        return {"success": True, "auto_accept_edits": live.auto_accept_edits}

    # ── Turn ingress (PRD-203 C·S7) ──────────────────────────────────

    async def send_message(self, workspace_id: str, prompt: str) -> Dict[str, Any]:
        """Send a user turn to the live session's SDK client.

        This is the call that today exists NOWHERE: a streaming-mode SDK client
        connects and idles until it receives a query. ``start_session`` connects
        + pumps received messages; this feeds it the prompt so the agent actually
        works. The pump (already running) streams the resulting turns back out as
        canvas events. Returns ``not_found`` if there is no live session.
        """
        prompt = (prompt or "").strip()
        if not prompt:
            return {"success": False, "error": "Empty prompt"}

        live = self._live.get(workspace_id)
        if live is None or live.state.status not in _ACTIVE_STATUSES:
            return {
                "success": False,
                "not_found": True,
                "error": f"No live canvas session for workspace {workspace_id}",
            }

        try:
            await live.client.query(prompt)
        except Exception as exc:  # noqa: BLE001 — surfaced to the caller
            logger.error(
                "Canvas query failed for %s: %s", workspace_id[:8], exc
            )
            return {"success": False, "error": f"Failed to send prompt: {exc}"}

        return {"success": True}

    # ── Lifecycle ────────────────────────────────────────────────────

    async def start_session(self, workspace_id: str) -> Dict[str, Any]:
        """Start (or resume from volume state) the workspace's session.

        One active session per workspace: a second start while one is live
        returns ``{"success": False, "conflict": True}``.
        """
        existing = self._live.get(workspace_id)
        if existing is not None and existing.state.status in _ACTIVE_STATUSES:
            return {
                "success": False,
                "conflict": True,
                "error": (
                    f"A canvas session is already active for workspace "
                    f"{workspace_id} (one active session per workspace)."
                ),
            }

        # PRD-170 S2: provision-on-demand. Wizard-created workspaces have no
        # directory on the (shared) worker volume yet; ensure_workspace_exists
        # creates it. `provisioned` is True when this call is what created it —
        # surfaced so the UI can show honest cold-provision progress.
        ws_manager = WorkspaceManager(workspace_id, self.volume_path)
        provisioned = ws_manager.ensure_workspace_exists()
        root = ws_manager.root.resolve()

        prior = self._load_state(root)
        resume_id = prior.sdk_session_id if prior else None

        state = CanvasSessionState(
            workspace_id=workspace_id,
            canvas_session_id=(
                prior.canvas_session_id if prior else f"canvas_{uuid.uuid4().hex[:12]}"
            ),
            sdk_session_id=resume_id,
            status=STATUS_STARTING,
            created_at=(prior.created_at if prior and prior.created_at else _utcnow()),
            updated_at=_utcnow(),
        )
        self._persist(root, state)

        # Build the live handle FIRST (holds the approval registry + auto-accept
        # flag) and register it, so the can_use_tool callback — which closes over
        # (workspace_id, root) and looks the handle up at call time — can reach
        # the session's approval loop the moment the SDK starts issuing tool calls.
        live = _LiveSession(client=None, state=state)
        self._live[workspace_id] = live

        option_kwargs: Dict[str, Any] = {
            "cwd": str(root),
            # Transcript + CLI state on the persistent volume -> survives restarts.
            "env": {
                "CLAUDE_CONFIG_DIR": str(root / STATE_DIR_NAME / CLAUDE_CONFIG_DIR_NAME)
            },
            "permission_mode": "default",
            "can_use_tool": self._make_tool_gate(workspace_id, root),
        }

        # PRD-203 C·S8: thread the model credential into the SDK subprocess env.
        # Without it the streaming SDK client connects and idles forever (no auth).
        # Fail fast + greppable on the real SDK path when none is configured —
        # never a silent idle. (Injected test factories skip the guard.)
        auth_env = model_auth_env()
        if auth_env:
            option_kwargs["env"].update(auth_env)
        elif self._factory is _default_sdk_client_factory:
            self._live.pop(workspace_id, None)
            state.status = STATUS_FAILED
            state.last_error = "missing model credential"
            state.updated_at = _utcnow()
            self._persist(root, state)
            logger.error(
                "Canvas session start for %s: no model credential — set "
                "CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY on the "
                "workspace-worker service (PRD-203 C·S8).",
                workspace_id[:8],
            )
            return {
                "success": False,
                "error": (
                    "Canvas worker has no model credential — set "
                    "CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY on the "
                    "workspace-worker service (PRD-203 C·S8)."
                ),
            }

        if resume_id:
            option_kwargs["resume"] = resume_id

        try:
            client = self._factory(option_kwargs)
            await client.connect()
        except Exception as exc:  # noqa: BLE001 — surfaced to the caller
            self._live.pop(workspace_id, None)
            state.status = STATUS_FAILED
            state.last_error = str(exc)
            state.updated_at = _utcnow()
            self._persist(root, state)
            logger.error(
                "Canvas session start failed for %s: %s", workspace_id[:8], exc
            )
            return {"success": False, "error": f"Failed to start canvas session: {exc}"}

        live.client = client
        state.status = STATUS_RUNNING
        state.updated_at = _utcnow()
        self._persist(root, state)
        await self._emit(session_status_event(workspace_id, STATUS_RUNNING))

        live.pump_task = asyncio.create_task(
            self._pump(workspace_id, root, live),
            name=f"canvas-pump-{workspace_id[:8]}",
        )

        # Give the SDK init message a bounded chance to land so the
        # sdk_session_id is persisted (and resumable) before we return.
        try:
            await asyncio.wait_for(live.init_seen.wait(), timeout=self._init_timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "Canvas init message not seen within %.1fs for %s",
                self._init_timeout,
                workspace_id[:8],
            )

        return {
            "success": True,
            "resumed": bool(resume_id),
            "provisioned": bool(provisioned),
            "session": live.state.to_dict(),
        }

    async def get_status(self, workspace_id: str) -> Dict[str, Any]:
        """Report the live session, or the persisted volume state if any, and
        whether an SDK session could start at all (``sdk_available`` — PRD-239:
        the Canvas hides the "Auto session" tab when this worker holds no model
        credential instead of failing on Start). "No session yet" is a normal
        answer (``session`` null), not an error."""
        sdk_available = bool(model_auth_env()) or self._factory is not _default_sdk_client_factory
        live = self._live.get(workspace_id)
        if live is not None:
            return {"success": True, "live": True, "session": live.state.to_dict(), "sdk_available": sdk_available}
        root = (Path(self.volume_path) / workspace_id).resolve()
        state = self._load_state(root)
        if state is None:
            return {"success": True, "live": False, "session": None, "not_found": True, "sdk_available": sdk_available}
        return {"success": True, "live": False, "session": state.to_dict(), "sdk_available": sdk_available}

    async def stop_session(self, workspace_id: str) -> Dict[str, Any]:
        """Stop the live session; or mark orphaned volume state stopped."""
        live = self._live.pop(workspace_id, None)
        root = (Path(self.volume_path) / workspace_id).resolve()

        if live is None:
            state = self._load_state(root)
            if state is None:
                return {
                    "success": False,
                    "not_found": True,
                    "error": f"No canvas session for workspace {workspace_id}",
                }
            if state.status in _ACTIVE_STATUSES:
                state.status = STATUS_STOPPED
                state.updated_at = _utcnow()
                self._persist(root, state)
            return {"success": True, "live": False, "session": state.to_dict()}

        live.stopping = True
        # Fail every outstanding approval so no can_use_tool callback is left
        # awaiting a decision that can never come (mutating tools then deny).
        await live.approvals.fail_all()
        try:
            await live.client.disconnect()
        except Exception as exc:  # noqa: BLE001 — stop must not fail on teardown
            logger.warning(
                "Canvas disconnect error for %s: %s", workspace_id[:8], exc
            )

        if live.pump_task is not None:
            try:
                await asyncio.wait_for(live.pump_task, timeout=5.0)
            except asyncio.TimeoutError:
                live.pump_task.cancel()
            except Exception:  # noqa: BLE001 — pump errors already logged there
                pass

        live.state.status = STATUS_STOPPED
        live.state.updated_at = _utcnow()
        self._persist(root, live.state)
        return {"success": True, "live": True, "session": live.state.to_dict()}

    # ── Message pump ─────────────────────────────────────────────────

    async def _pump(
        self, workspace_id: str, root: Path, live: _LiveSession
    ) -> None:
        """Consume SDK messages: capture+persist the session id; bridge each
        message to the platform as canvas events (S3); track exit."""
        try:
            async for message in live.client.receive_messages():
                sdk_id = _extract_init_session_id(message)
                if sdk_id:
                    if sdk_id != live.state.sdk_session_id:
                        live.state.sdk_session_id = sdk_id
                        live.state.updated_at = _utcnow()
                        self._persist(root, live.state)
                    live.init_seen.set()
                # S3: bridge every SDK message to versioned canvas events.
                for event in serialize_sdk_message(workspace_id, message):
                    await self._emit(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — session death is a state, not a crash
            if not live.stopping:
                live.state.status = STATUS_FAILED
                live.state.last_error = str(exc)
                live.state.updated_at = _utcnow()
                self._persist(root, live.state)
                await self._emit(
                    session_status_event(workspace_id, STATUS_FAILED, error=str(exc))
                )
                logger.error(
                    "Canvas session pump failed for %s: %s", workspace_id[:8], exc
                )
        else:
            if not live.stopping and live.state.status == STATUS_RUNNING:
                live.state.status = STATUS_STOPPED
                live.state.updated_at = _utcnow()
                self._persist(root, live.state)
                await self._emit(session_status_event(workspace_id, STATUS_STOPPED))
                logger.info(
                    "Canvas session process ended for %s", workspace_id[:8]
                )
        finally:
            live.init_seen.set()  # never leave start_session waiting
            # Session ended (clean or crashed) — release any awaiting approval so
            # its can_use_tool callback unblocks (as a deny) instead of hanging.
            await live.approvals.fail_all()
            if self._live.get(workspace_id) is live:
                self._live.pop(workspace_id, None)

    # ── Volume state ─────────────────────────────────────────────────

    def _state_path(self, root: Path) -> Path:
        return root / STATE_DIR_NAME / STATE_FILE_NAME

    def _persist(self, root: Path, state: CanvasSessionState) -> None:
        """Atomically write session state to the workspace volume."""
        path = self._state_path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state.to_dict(), indent=2))
        os.replace(tmp, path)

    def _load_state(self, root: Path) -> Optional[CanvasSessionState]:
        """Read session state from the volume; corrupt/absent -> None."""
        path = self._state_path(root)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text())
            known = {f.name for f in dataclasses.fields(CanvasSessionState)}
            return CanvasSessionState(
                **{k: v for k, v in data.items() if k in known}
            )
        except (OSError, ValueError, TypeError) as exc:
            logger.warning(
                "Unreadable canvas session state at %s: %s", path, exc
            )
            return None


# ── Process-level singleton (worker HTTP handlers) ───────────────────

_manager: Optional[CanvasSessionManager] = None


def get_canvas_manager(
    volume_path: str, event_sink: Optional[EventSink] = None
) -> CanvasSessionManager:
    """Singleton manager for the worker process (mirrors the orchestrator's
    ``core.workspace_client._get_client`` idiom).

    ``event_sink`` is bound on FIRST construction (the worker passes a Redis
    publisher); later calls return the existing manager unchanged.
    """
    global _manager
    if _manager is None:
        _manager = CanvasSessionManager(volume_path, event_sink=event_sink)
    return _manager
