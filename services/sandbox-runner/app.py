"""Standalone zero-secret ASGI HTTP server for the coding sandbox runner (PRD-296).

Holds zero Automatos database credentials and zero ``CREDENTIAL_ENCRYPTION_KEY``.
Authenticates callers via constant-time ``SANDBOX_RUNNER_TOKEN`` bearer check (or mTLS at
ingress in Enterprise Kubernetes deployments).
"""

import asyncio
import contextlib
import hmac
import os
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Protocol

from fastapi import Depends, FastAPI, Header, HTTPException, Response
try:
    from journal import HostJournalStore, validate_session_id
except ModuleNotFoundError:  # loaded via importlib without services/sandbox-runner on sys.path
    import importlib.util as _ilu
    from pathlib import Path as _Path

    _jspec = _ilu.spec_from_file_location("_sandbox_runner_journal", str(_Path(__file__).resolve().parent / "journal.py"))
    assert _jspec and _jspec.loader
    _jmod = _ilu.module_from_spec(_jspec)
    _jspec.loader.exec_module(_jmod)
    HostJournalStore = _jmod.HostJournalStore
    validate_session_id = _jmod.validate_session_id
from pydantic import BaseModel, Field
from session_limits import (
    RunnerLimits,
    SandboxSessionNotFound,
    SessionCapacityError,
    WorkspaceSessionTracker,
    run_idle_reaper,
)


class RunnerBackend(Protocol):
    backend_name: str

    async def create_session(self, spec: Dict[str, Any]) -> Dict[str, Any]: ...
    async def sync_repo(
        self,
        session_id: str,
        *,
        proxy_url: str,
        repo: str,
        base_ref: str,
        branch_name: Optional[str],
        depth: Optional[int],
        checkout_commit: Optional[str] = None,
    ) -> Dict[str, Any]: ...
    async def exec(
        self, session_id: str, *, argv: List[str], cwd: Optional[str], timeout_s: int, max_output_bytes: int = 65536,
    ) -> Dict[str, Any]: ...
    async def start_exec(
        self,
        session_id: str,
        *,
        argv: List[str],
        cwd: Optional[str],
        timeout_s: int,
        max_output_bytes: int = 65536,
        env: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]: ...
    async def poll_exec(self, session_id: str, job_id: str) -> Dict[str, Any]: ...
    async def cancel_exec(self, session_id: str, job_id: str) -> None: ...
    async def copy_files(self, session_id: str, files_b64: Dict[str, str]) -> None: ...
    async def read_artifacts(self, session_id: str, paths: List[str]) -> Dict[str, str]: ...
    async def destroy_session(self, session_id: str) -> None: ...


class CreateSessionRequest(BaseModel):
    session_id: str
    workspace_id: str
    task_id: str = "workspace-exec"
    image_ref: str
    egress_mode: str = "proxy_only"
    cpu_limit: float = 2.0
    memory_mb: int = 2048
    pids_limit: int = 256
    ttl_seconds: int = 3600
    git_proxy_url: Optional[str] = None
    package_mirror_url: Optional[str] = None
    allow_public_registries: bool = False
    env: Dict[str, str] = Field(default_factory=dict)
    mount_workspace: bool = False


class SyncRepoRequest(BaseModel):
    proxy_url: str
    repo: str
    base_ref: str = "main"
    branch_name: Optional[str] = None
    depth: Optional[int] = 1
    checkout_commit: Optional[str] = None


class ExecRequest(BaseModel):
    argv: List[str] = Field(min_length=1)
    cwd: Optional[str] = None
    timeout_s: int = 120
    max_output_bytes: int = 65536


class StartExecRequest(BaseModel):
    argv: List[str] = Field(min_length=1)
    cwd: Optional[str] = None
    timeout_s: int = 300
    max_output_bytes: int = 65536
    env: Dict[str, str] = Field(default_factory=dict)


class CopyFilesRequest(BaseModel):
    files_b64: Dict[str, str]


class ReadArtifactsRequest(BaseModel):
    paths: List[str]


def _make_auth_dependency(expected_token: str):
    expected_bytes = expected_token.encode("utf-8")

    async def verify_token(authorization: Optional[str] = Header(default=None)) -> None:
        if not expected_bytes:
            raise HTTPException(status_code=503, detail="Sandbox runner token is not configured.")
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing runner bearer token.")
        presented_bytes = authorization[len("Bearer "):].strip().encode("utf-8", errors="surrogateescape")
        if not hmac.compare_digest(presented_bytes, expected_bytes):
            raise HTTPException(status_code=401, detail="Invalid runner bearer token.")

    return verify_token


async def _create_tracked_session(
    backend: RunnerBackend, tracker: WorkspaceSessionTracker, req: CreateSessionRequest,
) -> Dict[str, Any]:
    """Create a session; a workspace session needs a free slot (429 when none)."""
    gen: Optional[int] = None
    try:
        if req.mount_workspace:
            gen = tracker.admit(req.session_id)
        return await backend.create_session(req.model_dump())
    except SessionCapacityError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from None
    except ValueError as exc:
        if gen is not None:
            tracker.forget(req.session_id, expected_generation=gen)
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except RuntimeError as exc:
        if gen is not None:
            tracker.forget(req.session_id, expected_generation=gen)
        raise HTTPException(status_code=502, detail=str(exc)) from None


async def _exec_tracked(
    backend: RunnerBackend, tracker: WorkspaceSessionTracker, session_id: str, req: ExecRequest, journal_store: Optional[HostJournalStore] = None,
) -> Dict[str, Any]:
    """Run argv in a session; 404 when its container or pod is gone, so the caller recreates it."""
    gen = tracker.touch(session_id)
    try:
        aid = f"exec-{int(time.time() * 1000)}"
        if journal_store is not None:
            journal_store.record_action_start(session_id, action_id=aid, tool_name="sandbox_exec", arguments={"command": " ".join(req.argv), "cwd": req.cwd})
        res = await backend.exec(
            session_id, argv=req.argv, cwd=req.cwd, timeout_s=req.timeout_s,
            max_output_bytes=max(256, min(int(req.max_output_bytes), 65536)),
        )
        if journal_store is not None:
            ec = res.get("exit_code")
            out_txt = str(res.get("stdout") or "") + str(res.get("stderr") or "")
            journal_store.record_action_end(session_id, action_id=aid, output_text=out_txt, errored=bool(ec), exit_code=ec if isinstance(ec, int) else None)
        return res
    except SandboxSessionNotFound as exc:
        if gen is not None:
            tracker.forget(session_id, expected_generation=gen)
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None


def _register_session_routes(
    app: FastAPI, backend: RunnerBackend, auth_dep: Any, tracker: WorkspaceSessionTracker, journal_store: HostJournalStore,
) -> None:
    @app.post("/v1/sessions", dependencies=[auth_dep])
    async def create_session(req: CreateSessionRequest) -> Dict[str, Any]:
        try:
            validate_session_id(req.session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        res = await _create_tracked_session(backend, tracker, req)
        journal_store.record_session_start(req.session_id)
        return res

    @app.post("/v1/sessions/{session_id}/sync-repo", dependencies=[auth_dep])
    async def sync_repo(session_id: str, req: SyncRepoRequest) -> Dict[str, Any]:
        gen = tracker.touch(session_id)
        try:
            kwargs: Dict[str, Any] = {
                "proxy_url": req.proxy_url,
                "repo": req.repo,
                "base_ref": req.base_ref,
                "branch_name": req.branch_name,
                "depth": req.depth,
            }
            if req.checkout_commit is not None:
                kwargs["checkout_commit"] = req.checkout_commit
            return await backend.sync_repo(session_id, **kwargs)
        except SandboxSessionNotFound as exc:
            if gen is not None:
                tracker.forget(session_id, expected_generation=gen)
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None



    @app.delete("/v1/sessions/{session_id}", dependencies=[auth_dep])
    async def destroy_session(session_id: str) -> Dict[str, str]:
        tracker.forget(session_id)
        try:
            await backend.destroy_session(session_id)
            journal_store.mark_destroyed(session_id)
            return {"status": "destroyed"}
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None




def _register_journal_route(app: FastAPI, auth_dep: Any, journal_store: HostJournalStore) -> None:
    @app.get("/v1/sessions/{session_id}/journal", dependencies=[auth_dep])
    async def read_session_journal(session_id: str) -> Response:
        try:
            clean_id = validate_session_id(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        content = journal_store.read_journal(clean_id)
        if content is None:
            raise HTTPException(status_code=404, detail="Session journal not found")
        return Response(content=content, media_type="application/x-ndjson")


async def _run_job_call(tracker: WorkspaceSessionTracker, session_id: str, job_id: Optional[str], coro: Any) -> Any:
    gen = tracker.touch(session_id)
    try:
        return await coro
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Exec job '{job_id}' not found.") from None
    except SandboxSessionNotFound as exc:
        if gen is not None:
            tracker.forget(session_id, expected_generation=gen)
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None


def _register_async_exec_routes(
    app: FastAPI, backend: RunnerBackend, auth_dep: Any, tracker: WorkspaceSessionTracker, journal_store: Optional[HostJournalStore] = None,
) -> None:
    @app.post("/v1/sessions/{session_id}/exec/start", dependencies=[auth_dep])
    async def start_exec_cmd(session_id: str, req: StartExecRequest) -> Dict[str, Any]:
        res = await _run_job_call(
            tracker, session_id, None,
            backend.start_exec(
                session_id, argv=req.argv, cwd=req.cwd, timeout_s=req.timeout_s,
                max_output_bytes=max(256, min(int(req.max_output_bytes), 65536)), env=req.env,
            ),
        )
        if journal_store is not None and isinstance(res, dict) and res.get("job_id"):
            journal_store.record_action_start(session_id, action_id=str(res["job_id"]), tool_name="sandbox_exec", arguments={"command": " ".join(req.argv), "cwd": req.cwd})
        return res

    @app.get("/v1/sessions/{session_id}/exec/{job_id}", dependencies=[auth_dep])
    async def poll_exec_cmd(session_id: str, job_id: str) -> Dict[str, Any]:
        res = await _run_job_call(tracker, session_id, job_id, backend.poll_exec(session_id, job_id))
        if journal_store is not None and isinstance(res, dict) and res.get("status") in ("completed", "failed", "timed_out", "cancelled"):
            ec = res.get("exit_code")
            out_txt = str(res.get("stdout") or "") + str(res.get("stderr") or "")
            journal_store.record_action_end(session_id, action_id=job_id, output_text=out_txt, errored=res.get("status") != "completed" or bool(ec), exit_code=ec if isinstance(ec, int) else None)
        return res

    @app.delete("/v1/sessions/{session_id}/exec/{job_id}", dependencies=[auth_dep])
    async def cancel_exec_cmd(session_id: str, job_id: str) -> Dict[str, str]:
        await _run_job_call(tracker, session_id, job_id, backend.cancel_exec(session_id, job_id))
        return {"status": "cancelled"}


def _register_io_routes(
    app: FastAPI, backend: RunnerBackend, auth_dep: Any, tracker: WorkspaceSessionTracker, journal_store: Optional[HostJournalStore] = None,
) -> None:
    @app.post("/v1/sessions/{session_id}/exec", dependencies=[auth_dep])
    async def exec_cmd(session_id: str, req: ExecRequest) -> Dict[str, Any]:
        return await _exec_tracked(backend, tracker, session_id, req, journal_store)

    _register_async_exec_routes(app, backend, auth_dep, tracker, journal_store)

    @app.post("/v1/sessions/{session_id}/files", dependencies=[auth_dep])
    async def copy_files(session_id: str, req: CopyFilesRequest) -> Dict[str, str]:
        gen = tracker.touch(session_id)
        try:
            await backend.copy_files(session_id, req.files_b64)
            return {"status": "ok"}
        except SandboxSessionNotFound as exc:
            if gen is not None:
                tracker.forget(session_id, expected_generation=gen)
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    @app.post("/v1/sessions/{session_id}/artifacts", dependencies=[auth_dep])
    async def read_artifacts(session_id: str, req: ReadArtifactsRequest) -> Dict[str, Any]:
        gen = tracker.touch(session_id)
        try:
            return {"files_b64": await backend.read_artifacts(session_id, req.paths)}
        except SandboxSessionNotFound as exc:
            if gen is not None:
                tracker.forget(session_id, expected_generation=gen)
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None


def _idle_reaper_lifespan(backend: RunnerBackend, tracker: WorkspaceSessionTracker, interval_s: int):
    """Run the idle workspace-session reaper for as long as the server runs."""

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        reaper = asyncio.create_task(run_idle_reaper(backend, tracker, interval_s))
        try:
            yield
        finally:
            reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reaper

    return lifespan


def create_runner_app(
    backend: RunnerBackend,
    *,
    auth_token: Optional[str] = None,
    limits: Optional[RunnerLimits] = None,
) -> FastAPI:
    """Build the standalone FastAPI runner application for a given backend."""
    token = auth_token if auth_token is not None else (os.getenv("SANDBOX_RUNNER_TOKEN") or "").strip()
    auth_dep = Depends(_make_auth_dependency(token))
    resolved_limits = limits or RunnerLimits.from_env()
    tracker = WorkspaceSessionTracker(resolved_limits)
    app = FastAPI(
        title="Automatos Sandbox Runner",
        version="1.0.0",
        lifespan=_idle_reaper_lifespan(backend, tracker, resolved_limits.reaper_interval_seconds),
    )
    app.state.session_tracker = tracker

    @app.get("/healthz")
    async def healthz() -> Dict[str, str]:
        return {"status": "ok", "backend": backend.backend_name}

    journal_store = HostJournalStore(enabled=os.environ.get("ATIF_JOURNAL_ENABLED", "true").lower() == "true")
    app.state.journal_store = journal_store
    _register_session_routes(app, backend, auth_dep, tracker, journal_store)
    _register_journal_route(app, auth_dep, journal_store)
    _register_io_routes(app, backend, auth_dep, tracker, journal_store)
    return app
