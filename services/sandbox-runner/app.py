"""Standalone zero-secret ASGI HTTP server for the coding sandbox runner (PRD-296).

Holds zero Automatos database credentials and zero ``CREDENTIAL_ENCRYPTION_KEY``.
Authenticates callers via constant-time ``SANDBOX_RUNNER_TOKEN`` bearer check (or mTLS at
ingress in Enterprise Kubernetes deployments).
"""

import hmac
import os
from typing import Any, Dict, List, Optional, Protocol

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field


class RunnerBackend(Protocol):
    backend_name: str

    async def create_session(self, spec: Dict[str, Any]) -> Dict[str, Any]: ...
    async def sync_repo(
        self, session_id: str, *, proxy_url: str, repo: str, base_ref: str, branch_name: str, depth: Optional[int],
    ) -> Dict[str, Any]: ...
    async def exec(
        self, session_id: str, *, argv: List[str], cwd: Optional[str], timeout_s: int, max_output_bytes: int = 65536,
    ) -> Dict[str, Any]: ...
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
    mount_workspace: bool = False


class SyncRepoRequest(BaseModel):
    proxy_url: str
    repo: str
    base_ref: str = "main"
    branch_name: str
    depth: Optional[int] = 1


class ExecRequest(BaseModel):
    argv: List[str] = Field(min_length=1)
    cwd: Optional[str] = None
    timeout_s: int = 120
    max_output_bytes: int = 65536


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


def _register_session_routes(app: FastAPI, backend: RunnerBackend, auth_dep: Any) -> None:
    @app.post("/v1/sessions", dependencies=[auth_dep])
    async def create_session(req: CreateSessionRequest) -> Dict[str, Any]:
        try:
            return await backend.create_session(req.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    @app.post("/v1/sessions/{session_id}/sync-repo", dependencies=[auth_dep])
    async def sync_repo(session_id: str, req: SyncRepoRequest) -> Dict[str, Any]:
        try:
            return await backend.sync_repo(
                session_id, proxy_url=req.proxy_url, repo=req.repo,
                base_ref=req.base_ref, branch_name=req.branch_name, depth=req.depth,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    @app.delete("/v1/sessions/{session_id}", dependencies=[auth_dep])
    async def destroy_session(session_id: str) -> Dict[str, str]:
        try:
            await backend.destroy_session(session_id)
            return {"status": "destroyed"}
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None


def _register_io_routes(app: FastAPI, backend: RunnerBackend, auth_dep: Any) -> None:
    @app.post("/v1/sessions/{session_id}/exec", dependencies=[auth_dep])
    async def exec_cmd(session_id: str, req: ExecRequest) -> Dict[str, Any]:
        try:
            return await backend.exec(
                session_id, argv=req.argv, cwd=req.cwd, timeout_s=req.timeout_s,
                max_output_bytes=max(256, min(int(req.max_output_bytes), 65536)),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    @app.post("/v1/sessions/{session_id}/files", dependencies=[auth_dep])
    async def copy_files(session_id: str, req: CopyFilesRequest) -> Dict[str, str]:
        try:
            await backend.copy_files(session_id, req.files_b64)
            return {"status": "ok"}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None

    @app.post("/v1/sessions/{session_id}/artifacts", dependencies=[auth_dep])
    async def read_artifacts(session_id: str, req: ReadArtifactsRequest) -> Dict[str, Any]:
        try:
            return {"files_b64": await backend.read_artifacts(session_id, req.paths)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from None


def create_runner_app(
    backend: RunnerBackend,
    *,
    auth_token: Optional[str] = None,
) -> FastAPI:
    """Build the standalone FastAPI runner application for a given backend."""
    token = auth_token if auth_token is not None else (os.getenv("SANDBOX_RUNNER_TOKEN") or "").strip()
    auth_dep = Depends(_make_auth_dependency(token))
    app = FastAPI(title="Automatos Sandbox Runner", version="1.0.0")

    @app.get("/healthz")
    async def healthz() -> Dict[str, str]:
        return {"status": "ok", "backend": backend.backend_name}

    _register_session_routes(app, backend, auth_dep)
    _register_io_routes(app, backend, auth_dep)
    return app
