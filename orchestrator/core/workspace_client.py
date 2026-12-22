"""
Workspace Client — Async proxy to the workspace worker HTTP API
=================================================================

Reusable httpx client for orchestrator code that needs to talk to
the workspace worker (file I/O, command execution, grep, git).

Used by:
  - unified_executor.py (agent workspace_* tools)
  - workspace_files.py  (frontend file browser API)

All methods return the worker's JSON response dict on success,
or {"success": False, "error": "..."} on connection/timeout errors.
"""

import base64
import functools
import logging
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Union

import httpx
from config import config
from core import editions
from core.local_projects_mount import worker_workspace_for
from core.monitoring.automatos_logging import request_id_var
from core.observability.error_response import safe_request_id
from core.security.room_turn import in_a_room_turn

logger = logging.getLogger(__name__)

# A binary file goes to the worker's /files/write a piece at a time: base64 grows a piece by a
# third, so each request stays under the worker's 1 MiB body limit (worker_http.MAX_BODY_BYTES).
BINARY_PIECE_BYTES = 600 * 1024
PART_SUFFIX = ".part"

# What a call the worker never answered returns (PRD-262 US-040), and the HTTP status the
# workspace endpoints give it. The local edition also says how to start the worker.
WORKER_NOT_RUNNING = "Workspace worker not running or unreachable"
WORKER_UNAVAILABLE = 503
WORKER_START_HINT = (
    ". Workspace files, commands and Code Canvas need it: start it with "
    "`docker compose up -d workspace-worker`, or `make up` without CORE=1 "
    "(the core stack runs without it)"
)

# Singleton client — reused across the orchestrator process
_client: Optional[httpx.AsyncClient] = None

REQUEST_ID_HEADER = "X-Request-ID"

# PRD-289 §5.6: a room's turn neither reads nor writes the workspace's volume (it holds a copy of every uploaded
# spreadsheet, whatever its team or person limit), by any caller. The refusal is made here, before a request
# reaches the worker (another process); the tools that reach the volume refuse first, with their own sentence.
NOT_IN_A_ROOMS_TURN = "The workspace's files are not read or written in a room. Nothing was read or written."
ROOM_REFUSED_STATUS = 403

Call = Callable[..., Awaitable[Dict[str, Any]]]


def kept_from_a_room(call: Call) -> Call:
    """Wrap a ``WorkspaceClient`` call: in a room's turn (``core.security.room_turn``) it answers a refusal and
    sends nothing to the worker; on any other turn it runs as before."""
    @functools.wraps(call)
    async def wrapped(self: "WorkspaceClient", *args: Any, **kwargs: Any) -> Dict[str, Any]:
        if in_a_room_turn():
            logger.info("WorkspaceClient %s refused in a room's turn", call.__name__)
            return {"success": False, "error": NOT_IN_A_ROOMS_TURN, "status_code": ROOM_REFUSED_STATUS}
        return await call(self, *args, **kwargs)
    return wrapped


async def _send_request_id(request: httpx.Request) -> None:
    """PRD-282: the API request's id on each call, so the worker's log lines carry it too."""
    request_id = safe_request_id(request_id_var.get(""))
    if request_id:
        request.headers[REQUEST_ID_HEADER] = request_id


def _get_client() -> httpx.AsyncClient:
    """Get or create the shared httpx client."""
    global _client
    if _client is None or _client.is_closed:
        headers = {}
        token = (config.WORKER_INTERNAL_TOKEN or "").strip()
        if token:
            headers["X-Internal-Token"] = token
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0),
            headers=headers,
            event_hooks={"request": [_send_request_id]},
        )
    return _client


def _worker_url(workspace_id: str, path: str) -> str:
    """Build full worker URL for a workspace endpoint."""
    return f"{config.WORKER_INTERNAL_URL}/workspaces/{workspace_id}{path}"


def _connection_error(action: str, err: Exception) -> Dict[str, Any]:
    """The answer to a call the worker never served (PRD-262 US-040).

    No connection, or none in time: the worker is not running (the core stack,
    docker-compose.core.yml, leaves it out) or cannot be reached. Every workspace
    endpoint answers this with a 503 and every agent workspace tool returns it, never a
    500. A connected call that ran out of time says that instead. The transport's own
    error goes to the log, not to the caller.
    """
    logger.error("WorkspaceClient %s failed: %s", action, err)
    if isinstance(err, httpx.TimeoutException) and not isinstance(err, httpx.ConnectTimeout):
        return {"success": False, "error": f"Workspace worker timed out ({action})", "status_code": WORKER_UNAVAILABLE}
    hint = WORKER_START_HINT if editions.current().operator_is_user else ""
    return {"success": False, "error": f"{WORKER_NOT_RUNNING} ({action}){hint}", "status_code": WORKER_UNAVAILABLE}


class WorkspaceClient:
    """Proxy client for workspace worker operations.

    Stateless — all state lives in the singleton httpx client.
    Instantiate with a workspace_id to scope all calls.
    """

    def __init__(self, workspace_id: str) -> None:
        self.workspace_id = workspace_id

    def _read_url(self, path: str, endpoint: str) -> str:
        """The worker URL a READ of ``path`` goes to. F333: on a local stack a
        ``projects/…`` path is served from the one projects mount, whichever
        workspace asks (core/local_projects_mount.py); writes stay in their own."""
        return _worker_url(worker_workspace_for(self.workspace_id, path), endpoint)

    # ── File operations ────────────────────────────────────────────

    @kept_from_a_room
    async def read_file(self, path: str) -> Dict[str, Any]:
        """Read a file from the workspace."""
        client = _get_client()
        url = self._read_url(path, "/files/content")
        try:
            resp = await client.get(url, params={"path": path})
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            data = resp.json()
            data["success"] = True
            return data
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("read_file", err)

    @kept_from_a_room
    async def write_file(self, path: str, content: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Write or create a file in the workspace (text, or one piece of ``write_binary``)."""
        client = _get_client()
        url = _worker_url(self.workspace_id, "/files/write")
        try:
            resp = await client.post(url, json={"path": path, "content": content})
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            data = resp.json()
            data["success"] = True
            return data
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("write_file", err)

    @kept_from_a_room
    async def write_binary(self, path: str, pieces: AsyncIterator[bytes]) -> Dict[str, Any]:
        """Write a binary file (a picture, a video) at ``path``, a piece at a time.

        Every piece goes to ``<path>.part``; the last one moves it to ``path``, so the
        workspace never shows a file half-written. ``pieces`` may come in any sizes: they
        are cut to ``BINARY_PIECE_BYTES``. The first failure stops the write and is returned.
        """
        part, pending, appended = path + PART_SUFFIX, b"", False
        async for piece in pieces:
            pending += piece
            while len(pending) > BINARY_PIECE_BYTES:
                result = await self._write_piece(part, pending[:BINARY_PIECE_BYTES], appended)
                if not result.get("success"):
                    return result
                pending, appended = pending[BINARY_PIECE_BYTES:], True
        return await self._write_piece(part, pending, appended, rename_to=path)

    async def _write_piece(self, part: str, data: bytes, append: bool, rename_to: Optional[str] = None) -> Dict[str, Any]:
        piece: Dict[str, Any] = {"base64": base64.b64encode(data).decode("ascii"), "append": append}
        if rename_to:
            piece["rename_to"] = rename_to
        return await self.write_file(part, piece)

    @kept_from_a_room
    async def list_dir(self, path: str = ".") -> Dict[str, Any]:
        """List directory contents."""
        client = _get_client()
        url = self._read_url(path, "/files")
        try:
            resp = await client.get(url, params={"path": path})
            if resp.status_code == 404:
                return {"path": path, "entries": [], "truncated": False}
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            return resp.json()
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("list_dir", err)

    @kept_from_a_room
    async def download_file(self, path: str) -> Dict[str, Any]:
        """Download a raw binary file from the workspace. Returns bytes content."""
        client = _get_client()
        url = self._read_url(path, "/files/download")
        try:
            resp = await client.get(url, params={"path": path})
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            return {
                "success": True,
                "content": resp.content,
                "filename": path.split("/")[-1],
                "size": len(resp.content),
                "content_type": resp.headers.get("content-type", "application/octet-stream"),
            }
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("download_file", err)

    def download_file_sync(self, path: str, max_bytes: int, timeout_s: float = 30.0) -> Optional[bytes]:
        """``download_file`` for a thread with no event loop (F353's thumbnail thread).

        Its own short-lived client: the shared async one belongs to the server's
        loop. None, logged, when the worker is unreachable, the file is missing or
        it is over ``max_bytes``, and in a room's turn.
        """
        if in_a_room_turn():  # PRD-289 §5.6, as ``kept_from_a_room``
            logger.info("WorkspaceClient download_file_sync %s refused in a room's turn", path)
            return None
        token = (config.WORKER_INTERNAL_TOKEN or "").strip()
        headers = {"X-Internal-Token": token} if token else {}
        url = self._read_url(path, "/files/download")
        try:
            with httpx.Client(timeout=timeout_s, headers=headers) as client:
                resp = client.get(url, params={"path": path})
        except httpx.HTTPError as err:
            logger.warning("WorkspaceClient download_file_sync %s failed: %s", path, err)
            return None
        if resp.status_code != 200:
            logger.info("WorkspaceClient download_file_sync %s: %s", path, _parse_error(resp))
            return None
        return resp.content if len(resp.content) <= max_bytes else None

    # ── Search ─────────────────────────────────────────────────────

    @kept_from_a_room
    async def grep(
        self,
        pattern: str,
        path: str = ".",
        include: str = "",
        max_results: int = 50,
    ) -> Dict[str, Any]:
        """Search for a regex pattern across workspace files."""
        client = _get_client()
        url = _worker_url(self.workspace_id, "/files/grep")
        params: Dict[str, Any] = {"pattern": pattern, "path": path, "max_results": max_results}
        if include:
            params["include"] = include
        try:
            resp = await client.get(url, params=params)
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            return resp.json()
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("grep", err)

    # ── Command execution ──────────────────────────────────────────

    @kept_from_a_room
    async def exec_command(
        self,
        command: str,
        cwd: Optional[str] = None,
        timeout: int = 120,
    ) -> Dict[str, Any]:
        """Run a sandboxed shell command in the workspace."""
        client = _get_client()
        url = _worker_url(self.workspace_id, "/exec")
        body: Dict[str, Any] = {"command": command, "timeout": min(timeout, 600)}
        if cwd:
            body["cwd"] = cwd
        try:
            resp = await client.post(url, json=body)
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            return resp.json()
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("exec_command", err)

    # ── Headless rendering ────────────────────────────────────────

    @kept_from_a_room
    async def html_to_png(
        self,
        url: str,
        viewport_w: int,
        viewport_h: int,
        output_path: str,
        wait_for: str = "[data-render-ready='true']",
        full_page: bool = False,
    ) -> Dict[str, Any]:
        """Render an HTML page to a PNG in the workspace via headless Chromium.

        Args mirror ``WorkspaceToolExecutor.html_to_png``. ``output_path`` is
        workspace-relative (e.g. ``deliverables/social/2026-04-29/foo.png``).
        Returns the worker's response dict; success path includes
        ``file_path``, ``file_size_bytes``, ``w``, ``h``, ``ms``.
        """
        client = _get_client()
        url_endpoint = _worker_url(self.workspace_id, "/html-to-png")
        body: Dict[str, Any] = {
            "url": url,
            "viewport": {"w": int(viewport_w), "h": int(viewport_h)},
            "output_path": output_path,
            "wait_for": wait_for,
            "full_page": bool(full_page),
        }
        try:
            resp = await client.post(url_endpoint, json=body)
            if resp.status_code != 200:
                return {
                    "success": False,
                    "error": _parse_error(resp),
                    "status_code": resp.status_code,
                }
            data = resp.json()
            data.setdefault("success", True)
            return data
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("html_to_png", err)

    # ── Canvas SDK session (PRD-170 S1) ───────────────────────────

    @kept_from_a_room
    async def canvas_session_start(self) -> Dict[str, Any]:
        """Start (or resume) the workspace's headless SDK canvas session."""
        client = _get_client()
        url = _worker_url(self.workspace_id, "/canvas/session")
        try:
            resp = await client.post(url)
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            data = resp.json()
            data.setdefault("success", True)
            return data
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("canvas_session_start", err)

    @kept_from_a_room
    async def canvas_session_status(self) -> Dict[str, Any]:
        """Get the workspace's canvas session status (live or volume state)."""
        client = _get_client()
        url = _worker_url(self.workspace_id, "/canvas/session")
        try:
            resp = await client.get(url)
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            data = resp.json()
            data.setdefault("success", True)
            return data
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("canvas_session_status", err)

    @kept_from_a_room
    async def canvas_session_stop(self) -> Dict[str, Any]:
        """Stop the workspace's canvas session."""
        client = _get_client()
        url = _worker_url(self.workspace_id, "/canvas/session")
        try:
            resp = await client.delete(url)
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            data = resp.json()
            data.setdefault("success", True)
            return data
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("canvas_session_stop", err)

    @kept_from_a_room
    async def canvas_session_decide(self, request_id: str, approved: bool) -> Dict[str, Any]:
        """Resolve a pending canvas approval (S4): approve applies, deny informs."""
        client = _get_client()
        url = _worker_url(self.workspace_id, "/canvas/session/decision")
        try:
            resp = await client.post(url, json={"request_id": request_id, "approved": approved})
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            data = resp.json()
            data.setdefault("success", True)
            return data
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("canvas_session_decide", err)

    @kept_from_a_room
    async def canvas_session_auto_accept(self, enabled: bool) -> Dict[str, Any]:
        """Toggle session-scoped auto-accept for file edits (S4)."""
        client = _get_client()
        url = _worker_url(self.workspace_id, "/canvas/session/auto-accept")
        try:
            resp = await client.post(url, json={"enabled": enabled})
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            data = resp.json()
            data.setdefault("success", True)
            return data
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("canvas_session_auto_accept", err)

    @kept_from_a_room
    async def canvas_session_send(self, prompt: str) -> Dict[str, Any]:
        """Send a user prompt to the workspace's live canvas session (PRD-203 C·S7).

        The turn ingress that makes the canvas usable: the worker calls
        ``client.query(prompt)`` and streams the resulting turns back over the
        canvas event stream.
        """
        client = _get_client()
        url = _worker_url(self.workspace_id, "/canvas/session/message")
        try:
            resp = await client.post(url, json={"prompt": prompt})
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            data = resp.json()
            data.setdefault("success", True)
            return data
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("canvas_session_send", err)

    # ── Git ────────────────────────────────────────────────────────

    @kept_from_a_room
    async def git(
        self,
        operation: str,
        cwd: Optional[str] = None,
        args: str = "",
    ) -> Dict[str, Any]:
        """Execute a git operation (status, diff, add, commit, push, etc.)."""
        client = _get_client()
        url = _worker_url(self.workspace_id, "/git")
        body: Dict[str, Any] = {"operation": operation}
        if cwd:
            body["cwd"] = cwd
        if args:
            body["args"] = args
        try:
            resp = await client.post(url, json=body)
            if resp.status_code != 200:
                return {"success": False, "error": _parse_error(resp), "status_code": resp.status_code}
            return resp.json()
        except (httpx.ConnectError, httpx.TimeoutException) as err:
            return _connection_error("git", err)


def _parse_error(resp: httpx.Response) -> str:
    """Extract error message from worker response."""
    try:
        data = resp.json()
        return data.get("error", "Worker error")
    except (ValueError, KeyError):
        return resp.text or "Worker error"
