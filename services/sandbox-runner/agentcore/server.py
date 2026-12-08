"""Zero-dependency HTTP server for the AWS Bedrock AgentCore Runtime PDLC sandbox (PRD-296 Wave 4).

Implements the AgentCore Runtime HTTP contract (``GET /ping`` and ``POST /invocations`` on port 8080)
and handles all ``SandboxConnector`` verbs (``create_session``, ``sync_repo``, ``exec``,
``copy_files``, ``read_artifacts``) inside an isolated Firecracker microVM.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import posixpath
import re
import shutil
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

MAX_OUTPUT_BYTES = 64 * 1024
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 10 * 1024 * 1024
MAX_EXEC_TIMEOUT_S = 900
TIMEOUT_EXIT_CODE = 124
SESSION_MARKER_NAME = ".automatos_session"
_GTOK_RE = re.compile(r"gtok_[A-Za-z0-9._-]+")
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._/-]{1,200}$")
logger = logging.getLogger("agentcore_sandbox")


class SessionRecycledError(RuntimeError):
    """Raised when a non-create op hits a fresh or mismatched microVM without the session marker."""


def _decode_output(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return raw


def _require_session_marker(base: Path, expected_session_id: Any = None) -> None:
    marker = base / SESSION_MARKER_NAME
    if not marker.is_file():
        raise SessionRecycledError("Sandbox session marker missing; microVM was recycled or not initialized.")
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionRecycledError(f"Sandbox session marker unreadable: {exc}") from None
    stored_sid = str(meta.get("session_id") or "").strip()
    want_sid = str(expected_session_id or "").strip()
    if stored_sid and want_sid and stored_sid != want_sid:
        raise SessionRecycledError("Sandbox session marker does not match requested session_id.")


def _workspace_root() -> Path:
    return Path(os.getenv("SANDBOX_WORKSPACE", "/workspace")).resolve()


def _scrub(text: str) -> str:
    return _GTOK_RE.sub("gtok_[REDACTED]", text or "")


def _truncate(text: str, max_bytes: int = MAX_OUTPUT_BYTES) -> Tuple[str, bool]:
    encoded = (text or "").encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text or "", False
    half = max(16, (max_bytes - 64) // 2)
    head = encoded[:half].decode("utf-8", errors="ignore")
    tail = encoded[-half:].decode("utf-8", errors="ignore")
    return f"{head}\n... [{len(encoded) - 2 * half} bytes truncated] ...\n{tail}", True


def resolve_workspace_path(rel_path: str, *, root: Path | None = None) -> Path:
    """Resolve a relative path inside ``/workspace`` and refuse traversal or control chars."""
    base = (root or _workspace_root()).resolve()
    raw = str(rel_path or "").strip()
    if not raw or "\x00" in raw or "\\" in raw or raw.startswith("/"):
        raise ValueError(f"Invalid sandbox path: {rel_path!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError(f"Control characters in sandbox path refused: {rel_path!r}")
    norm = posixpath.normpath(raw)
    if norm in (".", "..") or norm.startswith("../") or norm.startswith("/"):
        raise ValueError(f"Path traversal refused: {rel_path!r}")
    target = (base / norm).resolve()
    if target != base and base not in target.parents:
        raise ValueError(f"Path escapes workspace root: {rel_path!r}")
    return target


def _resolve_cwd(cwd: Any, *, root: Path) -> Path:
    if not cwd or str(cwd).strip() in (".", "/workspace"):
        return root
    raw = str(cwd).strip()
    rel = raw[len("/workspace/"):] if raw.startswith("/workspace/") else raw
    target = resolve_workspace_path(rel, root=root)
    if not target.is_dir():
        raise FileNotFoundError(f"Sandbox working directory does not exist: {raw}")
    return target


def _run_git(argv: Sequence[str], *, cwd: Path, timeout_s: int = 120) -> subprocess.CompletedProcess[bytes]:
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/false",
    }
    return subprocess.run(list(argv), cwd=str(cwd), capture_output=True, text=False, timeout=timeout_s, env=env)


def handle_create_session(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    egress_mode = str(body.get("egress_mode") or "proxy_only").strip()
    if egress_mode != "proxy_only":
        raise ValueError(f"AgentCore sandbox only supports egress_mode='proxy_only' (got {egress_mode!r}).")
    base = (root or _workspace_root()).resolve()
    (base / "repo").mkdir(parents=True, exist_ok=True)
    marker_payload = {"session_id": str(body.get("session_id") or "").strip()}
    (base / SESSION_MARKER_NAME).write_text(json.dumps(marker_payload), encoding="utf-8")
    return {"ok": True, "workdir": "/workspace/repo", "uid": os.getuid()}


def handle_sync_repo(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    base = (root or _workspace_root()).resolve()
    proxy_url = str(body.get("proxy_url") or "").strip()
    repo = str(body.get("repo") or "").strip()
    base_ref = str(body.get("base_ref") or "main").strip()
    branch_name = str(body.get("branch_name") or "").strip()
    depth = body.get("depth")
    if not proxy_url.startswith(("https://", "http://")):
        raise ValueError("proxy_url must be an http(s):// Git Branch-Guard Proxy URL.")
    if not _SAFE_REF_RE.match(base_ref) or not _SAFE_REF_RE.match(branch_name):
        raise ValueError("Invalid base_ref or branch_name.")
    repo_dir = base / "repo"
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    clone_cmd: List[str] = ["git", "clone", "--branch", base_ref]
    if isinstance(depth, int) and depth > 0:
        clone_cmd.extend(["--depth", str(depth)])
    clone_cmd.extend([proxy_url, str(repo_dir)])
    res = _run_git(clone_cmd, cwd=base, timeout_s=150)
    if res.returncode != 0:
        raise RuntimeError(f"git clone failed (rc={res.returncode}): {_scrub(_decode_output(res.stderr)[:400])}")
    co = _run_git(["git", "checkout", "-B", branch_name], cwd=repo_dir, timeout_s=30)
    if co.returncode != 0:
        raise RuntimeError(f"git checkout failed (rc={co.returncode}): {_scrub(_decode_output(co.stderr)[:400])}")
    sha = _run_git(["git", "rev-parse", "HEAD"], cwd=repo_dir, timeout_s=15)
    return {
        "ok": True,
        "repo": repo,
        "branch": branch_name,
        "base_ref": base_ref,
        "head_sha": _decode_output(sha.stdout).strip(),
        "workdir": "/workspace/repo",
    }


def handle_exec(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    base = (root or _workspace_root()).resolve()
    argv = body.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and "\x00" not in x for x in argv):
        raise ValueError("argv must be a non-empty list of strings without NUL bytes.")
    timeout_s = min(max(int(body.get("timeout_s", 120)), 1), MAX_EXEC_TIMEOUT_S)
    max_bytes = min(max(int(body.get("max_output_bytes", MAX_OUTPUT_BYTES)), 256), MAX_OUTPUT_BYTES)
    cwd = _resolve_cwd(body.get("cwd"), root=base)
    t0 = time.monotonic()
    timed_out = False
    try:
        res = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=False, timeout=timeout_s)
        exit_code = res.returncode
        raw_out, raw_err = res.stdout, res.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = TIMEOUT_EXIT_CODE
        raw_out, raw_err = exc.stdout, exc.stderr
    stdout, out_trunc = _truncate(_scrub(_decode_output(raw_out)), max_bytes)
    stderr, err_trunc = _truncate(_scrub(_decode_output(raw_err)), max_bytes)
    return {
        "ok": True,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "duration_ms": int((time.monotonic() - t0) * 1000),
        "truncated": bool(out_trunc or err_trunc),
        "timed_out": timed_out,
    }


def handle_copy_files(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    base = (root or _workspace_root()).resolve()
    files_b64 = body.get("files_b64")
    if not isinstance(files_b64, Mapping):
        raise ValueError("files_b64 must be a mapping of relative path -> base64 string.")
    total = 0
    for rel_path, encoded in files_b64.items():
        target = resolve_workspace_path(str(rel_path), root=base)
        raw = base64.b64decode(str(encoded))
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError(f"File '{rel_path}' exceeds {MAX_FILE_BYTES} bytes.")
        total += len(raw)
        if total > MAX_TOTAL_BYTES:
            raise ValueError(f"Total file transfer exceeds {MAX_TOTAL_BYTES} bytes.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    return {"ok": True, "written": len(files_b64)}


def handle_read_artifacts(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    base = (root or _workspace_root()).resolve()
    paths = body.get("paths")
    if not isinstance(paths, list):
        raise ValueError("paths must be a list of relative paths.")
    total = 0
    out: Dict[str, str] = {}
    for rel_path in paths:
        target = resolve_workspace_path(str(rel_path), root=base)
        if not target.is_file():
            raise FileNotFoundError(f"Artifact not found: {rel_path}")
        raw = target.read_bytes()
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError(f"Artifact '{rel_path}' exceeds {MAX_FILE_BYTES} bytes.")
        total += len(raw)
        if total > MAX_TOTAL_BYTES:
            raise ValueError(f"Total artifacts exceed {MAX_TOTAL_BYTES} bytes.")
        out[str(rel_path)] = base64.b64encode(raw).decode("ascii")
    return {"ok": True, "files_b64": out}


_DISPATCH = {
    "create_session": handle_create_session,
    "sync_repo": handle_sync_repo,
    "exec": handle_exec,
    "copy_files": handle_copy_files,
    "read_artifacts": handle_read_artifacts,
}


def dispatch_operation(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    op = str(body.get("op") or "").strip()
    handler = _DISPATCH.get(op)
    if handler is None:
        raise ValueError(f"Unsupported sandbox operation: {op!r}")
    if op != "create_session":
        _require_session_marker((root or _workspace_root()).resolve(), body.get("session_id"))
    return handler(body, root=root)


class AgentCoreHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/ping":
            self._send_json(200, {"status": "Healthy", "time_of_last_update": int(time.time())})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/invocations":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_TOTAL_BYTES * 2:
            self._send_json(413, {"error": "payload too large"})
            return
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
            self._send_json(200, dispatch_operation(body))
        except SessionRecycledError as exc:
            # Return HTTP 200 with structured code so AgentCore InvokeAgentRuntime passes
            # the payload through verbatim instead of wrapping 4xx in 424 RuntimeClientError.
            self._send_json(200, {"ok": False, "code": "session_recycled", "error": _scrub(str(exc))})
        except (ValueError, FileNotFoundError) as exc:
            self._send_json(400, {"ok": False, "error": _scrub(str(exc))})
        except Exception as exc:  # noqa: BLE001
            self._send_json(500, {"ok": False, "error": _scrub(f"{type(exc).__name__}: {exc}")})

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
        logger.info("%s - %s", self.address_string(), fmt % args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[agentcore-sandbox] %(message)s")
    port = int(os.getenv("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), AgentCoreHandler)
    logger.info("listening on 0.0.0.0:%s", port)
    server.serve_forever()
