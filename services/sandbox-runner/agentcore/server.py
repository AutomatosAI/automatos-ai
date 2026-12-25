"""Zero-dependency HTTP server for the AWS Bedrock AgentCore Runtime PDLC sandbox (PRD-296 Wave 4).

Implements the AgentCore Runtime HTTP contract (``GET /ping`` and ``POST /invocations`` on port 8080)
and handles all ``SandboxConnector`` verbs (``create_session``, ``sync_repo``, ``exec``,
``copy_files``, ``read_artifacts``) inside an isolated Firecracker microVM.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import logging
import os
import posixpath
import re
import shutil
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple
from urllib.parse import urlparse
from uuid import uuid4

MAX_OUTPUT_BYTES = 64 * 1024
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 10 * 1024 * 1024
MAX_EXEC_TIMEOUT_S = 3600
MAX_JOBS = 200
TIMEOUT_EXIT_CODE = 124
SESSION_MARKER_NAME = ".automatos_session"
_ALLOWED_EGRESS_MODES = frozenset({"none", "proxy_only", "mirror_allowlist"})
_GTOK_RE = re.compile(r"gtok_[A-Za-z0-9._-]+")
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._/-]{1,200}$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
_MIRROR_FORBIDDEN_CHARS_RE = re.compile(r"[\x00-\x20\x7f,|;]")
_OPERATOR_MIRROR_ENV_NAMES = frozenset({
    "AUTOMATOS_PACKAGE_MIRROR_URL",
    "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL",
    "UV_DEFAULT_INDEX",
    "UV_INDEX_URL",
    "NPM_CONFIG_REGISTRY",
    "YARN_NPM_REGISTRY_SERVER",
    "GOPROXY",
})
_SIGNING_AND_REGISTRY_FORBIDDEN_ENV_NAMES = frozenset({
    "COSIGN_PASSWORD",
    "COSIGN_PRIVATE_KEY",
    "COSIGN_KEY",
    "COSIGN_YES",
    "DOCKER_AUTH_CONFIG",
    "DOCKER_CONFIG",
    "DOCKER_HOST",
    "BUILDKIT_HOST",
    "REGISTRY_PASSWORD",
    "REGISTRY_TOKEN",
    "REGISTRY_USERNAME",
    "SIGNING_KEY",
    "GPG_PRIVATE_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
})
_FORBIDDEN_ENV_PREFIXES = (
    "COSIGN_",
    "NOTARY_",
    "SIGSTORE_",
    "SIGNING_",
    "GPG_PRIVATE_",
    "DOCKER_AUTH",
    "REGISTRY_PASS",
    "REGISTRY_TOKEN",
    "REGISTRY_SECRET",
    "AWS_SECRET_",
)
_FORBIDDEN_ENV_NAMES = frozenset({
    "PATH",
    "HOME",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "GCONV_PATH",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONHOME",
    "NODE_OPTIONS",
    "NODE_TLS_REJECT_UNAUTHORIZED",
    "BASH_ENV",
    "ENV",
    "ZDOTDIR",
    "PROMPT_COMMAND",
    "SHELLOPTS",
    "IFS",
    "GIT_SSH_COMMAND",
    "GIT_EXEC_PATH",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "GIT_EXTERNAL_DIFF",
    "GIT_ASKPASS",
    "GIT_PROXY_COMMAND",
    "GIT_TEMPLATE_DIR",
    "GIT_SSL_NO_VERIFY",
    "GIT_SSL_CAINFO",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
}) | _OPERATOR_MIRROR_ENV_NAMES | _SIGNING_AND_REGISTRY_FORBIDDEN_ENV_NAMES
_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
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


def _validate_mirror_url(raw: str) -> str:
    cleaned = str(raw or "").strip().rstrip("/")
    if not cleaned or _MIRROR_FORBIDDEN_CHARS_RE.search(cleaned):
        raise ValueError("package_mirror_url contains forbidden characters or whitespace.")
    try:
        parsed = urlparse(cleaned)
    except ValueError as exc:
        raise ValueError("package_mirror_url must be a valid http(s):// URL with a hostname.") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("package_mirror_url must be a valid http(s):// URL with a hostname.")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("package_mirror_url must not contain credentials or URL fragments.")
    host = parsed.hostname.strip().lower()
    if host in ("metadata.google.internal", "169.254.169.254"):
        raise ValueError("package_mirror_url must not target cloud metadata endpoints.")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None and (ip.is_link_local or ip.is_unspecified or ip.is_multicast):
        raise ValueError("package_mirror_url must not target link-local, unspecified, or multicast IPs.")
    return cleaned


def _clean_env_map(raw_env: Any, package_mirror_url: Any = None) -> Dict[str, str]:
    merged: Dict[str, str] = {}
    if isinstance(raw_env, Mapping):
        for k, v in raw_env.items():
            name = str(k or "").strip()
            if (
                not _SAFE_ENV_NAME_RE.match(name)
                or name in _FORBIDDEN_ENV_NAMES
                or any(name.startswith(prefix) for prefix in _FORBIDDEN_ENV_PREFIXES)
            ):
                raise ValueError(f"Sandbox env variable '{name}' is forbidden.")
            val = str(v)
            if "\x00" in val or any(ord(ch) < 32 or ord(ch) == 127 for ch in val):
                raise ValueError(f"Sandbox env variable '{name}' contains control characters.")
            merged[name] = val
    mirror = str(package_mirror_url or "").strip().rstrip("/")
    if mirror:
        clean_mirror = _validate_mirror_url(mirror)
        for key in ("AUTOMATOS_PACKAGE_MIRROR_URL", "PIP_INDEX_URL", "UV_DEFAULT_INDEX", "NPM_CONFIG_REGISTRY", "YARN_NPM_REGISTRY_SERVER", "GOPROXY"):
            merged[key] = clean_mirror
    return merged


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        proc.kill()


def _read_pipe_bounded(pipe: Any, cap_bytes: int, sink: List[Any]) -> None:
    chunks: List[bytes] = []
    collected = 0
    truncated = False
    try:
        while True:
            chunk = pipe.read(8192)
            if not chunk:
                break
            remaining = cap_bytes - collected
            if remaining > 0:
                chunks.append(chunk[:remaining])
                collected += min(len(chunk), remaining)
                if len(chunk) > remaining:
                    truncated = True
            else:
                truncated = True
    finally:
        pipe.close()
    sink.append((b"".join(chunks), truncated))


def _communicate_bounded(proc: subprocess.Popen[bytes], *, timeout_s: int, max_bytes: int) -> Tuple[int, bytes, bytes, bool, bool]:
    out_box: List[Any] = []
    err_box: List[Any] = []
    t_out = threading.Thread(target=_read_pipe_bounded, args=(proc.stdout, max_bytes, out_box), daemon=True)
    t_err = threading.Thread(target=_read_pipe_bounded, args=(proc.stderr, max_bytes, err_box), daemon=True)
    t_out.start()
    t_err.start()
    timed_out = False
    deadline = time.monotonic() + max(1, int(timeout_s))
    try:
        rc = proc.wait(timeout=max(0.05, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_group(proc)
        rc = TIMEOUT_EXIT_CODE
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    for thread in (t_out, t_err):
        remaining = deadline - time.monotonic()
        if remaining > 0:
            thread.join(timeout=remaining)
    if t_out.is_alive() or t_err.is_alive():
        timed_out = True
        _kill_process_group(proc)
        rc = TIMEOUT_EXIT_CODE
        t_out.join(timeout=2)
        t_err.join(timeout=2)
    raw_out, out_trunc = out_box[0] if out_box else (b"", False)
    raw_err, err_trunc = err_box[0] if err_box else (b"", False)
    return rc, raw_out, raw_err, bool(out_trunc or err_trunc), timed_out


def _evict_old_jobs() -> None:
    if len(_JOBS) <= MAX_JOBS:
        return
    terminal = sorted(
        ((jid, float(job.get("started") or 0.0)) for jid, job in _JOBS.items() if job.get("status") != "running"),
        key=lambda item: item[1],
    )
    for jid, _ in terminal[: len(_JOBS) - MAX_JOBS]:
        _JOBS.pop(jid, None)


def _load_session_env(base: Path) -> Dict[str, str]:
    marker = base / SESSION_MARKER_NAME
    if not marker.is_file():
        return {}
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        return dict(meta.get("env") or {})
    except (OSError, ValueError, TypeError):
        return {}


def handle_create_session(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    egress_mode = str(body.get("egress_mode") or "proxy_only").strip()
    mirror_url = str(body.get("package_mirror_url") or "").strip()
    if egress_mode not in _ALLOWED_EGRESS_MODES or (egress_mode == "mirror_allowlist" and not mirror_url):
        raise ValueError(
            "AgentCore sandbox supports egress_mode='proxy_only', 'none', or 'mirror_allowlist' "
            f"with package_mirror_url (got {egress_mode!r})."
        )
    env_map = _clean_env_map(body.get("env"), body.get("package_mirror_url"))
    base = (root or _workspace_root()).resolve()
    (base / "repo").mkdir(parents=True, exist_ok=True)
    marker_payload = {"session_id": str(body.get("session_id") or "").strip(), "env": env_map}
    (base / SESSION_MARKER_NAME).write_text(json.dumps(marker_payload), encoding="utf-8")
    return {"ok": True, "workdir": "/workspace/repo", "uid": os.getuid()}


def _sync_exact_commit(base: Path, repo_dir: Path, *, proxy_url: str, repo: str, commit: str) -> Dict[str, Any]:
    if not _COMMIT_SHA_RE.match(commit):
        raise ValueError(f"Invalid checkout_commit SHA: {commit!r}")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    steps = (
        (["git", "init", str(repo_dir)], base, 30, "git init"),
        (["git", "remote", "add", "origin", "--", proxy_url], repo_dir, 30, "git remote add"),
        (["git", "fetch", "--depth", "1", "origin", commit], repo_dir, 150, "git fetch commit"),
        (["git", "checkout", "--detach", "FETCH_HEAD"], repo_dir, 30, "git checkout commit"),
    )
    for cmd, workdir, timeout_s, label in steps:
        res = _run_git(cmd, cwd=workdir, timeout_s=timeout_s)
        if res.returncode != 0:
            raise RuntimeError(f"{label} failed (rc={res.returncode}): {_scrub(_decode_output(res.stderr)[:400])}")
    sha = _run_git(["git", "rev-parse", "HEAD"], cwd=repo_dir, timeout_s=15)
    head_sha = _decode_output(sha.stdout).strip()
    if sha.returncode != 0 or head_sha.lower() != commit.lower():
        raise RuntimeError(f"Checked out HEAD '{head_sha}' does not match '{commit}'.")
    return {"ok": True, "repo": repo, "branch": "HEAD", "base_ref": commit, "head_sha": head_sha, "workdir": "/workspace/repo"}


def handle_sync_repo(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    base = (root or _workspace_root()).resolve()
    proxy_url = str(body.get("proxy_url") or "").strip()
    repo = str(body.get("repo") or "").strip()
    base_ref = str(body.get("base_ref") or "main").strip()
    branch_name = str(body.get("branch_name") or "").strip()
    checkout_commit = str(body.get("checkout_commit") or "").strip()
    depth = body.get("depth")
    if not proxy_url.startswith(("https://", "http://")):
        raise ValueError("proxy_url must be an http(s):// Git Branch-Guard Proxy URL.")
    repo_dir = base / "repo"
    if checkout_commit:
        return _sync_exact_commit(base, repo_dir, proxy_url=proxy_url, repo=repo, commit=checkout_commit)
    if not _SAFE_REF_RE.match(base_ref) or not _SAFE_REF_RE.match(branch_name):
        raise ValueError("Invalid base_ref or branch_name.")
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
    proc_env = {**os.environ, **_clean_env_map(body.get("env")), **_load_session_env(base)}
    t0 = time.monotonic()
    proc = subprocess.Popen(
        argv, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=proc_env, start_new_session=True,
    )
    exit_code, raw_out, raw_err, pipe_trunc, timed_out = _communicate_bounded(
        proc, timeout_s=timeout_s, max_bytes=max_bytes,
    )
    stdout, out_trunc = _truncate(_scrub(_decode_output(raw_out)), max_bytes)
    stderr, err_trunc = _truncate(_scrub(_decode_output(raw_err)), max_bytes)
    return {
        "ok": True,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "duration_ms": int((time.monotonic() - t0) * 1000),
        "truncated": bool(pipe_trunc or out_trunc or err_trunc),
        "timed_out": timed_out,
    }


def _watch_job(job: Dict[str, Any], proc: subprocess.Popen[bytes], timeout_s: int, max_bytes: int) -> None:
    rc, raw_out, raw_err, pipe_trunc, timed_out = _communicate_bounded(
        proc, timeout_s=timeout_s, max_bytes=max_bytes,
    )
    if job.get("cancelled"):
        status = "cancelled"
    elif timed_out:
        status = "timed_out"
    else:
        status = "completed" if rc == 0 else "failed"
    stdout, out_trunc = _truncate(_scrub(_decode_output(raw_out)), max_bytes)
    stderr, err_trunc = _truncate(_scrub(_decode_output(raw_err)), max_bytes)
    with _JOBS_LOCK:
        job.update({
            "status": status,
            "exit_code": rc,
            "stdout": stdout,
            "stderr": stderr,
            "duration_ms": int((time.monotonic() - job["started"]) * 1000),
            "truncated": bool(pipe_trunc or out_trunc or err_trunc),
        })


def handle_start_exec(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    base = (root or _workspace_root()).resolve()
    argv = body.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) and "\x00" not in x for x in argv):
        raise ValueError("argv must be a non-empty list of strings without NUL bytes.")
    timeout_s = min(max(int(body.get("timeout_s", 300)), 1), MAX_EXEC_TIMEOUT_S)
    max_bytes = min(max(int(body.get("max_output_bytes", MAX_OUTPUT_BYTES)), 256), MAX_OUTPUT_BYTES)
    cwd = _resolve_cwd(body.get("cwd"), root=base)
    proc_env = {**os.environ, **_clean_env_map(body.get("env")), **_load_session_env(base)}
    proc = subprocess.Popen(
        argv, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=proc_env, start_new_session=True,
    )
    job_id = uuid4().hex
    job: Dict[str, Any] = {
        "job_id": job_id, "status": "running", "exit_code": None, "stdout": "", "stderr": "",
        "duration_ms": 0, "truncated": False, "started": time.monotonic(), "proc": proc, "cancelled": False,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = job
        _evict_old_jobs()
    threading.Thread(target=_watch_job, args=(job, proc, timeout_s, max_bytes), daemon=True).start()
    return {"ok": True, "job_id": job_id, "status": "running"}


def handle_poll_exec(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    del root
    job_id = str(body.get("job_id") or "").strip()
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise FileNotFoundError(f"Exec job not found: {job_id}")
        elapsed = int((time.monotonic() - job["started"]) * 1000)
        return {
            "ok": True,
            "job_id": job_id,
            "status": job["status"],
            "exit_code": job["exit_code"],
            "stdout": job["stdout"],
            "stderr": job["stderr"],
            "duration_ms": elapsed if job["status"] == "running" else job["duration_ms"],
            "truncated": job["truncated"],
        }


def handle_cancel_exec(body: Mapping[str, Any], *, root: Path | None = None) -> Dict[str, Any]:
    del root
    job_id = str(body.get("job_id") or "").strip()
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise FileNotFoundError(f"Exec job not found: {job_id}")
        job["cancelled"] = True
        job["status"] = "cancelled"
        proc = job.get("proc")
    if proc is not None and proc.poll() is None:
        _kill_process_group(proc)
    return {"ok": True, "job_id": job_id, "status": "cancelled"}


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
    "start_exec": handle_start_exec,
    "poll_exec": handle_poll_exec,
    "cancel_exec": handle_cancel_exec,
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
