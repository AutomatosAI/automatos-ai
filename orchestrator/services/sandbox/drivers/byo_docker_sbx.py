"""BYO Docker Sandboxes (``sbx`` CLI / Cloud) connector driver (Track C · IDEA-067).

Runs coding sandboxes on the customer's OWN Docker Sandboxes account (local ``sbx`` v0.55+
microVMs or Docker Sandboxes Cloud ``sbx --cloud``) using workspace-scoped ``docker_sandboxes``
credentials — zero Automatos multi-tenant compute and zero Automatos LLM/DB secrets inside
the sandbox environment.

Security invariants:
- Resolves ``docker_sandboxes`` credential strictly for ``spec.workspace_id`` (never global).
- Strips all platform/LLM/DB secrets via ``FORBIDDEN_SANDBOX_ENV_KEYS`` and isolates per-call
  ``HOME`` / ``DOCKER_CONFIG`` / ``XDG_*`` into an ephemeral ``TemporaryDirectory``.
- Passes ``DOCKER_PAT`` only via process environment and passes ``gtok_*`` Git proxy URLs
  only via stdin to ``bash -s`` (NEVER on host CLI argv).
- Enforces strict OCI image, Git ref, hostname, external_ref, and realpath/no-symlink checks.
- Bounds subprocess stdout/stderr reads, cleans up killed processes on cancellation, shares
  a tenant-scoped bounded async job registry across credential re-bindings, and scrubs
  exact active tokens plus secret patterns from all outputs and errors.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import shutil
import tempfile
import time
import uuid
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from config import config
from core import editions
from services.git_proxy.grants import IssuedGitGrant
from services.sandbox.protocol import (
    DEFAULT_EXEC_TIMEOUT_S,
    MAX_ARTIFACT_FILE_BYTES,
    MAX_ARTIFACT_TOTAL_BYTES,
    ExecJobStart,
    ExecJobStatus,
    ExecResult,
    RepoSyncResult,
    SandboxError,
    SandboxHandle,
    SandboxPathError,
    SandboxPolicyError,
    SandboxSpec,
    SandboxTimeoutError,
    validate_commit_sha,
    validate_exec_argv,
    validate_file_transfer,
    validate_job_id,
    validate_relative_sandbox_path,
    validate_sandbox_env,
)

CommandRunner = Callable[
    [Sequence[str], Mapping[str, str], float, Optional[bytes]],
    Awaitable[Tuple[int, str, str]],
]

_SECRET_SCRUB_RE = re.compile(
    r"(?:gtok_[A-Za-z0-9._-]+|dckr_pat_[A-Za-z0-9._-]+|cfut_[A-Za-z0-9._-]+"
    r"|github_pat_[A-Za-z0-9_]+|gh[posru]_[A-Za-z0-9._-]+|x-access-token:[^\s@]+@"
    r"|(?i:bearer\s+)[A-Za-z0-9._~+/=-]{8,})",
)
_SAFE_SANDBOX_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,60}$")
_SAFE_IMAGE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]{0,254}$")
_SAFE_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")
_SAFE_HOSTNAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_MAX_CAPTURE_BYTES = 8 * 1024 * 1024
_MAX_JOBS = 256
_JOB_TTL_S = 3600.0

FORBIDDEN_SANDBOX_ENV_KEYS = frozenset({
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "DATABASE_URL",
    "POSTGRES_PASSWORD",
    "REDIS_URL",
    "CREDENTIAL_ENCRYPTION_KEY",
    "CLERK_SECRET_KEY",
    "COMPOSIO_API_KEY",
    "SANDBOX_RUNNER_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "JWT_SECRET",
    "STRIPE_SECRET_KEY",
})

_DEFAULT_MIRROR_HOSTS = ("pypi.org", "files.pythonhosted.org", "registry.npmjs.org")
_LOCAL_PASSTHROUGH_ENV_KEYS = ("PATH", "USER", "TMPDIR", "LANG", "LC_ALL", "DOCKER_HOST", "DOCKER_CONFIG")
_CLOUD_PASSTHROUGH_ENV_KEYS = ("PATH", "USER", "TMPDIR", "LANG", "LC_ALL")
_DEFAULT_SUBPROCESS_ENV: Mapping[str, str] = {
    "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
}

_COPY_FILES_HELPER = (
    "import base64, json, os, sys; root=os.path.realpath(sys.argv[1]); data=json.load(sys.stdin); "
    "os.makedirs(root, exist_ok=True)\n"
    "for rel, b64 in data.items():\n"
    "    parts = [p for p in rel.split('/') if p]\n"
    "    cur = root\n"
    "    for seg in parts[:-1]:\n"
    "        cur = os.path.join(cur, seg)\n"
    "        if os.path.islink(cur): raise SystemExit('symlink component rejected')\n"
    "        os.makedirs(cur, exist_ok=True)\n"
    "    p = os.path.join(cur, parts[-1])\n"
    "    if os.path.islink(p): raise SystemExit('symlink target rejected')\n"
    "    dp = os.path.realpath(os.path.dirname(p))\n"
    "    if dp != root and not dp.startswith(root + os.sep): raise SystemExit('path escape')\n"
    "    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0), 0o600)\n"
    "    with os.fdopen(fd, 'wb') as fh: fh.write(base64.b64decode(b64))\n"
)

_READ_ARTIFACTS_HELPER = (
    "import base64, json, os, sys; root=os.path.realpath(sys.argv[1]); limit=int(sys.argv[2]); out={}\n"
    "for rel in sys.argv[3:]:\n"
    "    p = os.path.join(root, rel)\n"
    "    if os.path.islink(p) or not os.path.isfile(p):\n"
    "        out[rel] = None; continue\n"
    "    rp = os.path.realpath(p)\n"
    "    if rp != root and not rp.startswith(root + os.sep):\n"
    "        out[rel] = None; continue\n"
    "    fd = os.open(p, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))\n"
    "    with os.fdopen(fd, 'rb') as fh: raw = fh.read(limit + 1)\n"
    "    out[rel] = base64.b64encode(raw).decode('ascii')\n"
    "print(json.dumps(out))\n"
)


def _scrub(text: str, *, extra_secrets: Sequence[str] = ()) -> str:
    cleaned = text or ""
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return _SECRET_SCRUB_RE.sub("[REDACTED]", cleaned)


def _sandbox_name(session_id: str) -> str:
    cleaned = re.sub(r"[^a-z0-9-]", "-", f"atm-{session_id.lower()}")[:52].strip("-")
    if not _SAFE_SANDBOX_ID_RE.fullmatch(cleaned):
        raise SandboxError("Invalid sandbox session identifier.")
    return cleaned


def _validate_external_ref(ref: str) -> str:
    clean = str(ref or "").strip()
    if not _SAFE_SANDBOX_ID_RE.fullmatch(clean):
        raise SandboxError("Invalid Docker sandbox external_ref.")
    return clean


def _validate_image_ref(image_ref: str) -> str:
    clean = str(image_ref or "").strip()
    if not clean or clean.startswith("-") or not _SAFE_IMAGE_REF_RE.fullmatch(clean):
        raise SandboxPolicyError("Invalid sandbox image_ref.")
    return clean


def _validate_git_ref(ref: str, *, label: str) -> str:
    clean = str(ref or "").strip()
    if not clean or clean.startswith("-") or ".." in clean or "@{" in clean or not _SAFE_GIT_REF_RE.fullmatch(clean):
        raise SandboxError(f"Invalid Git {label}.")
    return clean


def _safe_host(raw: Optional[str]) -> Optional[str]:
    host = (raw or "").strip().lower()
    if host and _SAFE_HOSTNAME_RE.fullmatch(host):
        return host
    return None


def _allowed_egress_hosts(spec: SandboxSpec) -> Tuple[str, ...]:
    if spec.egress_mode == "none":
        return ()
    hosts = []
    if spec.git_proxy_url:
        h = _safe_host(urlparse(spec.git_proxy_url).hostname)
        if h:
            hosts.append(h)
    if spec.package_mirror_url:
        h = _safe_host(urlparse(spec.package_mirror_url).hostname)
        if h:
            hosts.append(h)
    if spec.egress_mode == "mirror_allowlist":
        raw_extra = str(getattr(config, "SANDBOX_MIRROR_ALLOWLIST", "") or "")
        extra = [h for item in raw_extra.split(",") if (h := _safe_host(item))]
        if extra:
            hosts.extend(extra)
        elif spec.allow_public_registries:
            hosts.extend(_DEFAULT_MIRROR_HOSTS)
    return tuple(dict.fromkeys(hosts))


def build_clean_subprocess_env(
    credential_data: Mapping[str, Any],
    *,
    base_env: Optional[Mapping[str, str]] = None,
    isolated_home: Optional[str] = None,
    cloud_mode: bool = False,
) -> Dict[str, str]:
    """Construct a minimal, secret-scrubbed subprocess env for ``sbx`` (never inherits host secrets)."""
    src = base_env if base_env is not None else _DEFAULT_SUBPROCESS_ENV
    keys = _CLOUD_PASSTHROUGH_ENV_KEYS if (cloud_mode or editions.current().multi_person) else _LOCAL_PASSTHROUGH_ENV_KEYS
    env: Dict[str, str] = {}
    for key in keys:
        val = src.get(key)
        if val:
            env[key] = val
    for forbidden in FORBIDDEN_SANDBOX_ENV_KEYS:
        env.pop(forbidden, None)
    if isolated_home:
        env["HOME"] = isolated_home
        env["DOCKER_CONFIG"] = f"{isolated_home}/.docker"
        env["XDG_CONFIG_HOME"] = f"{isolated_home}/.config"
        env["XDG_CACHE_HOME"] = f"{isolated_home}/.cache"
    token = str(credential_data.get("token") or "").strip()
    if token:
        env["DOCKER_PAT"] = token
    org = str(credential_data.get("org") or "").strip()
    if org:
        env["DOCKER_SANDBOX_ORG"] = org
    return env


async def _read_stream_bounded(
    stream: Optional[asyncio.StreamReader], max_bytes: int = _MAX_CAPTURE_BYTES,
) -> str:
    if stream is None:
        return ""
    buf = bytearray()
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        remaining = max_bytes - len(buf)
        if remaining > 0:
            buf.extend(chunk[:remaining])
    return buf.decode("utf-8", errors="replace")


async def _default_run_cmd(
    argv: Sequence[str],
    env: Mapping[str, str],
    timeout_s: float,
    stdin_bytes: Optional[bytes] = None,
    max_capture_bytes: int = _MAX_CAPTURE_BYTES,
) -> Tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=dict(env),
    )

    async def _run() -> Tuple[int, str, str]:
        if stdin_bytes is not None and proc.stdin is not None:
            proc.stdin.write(stdin_bytes)
            await proc.stdin.drain()
            proc.stdin.close()
        out_text, err_text = await asyncio.gather(
            _read_stream_bounded(proc.stdout, max_bytes=max_capture_bytes),
            _read_stream_bounded(proc.stderr, max_bytes=max_capture_bytes),
        )
        code = await proc.wait()
        return int(code or 0), out_text, err_text

    try:
        return await asyncio.wait_for(_run(), timeout=timeout_s)
    except asyncio.TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise SandboxTimeoutError(f"sbx command timed out after {int(timeout_s)}s") from exc
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise


_SYNC_RUNNER = (
    "import json, os, subprocess, sys; d=json.load(sys.stdin); "
    "r=subprocess.run(['bash', '-s'], input=d['script'], env={**dict(os.environ), 'REPO_URL': d['url']}, "
    "capture_output=True, text=True); sys.stdout.write(r.stdout); sys.stderr.write(r.stderr); sys.exit(r.returncode)"
)


def _build_sync_script(
    safe_base: str,
    branch_name: Optional[str],
    allowed_prefix: str,
    depth: Optional[int],
    checkout_commit: Optional[str],
) -> Tuple[str, str]:
    if checkout_commit:
        sha = validate_commit_sha(checkout_commit)
        script = (
            "set -euo pipefail\n"
            "rm -rf /workspace/repo && mkdir -p /workspace/repo\n"
            'git clone -- "$REPO_URL" /workspace/repo\n'
            f"cd /workspace/repo && git fetch origin -- {sha} && git checkout --detach {sha}\n"
            "git rev-parse HEAD\n"
        )
        return "", script
    target_branch = _validate_git_ref(branch_name or f"{allowed_prefix}work", label="branch_name")
    depth_flag = f"--depth={max(1, int(depth))} " if depth else ""
    script = (
        "set -euo pipefail\n"
        "rm -rf /workspace/repo && mkdir -p /workspace/repo\n"
        f'git clone {depth_flag}--branch={safe_base} -- "$REPO_URL" /workspace/repo\n'
        f"cd /workspace/repo && git checkout -B {target_branch}\n"
        "git rev-parse HEAD\n"
    )
    return target_branch, script


def _resolve_exec_workdir(handle: SandboxHandle, cwd: Optional[str]) -> str:
    if cwd is None or cwd == ".":
        return handle.workdir
    clean = validate_relative_sandbox_path(cwd)
    if handle.workdir.rstrip("/") == "/workspace/repo" and (clean == "repo" or clean.startswith("repo/")):
        return f"/workspace/{clean}"
    return f"{handle.workdir.rstrip('/')}/{clean}"


class ByoDockerSbxDriver:
    """``SandboxConnector`` backed by the customer's Docker Sandboxes (``sbx`` local or ``--cloud``)."""

    driver_name = "byo_docker_sbx"
    required_credential_type = "docker_sandboxes"

    def __init__(
        self,
        *,
        credential_data: Optional[Mapping[str, Any]] = None,
        sbx_binary: Optional[str] = None,
        runner_fn: Optional[CommandRunner] = None,
        job_registry: Optional[Dict[Tuple[str, str, str], Dict[str, Any]]] = None,
    ) -> None:
        self._credential_data: Dict[str, Any] = dict(credential_data or {})
        self._sbx_binary = sbx_binary
        self._runner_fn = runner_fn or _default_run_cmd
        self._jobs: Dict[Tuple[str, str, str], Dict[str, Any]] = (
            job_registry if job_registry is not None else {}
        )

    def for_workspace_credential(self, credential_data: Mapping[str, Any]) -> "ByoDockerSbxDriver":
        return ByoDockerSbxDriver(
            credential_data=credential_data,
            sbx_binary=self._sbx_binary,
            runner_fn=self._runner_fn,
            job_registry=self._jobs,
        )

    def _active_secrets(self) -> Tuple[str, ...]:
        token = str(self._credential_data.get("token") or "").strip()
        return (token,) if token else ()

    def _tenant_scope_key(self) -> str:
        ws_id = str(self._credential_data.get("_workspace_id") or "").strip()
        cred_id = str(self._credential_data.get("_credential_id") or "").strip()
        if ws_id or cred_id:
            raw = f"ws:{ws_id}|cred:{cred_id}"
        else:
            raw = "|".join([
                str(self._credential_data.get("mode") or ""),
                str(self._credential_data.get("org") or ""),
                str(self._credential_data.get("token") or ""),
            ])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _prune_jobs(self) -> None:
        now = time.monotonic()
        stale = [
            k for k, v in self._jobs.items()
            if v["task"].done() and (now - v["started"]) > _JOB_TTL_S
        ]
        for k in stale:
            self._jobs.pop(k, None)
        while len(self._jobs) >= _MAX_JOBS:
            completed = [k for k, v in self._jobs.items() if v["task"].done()]
            if not completed:
                raise SandboxError("Too many concurrent BYO Docker sandbox jobs; wait for an active job to finish.")
            oldest_done = min(completed, key=lambda k: self._jobs[k]["started"])
            self._jobs.pop(oldest_done, None)

    def _assert_permitted(self) -> Tuple[str, str]:
        caps = editions.current()
        if not caps.allows_byo_sandboxes or self.driver_name not in caps.allowed_byo_sandbox_drivers:
            raise SandboxPolicyError("BYO Docker Sandboxes are not enabled in this edition.")
        mode = str(self._credential_data.get("mode") or ("cloud" if caps.multi_person else "local")).strip().lower()
        if mode not in ("cloud", "local"):
            raise SandboxPolicyError(f"Unsupported docker_sandboxes mode '{mode}' (expected 'cloud' or 'local').")
        if mode == "local" and caps.hosts_automatos_cloud:
            raise SandboxPolicyError(
                "Local Docker Sandboxes mode is not permitted on Automatos Cloud; use mode='cloud' or a paired remote cli-host."
            )
        if mode == "cloud" and not str(self._credential_data.get("token") or "").strip():
            raise SandboxPolicyError("A workspace 'docker_sandboxes' Personal Access Token is required for cloud mode.")
        binary = self._sbx_binary or shutil.which("sbx") or "sbx"
        return binary, mode

    async def _run_sbx(
        self,
        args: Sequence[str],
        *,
        timeout_s: float = 120.0,
        stdin_bytes: Optional[bytes] = None,
        check: bool = True,
        max_capture_bytes: int = _MAX_CAPTURE_BYTES,
    ) -> Tuple[int, str, str]:
        binary, mode = self._assert_permitted()
        argv = [binary, *(["--cloud"] if mode == "cloud" else []), *args]
        secrets = self._active_secrets()
        with tempfile.TemporaryDirectory(prefix="atm-sbx-") as iso_home:
            env = build_clean_subprocess_env(
                self._credential_data,
                isolated_home=iso_home,
                cloud_mode=(mode == "cloud"),
            )
            try:
                if self._runner_fn is _default_run_cmd:
                    code, out, err = await _default_run_cmd(
                        argv, env, timeout_s, stdin_bytes, max_capture_bytes=max_capture_bytes,
                    )
                else:
                    code, out, err = await self._runner_fn(argv, env, timeout_s, stdin_bytes)
            except FileNotFoundError as exc:
                raise SandboxError("Docker Sandboxes CLI ('sbx') is not installed on this host.") from exc
            except SandboxTimeoutError as exc:
                raise SandboxTimeoutError(_scrub(str(exc), extra_secrets=secrets)) from None
        clean_out = _scrub(out, extra_secrets=secrets)
        clean_err = _scrub(err, extra_secrets=secrets)
        if check and code != 0:
            raise SandboxError(f"sbx exited with status {code}: {clean_err[:300] or clean_out[:300]}")
        return code, clean_out, clean_err

    async def create_session(self, spec: SandboxSpec) -> SandboxHandle:
        name = _sandbox_name(spec.session_id)
        image_ref = _validate_image_ref(spec.image_ref)
        args = ["create", "--name", name, "--image", image_ref]
        for host in _allowed_egress_hosts(spec):
            args.extend(["--allow-host", host])
        await self._run_sbx(args, timeout_s=90.0)
        return SandboxHandle(
            session_id=spec.session_id,
            driver=self.driver_name,
            external_ref=name,
            source_ip=None,
            workdir="/workspace/repo",
        )

    async def sync_repo(
        self,
        handle: SandboxHandle,
        grant: IssuedGitGrant,
        *,
        base_ref: str = "main",
        branch_name: Optional[str] = None,
        depth: Optional[int] = 1,
        checkout_commit: Optional[str] = None,
    ) -> RepoSyncResult:
        ext_ref = _validate_external_ref(handle.external_ref)
        safe_base = _validate_git_ref(base_ref, label="base_ref")
        target_branch, script = _build_sync_script(
            safe_base, branch_name, grant.allowed_branch_prefix, depth, checkout_commit,
        )
        # Pass script + gtok_* URL exclusively via stdin (never on host CLI argv).
        payload = json.dumps({"script": script, "url": grant.remote_url}).encode("utf-8")
        _code, out, _err = await self._run_sbx(
            ["exec", ext_ref, "--", "python3", "-c", _SYNC_RUNNER],
            timeout_s=150.0,
            stdin_bytes=payload,
        )
        head_sha = (out.strip().splitlines() or [""])[-1].strip()
        if not _SHA_RE.fullmatch(head_sha):
            raise SandboxError("Repository sync did not produce a valid commit SHA.")
        return RepoSyncResult(
            repo=grant.repo,
            branch=target_branch,
            base_ref=safe_base,
            head_sha=head_sha,
            workdir=handle.workdir,
        )

    async def exec(
        self,
        handle: SandboxHandle,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
        env: Optional[Mapping[str, str]] = None,
    ) -> ExecResult:
        ext_ref = _validate_external_ref(handle.external_ref)
        clean_argv = validate_exec_argv(argv)
        clean_env = validate_sandbox_env(env)
        args = ["exec", ext_ref, "--workdir", _resolve_exec_workdir(handle, cwd)]
        for k, v in clean_env.items():
            args.extend(["--env", f"{k}={v}"])
        args.append("--")
        args.extend(clean_argv)
        started = time.monotonic()
        code, out, err = await self._run_sbx(args, timeout_s=float(timeout_s), check=False)
        duration_ms = int((time.monotonic() - started) * 1000)
        return ExecResult(exit_code=code, stdout=out, stderr=err, duration_ms=duration_ms, truncated=False)

    async def start_exec(
        self,
        handle: SandboxHandle,
        argv: Sequence[str],
        *,
        cwd: Optional[str] = None,
        timeout_s: int = DEFAULT_EXEC_TIMEOUT_S,
        env: Optional[Mapping[str, str]] = None,
    ) -> ExecJobStart:
        _validate_external_ref(handle.external_ref)
        clean_argv = validate_exec_argv(argv)
        clean_env = validate_sandbox_env(env)
        self._prune_jobs()
        job_id = uuid.uuid4().hex
        task = asyncio.create_task(self.exec(handle, clean_argv, cwd=cwd, timeout_s=timeout_s, env=clean_env))
        key = (self._tenant_scope_key(), handle.session_id, job_id)
        self._jobs[key] = {"task": task, "started": time.monotonic(), "cancelled": False}
        return ExecJobStart(job_id=job_id, status="running")

    async def poll_exec(self, handle: SandboxHandle, job_id: str) -> ExecJobStatus:
        _validate_external_ref(handle.external_ref)
        clean_id = validate_job_id(job_id)
        key = (self._tenant_scope_key(), handle.session_id, clean_id)
        entry = self._jobs.get(key)
        if entry is None:
            raise SandboxError(f"Unknown sandbox exec job_id '{clean_id}'.")
        task: asyncio.Task = entry["task"]
        if not task.done():
            elapsed = int((time.monotonic() - entry["started"]) * 1000)
            return ExecJobStatus(job_id=clean_id, status="running", duration_ms=elapsed)
        self._jobs.pop(key, None)
        if entry["cancelled"] or task.cancelled():
            return ExecJobStatus(job_id=clean_id, status="cancelled", exit_code=-1)
        exc = task.exception()
        if isinstance(exc, SandboxTimeoutError):
            return ExecJobStatus(
                job_id=clean_id, status="timed_out", exit_code=124,
                stderr=_scrub(str(exc), extra_secrets=self._active_secrets()),
            )
        if exc is not None:
            return ExecJobStatus(
                job_id=clean_id, status="failed", exit_code=1,
                stderr=_scrub(str(exc), extra_secrets=self._active_secrets()),
            )
        res: ExecResult = task.result()
        status = "completed" if res.exit_code == 0 else "failed"
        return ExecJobStatus(
            job_id=clean_id, status=status, exit_code=res.exit_code,
            stdout=res.stdout, stderr=res.stderr, duration_ms=res.duration_ms, truncated=res.truncated,
        )

    async def cancel_exec(self, handle: SandboxHandle, job_id: str) -> None:
        _validate_external_ref(handle.external_ref)
        clean_id = validate_job_id(job_id)
        key = (self._tenant_scope_key(), handle.session_id, clean_id)
        entry = self._jobs.get(key)
        if entry is None:
            return
        entry["cancelled"] = True
        task: asyncio.Task = entry["task"]
        if not task.done():
            task.cancel()

    async def copy_files(self, handle: SandboxHandle, files: Mapping[str, bytes]) -> None:
        ext_ref = _validate_external_ref(handle.external_ref)
        validated = validate_file_transfer(files)
        if not validated:
            return
        payload = json.dumps({k: base64.b64encode(v).decode("ascii") for k, v in validated.items()}).encode("utf-8")
        await self._run_sbx(
            ["exec", ext_ref, "--", "python3", "-c", _COPY_FILES_HELPER, handle.workdir],
            timeout_s=60.0,
            stdin_bytes=payload,
        )

    async def read_artifacts(self, handle: SandboxHandle, paths: Sequence[str]) -> Dict[str, bytes]:
        ext_ref = _validate_external_ref(handle.external_ref)
        clean_paths = [validate_relative_sandbox_path(p) for p in paths]
        if not clean_paths:
            return {}
        artifact_budget = MAX_ARTIFACT_TOTAL_BYTES * 4 // 3 + 64 * 1024
        _code, out, _err = await self._run_sbx(
            ["exec", ext_ref, "--", "python3", "-c", _READ_ARTIFACTS_HELPER, handle.workdir, str(MAX_ARTIFACT_FILE_BYTES), *clean_paths],
            timeout_s=60.0,
            max_capture_bytes=artifact_budget,
        )
        try:
            parsed = json.loads(out or "{}")
        except ValueError:
            raise SandboxError("Sandbox read_artifacts returned malformed JSON.") from None
        if not isinstance(parsed, dict):
            raise SandboxError("Sandbox read_artifacts response must be a JSON object.")
        result: Dict[str, bytes] = {}
        total = 0
        for rel in clean_paths:
            b64 = parsed.get(rel)
            if not isinstance(b64, str):
                continue
            try:
                raw = base64.b64decode(b64, validate=True)
            except (ValueError, TypeError):
                raise SandboxError(f"Sandbox returned invalid base64 for artifact '{rel}'.") from None
            if len(raw) > MAX_ARTIFACT_FILE_BYTES:
                raise SandboxPathError(f"Artifact '{rel}' exceeds {MAX_ARTIFACT_FILE_BYTES} byte limit.")
            total += len(raw)
            if total > MAX_ARTIFACT_TOTAL_BYTES:
                raise SandboxPathError(f"Total artifacts exceed {MAX_ARTIFACT_TOTAL_BYTES} byte limit.")
            result[rel] = raw
        return result

    async def destroy_session(self, handle: SandboxHandle) -> None:
        ext_ref = _validate_external_ref(handle.external_ref)
        scope = self._tenant_scope_key()
        for key in [k for k in self._jobs if k[0] == scope and k[1] == handle.session_id]:
            entry = self._jobs.pop(key, None)
            if entry and not entry["task"].done():
                entry["cancelled"] = True
                entry["task"].cancel()
        code, out, err = await self._run_sbx(["rm", "--force", "--", ext_ref], timeout_s=60.0, check=False)
        if code != 0:
            combined = f"{out} {err}".lower()
            absent = any(m in combined for m in ("not found", "no such", "does not exist", "404"))
            if not absent:
                raise SandboxError(f"sbx rm failed (status {code}): {err[:300] or out[:300]}")
