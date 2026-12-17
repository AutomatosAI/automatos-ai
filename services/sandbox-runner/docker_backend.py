"""Hardened Docker backend for the local coding sandbox runner (PRD-296 Wave 2 · S2.2).

Runs inside the dedicated, zero-secret ``sandbox-runner`` process (never inside the core
Automatos API). Spawns ephemeral containers attached only to a verified ``--internal``
Docker bridge network with dropped capabilities, read-only rootfs, non-root UID/GID
owned writable tmpfs, ``--rm --entrypoint sleep <ttl>``, streaming output caps, and
mounted local Git Proxy CA certificates.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import posixpath
import re
import tarfile
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,80}$")
_SAFE_IMAGE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/@-]{1,240}$")
_UID_GID_RE = re.compile(r"^(\d+):(\d+)$")
_CA_CONTAINER_PATH = "/etc/ssl/certs/automatos-git-proxy-ca.crt"
_MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
_SUPPORTED_EGRESS_MODES = frozenset({"proxy_only"})
_SENSITIVE_ENTRY_NAMES = frozenset({".ssh", ".gitconfig", ".aws", ".gcp", ".workspace_meta.json", ".canvas"})
_SENSITIVE_ENTRY_PREFIXES = (".task_env_",)


class RunnerConfigError(ValueError):
    """Raised when a sandbox container specification violates hardening invariants."""


class RunnerExecError(RuntimeError):
    """Raised when a Docker CLI subprocess fails unexpectedly."""


@dataclass(frozen=True)
class DockerRunnerConfig:
    network_name: str = "automatos-sandbox-internal"
    allowed_images: Tuple[str, ...] = ()
    ca_cert_host_path: Optional[str] = None
    container_uid_gid: str = "1000:1000"
    pull_policy: str = "never"
    require_internal_network: bool = True
    docker_bin: str = "docker"
    workspaces_host_root: Optional[str] = None

    @classmethod
    def from_env(cls) -> "DockerRunnerConfig":
        raw_imgs = (os.getenv("SANDBOX_ALLOWED_IMAGES") or "").strip()
        allowed = tuple(i.strip() for i in raw_imgs.split(",") if i.strip())
        ca_path = (os.getenv("SANDBOX_GIT_PROXY_CA_PATH") or "").strip() or None
        network = (os.getenv("SANDBOX_DOCKER_NETWORK") or "automatos-sandbox-internal").strip()
        uid_gid = (os.getenv("SANDBOX_CONTAINER_UID_GID") or "1000:1000").strip()
        pull_policy = (os.getenv("SANDBOX_DOCKER_PULL_POLICY") or "never").strip().lower()
        ws_root = (os.getenv("SANDBOX_WORKSPACES_HOST_ROOT") or "").strip() or None
        return cls(
            network_name=network,
            allowed_images=allowed,
            ca_cert_host_path=ca_path,
            container_uid_gid=uid_gid,
            pull_policy=pull_policy,
            workspaces_host_root=ws_root,
        )


def _container_name(session_id: str) -> str:
    clean = str(session_id or "").strip()
    if not _SAFE_SESSION_RE.match(clean):
        raise RunnerConfigError("Invalid sandbox session_id.")
    return f"automatos-sbx-{clean[:48]}"


def _validate_image(image_ref: str, allowed_images: Sequence[str]) -> str:
    clean = str(image_ref or "").strip()
    if not clean or not _SAFE_IMAGE_RE.match(clean):
        raise RunnerConfigError("Invalid container image reference.")
    if not allowed_images:
        raise RunnerConfigError("SANDBOX_ALLOWED_IMAGES must be configured (fail-closed).")
    if clean not in allowed_images:
        raise RunnerConfigError(f"Container image '{clean}' is not in SANDBOX_ALLOWED_IMAGES.")
    return clean


def _validate_network_name(network_name: str) -> str:
    clean = str(network_name or "").strip()
    if not clean or clean.lower() in ("host", "bridge", "default") or clean.lower().startswith("container:"):
        raise RunnerConfigError(f"Unsafe Docker network '{clean}' is forbidden for coding sandboxes.")
    return clean


def _parse_uid_gid(uid_gid: str) -> Tuple[int, int]:
    m = _UID_GID_RE.match((uid_gid or "").strip())
    if not m or int(m.group(1)) == 0 or int(m.group(2)) == 0:
        raise RunnerConfigError(f"container_uid_gid must be non-root numeric uid:gid (got {uid_gid!r}).")
    return int(m.group(1)), int(m.group(2))


def _validate_rel_path(path: str, *, allow_dot: bool = False) -> str:
    raw = str(path or "").strip()
    if allow_dot and raw == ".":
        return "."
    if not raw or raw.startswith("/") or "\x00" in raw or "\\" in raw:
        raise RunnerConfigError(f"Invalid relative sandbox path: {path!r}")
    norm = posixpath.normpath(raw)
    if norm in ("", ".", "..") or norm.startswith("../"):
        raise RunnerConfigError(f"Path traversal forbidden in sandbox path: {path!r}")
    return norm


def _is_sensitive_entry(name: str) -> bool:
    folded = name.lower()
    return folded in _SENSITIVE_ENTRY_NAMES or folded.startswith(_SENSITIVE_ENTRY_PREFIXES)


def _validate_workspace_id(workspace_id: str) -> str:
    clean = str(workspace_id or "").strip()
    try:
        if str(uuid.UUID(clean)) != clean:
            raise RunnerConfigError("workspace_id must be a canonical lowercase UUID.")
    except ValueError:
        raise RunnerConfigError("workspace_id must be a canonical lowercase UUID.") from None
    return clean


def _workspace_mount_args(workspace_id: str, workspaces_host_root: Optional[str]) -> List[str]:
    """Build bind-mount args for a single workspace root, masking sensitive entries."""
    if not workspaces_host_root:
        raise RunnerConfigError("SANDBOX_WORKSPACES_HOST_ROOT must be configured to mount a workspace.")
    ws_id = _validate_workspace_id(workspace_id)
    root_real = os.path.realpath(workspaces_host_root)
    ws_dir = os.path.realpath(os.path.join(root_real, ws_id))
    if os.path.dirname(ws_dir) != root_real or os.path.basename(ws_dir) != ws_id:
        raise RunnerConfigError("Workspace mount path escapes SANDBOX_WORKSPACES_HOST_ROOT.")
    if "docker.sock" in ws_dir:
        raise RunnerConfigError("Docker socket mounts are strictly forbidden.")
    args: List[str] = ["--volume", f"{ws_dir}:/workspace:rw"]
    if not os.path.isdir(ws_dir):
        return args
    for entry in sorted(os.listdir(ws_dir)):
        if not _is_sensitive_entry(entry):
            continue
        full = os.path.join(ws_dir, entry)
        if os.path.isdir(full):
            args.extend(["--tmpfs", f"/workspace/{entry}:ro,noexec,nosuid,size=64k,mode=0000"])
        else:
            args.extend(["--volume", f"/dev/null:/workspace/{entry}:ro"])
    return args


def build_docker_run_argv(
    spec: Mapping[str, Any],
    cfg: DockerRunnerConfig,
) -> Tuple[str, List[str]]:
    """Construct hardened ``docker run`` argv enforcing PRD-296 §5.2 isolation invariants."""
    egress_mode = str(spec.get("egress_mode") or "proxy_only").strip()
    if egress_mode not in _SUPPORTED_EGRESS_MODES:
        raise RunnerConfigError(f"Unsupported docker_local egress_mode '{egress_mode}'.")
    session_id = str(spec.get("session_id") or "")
    cname = _container_name(session_id)
    image_ref = _validate_image(str(spec.get("image_ref") or ""), cfg.allowed_images)
    network = _validate_network_name(cfg.network_name)
    uid, gid = _parse_uid_gid(cfg.container_uid_gid)
    cpu_limit = max(0.25, min(float(spec.get("cpu_limit") or 2.0), 8.0))
    memory_mb = max(256, min(int(spec.get("memory_mb") or 2048), 16384))
    pids_limit = max(32, min(int(spec.get("pids_limit") or 256), 1024))
    ttl_s = max(60, min(int(spec.get("ttl_seconds") or 3600), 14400))
    if spec.get("mount_workspace"):
        ws_mount_args = _workspace_mount_args(str(spec.get("workspace_id") or ""), cfg.workspaces_host_root)
    else:
        ws_mount_args = ["--tmpfs", f"/workspace:rw,nosuid,size=1024m,uid={uid},gid={gid},mode=0700"]

    argv: List[str] = [
        cfg.docker_bin, "run", "-d", "--rm",
        f"--pull={cfg.pull_policy}",
        "--name", cname,
        "--label", f"automatos.sandbox.session_id={session_id}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--pids-limit", str(pids_limit),
        "--memory", f"{memory_mb}m",
        "--cpus", f"{cpu_limit:.2f}",
        "--user", f"{uid}:{gid}",
        "--network", network,
        "--tmpfs", f"/tmp:rw,noexec,nosuid,size=256m,uid={uid},gid={gid},mode=0700",
        *ws_mount_args,
        "--workdir", "/workspace",
        "--entrypoint", "sleep",
        "-e", "HOME=/tmp",
    ]
    if cfg.ca_cert_host_path:
        if "docker.sock" in os.path.realpath(cfg.ca_cert_host_path):
            raise RunnerConfigError("Docker socket mounts are strictly forbidden.")
        argv.extend([
            "--volume", f"{cfg.ca_cert_host_path}:{_CA_CONTAINER_PATH}:ro",
            "-e", f"GIT_SSL_CAINFO={_CA_CONTAINER_PATH}",
            "-e", f"SSL_CERT_FILE={_CA_CONTAINER_PATH}",
        ])
    argv.extend([image_ref, str(ttl_s)])
    return cname, argv


async def _read_stream_capped(stream: Optional[asyncio.StreamReader], max_bytes: int) -> Tuple[bytes, bool]:
    if stream is None:
        return b"", False
    chunks: List[bytes] = []
    collected = 0
    truncated = False
    while True:
        chunk = await stream.read(8192)
        if not chunk:
            break
        remaining = max_bytes - collected
        if remaining > 0:
            chunks.append(chunk[:remaining])
            collected += min(len(chunk), remaining)
            if len(chunk) > remaining:
                truncated = True
        else:
            truncated = True
    return b"".join(chunks), truncated


async def _run_cmd(
    argv: Sequence[str],
    *,
    timeout_s: int = 120,
    stdin_bytes: Optional[bytes] = None,
    max_output_bytes: int = 256 * 1024,
) -> Tuple[int, bytes, bytes, int, bool]:
    started = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    if stdin_bytes is not None and proc.stdin is not None:
        proc.stdin.write(stdin_bytes)
        await proc.stdin.drain()
        proc.stdin.close()
    try:
        (out, t_out), (err, t_err) = await asyncio.wait_for(
            asyncio.gather(
                _read_stream_capped(proc.stdout, max_output_bytes),
                _read_stream_capped(proc.stderr, max_output_bytes),
            ),
            timeout=timeout_s,
        )
        await asyncio.wait_for(proc.wait(), timeout=10)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RunnerExecError(f"Sandbox command timed out after {timeout_s}s.") from None
    duration_ms = int((time.monotonic() - started) * 1000)
    return int(proc.returncode or 0), out, err, duration_ms, (t_out or t_err)


def _scrub_gtok(text: str) -> str:
    return re.sub(r"gtok_[A-Za-z0-9._-]+", "gtok_[REDACTED]", text)


class DockerRunnerBackend:
    """Executes hardened ephemeral Docker containers for ``AUTH_EDITION=local``."""

    backend_name = "docker_local"

    def __init__(self, cfg: Optional[DockerRunnerConfig] = None) -> None:
        self._cfg = cfg or DockerRunnerConfig.from_env()
        self._sessions: Dict[str, str] = {}
        self._synced: Dict[str, bool] = {}

    async def _verify_internal_network(self) -> None:
        if not self._cfg.require_internal_network:
            return
        rc, out, err, _, _ = await _run_cmd(
            [self._cfg.docker_bin, "network", "inspect", "-f", "{{.Internal}}", self._cfg.network_name],
            timeout_s=10,
        )
        if rc != 0 or out.decode("utf-8", errors="replace").strip().lower() != "true":
            detail = _scrub_gtok(err.decode("utf-8", errors="replace").strip())
            raise RunnerConfigError(
                f"Docker sandbox network '{self._cfg.network_name}' must exist with Internal=true. {detail}"
            )

    async def create_session(self, spec: Mapping[str, Any]) -> Dict[str, Any]:
        cname, argv = build_docker_run_argv(spec, self._cfg)
        await self._verify_internal_network()
        try:
            rc, out, err, _, _ = await _run_cmd(argv, timeout_s=60)
            if rc != 0:
                raise RunnerExecError(_scrub_gtok(err.decode("utf-8", errors="replace").strip() or "docker run failed"))
            container_id = out.decode("utf-8", errors="replace").strip() or cname
            session_id = str(spec["session_id"])
            self._sessions[session_id] = cname
            self._synced[session_id] = False
            source_ip = await self._inspect_ip(cname)
            return {
                "session_id": session_id,
                "driver": self.backend_name,
                "external_ref": container_id,
                "source_ip": source_ip,
                "workdir": "/workspace" if spec.get("mount_workspace") else "/workspace/repo",
            }
        except Exception:
            await _run_cmd([self._cfg.docker_bin, "rm", "-f", cname], timeout_s=15)
            raise

    async def _inspect_ip(self, cname: str) -> Optional[str]:
        rc, out, _, _, _ = await _run_cmd(
            [self._cfg.docker_bin, "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}} {{end}}", cname],
            timeout_s=10,
        )
        if rc != 0:
            return None
        ips = [part for part in out.decode("utf-8", errors="replace").split() if part]
        return ips[0] if ips else None

    async def sync_repo(
        self,
        session_id: str,
        *,
        proxy_url: str,
        repo: str,
        base_ref: str,
        branch_name: str,
        depth: Optional[int] = 1,
    ) -> Dict[str, Any]:
        cname = self._sessions.get(session_id) or _container_name(session_id)
        clone_argv = [self._cfg.docker_bin, "exec", cname, "git", "clone"]
        if depth and depth > 0:
            clone_argv.extend(["--depth", str(int(depth))])
        clone_argv.extend(["--branch", base_ref, "--", proxy_url, "/workspace/repo"])
        rc, _, err, _, _ = await _run_cmd(clone_argv, timeout_s=120)
        if rc != 0:
            raise RunnerExecError(_scrub_gtok(err.decode("utf-8", errors="replace").strip() or "git clone failed"))
        rc, _, err, _, _ = await _run_cmd(
            [self._cfg.docker_bin, "exec", "-w", "/workspace/repo", cname, "git", "checkout", "-B", branch_name],
            timeout_s=30,
        )
        if rc != 0:
            raise RunnerExecError(_scrub_gtok(err.decode("utf-8", errors="replace").strip() or "git checkout failed"))
        _, sha_out, _, _, _ = await _run_cmd(
            [self._cfg.docker_bin, "exec", "-w", "/workspace/repo", cname, "git", "rev-parse", "HEAD"],
            timeout_s=15,
        )
        self._synced[session_id] = True
        return {
            "repo": repo,
            "branch": branch_name,
            "base_ref": base_ref,
            "head_sha": sha_out.decode("utf-8", errors="replace").strip(),
            "workdir": "/workspace/repo",
        }

    async def exec(
        self,
        session_id: str,
        *,
        argv: Sequence[str],
        cwd: Optional[str] = None,
        timeout_s: int = 120,
        max_output_bytes: int = 65536,
    ) -> Dict[str, Any]:
        if not argv or isinstance(argv, (str, bytes)):
            raise RunnerConfigError("argv must be a non-empty list of strings.")
        cname = self._sessions.get(session_id) or _container_name(session_id)
        if cwd:
            rel = _validate_rel_path(cwd, allow_dot=True)
            workdir = "/workspace" if rel == "." else posixpath.join("/workspace", rel)
        else:
            workdir = "/workspace/repo" if self._synced.get(session_id) else "/workspace"
        clamped_t = max(1, min(int(timeout_s), 900))
        cap = max(256, min(int(max_output_bytes), 65536))
        cmd = [self._cfg.docker_bin, "exec", "-w", workdir, cname, "timeout", "-s", "KILL", "--", str(clamped_t), *argv]
        rc, out, err, duration_ms, truncated = await _run_cmd(cmd, timeout_s=clamped_t + 10, max_output_bytes=cap)
        return {
            "exit_code": rc,
            "stdout": _scrub_gtok(out.decode("utf-8", errors="replace")),
            "stderr": _scrub_gtok(err.decode("utf-8", errors="replace")),
            "duration_ms": duration_ms,
            "truncated": truncated,
        }

    async def copy_files(self, session_id: str, files_b64: Mapping[str, str]) -> None:
        """Stream files via ``docker exec -i <cname> tar -x -C /workspace`` (works on --read-only)."""
        cname = self._sessions.get(session_id) or _container_name(session_id)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for rel, encoded in files_b64.items():
                norm = _validate_rel_path(rel)
                raw = base64.b64decode(encoded)
                if len(raw) > _MAX_ARTIFACT_BYTES:
                    raise RunnerConfigError(f"File '{norm}' exceeds {_MAX_ARTIFACT_BYTES} byte limit.")
                info = tarfile.TarInfo(name=norm)
                info.size = len(raw)
                tf.addfile(info, io.BytesIO(raw))
        rc, _, err, _, _ = await _run_cmd(
            [self._cfg.docker_bin, "exec", "-i", cname, "tar", "-x", "-C", "/workspace"],
            timeout_s=60,
            stdin_bytes=buf.getvalue(),
        )
        if rc != 0:
            raise RunnerExecError(_scrub_gtok(err.decode("utf-8", errors="replace").strip() or "tar extract failed"))

    async def read_artifacts(self, session_id: str, paths: Sequence[str]) -> Dict[str, str]:
        cname = self._sessions.get(session_id) or _container_name(session_id)
        results: Dict[str, str] = {}
        for rel in paths:
            norm = _validate_rel_path(rel)
            target = posixpath.join("/workspace", norm)
            rc_chk, sz_out, _, _, _ = await _run_cmd(
                [self._cfg.docker_bin, "exec", cname, "stat", "-c", "%F:%s", target], timeout_s=15,
            )
            if rc_chk != 0:
                raise RunnerConfigError(f"Artifact '{norm}' does not exist in sandbox.")
            kind, _, size_txt = sz_out.decode("utf-8", errors="replace").strip().partition(":")
            if "regular" not in kind or not size_txt.isdigit() or int(size_txt) > _MAX_ARTIFACT_BYTES:
                raise RunnerConfigError(f"Artifact '{norm}' must be a regular file <= {_MAX_ARTIFACT_BYTES} bytes.")
            rc, out, _, _, _ = await _run_cmd(
                [self._cfg.docker_bin, "exec", cname, "head", "-c", str(_MAX_ARTIFACT_BYTES), target],
                timeout_s=30,
                max_output_bytes=_MAX_ARTIFACT_BYTES,
            )
            if rc != 0:
                raise RunnerExecError(f"Failed reading artifact '{norm}'.")
            results[norm] = base64.b64encode(out).decode("ascii")
        return results

    async def destroy_session(self, session_id: str) -> None:
        self._synced.pop(session_id, None)
        cname = self._sessions.pop(session_id, None) or _container_name(session_id)
        rc, _, err, _, _ = await _run_cmd([self._cfg.docker_bin, "rm", "-f", cname], timeout_s=30)
        err_txt = err.decode("utf-8", errors="replace")
        if rc != 0 and "no such container" not in err_txt.lower():
            raise RunnerExecError(_scrub_gtok(err_txt.strip() or "docker rm failed"))
