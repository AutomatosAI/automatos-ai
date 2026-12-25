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
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

from session_limits import SandboxSessionNotFound, collect_safe_env, evict_terminal_jobs
from workspace_masks import (
    WORKSPACE_MOUNT_PATH,
    is_canonical_workspace_id,
    masked_dir_paths,
    masked_file_paths,
    spec_fingerprint,
)

_SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,80}$")
_SAFE_IMAGE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/@-]{1,240}$")
_UID_GID_RE = re.compile(r"^(\d+):(\d+)$")
_CA_CONTAINER_PATH = "/etc/ssl/certs/automatos-git-proxy-ca.crt"
_MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
_SUPPORTED_EGRESS_MODES = frozenset({"none", "proxy_only", "mirror_allowlist"})
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SPEC_LABEL = "automatos.sandbox.spec"
_NO_SUCH_CONTAINER = "no such container"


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
    package_mirror_url: Optional[str] = None
    mirror_network_name: Optional[str] = None

    @classmethod
    def from_env(cls) -> "DockerRunnerConfig":
        raw_imgs = (os.getenv("SANDBOX_ALLOWED_IMAGES") or "").strip()
        allowed = tuple(i.strip() for i in raw_imgs.split(",") if i.strip())
        ca_path = (os.getenv("SANDBOX_GIT_PROXY_CA_PATH") or "").strip() or None
        network = (os.getenv("SANDBOX_DOCKER_NETWORK") or "automatos-sandbox-internal").strip()
        uid_gid = (os.getenv("SANDBOX_CONTAINER_UID_GID") or "1000:1000").strip()
        pull_policy = (os.getenv("SANDBOX_DOCKER_PULL_POLICY") or "never").strip().lower()
        ws_root = (os.getenv("SANDBOX_WORKSPACES_HOST_ROOT") or "").strip() or None
        mirror_url = (os.getenv("SANDBOX_PACKAGE_MIRROR_URL") or "").strip().rstrip("/") or None
        mirror_net = (os.getenv("SANDBOX_MIRROR_DOCKER_NETWORK") or "").strip() or None
        return cls(
            network_name=network,
            allowed_images=allowed,
            ca_cert_host_path=ca_path,
            container_uid_gid=uid_gid,
            pull_policy=pull_policy,
            workspaces_host_root=ws_root,
            package_mirror_url=mirror_url,
            mirror_network_name=mirror_net,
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


def _validate_workspace_id(workspace_id: str) -> str:
    clean = str(workspace_id or "").strip()
    if not is_canonical_workspace_id(clean):
        raise RunnerConfigError("workspace_id must be a canonical lowercase UUID.")
    return clean


def _workspace_mount_args(workspace_id: str, workspaces_host_root: Optional[str]) -> List[str]:
    """Bind-mount one workspace at /workspace and mask the worker's own state in it.

    The masks come from ``workspace_masks`` (shared with the Kubernetes backend) and
    are applied whether or not the entry exists: the worker creates both before it
    asks for a session, so nothing is created on the host here. Secrets are never in
    this directory when a runner is configured (the worker keeps them outside it).
    """
    if not workspaces_host_root:
        raise RunnerConfigError("SANDBOX_WORKSPACES_HOST_ROOT must be configured to mount a workspace.")
    ws_id = _validate_workspace_id(workspace_id)
    root = posixpath.normpath(workspaces_host_root)
    if not posixpath.isabs(root):
        raise RunnerConfigError("SANDBOX_WORKSPACES_HOST_ROOT must be an absolute host path.")
    ws_dir = posixpath.join(root, ws_id)
    if "docker.sock" in ws_dir:
        raise RunnerConfigError("Docker socket mounts are strictly forbidden.")
    args: List[str] = ["--volume", f"{ws_dir}:{WORKSPACE_MOUNT_PATH}:rw"]
    for path in masked_dir_paths():
        args.extend(["--tmpfs", f"{path}:ro,noexec,nosuid,size=64k,mode=0000"])
    for path in masked_file_paths():
        args.extend(["--volume", f"/dev/null:{path}:ro"])
    return args


def _collect_env_flags(spec: Mapping[str, Any], cfg: DockerRunnerConfig) -> List[str]:
    mirror = str(spec.get("package_mirror_url") or cfg.package_mirror_url or "").strip().rstrip("/") or None
    try:
        merged = collect_safe_env(spec.get("env"), mirror_url=mirror)
    except ValueError as exc:
        raise RunnerConfigError(str(exc)) from None
    flags: List[str] = []
    for key in sorted(merged):
        flags.extend(["-e", f"{key}={merged[key]}"])
    return flags


def _target_docker_network(egress_mode: str, cfg: DockerRunnerConfig) -> str:
    if egress_mode == "none":
        return "none"
    if egress_mode == "mirror_allowlist" and cfg.mirror_network_name:
        return _validate_network_name(cfg.mirror_network_name)
    return _validate_network_name(cfg.network_name)


def _ca_cert_flags(cfg: DockerRunnerConfig) -> List[str]:
    if not cfg.ca_cert_host_path:
        return []
    if "docker.sock" in os.path.realpath(cfg.ca_cert_host_path):
        raise RunnerConfigError("Docker socket mounts are strictly forbidden.")
    return [
        "--volume", f"{cfg.ca_cert_host_path}:{_CA_CONTAINER_PATH}:ro",
        "-e", f"GIT_SSL_CAINFO={_CA_CONTAINER_PATH}",
        "-e", f"SSL_CERT_FILE={_CA_CONTAINER_PATH}",
    ]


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
    network = _target_docker_network(egress_mode, cfg)
    uid, gid = _parse_uid_gid(cfg.container_uid_gid)
    cpu_limit = max(0.25, min(float(spec.get("cpu_limit") or 2.0), 8.0))
    memory_mb = max(256, min(int(spec.get("memory_mb") or 2048), 16384))
    pids_limit = max(32, min(int(spec.get("pids_limit") or 256), 1024))
    ttl_s = max(60, min(int(spec.get("ttl_seconds") or 3600), 14400))
    ws_mount_args = (
        _workspace_mount_args(str(spec.get("workspace_id") or ""), cfg.workspaces_host_root)
        if spec.get("mount_workspace")
        else ["--tmpfs", f"/workspace:rw,nosuid,size=1024m,uid={uid},gid={gid},mode=0700"]
    )
    argv: List[str] = [
        cfg.docker_bin, "run", "-d", "--rm", f"--pull={cfg.pull_policy}", "--name", cname,
        "--label", f"automatos.sandbox.session_id={session_id}",
        "--label", f"{_SPEC_LABEL}={spec_fingerprint(spec)}",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only",
        "--pids-limit", str(pids_limit), "--memory", f"{memory_mb}m", "--cpus", f"{cpu_limit:.2f}",
        "--user", f"{uid}:{gid}", "--network", network,
        "--tmpfs", f"/tmp:rw,noexec,nosuid,size=256m,uid={uid},gid={gid},mode=0700",
        *ws_mount_args, "--workdir", "/workspace", "--entrypoint", "sleep",
        *_collect_env_flags(spec, cfg), "-e", "HOME=/tmp", *_ca_cert_flags(cfg), image_ref, str(ttl_s),
    ]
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
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise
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
        self._jobs: Dict[str, Dict[str, Any]] = {}

    async def _verify_internal_network(self, network_name: Optional[str] = None) -> None:
        if not self._cfg.require_internal_network:
            return
        target = network_name or self._cfg.network_name
        rc, out, err, _, _ = await _run_cmd(
            [self._cfg.docker_bin, "network", "inspect", "-f", "{{.Internal}}", target],
            timeout_s=10,
        )
        if rc != 0 or out.decode("utf-8", errors="replace").strip().lower() != "true":
            detail = _scrub_gtok(err.decode("utf-8", errors="replace").strip())
            raise RunnerConfigError(
                f"Docker sandbox network '{target}' must exist with Internal=true. {detail}"
            )

    def _session_info(self, spec: Mapping[str, Any], container_id: str, source_ip: Optional[str]) -> Dict[str, Any]:
        session_id = str(spec["session_id"])
        return {
            "session_id": session_id,
            "driver": self.backend_name,
            "external_ref": container_id,
            "source_ip": source_ip,
            "workdir": WORKSPACE_MOUNT_PATH if spec.get("mount_workspace") else "/workspace/repo",
            "workspace_id": str(spec.get("workspace_id") or ""),
            "workspace_mounted": bool(spec.get("mount_workspace")),
        }

    async def _existing_spec(self, cname: str) -> Optional[str]:
        """The spec label of a running container named ``cname``, or None."""
        rc, out, _, _, _ = await _run_cmd(
            [self._cfg.docker_bin, "inspect", "-f",
             f'{{{{index .Config.Labels "{_SPEC_LABEL}"}}}}|{{{{.State.Running}}}}', cname],
            timeout_s=10,
        )
        if rc != 0:
            return None
        label, _, running = out.decode("utf-8", errors="replace").strip().partition("|")
        return label if running.strip().lower() == "true" else ""

    async def _reuse_if_same(self, spec: Mapping[str, Any], cname: str) -> Optional[Dict[str, Any]]:
        """Return the live container for this exact spec; remove one that differs.

        A container left by an earlier worker or runner process with another spec
        (no workspace mount, another image or limits) is never reused.
        """
        existing = await self._existing_spec(cname)
        if existing is None:
            return None
        if existing == spec_fingerprint(spec):
            self._sessions[str(spec["session_id"])] = cname
            return self._session_info(spec, cname, await self._inspect_ip(cname))
        await _run_cmd([self._cfg.docker_bin, "rm", "-f", cname], timeout_s=30)
        return None

    async def create_session(self, spec: Mapping[str, Any]) -> Dict[str, Any]:
        cname, argv = build_docker_run_argv(spec, self._cfg)
        egress_mode = str(spec.get("egress_mode") or "proxy_only").strip()
        if egress_mode != "none":
            await self._verify_internal_network(_target_docker_network(egress_mode, self._cfg))
        reused = await self._reuse_if_same(spec, cname)
        if reused is not None:
            return reused
        try:
            rc, out, err, _, _ = await _run_cmd(argv, timeout_s=60)
            if rc != 0:
                raise RunnerExecError(_scrub_gtok(err.decode("utf-8", errors="replace").strip() or "docker run failed"))
            container_id = out.decode("utf-8", errors="replace").strip() or cname
            session_id = str(spec["session_id"])
            self._sessions[session_id] = cname
            self._synced[session_id] = False
            return self._session_info(spec, container_id, await self._inspect_ip(cname))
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

    async def _sync_exact_commit(
        self, session_id: str, cname: str, *, proxy_url: str, repo: str, commit: str,
    ) -> Dict[str, Any]:
        if not proxy_url.startswith(("http://", "https://")):
            raise RunnerConfigError("proxy_url must be an http(s):// Git proxy URL.")
        if not _COMMIT_SHA_RE.match(commit):
            raise RunnerConfigError(f"Invalid checkout_commit SHA: {commit!r}")
        steps = (
            ([self._cfg.docker_bin, "exec", cname, "rm", "-rf", "/workspace/repo"], 30, "clean repo dir"),
            ([self._cfg.docker_bin, "exec", cname, "git", "init", "/workspace/repo"], 30, "git init"),
            ([self._cfg.docker_bin, "exec", "-w", "/workspace/repo", cname, "git", "remote", "add", "origin", "--", proxy_url], 30, "git remote add"),
            ([self._cfg.docker_bin, "exec", "-w", "/workspace/repo", cname, "git", "fetch", "--depth", "1", "origin", commit], 120, "git fetch commit"),
            ([self._cfg.docker_bin, "exec", "-w", "/workspace/repo", cname, "git", "checkout", "--detach", "FETCH_HEAD"], 30, "git checkout commit"),
        )
        for cmd, timeout_s, label in steps:
            rc, _, err, _, _ = await _run_cmd(cmd, timeout_s=timeout_s)
            if rc != 0:
                raise RunnerExecError(_scrub_gtok(err.decode("utf-8", errors="replace").strip() or f"{label} failed"))
        rc, sha_out, err, _, _ = await _run_cmd(
            [self._cfg.docker_bin, "exec", "-w", "/workspace/repo", cname, "git", "rev-parse", "HEAD"], timeout_s=15,
        )
        head_sha = sha_out.decode("utf-8", errors="replace").strip()
        if rc != 0 or head_sha.lower() != commit.lower():
            raise RunnerExecError(f"Checked out HEAD '{head_sha}' does not match '{commit}'.")
        self._synced[session_id] = True
        return {"repo": repo, "branch": "HEAD", "base_ref": commit, "head_sha": head_sha, "workdir": "/workspace/repo"}

    async def sync_repo(
        self,
        session_id: str,
        *,
        proxy_url: str,
        repo: str,
        base_ref: str,
        branch_name: Optional[str] = None,
        depth: Optional[int] = 1,
        checkout_commit: Optional[str] = None,
    ) -> Dict[str, Any]:
        cname = self._sessions.get(session_id) or _container_name(session_id)
        if checkout_commit:
            return await self._sync_exact_commit(
                session_id, cname, proxy_url=proxy_url, repo=repo, commit=checkout_commit.strip(),
            )
        target_branch = branch_name or base_ref
        clone_argv = [self._cfg.docker_bin, "exec", cname, "git", "clone"]
        if depth and depth > 0:
            clone_argv.extend(["--depth", str(int(depth))])
        clone_argv.extend(["--branch", base_ref, "--", proxy_url, "/workspace/repo"])
        rc, _, err, _, _ = await _run_cmd(clone_argv, timeout_s=120)
        if rc != 0:
            raise RunnerExecError(_scrub_gtok(err.decode("utf-8", errors="replace").strip() or "git clone failed"))
        rc, _, err, _, _ = await _run_cmd(
            [self._cfg.docker_bin, "exec", "-w", "/workspace/repo", cname, "git", "checkout", "-B", target_branch],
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
            "branch": target_branch,
            "base_ref": base_ref,
            "head_sha": sha_out.decode("utf-8", errors="replace").strip(),
            "workdir": "/workspace/repo",
        }

    def _resolve_workdir(self, session_id: str, cwd: Optional[str]) -> str:
        if cwd:
            rel = _validate_rel_path(cwd, allow_dot=True)
            return "/workspace" if rel == "." else posixpath.join("/workspace", rel)
        return "/workspace/repo" if self._synced.get(session_id) else "/workspace"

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
        workdir = self._resolve_workdir(session_id, cwd)
        clamped_t = max(1, min(int(timeout_s), 900))
        cap = max(256, min(int(max_output_bytes), 65536))
        cmd = [self._cfg.docker_bin, "exec", "-w", workdir, cname, "timeout", "-s", "KILL", "--", str(clamped_t), *argv]
        rc, out, err, duration_ms, truncated = await _run_cmd(cmd, timeout_s=clamped_t + 10, max_output_bytes=cap)
        if rc != 0 and _NO_SUCH_CONTAINER in err.decode("utf-8", errors="replace").lower():
            await self._raise_if_gone(session_id, cname)
        return {
            "exit_code": rc,
            "stdout": _scrub_gtok(out.decode("utf-8", errors="replace")),
            "stderr": _scrub_gtok(err.decode("utf-8", errors="replace")),
            "duration_ms": duration_ms,
            "truncated": truncated,
        }

    async def _raise_if_gone(self, session_id: str, cname: str) -> None:
        """Raise SandboxSessionNotFound when the container really is gone.

        Checked with ``docker inspect`` so a command that merely prints the same
        words is never mistaken for a missing session (and never run twice).
        """
        if await self._existing_spec(cname) is None:
            self._sessions.pop(session_id, None)
            self._synced.pop(session_id, None)
            raise SandboxSessionNotFound(f"Sandbox session {session_id} no longer exists.")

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

    async def start_exec(
        self,
        session_id: str,
        *,
        argv: Sequence[str],
        cwd: Optional[str] = None,
        timeout_s: int = 300,
        max_output_bytes: int = 65536,
        env: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        if not argv or isinstance(argv, (str, bytes)):
            raise RunnerConfigError("argv must be a non-empty list of strings.")
        cname = self._sessions.get(session_id) or _container_name(session_id)
        workdir = self._resolve_workdir(session_id, cwd)
        clamped_t = max(1, min(int(timeout_s), 3600))
        cap = max(256, min(int(max_output_bytes), 65536))
        env_flags = _collect_env_flags({"env": dict(env or {})}, DockerRunnerConfig(package_mirror_url=None))
        job_id = uuid4().hex
        pid_file = f"/tmp/automatos-job-{job_id}.pid"
        cmd = [
            self._cfg.docker_bin, "exec", "-w", workdir, *env_flags, cname,
            "sh", "-c", 'echo $$ > "$1"; shift; exec "$@"', "_", pid_file,
            "timeout", "-s", "KILL", "--", str(clamped_t), *argv,
        ]
        job: Dict[str, Any] = {
            "job_id": job_id, "session_id": session_id, "cname": cname, "pid_file": pid_file,
            "status": "running", "exit_code": None, "stdout": "", "stderr": "",
            "duration_ms": 0, "truncated": False, "started": time.monotonic(),
        }
        job["task"] = asyncio.create_task(self._run_async_job(job, cmd, clamped_t, cap))
        self._jobs[job_id] = job
        evict_terminal_jobs(self._jobs)
        return {"job_id": job_id, "status": "running"}

    async def _run_async_job(self, job: Dict[str, Any], cmd: List[str], timeout_s: int, cap: int) -> None:
        try:
            rc, out, err, duration_ms, truncated = await _run_cmd(cmd, timeout_s=timeout_s + 10, max_output_bytes=cap)
            job["exit_code"] = rc
            job["stdout"] = _scrub_gtok(out.decode("utf-8", errors="replace"))
            job["stderr"] = _scrub_gtok(err.decode("utf-8", errors="replace"))
            job["duration_ms"] = duration_ms
            job["truncated"] = truncated
            job["status"] = "timed_out" if rc in (124, 137) else ("completed" if rc == 0 else "failed")
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            job["duration_ms"] = int((time.monotonic() - job["started"]) * 1000)
        except RunnerExecError as exc:
            job["status"] = "timed_out" if "timed out" in str(exc).lower() else "failed"
            job["stderr"] = _scrub_gtok(str(exc))
            job["duration_ms"] = int((time.monotonic() - job["started"]) * 1000)

    async def poll_exec(self, session_id: str, job_id: str) -> Dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None or job.get("session_id") != session_id:
            raise KeyError(job_id)
        elapsed = int((time.monotonic() - job["started"]) * 1000)
        return {
            "job_id": job_id,
            "status": job["status"],
            "exit_code": job["exit_code"],
            "stdout": job["stdout"],
            "stderr": job["stderr"],
            "duration_ms": elapsed if job["status"] == "running" else job["duration_ms"],
            "truncated": job["truncated"],
        }

    async def cancel_exec(self, session_id: str, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if job is None or job.get("session_id") != session_id:
            raise KeyError(job_id)
        cname = str(job.get("cname") or self._sessions.get(session_id) or _container_name(session_id))
        pid_file = str(job.get("pid_file") or "")
        if pid_file:
            kill_script = (
                'if [ -f "$1" ]; then '
                'p=$(cat "$1"); '
                'kill -TERM -"$p" "$p" 2>/dev/null || true; '
                'sleep 0.1; '
                'kill -KILL -"$p" "$p" 2>/dev/null || true; '
                'rm -f "$1"; '
                "fi"
            )
            try:
                await _run_cmd([self._cfg.docker_bin, "exec", cname, "sh", "-c", kill_script, "_", pid_file], timeout_s=10)
            except RunnerExecError:
                pass
        task = job.get("task")
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        job["status"] = "cancelled"

    async def destroy_session(self, session_id: str) -> None:
        for job_id, job in list(self._jobs.items()):
            if job.get("session_id") == session_id:
                await self.cancel_exec(session_id, job_id)
                self._jobs.pop(job_id, None)
        self._synced.pop(session_id, None)
        cname = self._sessions.pop(session_id, None) or _container_name(session_id)
        rc, _, err, _, _ = await _run_cmd([self._cfg.docker_bin, "rm", "-f", cname], timeout_s=30)
        err_txt = err.decode("utf-8", errors="replace")
        if rc != 0 and _NO_SUCH_CONTAINER not in err_txt.lower():
            raise RunnerExecError(_scrub_gtok(err_txt.strip() or "docker rm failed"))
