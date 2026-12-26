"""Host-side git for a workspace whose commands run in a sandbox runner.

A workspace container has no internet and no deploy key, so clone, fetch, pull and
push cannot run inside it. They run here, on the worker, under one rule:

    Host-side git only ever opens repositories the worker alone writes.

The worker keeps a bare mirror of each repository in the workspace's private
directory (``<volume>/.worker-private/<workspace_id>/git-mirrors/``), which no
container mounts. Network traffic goes between the mirror and the remote. Objects
move between the mirror and the container's checkout as git bundle files, which
host-side git reads as data; it never runs against the container's ``.git``, whose
config, hooks, attributes and object store the container controls.

Defence in depth on every host-side call, though no sandbox-written config is read:

- ``GIT_CONFIG_NOSYSTEM=1``; ``GIT_CONFIG_GLOBAL`` is the worker-written identity
  file (or ``/dev/null``); ``HOME`` is the private directory.
- ``-c`` overrides that win over any file: ``core.hooksPath=/dev/null``,
  ``core.fsmonitor=false``, ``core.askPass=``, ``credential.helper=`` (empties the
  helper list), ``protocol.allow=never`` with only ``https`` and ``ssh`` allowed
  (plus ``file`` for the worker's own mirror and bundle paths),
  ``submodule.recurse=false``, ``fetch.recurseSubmodules=false``,
  ``push.gpgSign=false``, ``gc.auto=0``, ``maintenance.auto=false``,
  ``http.sslVerify=true``.
- ``GIT_TERMINAL_PROMPT=0``; the SSH command is the deploy key's, as on the host path.

Files the container hands over (a push bundle) are opened relative to the
workspace directory with ``O_NOFOLLOW``, must be regular files under the size cap,
and are copied into the private directory before git reads them.
"""

from __future__ import annotations

import logging
import os
import shutil
import stat
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from bounded_process import run_bounded
from worker_config import sandbox_git_transfer_max_bytes
from workspace_manager import CREDENTIAL_GITCONFIG, CREDENTIAL_SSH_DIR, WorkspaceManager

logger = logging.getLogger("workspace-worker.sandbox-git")

HOST_GIT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
MIRRORS_DIR = "git-mirrors"
TRANSFER_DIR = "git-transfer"
BUNDLE_PREFIX = ".automatos-git-"
BUNDLE_SUFFIX = ".bundle"
_MAX_GIT_OUTPUT = 100_000
_COPY_CHUNK = 1024 * 1024
_HARDENING = (
    "core.hooksPath=/dev/null", "core.fsmonitor=false", "core.askPass=", "credential.helper=",
    "protocol.allow=never", "protocol.https.allow=always", "protocol.ssh.allow=always",
    "submodule.recurse=false", "fetch.recurseSubmodules=false", "push.gpgSign=false",
    "gc.auto=0", "maintenance.auto=false", "http.sslVerify=true",
    # A redirect would reach a host sandbox_git_remote never checked.
    "http.followRedirects=false",
)


class GitTransferError(Exception):
    """A host-side git step or a bundle handoff failed; the message is safe to show."""


def _ssh_command(ws: WorkspaceManager) -> str:
    ssh_dir = ws.credentials_root / CREDENTIAL_SSH_DIR
    key, config = ssh_dir / "id_ed25519", ssh_dir / "config"
    # Keep TOFU known_hosts under private_root so task credential cleanup never wipes it
    # and fresh workspaces always have a writable directory for first-use persistence.
    known_hosts = ws.ensure_ssh_known_hosts_path()
    tofu = f"-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile={known_hosts}"
    if key.exists():
        return f"ssh -F {config if config.exists() else os.devnull} -i {key} {tofu}"
    return f"ssh -F {os.devnull} {tofu}"


def hardened_git_env(ws: WorkspaceManager) -> Dict[str, str]:
    """The whole environment of a host-side git call: nothing inherited from the worker."""
    identity = ws.credentials_root / CREDENTIAL_GITCONFIG
    return {
        "PATH": HOST_GIT_PATH,
        "HOME": str(ws.private_root),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": str(identity) if identity.is_file() else os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_SSH_COMMAND": _ssh_command(ws),
        "LANG": "C.UTF-8",
    }


def hardened_git_argv(args: List[str], *, allow_local: bool = False) -> List[str]:
    """``git -c ... <args>``; ``allow_local`` admits the worker's own mirror and bundles."""
    argv = ["git"]
    for item in _HARDENING:
        argv.extend(["-c", item])
    if allow_local:
        argv.extend(["-c", "protocol.file.allow=always"])
    return [*argv, *args]


async def run_host_git(
    ws: WorkspaceManager, args: List[str], *, timeout: int = 300, allow_local: bool = False,
) -> Dict[str, object]:
    """Run hardened git on the worker; never raises for a git failure (exit code says)."""
    ws.private_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    done = await run_bounded(
        hardened_git_argv(args, allow_local=allow_local),
        cwd=str(ws.private_root), env=hardened_git_env(ws), timeout=timeout,
    )
    if done.timed_out:
        return {"exit_code": -1, "stdout": "", "stderr": f"git timed out after {timeout}s"}
    return {
        "exit_code": done.exit_code,
        "stdout": done.stdout[:_MAX_GIT_OUTPUT].decode("utf-8", errors="replace"),
        "stderr": done.stderr[:_MAX_GIT_OUTPUT].decode("utf-8", errors="replace"),
    }


def mirror_path(ws: WorkspaceManager, repo_name: str) -> Path:
    return ws.private_root / MIRRORS_DIR / f"{repo_name}.git"


def private_scratch(ws: WorkspaceManager, suffix: str = "") -> Path:
    """A fresh path in the private transfer directory (not created)."""
    transfer = ws.private_root / TRANSFER_DIR
    transfer.mkdir(mode=0o700, parents=True, exist_ok=True)
    return transfer / f"{uuid.uuid4().hex}{suffix}"


def new_bundle_name() -> str:
    """A name for a bundle file at the workspace root, chosen by the worker."""
    return f"{BUNDLE_PREFIX}{uuid.uuid4().hex}{BUNDLE_SUFFIX}"


def _open_root(ws: WorkspaceManager) -> int:
    return os.open(str(ws.root), os.O_RDONLY | os.O_DIRECTORY)


def _copy_fd(src_fd: int, dst_fd: int, limit: int) -> None:
    copied = 0
    while chunk := os.read(src_fd, _COPY_CHUNK):
        copied += len(chunk)
        if copied > limit:
            raise GitTransferError("The git bundle is larger than SANDBOX_GIT_TRANSFER_MAX_BYTES.")
        os.write(dst_fd, chunk)


def place_bundle(ws: WorkspaceManager, source: Path, name: str) -> None:
    """Copy a worker-made bundle to ``<workspace>/<name>`` for the container to read."""
    root_fd = _open_root(ws)
    try:
        dst_fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=root_fd)
        src_fd = os.open(str(source), os.O_RDONLY)
        try:
            _copy_fd(src_fd, dst_fd, sandbox_git_transfer_max_bytes())
        finally:
            os.close(src_fd)
            os.close(dst_fd)
    finally:
        os.close(root_fd)


def take_bundle(ws: WorkspaceManager, name: str) -> Path:
    """Move a container-made bundle at ``<workspace>/<name>`` into the private directory.

    Refuses a symlink, anything but a regular file, and anything over the size cap.
    """
    target = private_scratch(ws, BUNDLE_SUFFIX)
    root_fd = _open_root(ws)
    try:
        src_fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root_fd)
        try:
            info = os.fstat(src_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > sandbox_git_transfer_max_bytes():
                raise GitTransferError("The sandbox did not hand over a usable git bundle.")
            dst_fd = os.open(str(target), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                _copy_fd(src_fd, dst_fd, sandbox_git_transfer_max_bytes())
            finally:
                os.close(dst_fd)
        finally:
            os.close(src_fd)
    except OSError as exc:
        raise GitTransferError("The sandbox did not hand over a usable git bundle.") from exc
    finally:
        os.close(root_fd)
    return target


def remove_bundle(ws: WorkspaceManager, name: str) -> None:
    """Delete ``<workspace>/<name>`` without following a symlink."""
    try:
        root_fd = _open_root(ws)
    except OSError:
        logger.exception("Could not open workspace %s to remove a git bundle", ws.workspace_id[:8])
        return
    try:
        os.unlink(name, dir_fd=root_fd)
    except FileNotFoundError:
        pass
    except OSError:
        logger.exception("Could not remove git bundle %s from workspace %s", name, ws.workspace_id[:8])
    finally:
        os.close(root_fd)


def move_into_repos(ws: WorkspaceManager, source: Path, repo_name: str) -> None:
    """Rename a worker-made checkout to ``<workspace>/repos/<repo_name>``.

    Opened step by step with ``O_NOFOLLOW`` from the workspace directory, so a
    symlink the container planted at ``repos`` cannot send it anywhere else.
    """
    root_fd = _open_root(ws)
    try:
        try:
            os.mkdir("repos", 0o755, dir_fd=root_fd)
        except FileExistsError:
            pass
        repos_fd = os.open("repos", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
        try:
            os.rename(str(source), repo_name, dst_dir_fd=repos_fd)
        finally:
            os.close(repos_fd)
    except OSError as exc:
        raise GitTransferError(f"Could not place the clone at repos/{repo_name}.") from exc
    finally:
        os.close(root_fd)


def discard(path: Optional[Path]) -> None:
    """Remove a private scratch file or directory, if any."""
    if path is None or not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)
