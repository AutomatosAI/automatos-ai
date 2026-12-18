"""Clone, fetch, pull and push for a workspace whose commands run in a sandbox runner.

Only used when a sandbox runner is configured. The network half of each operation
runs on the worker against a worker-owned bare mirror (``sandbox_git_host``); the
working-tree half (checkout, merge, bundle creation) runs inside the workspace's
container. See ``sandbox_git_host`` for why host-side git never opens the
container's repository.

Clones are full (not shallow): bundles from a shallow mirror are not reliable.
``push``, ``pull`` and ``fetch`` from the git route accept a reduced form here:
``push [-u] [origin] [<branch>|HEAD]``, ``pull [origin] [<branch>]``, ``fetch [origin]``.
"""

from __future__ import annotations

import logging
import posixpath
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sandbox_client import (
    SANDBOX_WORKDIR,
    SandboxUnavailableError,
    WorkspaceSandboxClient,
    get_sandbox_client,
    unavailable_result,
)
from sandbox_git_host import (
    GitTransferError,
    discard,
    mirror_path,
    move_into_repos,
    new_bundle_name,
    place_bundle,
    private_scratch,
    remove_bundle,
    run_host_git,
    take_bundle,
)
from sandbox_git_remote import guard_remote
from workspace_manager import WorkspaceManager

_BRANCH_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._/\-]{0,254}$")
_MIRROR_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
_SCP_URL_RE = re.compile(r"^[A-Za-z0-9._-]+@[A-Za-z0-9.-]+:[A-Za-z0-9._~/-]+$")
_REMOTE_URL_PREFIXES = ("https://", "ssh://")
_UPSTREAM_FLAGS = frozenset({"-u", "--set-upstream"})
_EMPTY_BUNDLE = "empty bundle"
_REDUCED_FORMS = {
    "push": "git push [-u] [origin] [<branch>|HEAD]",
    "pull": "git pull [origin] [<branch>]",
    "fetch": "git fetch [origin]",
}

Result = Dict[str, Any]
logger = logging.getLogger("workspace-worker.sandbox-git")


def validate_remote_url(url: str) -> str:
    """An https, ssh:// or user@host:path URL; anything else (file paths, ext::) is refused."""
    clean = (url or "").strip()
    if clean.startswith(_REMOTE_URL_PREFIXES) or _SCP_URL_RE.match(clean):
        if not clean.startswith("-") and " " not in clean:
            return clean
    raise GitTransferError("With command isolation on, repositories must use an https or ssh URL.")


def validate_branch(branch: str) -> str:
    if branch.startswith("-") or ".." in branch or not _BRANCH_RE.match(branch):
        raise GitTransferError(f"Invalid branch name: {branch}")
    return branch


def parse_remote_args(operation: str, args: str) -> Tuple[Optional[str], bool]:
    """Parse the git route's ``args`` for push/pull/fetch: (branch or None, set upstream)."""
    try:
        tokens = shlex.split(args or "")
    except ValueError as exc:
        raise GitTransferError(f"Could not parse git {operation} arguments.") from exc
    set_upstream = operation == "push" and any(t in _UPSTREAM_FLAGS for t in tokens)
    positional = [t for t in tokens if not (operation == "push" and t in _UPSTREAM_FLAGS)]
    if positional and positional[0] == "origin":
        positional = positional[1:]
    allowed = 0 if operation == "fetch" else 1
    if len(positional) > allowed or any(t.startswith("-") or ":" in t for t in positional):
        raise GitTransferError(f"With command isolation on, this form is supported: {_REDUCED_FORMS[operation]}")
    branch = positional[0] if positional else None
    return (None if branch == "HEAD" else branch), set_upstream


def _failed(message: str) -> Result:
    return {"exit_code": 1, "stdout": "", "stderr": message, "error": message}


def _mirror_key(repo_rel: str) -> str:
    key = repo_rel.strip("/").replace("/", "__")
    if not _MIRROR_KEY_RE.match(key):
        raise GitTransferError("This repository's path cannot be mirrored.")
    return key


class SandboxGit:
    """Git network operations for one workspace, on the sandbox-runner path."""

    def __init__(self, ws: WorkspaceManager, client: Optional[WorkspaceSandboxClient] = None) -> None:
        self.ws = ws
        self._client = client or get_sandbox_client()

    async def _box(self, argv: List[str], cwd: str, timeout: int = 120) -> Result:
        return await self._client.run_argv(
            self.ws.workspace_id, argv, cwd=cwd, timeout=timeout, prepare=self.ws.prepare_for_sandbox,
        )

    async def _box_value(self, argv: List[str], cwd: str) -> str:
        result = await self._box(argv, cwd)
        if result["exit_code"] != 0:
            raise GitTransferError(str(result["stderr"]).strip() or f"{' '.join(argv)} failed")
        return str(result["stdout"]).strip()

    async def _repo_root(self, cwd: Optional[str]) -> str:
        """The repository's directory relative to the workspace (e.g. ``repos/app``)."""
        top = await self._box_value(["git", "rev-parse", "--show-toplevel"], cwd or ".")
        rel = posixpath.relpath(posixpath.normpath(top), SANDBOX_WORKDIR)
        if rel.startswith("..") or rel == ".":
            raise GitTransferError("Run git from inside a repository under the workspace.")
        return rel

    async def _sync_mirror(self, repo_rel: str, url: Optional[str] = None) -> Result:
        """Bring the worker's bare mirror of this repository up to date with its remote.

        ``url`` comes only from a clone request (checked by ``guard_remote``). Fetch,
        pull and push pass none and use the URL the mirror recorded at clone time,
        never the container's ``origin``, which the container can point anywhere.
        """
        mirror = mirror_path(self.ws, _mirror_key(repo_rel))
        if not mirror.exists():
            if url is None:
                raise GitTransferError(
                    "This repository was not cloned through the workspace, so the worker has no remote "
                    "for it. Clone it with git clone first."
                )
            mirror.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            return await run_host_git(self.ws, ["clone", "--bare", "--", url, str(mirror)])
        if url is not None:
            result = await run_host_git(self.ws, ["-C", str(mirror), "remote", "set-url", "origin", url])
            if result["exit_code"] != 0:
                return result
        else:
            await self._guard_recorded_remote(mirror)
        return await run_host_git(self.ws, [
            "-C", str(mirror), "fetch", "--prune", "origin",
            "+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*",
        ])

    async def _guard_recorded_remote(self, mirror: Path) -> None:
        """Check the mirror's recorded remote again: its name may resolve elsewhere now."""
        recorded = await run_host_git(self.ws, ["-C", str(mirror), "remote", "get-url", "origin"], allow_local=True)
        if recorded["exit_code"] != 0:
            raise GitTransferError("The worker's copy of this repository has no remote.")
        await guard_remote(str(recorded["stdout"]).strip())

    async def _hand_in(self, repo_rel: str) -> Result:
        """Copy every mirror ref into the container's ``refs/remotes/origin/*`` via a bundle."""
        mirror = mirror_path(self.ws, _mirror_key(repo_rel))
        scratch, name = private_scratch(self.ws, ".bundle"), new_bundle_name()
        try:
            made = await run_host_git(self.ws, ["-C", str(mirror), "bundle", "create", str(scratch), "--all"])
            if made["exit_code"] != 0:
                return made
            place_bundle(self.ws, scratch, name)
            return await self._box([
                "git", "fetch", "--no-recurse-submodules", f"{SANDBOX_WORKDIR}/{name}",
                "+refs/heads/*:refs/remotes/origin/*", "+refs/tags/*:refs/tags/*",
            ], repo_rel, timeout=300)
        finally:
            discard(scratch)
            remove_bundle(self.ws, name)

    async def _fetch_into_box(self, cwd: Optional[str]) -> Tuple[str, Result]:
        repo_rel = await self._repo_root(cwd)
        synced = await self._sync_mirror(repo_rel)
        if synced["exit_code"] != 0:
            return repo_rel, synced
        return repo_rel, await self._hand_in(repo_rel)

    async def _guarded(self, coro: Any) -> Result:
        """Turn runner and transfer failures into the route's usual result shapes."""
        try:
            return await coro
        except SandboxUnavailableError as exc:
            return unavailable_result(exc.public_message)
        except GitTransferError as exc:
            return _failed(str(exc))
        except OSError:
            logger.exception("Git transfer for workspace %s failed on the worker", self.ws.workspace_id[:8])
            return _failed("The git operation failed on the worker.")

    # ── operations ───────────────────────────────────────────────────────────

    async def _clone(self, url: str, branch: Optional[str], repo_name: str) -> Result:
        repo_rel = f"repos/{repo_name}"
        url = validate_remote_url(url)
        await guard_remote(url)
        synced = await self._sync_mirror(repo_rel, url)
        if synced["exit_code"] != 0:
            return synced
        work = private_scratch(self.ws)
        try:
            args = ["clone", "--no-hardlinks", *(["--branch", branch] if branch else []), "--"]
            cloned = await run_host_git(self.ws, [*args, str(mirror_path(self.ws, _mirror_key(repo_rel))), str(work)],
                                        allow_local=True)
            if cloned["exit_code"] != 0:
                return cloned
            await run_host_git(self.ws, ["-C", str(work), "remote", "set-url", "origin", url])
            self.ws.prepare_for_sandbox()
            move_into_repos(self.ws, work, repo_name)
            return cloned
        finally:
            discard(work)

    async def clone(self, url: str, branch: Optional[str], repo_name: str) -> Result:
        """Clone ``url`` to ``repos/<repo_name>`` through the worker's mirror."""
        if not _MIRROR_KEY_RE.match(repo_name):
            return _failed(f"Invalid repository name: {repo_name}")
        return await self._guarded(self._clone(url, branch, repo_name))

    async def _pull(self, cwd: Optional[str], branch: Optional[str]) -> Result:
        repo_rel, fetched = await self._fetch_into_box(cwd)
        if fetched["exit_code"] != 0:
            return fetched
        if branch:
            checked_out = await self._box(["git", "checkout", validate_branch(branch)], repo_rel)
            if checked_out["exit_code"] != 0:
                return checked_out
        current = branch or await self._box_value(["git", "symbolic-ref", "--short", "HEAD"], repo_rel)
        return await self._box(["git", "merge", "--no-edit", f"refs/remotes/origin/{validate_branch(current)}"],
                               repo_rel, timeout=300)

    async def pull(self, cwd: Optional[str], branch: Optional[str] = None) -> Result:
        """Fetch through the mirror, then merge ``origin/<branch>`` inside the container."""
        return await self._guarded(self._pull(cwd, branch))

    async def _fetch(self, cwd: Optional[str]) -> Result:
        _, fetched = await self._fetch_into_box(cwd)
        return fetched

    async def fetch(self, cwd: Optional[str]) -> Result:
        """Update the container's ``refs/remotes/origin/*`` through the mirror."""
        return await self._guarded(self._fetch(cwd))

    async def _bundle_out(self, repo_rel: str, branch: str) -> Optional[Path]:
        """Have the container bundle its new commits on ``branch``; None if there are none."""
        name = new_bundle_name()
        try:
            made = await self._box([
                "git", "bundle", "create", f"{SANDBOX_WORKDIR}/{name}",
                f"refs/heads/{branch}", "--not", "--remotes=origin",
            ], repo_rel, timeout=300)
            if made["exit_code"] != 0:
                if _EMPTY_BUNDLE in str(made["stderr"]).lower():
                    return None
                raise GitTransferError(str(made["stderr"]).strip() or "git bundle create failed")
            return take_bundle(self.ws, name)
        finally:
            remove_bundle(self.ws, name)

    async def _push_bundle(self, repo_rel: str, branch: str, bundle: Path) -> Result:
        mirror = str(mirror_path(self.ws, _mirror_key(repo_rel)))
        ref = f"refs/heads/{branch}"
        loaded = await run_host_git(self.ws, ["-C", mirror, "fetch", str(bundle), f"+{ref}:{ref}"], allow_local=True)
        if loaded["exit_code"] != 0:
            return loaded
        pushed = await run_host_git(self.ws, ["-C", mirror, "push", "origin", f"{ref}:{ref}"])
        if pushed["exit_code"] == 0:
            sha = await run_host_git(self.ws, ["-C", mirror, "rev-parse", ref])
            await self._box(["git", "update-ref", f"refs/remotes/origin/{branch}", str(sha["stdout"]).strip()],
                            repo_rel)
        return pushed

    async def _push(self, cwd: Optional[str], branch: Optional[str], set_upstream: bool) -> Result:
        repo_rel = await self._repo_root(cwd)
        branch = validate_branch(branch or await self._box_value(["git", "symbolic-ref", "--short", "HEAD"], repo_rel))
        synced = await self._sync_mirror(repo_rel)
        if synced["exit_code"] != 0:
            return synced
        bundle = await self._bundle_out(repo_rel, branch)
        if bundle is None:
            return {"exit_code": 0, "stdout": "", "stderr": "Everything up-to-date\n"}
        try:
            pushed = await self._push_bundle(repo_rel, branch, bundle)
        finally:
            discard(bundle)
        if pushed["exit_code"] == 0 and set_upstream:
            await self._box(["git", "branch", f"--set-upstream-to=origin/{branch}", branch], repo_rel)
        return pushed

    async def push(self, cwd: Optional[str], args: str) -> Result:
        """Push the container's branch: bundle it out, load it into the mirror, push the mirror."""
        try:
            branch, set_upstream = parse_remote_args("push", args)
        except GitTransferError as exc:
            return _failed(str(exc))
        return await self._guarded(self._push(cwd, branch, set_upstream))
