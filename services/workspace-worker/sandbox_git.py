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

from git_step_outcome import renews_login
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
NOTHING_TO_MERGE = "The repository is at a tag or a commit, not on a branch: there is nothing to merge.\n"
_COMMIT_RE = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")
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

        ``url`` comes only from a clone request (checked by ``guard_remote``). Fetch, pull
        and push pass none and use the URL the mirror recorded from the last such request,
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

    async def _recorded_remote(self, mirror: Path) -> str:
        recorded = await run_host_git(self.ws, ["-C", str(mirror), "remote", "get-url", "origin"], allow_local=True)
        if recorded["exit_code"] != 0:
            raise GitTransferError("The worker's copy of this repository has no remote.")
        return str(recorded["stdout"]).strip()

    async def _guard_recorded_remote(self, mirror: Path) -> None:
        """Check the mirror's recorded remote again: its name may resolve elsewhere now."""
        await guard_remote(await self._recorded_remote(mirror))

    async def _renewed_url(self, repo_rel: str, url: Optional[str]) -> Optional[str]:
        """``url``, checked, when it only brings the recorded remote another login; else None.

        The token of the first clone may have expired since. The address of another
        repository never replaces the one this mirror was made from.
        """
        mirror = mirror_path(self.ws, _mirror_key(repo_rel))
        if url is None or not mirror.exists() or not renews_login(url, await self._recorded_remote(mirror)):
            return None
        await guard_remote(validate_remote_url(url))
        return url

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

    async def _fetch_into_box(self, cwd: Optional[str], url: Optional[str] = None) -> Tuple[str, Result]:
        repo_rel = await self._repo_root(cwd)
        synced = await self._sync_mirror(repo_rel, await self._renewed_url(repo_rel, url))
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

    async def _pull(self, cwd: Optional[str], branch: Optional[str], url: Optional[str]) -> Result:
        repo_rel, fetched = await self._fetch_into_box(cwd, url)
        if fetched["exit_code"] != 0:
            return fetched
        if branch:
            checked_out = await self._box(["git", "checkout", validate_branch(branch)], repo_rel)
            if checked_out["exit_code"] != 0:
                return checked_out
        head = await self._box(["git", "symbolic-ref", "--quiet", "--short", "HEAD"], repo_rel)
        if head["exit_code"] == 1 and (branch or url):
            return {"exit_code": 0, "stdout": "", "stderr": NOTHING_TO_MERGE}
        if head["exit_code"] != 0:
            raise GitTransferError(str(head["stderr"]).strip() or "The repository is not on a branch.")
        current = validate_branch(str(head["stdout"]).strip())
        return await self._box(["git", "merge", "--no-edit", f"refs/remotes/origin/{current}"],
                               repo_rel, timeout=300)

    async def pull(self, cwd: Optional[str], branch: Optional[str] = None, url: Optional[str] = None) -> Result:
        """Fetch through the mirror, then merge ``origin/<branch>`` inside the container.

        ``url`` is the address of a clone request that found its repository already here. A
        tag or a commit the caller named, or a clone left at one, has nothing to merge.
        """
        return await self._guarded(self._pull(cwd, branch, url))

    async def _fetch(self, cwd: Optional[str]) -> Result:
        _, fetched = await self._fetch_into_box(cwd)
        return fetched

    async def fetch(self, cwd: Optional[str]) -> Result:
        """Update the container's ``refs/remotes/origin/*`` through the mirror."""
        return await self._guarded(self._fetch(cwd))

    async def _bundle_out(self, repo_rel: str, branch: str) -> Optional[Path]:
        """Have the container bundle its new commits on ``branch``; None if there are none.

        New means on no remote branch, whichever it is (``_push_existing``).
        """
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

    async def _in_mirror(self, repo_rel: str, *args: str) -> Result:
        """Run git in the worker's mirror of this repository, without going to the remote."""
        mirror = str(mirror_path(self.ws, _mirror_key(repo_rel)))
        return await run_host_git(self.ws, ["-C", mirror, *args], allow_local=True)

    async def _track(self, repo_rel: str, branch: str, commit: str) -> None:
        """Tell the container that the remote's ``branch`` is at ``commit``."""
        await self._box(["git", "update-ref", f"refs/remotes/origin/{branch}", commit], repo_rel)

    async def _push_bundle(self, repo_rel: str, branch: str, bundle: Path) -> Result:
        ref = f"refs/heads/{branch}"
        try:
            loaded = await self._in_mirror(repo_rel, "fetch", str(bundle), f"+{ref}:{ref}")
        finally:
            discard(bundle)
        return await self._push_ref(repo_rel, branch) if loaded["exit_code"] == 0 else loaded

    async def _push_ref(self, repo_rel: str, branch: str) -> Result:
        """Push the mirror's ``branch`` to the remote, which refuses anything but a fast-forward."""
        mirror = str(mirror_path(self.ws, _mirror_key(repo_rel)))
        ref = f"refs/heads/{branch}"
        pushed = await run_host_git(self.ws, ["-C", mirror, "push", "origin", f"{ref}:{ref}"])
        if pushed["exit_code"] == 0:
            sha = await self._in_mirror(repo_rel, "rev-parse", ref)
            await self._track(repo_rel, branch, str(sha["stdout"]).strip())
        return pushed

    async def _push_existing(self, repo_rel: str, branch: str) -> Result:
        """Push a ``branch`` whose commits are all on some remote branch already.

        There is nothing to bundle, but the remote's own ``branch`` may be elsewhere or not
        exist yet, so the mirror's is moved to the container's commit and pushed.
        """
        ref = f"refs/heads/{branch}"
        commit = await self._box_value(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], repo_rel)
        if not _COMMIT_RE.match(commit):
            raise GitTransferError(f"Could not read the commit {branch} is at.")
        remote_at = await self._in_mirror(repo_rel, "rev-parse", "--verify", "--quiet", ref)
        if str(remote_at["stdout"]).strip() == commit:
            await self._track(repo_rel, branch, commit)
            return {"exit_code": 0, "stdout": "", "stderr": "Everything up-to-date\n"}
        moved = await self._in_mirror(repo_rel, "update-ref", ref, commit)
        return await self._push_ref(repo_rel, branch) if moved["exit_code"] == 0 else moved

    async def _push(self, cwd: Optional[str], branch: Optional[str], set_upstream: bool) -> Result:
        repo_rel = await self._repo_root(cwd)
        branch = validate_branch(branch or await self._box_value(["git", "symbolic-ref", "--short", "HEAD"], repo_rel))
        synced = await self._sync_mirror(repo_rel)
        if synced["exit_code"] != 0:
            return synced
        bundle = await self._bundle_out(repo_rel, branch)
        if bundle is None:
            pushed = await self._push_existing(repo_rel, branch)
        else:
            pushed = await self._push_bundle(repo_rel, branch, bundle)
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
