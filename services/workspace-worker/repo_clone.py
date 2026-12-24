"""Clone or pull a repository on the worker itself; ``repos/<name>`` only ever holds a finished clone.

A repository that is already there is pulled instead of cloned, so a half-written one would
never be cloned again. git therefore writes to a scratch folder under ``tasks/``, which is
renamed into ``repos/`` once git has succeeded. With a sandbox runner both go through
``sandbox_git``, which places its checkout the same way.
"""

from __future__ import annotations

import asyncio
import logging
import shlex
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from bounded_process import run_bounded
from git_step_outcome import renews_login
from sandbox_git_host import GitTransferError, discard, move_into_repos
from workspace_manager import WorkspaceManager

logger = logging.getLogger("workspace-worker")

CLONE_TIMEOUT_SECONDS = 300
PULL_TIMEOUT_SECONDS = 120
CONFIG_TIMEOUT_SECONDS = 30
NOTHING_TO_PULL = "The repository is at a tag or a commit, not on a branch: there is nothing to pull.\n"
SCRATCH_PREFIX = ".clone-"
# Far past the longest clone, so a scratch folder this old belongs to a worker that was killed.
ABANDONED_AFTER_SECONDS = 3600

RunCommand = Callable[..., Awaitable[Dict[str, Any]]]


def _remove_abandoned(ws: WorkspaceManager) -> None:
    """Delete the scratch folders of clones a killed worker never finished."""
    cutoff = time.time() - ABANDONED_AFTER_SECONDS
    for folder in (ws.root / "tasks").glob(f"{SCRATCH_PREFIX}*"):
        try:
            if folder.lstat().st_mtime < cutoff:
                shutil.rmtree(folder)
        except OSError:
            logger.exception("Could not remove an unfinished clone from workspace %s", ws.workspace_id[:8])


async def clone_on_worker(
    ws: WorkspaceManager, run: RunCommand, repo_url: str, branch: Optional[str], shallow: bool, repo_name: str,
) -> Dict[str, Any]:
    """Clone ``repo_url`` to ``repos/<repo_name>``; ``run`` is the executor's checked command runner.

    ``--`` ends git's options, so neither the address nor the path can be read as one.
    """
    await asyncio.to_thread(_remove_abandoned, ws)
    scratch = ws.root / "tasks" / f"{SCRATCH_PREFIX}{uuid.uuid4().hex}"
    depth = ["--depth", "1"] if shallow else []
    on_branch = ["--branch", branch] if branch else []
    command = shlex.join(["git", "clone", *depth, *on_branch, "--", repo_url, str(scratch)])
    try:
        result = await run(command, timeout=CLONE_TIMEOUT_SECONDS)
        if result.get("exit_code") == 0:
            move_into_repos(ws, scratch, repo_name)
    except GitTransferError as exc:
        return {"exit_code": 1, "stdout": "", "stderr": str(exc), "error": str(exc)}
    finally:
        await asyncio.to_thread(discard, scratch)
    # git names the folder it wrote to: say where the repository belongs instead.
    placed = str(ws.get_repo_path(repo_name))
    return {key: value.replace(str(scratch), placed) if isinstance(value, str) else value
            for key, value in result.items()}


async def _renew_login(repo: Path, url: str, env: Mapping[str, str]) -> None:
    """Record ``url`` as the remote of ``repo`` when it only brings another login.

    git keeps the address of the first clone, whose token may have expired since. An address
    of another repository is left alone.
    """
    async def config(*args: str):
        return await run_bounded(["git", *args], cwd=str(repo), env=env, timeout=CONFIG_TIMEOUT_SECONDS)

    recorded = (await config("config", "--get", "remote.origin.url")).stdout.decode("utf-8", errors="replace").strip()
    if not renews_login(url, recorded):
        return
    if (await config("remote", "set-url", "origin", url)).exit_code != 0:
        logger.warning("Could not renew the login of %s; pulling with the recorded one", repo.name)


async def pull_on_worker(
    ws: WorkspaceManager, run: RunCommand, repo_name: str, branch: Optional[str], url: Optional[str],
    env: Mapping[str, str],
) -> Dict[str, Any]:
    """Bring ``repos/<repo_name>`` up to date, on ``branch`` if one is named.

    ``url`` is the address of a clone request that found its repository already here. A tag or
    a commit has nothing to pull, so being at one is an answer, not a failure, when the caller
    named it or asked for a clone.
    """
    place = {"cwd": f"repos/{repo_name}", "timeout": PULL_TIMEOUT_SECONDS}
    placed: Dict[str, Any] = {"exit_code": 0, "stdout": "", "stderr": NOTHING_TO_PULL}
    if branch:
        placed = await run(f"git checkout {shlex.quote(branch)}", **place)
        if placed.get("exit_code") != 0:
            return placed
    head = await run("git symbolic-ref --quiet HEAD", **place)
    if head.get("exit_code") == 1 and (branch or url):
        return placed
    if url:
        await _renew_login(ws.resolve_safe_path(place["cwd"]), url, env)
    return await run("git pull", **place)
