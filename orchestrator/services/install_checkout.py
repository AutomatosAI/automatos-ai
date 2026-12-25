"""The install's own code checkout, made ready before a playbook step's ``pre_exec`` command uses git.

Only for the install's own workspace (``install_credentials.install_workspace_id``): the step gives the
checkout the install's GitHub token, and resets it to a clean ``main``.
"""
from __future__ import annotations

import logging
import posixpath
import re
from typing import Any

from config import config
from core.llm.install_credentials import is_install_workspace
from core.workspace_client import WorkspaceClient

logger = logging.getLogger(__name__)

REPOS_FOLDER = "repos"
_REPO_DIR = re.compile(rf"cd\s+({REPOS_FOLDER}/[^\s&;|]+)")
REMOTE_TIMEOUT_SECONDS = 10
RESET_TIMEOUT_SECONDS = 30


async def refresh_install_checkout(workspace_id: Any, pre_exec: str, step_order: int) -> None:
    """Set the push credentials of the install's checkout and reset it to ``main``. Does nothing in any
    other workspace, for a command without git, for one that works in another repository, or with no install
    token. Never raises: a push may still work with the credentials the checkout has."""
    if "git" not in pre_exec or not config.GITHUB_PAT or not is_install_workspace(workspace_id):
        return
    owner = config.GITHUB_REPO_OWNER or "AutomatosAI"
    repo = config.GITHUB_REPO_NAME or "automatos-ai"
    checkout = f"{REPOS_FOLDER}/{repo}"
    named = _REPO_DIR.search(pre_exec)
    repo_dir = posixpath.normpath(named.group(1)) if named else checkout
    if repo_dir != checkout and not repo_dir.startswith(f"{checkout}/"):
        return
    remote = f"https://x-access-token:{config.GITHUB_PAT}@github.com/{owner}/{repo}.git"
    try:
        client = WorkspaceClient(str(workspace_id))
        await client.exec_command(
            command=f"cd {repo_dir} && git remote set-url origin {remote}", timeout=REMOTE_TIMEOUT_SECONDS)
        logger.info("[recipe_direct] Step %d: set GitHub push credentials for %s/%s", step_order, owner, repo)
        # An earlier step may leave the checkout on a dirty branch, where the pre_exec's own
        # "git checkout main" fails without a word. Each command runs only after the one before it worked:
        # a missing folder must never have the clean run in the folder the shell starts in.
        reset = await client.exec_command(
            command=f"cd {repo_dir} && git checkout -f main 2>&1 && git clean -fd 2>&1", timeout=RESET_TIMEOUT_SECONDS)
        logger.info("[recipe_direct] Step %d: workspace reset to main (exit=%s)", step_order, reset.get("exit_code"))
    except Exception as exc:  # noqa: BLE001 — the step goes on, as its docstring says
        logger.warning("[recipe_direct] Git setup skipped: %s", type(exc).__name__)
