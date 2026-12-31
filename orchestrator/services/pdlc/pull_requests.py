"""The open pull requests of an app, and a comment on one, through the workspace's own GitHub connection.

GitHub is asked with no database session open. What it answers when it refuses goes to the log, and a person gets words."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional
from uuid import UUID

from services import ticket_pr_merge as github
from services.native_github import NativeGitHubExecutor
from services.pdlc.change_facts import LivePull
from services.pdlc.plain_text import MAX_NAME, plain
from services.workflow_engine.checks import github as github_checks
from services.workflow_engine.checks.base import CheckFailed, NoAnswer
from services.workflow_engine.checks.github_pr import LIST_PRS_ACTION

logger = logging.getLogger(__name__)

MOST_OPEN = 30
READ_AT_ONCE = 100
# The GitHub App and Composio have their own names for the same call.
APP_COMMENT, COMPOSIO_COMMENT = "GITHUB_CREATE_ISSUE_COMMENT", "GITHUB_CREATE_AN_ISSUE_COMMENT"
NOT_CONNECTED = "GitHub is not connected. Connect it under Tools, and then try again."
NOT_ALLOWED = "GitHub does not let us do that. Someone has to give our connection the right to write on pull requests."
NOT_FOUND = "GitHub can't find it, or does not let us see it."
NO_ANSWER = "GitHub did not answer. Try again in a moment."
NOT_TAKEN = "GitHub did not say that it took the comment, so nothing is noted here. Look there before you try again."


class GithubSaysNo(Exception):
    """GitHub did not do it. The message is for the person who asked. ``is_connected`` False: there is no connection to ask through."""

    def __init__(self, message: str, *, is_connected: bool = True) -> None:
        super().__init__(message)
        self.is_connected = is_connected


def in_words(problem: Exception) -> str:
    """Why GitHub could not be read. What it said itself goes to the log."""
    logger.warning("[pdlc] GitHub could not be read: %s", problem)
    return NOT_CONNECTED if isinstance(problem, CheckFailed) else _in_words(str(problem), NO_ANSWER)


def _in_words(error: str, otherwise: str) -> str:
    low = error.lower()
    if any(one in low for one in ("403", "401", "not accessible", "permission", "forbidden")):
        return NOT_ALLOWED
    return NOT_FOUND if "404" in low or "not found" in low else otherwise


async def _ask(workspace_id: UUID, action: str, params: Mapping[str, Any], *, otherwise: str = NO_ANSWER) -> Mapping[str, Any]:
    try:
        async with github_checks.reading(workspace_id) as ask:
            return await ask(action, params)
    except CheckFailed as problem:
        logger.info("[pdlc] GitHub is not connected in workspace %s: %s", workspace_id, problem)
        raise GithubSaysNo(NOT_CONNECTED, is_connected=False) from None
    except NoAnswer as problem:
        logger.warning("[pdlc] %s got no answer: %s", action, problem)
        raise GithubSaysNo(_in_words(str(problem), otherwise)) from None


async def read_pull(workspace_id: UUID, repository: str, number: int) -> LivePull:
    owner, name = repository.split("/", 1)
    found = await _ask(workspace_id, github.GET_PULL_REQUEST, {"owner": owner, "repo": name, "pull_number": number})
    commit, is_merged = github.head_sha(found), found.get("merged") is True
    if not commit:
        logger.warning("[pdlc] %s#%s came without its newest commit", repository, number)
        raise GithubSaysNo(NO_ANSWER)
    return LivePull(commit, is_open=found.get("state") == github.OPEN and not is_merged, is_merged=is_merged)


async def pull_or_nothing(workspace_id: UUID, repository: str, number: int) -> Optional[LivePull]:
    """The same for a page that opens also when GitHub does not answer. What it could not say is said there."""
    try:
        return await read_pull(workspace_id, repository, number)
    except GithubSaysNo:
        return None


async def write_comment(workspace_id: UUID, repository: str, number: int, body: str) -> str:
    """Write it, and give its address on GitHub."""
    owner, name = repository.split("/", 1)
    where: Dict[str, Any] = {"owner": owner, "repo": name, "issue_number": number, "body": body}
    try:
        async with github_checks._executor(workspace_id) as executor:
            native = isinstance(executor, NativeGitHubExecutor)
            action, params = (APP_COMMENT, {**where, "pull_number": number}) if native else (COMPOSIO_COMMENT, where)
            answer, error = await github.ask_github(executor, workspace_id, action, params)
    except CheckFailed as problem:
        logger.info("[pdlc] GitHub is not connected in workspace %s: %s", workspace_id, problem)
        raise GithubSaysNo(NOT_CONNECTED, is_connected=False) from None
    if answer is None or not answer.get("id"):
        logger.warning("[pdlc] a comment on %s#%s was not taken: %s", repository, number, error or "no id in the answer")
        raise GithubSaysNo(_in_words(error, NOT_TAKEN))
    return str(answer.get("html_url") or "")


def _listed(answer: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    raw = next((answer[name] for name in ("items", "pull_requests", "files", "data") if isinstance(answer.get(name), list)), None)
    if raw is None:
        raise GithubSaysNo(NO_ANSWER)
    return [one for one in raw if isinstance(one, Mapping) and isinstance(one.get("number"), int)]


def _when(raw: Any) -> str:
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).isoformat()
    except ValueError:
        return ""


async def open_pulls(workspace_id: UUID, repository: str) -> List[Dict[str, Any]]:
    """The app's open pull requests, the one that changed last first."""
    owner, name = repository.split("/", 1)
    answer = await _ask(workspace_id, LIST_PRS_ACTION, {"owner": owner, "repo": name, "state": "open", "per_page": READ_AT_ONCE})
    found = [{
        "pull": int(one["number"]), "title": plain(one.get("title")) or f"Change #{one['number']}",
        "login": plain((one.get("user") or {}).get("login") if isinstance(one.get("user"), Mapping) else None, MAX_NAME),
        "updated_at": _when(one.get("updated_at") or one.get("created_at")), "commit": github.head_sha(one),
    } for one in _listed(answer)]
    return sorted(found, key=lambda one: one["updated_at"], reverse=True)[:MOST_OPEN]


__all__ = ["GithubSaysNo", "in_words", "open_pulls", "pull_or_nothing", "read_pull", "write_comment"]
