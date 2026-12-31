"""Read a pull request and its tests, and merge it at one commit, through the workspace's own GitHub connection.

They use ``services.ticket_pr_merge``, which already merges when a person approves a ticket, and keep every refusal it has: the
repository must be one the install lists, the branch must be the repository's own, and GitHub must call it clean and green."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Mapping, Optional
from uuid import UUID

from core.database.database import SessionLocal
from services import ticket_pr_merge as github
from services.native_github import NativeGitHubExecutor
from services.ticket_pull_request import GITHUB_HOST, PullRequestAddress, parse_pull_request_url
from services.workflow_engine.checks.base import Answer, Call, Check, CheckFailed, NoAnswer
from services.workflow_engine.format.spec import CheckSpec

RUNNING, PASSED, FAILED, NONE = "running", "passed", "failed", "none"
OPEN, DRAFT, MERGED, CLOSED = "open", "draft", "merged", "closed"
TITLE_CHARS = 300
NOT_AN_ADDRESS = "{repo} is not a repository. Write it as owner/name"
OTHER_BRANCH = "the pull request goes into {now} now, not into {approved}, which is the branch this run is about"
NEWER_COMMIT = "the pull request is at {now} now, not at {approved}, which is the commit this run is about"
NOT_MERGED = "The pull request was not merged: {reason}"
APP_COMMENT, COMPOSIO_COMMENT = "GITHUB_CREATE_ISSUE_COMMENT", "GITHUB_CREATE_AN_ISSUE_COMMENT"
# GitHub works these out by itself in a moment, so they are asked again instead of ending the step.
PASSING = (github.NOT_WORKED_OUT, github.UNREADABLE)

Ask = Callable[[str, Mapping[str, Any]], Any]


async def read(call: Call) -> Answer:
    async with _asking(call) as ask:
        pull = await ask(github.GET_PULL_REQUEST, _which(call))
        head, into = github.head_sha(pull), github.base_branch(pull)
        if head is None or into is None:
            raise NoAnswer(github.UNREADABLE)
        owner_and_repo = {key: _which(call)[key] for key in ("owner", "repo")}
        runs = await ask(github.LIST_CHECK_RUNS, {**owner_and_repo, "ref": head, "per_page": github.CHECK_RUNS_PER_PAGE})
    return {"state": _state(pull), "tests": tests_of(runs), "commit": head, "into": into, "title": str(pull.get("title") or "")[:TITLE_CHARS]}


async def merge(call: Call) -> Answer:
    address = _address(call)
    from core import editions

    blocker = github.ENTERPRISE_MERGE_DISABLED if not editions.current().core_pr_merge else github.repository_blocker(address)
    if blocker:
        raise CheckFailed(NOT_MERGED.format(reason=blocker))
    commit = call.inputs["commit"]
    async with _executor(call.workspace_id) as executor:
        ready = await github.readiness(executor, call.workspace_id, address, None)
        if ready.reason in PASSING or (ready.reason or "").startswith(github.NO_ANSWER.split("{")[0]):
            raise NoAnswer(ready.reason)
        if ready.merged_already:
            raise CheckFailed(NOT_MERGED.format(reason="somebody merged it already, at another commit or into another branch"))
        if not ready.reason and ready.base != call.inputs["into"]:
            raise CheckFailed(NOT_MERGED.format(reason=OTHER_BRANCH.format(now=ready.base, approved=call.inputs["into"])))
        if ready.reason or ready.head_sha != commit:
            reason = ready.reason or NEWER_COMMIT.format(now=(ready.head_sha or "")[:12], approved=commit[:12])
            raise CheckFailed(NOT_MERGED.format(reason=reason))
        answer, error = await github.ask_github(executor, call.workspace_id, github.MERGE_PULL_REQUEST, {
            **_which(call), "merge_method": github.MERGE_METHOD, "sha": commit})
    if answer is None or answer.get("merged") is not True:
        raise NoAnswer(github.MERGE_REFUSED.format(error=error or github.said((answer or {}).get("message"))))
    return {"merged_as": str(answer.get("sha") or commit)}


async def merged(call: Call) -> Optional[Answer]:
    """The merge, if this pull request was merged at this commit and into this branch. None when it was not."""
    async with _asking(call) as ask:
        pull = await ask(github.GET_PULL_REQUEST, _which(call))
    if not isinstance(pull.get("merged"), bool) or github.head_sha(pull) is None:
        raise NoAnswer(github.UNREADABLE)
    if not pull["merged"] or (github.head_sha(pull), github.base_branch(pull)) != (call.inputs["commit"], call.inputs["into"]):
        return None
    return {"merged_as": str(pull.get("merge_commit_sha") or call.inputs["commit"])}


def tests_of(answer: Mapping[str, Any]) -> str:
    """How the tests of one commit stand, read as strictly as the merge reads them."""
    blocker = github.checks_blocker(answer)
    if blocker is None:
        return PASSED
    if blocker == github.NO_CHECKS:
        return NONE
    if blocker in (github.UNREADABLE, github.TOO_MANY_CHECKS):
        raise NoAnswer(blocker)
    return RUNNING if any(run.get("status") != github.COMPLETED for run in answer["check_runs"]) else FAILED


def _state(pull: Mapping[str, Any]) -> str:
    if pull.get("merged") is True:
        return MERGED
    if pull.get("state") != github.OPEN:
        return CLOSED
    return DRAFT if pull.get("draft") is True else OPEN


def _address(call: Call) -> PullRequestAddress:
    repo, number = call.inputs["repo"], call.inputs["number"]
    address = parse_pull_request_url(f"https://{GITHUB_HOST}/{repo}/pull/{number}")
    if address is None or address.repository != repo:
        raise CheckFailed(NOT_AN_ADDRESS.format(repo=repo))
    return address


def _which(call: Call) -> Mapping[str, Any]:
    address = _address(call)
    return {"owner": address.owner, "repo": address.repo, "pull_number": address.number}


@asynccontextmanager
async def _asking(call: Call) -> AsyncIterator[Ask]:
    """Ask GitHub, as ``(action, params)``. ``NoAnswer`` when it does not answer."""
    _address(call)
    async with reading(call.workspace_id) as ask:
        yield ask


@asynccontextmanager
async def reading(workspace_id: UUID) -> AsyncIterator[Ask]:
    """Ask GitHub through the workspace's own connection. It refuses to ask for a merge."""
    async with _executor(workspace_id) as executor:
        async def ask(action: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
            if action == github.MERGE_PULL_REQUEST:
                raise CheckFailed("A pull request is merged only by its own check")
            answer, error = await github.ask_github(executor, workspace_id, action, dict(params))
            if answer is None:
                raise NoAnswer(github.UNREADABLE if error == github.UNREADABLE else github.NO_ANSWER.format(error=error))
            return answer
        yield ask


async def comment(workspace_id: UUID, owner: str, repo: str, number: int, body: str) -> Mapping[str, Any]:
    """Write a comment on a pull request, and give GitHub's answer. The GitHub App and Composio have their own names for the call."""
    where = {"owner": owner, "repo": repo, "issue_number": number, "body": body}
    async with _executor(workspace_id) as executor:
        native = isinstance(executor, NativeGitHubExecutor)
        action, params = (APP_COMMENT, {**where, "pull_number": number}) if native else (COMPOSIO_COMMENT, where)
        answer, error = await github.ask_github(executor, workspace_id, action, params)
    if answer is None:
        raise NoAnswer(github.UNREADABLE if error == github.UNREADABLE else github.NO_ANSWER.format(error=error))
    return answer


@asynccontextmanager
async def _executor(workspace_id: UUID) -> AsyncIterator[Any]:
    """The workspace's GitHub connection. Its session is this call's own, and holds no transaction while GitHub is asked."""
    db = SessionLocal()
    try:
        if not await asyncio.to_thread(github.github_connected, db, workspace_id):
            raise CheckFailed(f"{github.NOT_CONNECTED}. Connect it on Tools & Integrations, then try again")
        executor = await github.executor_for(db, workspace_id)
        await asyncio.to_thread(db.commit)
        yield executor
    finally:
        await asyncio.to_thread(db.close)


_PULL_REQUEST = {"repo": "text", "number": "number"}
READ = Check(
    spec=CheckSpec(takes=_PULL_REQUEST, gives={
        "state": {"one_of": [OPEN, DRAFT, MERGED, CLOSED]}, "tests": {"one_of": [RUNNING, PASSED, FAILED, NONE]},
        "commit": "text", "into": "text", "title": "text"}),
    title="Read a pull request and its tests", says="Read pull request {number} in {repo}, and its tests", do=read, looks=True)
MERGE = Check(
    spec=CheckSpec(takes={**_PULL_REQUEST, "commit": "text", "into": "text"}, gives={"merged_as": "text"}, changes=True),
    title="Merge a pull request", says="Merge pull request {number} in {repo} into {into}, at commit {commit}", do=merge, already=merged,
    permission=github.MERGE_PERMISSION, timeout_seconds=60)

from services.workflow_engine.checks.github_pr import (  # noqa: E402, F401
    BRANCH_HEAD,
    MARK_PR_READY,
    OPEN_DRAFT_PR,
    PR_DIFF,
)
