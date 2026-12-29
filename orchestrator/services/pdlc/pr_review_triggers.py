"""PRD-323 Wave 2: Opt-in mention & reviewer-assigned webhook triggers for PR reviews.

Governance boundaries:
- Strictly disabled on enterprise workspaces (``allows_autonomous_webhook_triggers()`` is False).
- Strictly opt-in: NEVER auto-creates ``review-pull-request`` from untrusted webhooks; the workflow
  must already be installed and confirmed/runnable in the workspace.
- Fetches authoritative head commit & base branch from GitHub, rejects closed/merged PRs, and
  deduplicates existing ``running``/``finished`` runs for the same ``(repo, pull, commit)``.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.workflow_definitions import FINISHED, RUNNING, WorkflowDefinition, WorkflowRun
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.pr_review_runner import REVIEW_PR_WORKFLOW_NAME
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine import start, store
from services.workflow_engine.checks import checks_to_read, github

logger = logging.getLogger(__name__)

PR_REVIEW_TRIGGER_KINDS = frozenset({
    "github.issue_comment.created",
    "github.pull_request.review_requested",
})
_WEBHOOK_CREATOR_LABEL = "github_webhook"
_DEDUP_STATES = (RUNNING, FINISHED)


def _signal_meta(signal: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = signal.get("payload")
    if isinstance(payload, Mapping):
        return payload
    meta = signal.get("meta")
    return meta if isinstance(meta, Mapping) else {}


def _extract_repo_and_pull(meta: Mapping[str, Any]) -> Optional[Tuple[str, int]]:
    raw_repo = str(meta.get("repository") or "").strip()
    try:
        clean_repo = validate_repo_slug(raw_repo)
    except GitGrantError:
        return None
    raw_pull = meta.get("pull_number")
    if isinstance(raw_pull, bool) or raw_pull is None:
        return None
    try:
        pull_num = int(raw_pull)
    except (TypeError, ValueError):
        return None
    if pull_num < 1:
        return None
    return clean_repo, pull_num


def _find_runnable_review_workflow(
    db: Session, workspace_id: UUID,
) -> Optional[Tuple[WorkflowDefinition, Any]]:
    wf = (
        db.query(WorkflowDefinition)
        .filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == REVIEW_PR_WORKFLOW_NAME,
            WorkflowDefinition.archived_at.is_(None),
        )
        .first()
    )
    if wf is None:
        return None
    checks = checks_to_read(db, workspace_id)
    runnable = store.may_run(db, wf, checks)
    return (wf, runnable) if runnable is not None else None


async def _fetch_open_pr_target(
    workspace_id: UUID, repo: str, pull_num: int,
) -> Optional[Tuple[str, str]]:
    owner, name = repo.split("/", 1)
    async with github.reading(workspace_id) as ask:
        pull_data = await ask(
            "GITHUB_GET_A_PULL_REQUEST",
            {"owner": owner, "repo": name, "pull_number": pull_num},
        )
    if str(pull_data.get("state") or "").strip().lower() != "open" or pull_data.get("merged") is True:
        return None
    head = pull_data.get("head") if isinstance(pull_data.get("head"), Mapping) else {}
    base = pull_data.get("base") if isinstance(pull_data.get("base"), Mapping) else {}
    try:
        commit = validate_commit_sha(str(head.get("sha") or "").strip())
        branch = validate_branch_name(str(base.get("ref") or "").strip(), field="branch")
    except (SandboxError, AppYamlError):
        return None
    return commit, branch


def _find_existing_review_run(
    db: Session, workspace_id: UUID, definition_id: UUID, repo: str, pull_num: int, commit: str,
) -> Optional[WorkflowRun]:
    repo_low = repo.lower()
    commit_low = commit.lower()
    rows = (
        db.query(WorkflowRun)
        .filter(
            WorkflowRun.workspace_id == workspace_id,
            WorkflowRun.definition_id == definition_id,
            WorkflowRun.state.in_(_DEDUP_STATES),
        )
        .order_by(WorkflowRun.started_at.desc(), WorkflowRun.id.desc())
        .all()
    )
    for row in rows:
        facts = row.facts if isinstance(row.facts, Mapping) else {}
        if (
            str(facts.get("repo") or "").strip().lower() == repo_low
            and _safe_pull_match(facts.get("pull"), pull_num)
            and str(facts.get("commit") or "").strip().lower() == commit_low
        ):
            return row
    return None


def _safe_pull_match(raw_pull: Any, expected: int) -> bool:
    if isinstance(raw_pull, bool) or raw_pull is None:
        return False
    try:
        return int(raw_pull) == expected
    except (TypeError, ValueError):
        return False


def _start_triggered_run(
    db: Session,
    workspace_id: UUID,
    wf: WorkflowDefinition,
    runnable: Any,
    *,
    repo: str,
    pull_num: int,
    commit: str,
    branch: str,
    kind: str,
    delivery_id: Optional[str],
) -> UUID:
    starter_person = int(
        getattr(wf, "created_by", None)
        or getattr(runnable, "saved_by", None)
        or getattr(runnable, "confirmed_by", None)
        or 1
    )
    facts = {"repo": repo, "pull": pull_num, "commit": commit, "branch": branch}
    run = start.start(
        db,
        workspace_id,
        wf.id,
        facts,
        start.Starter(person=starter_person, created_by=_WEBHOOK_CREATOR_LABEL),
    )
    run.because = {
        "source": _WEBHOOK_CREATOR_LABEL,
        "kind": kind,
        "repo": repo,
        "pull": pull_num,
        "commit": commit,
        "delivery_id": delivery_id,
    }
    db.flush()
    return run.id


async def maybe_route_pr_review_signal(
    db: Session, workspace_id: UUID, signal: Mapping[str, Any],
) -> Optional[UUID]:
    """Optionally start a ``review-pull-request`` run from an actionable GitHub signal."""
    from services.connector_signals import allows_autonomous_webhook_triggers, is_actionable_signal

    if not allows_autonomous_webhook_triggers():
        return None
    kind = str(signal.get("kind") or "").strip().lower()
    if kind not in PR_REVIEW_TRIGGER_KINDS or not is_actionable_signal(signal):
        return None

    ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))
    found = _find_runnable_review_workflow(db, ws_uuid)
    if found is None:
        return None
    wf, runnable = found

    meta = _signal_meta(signal)
    target = _extract_repo_and_pull(meta)
    if target is None:
        return None
    clean_repo, pull_num = target

    pr_state = await _fetch_open_pr_target(ws_uuid, clean_repo, pull_num)
    if pr_state is None:
        return None
    commit, branch = pr_state

    existing = _find_existing_review_run(db, ws_uuid, wf.id, clean_repo, pull_num, commit)
    if existing is not None:
        return existing.id

    delivery_id = str(meta.get("delivery_id") or "").strip() or None
    return _start_triggered_run(
        db, ws_uuid, wf, runnable,
        repo=clean_repo, pull_num=pull_num, commit=commit, branch=branch,
        kind=kind, delivery_id=delivery_id,
    )
