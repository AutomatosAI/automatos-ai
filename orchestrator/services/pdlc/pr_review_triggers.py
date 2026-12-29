"""PRD-323 Wave 2: Opt-in mention & reviewer-assigned webhook triggers for PR reviews.

Governance boundaries:
- Strictly disabled on enterprise workspaces (``allows_autonomous_webhook_triggers()`` is False).
- Strictly authorized:
  - ``github.issue_comment.created`` requires ``author_association`` in OWNER/MEMBER/COLLABORATOR.
  - ``github.pull_request.review_requested`` requires a bot requested reviewer.
- Strictly opt-in:
  - NEVER auto-creates ``review-pull-request`` from untrusted webhooks; the workflow must already
    be installed and runnable in the workspace.
  - Requires ``.automatos-review.yaml`` on the PR's **protected base ref** with ``enabled: true``
    and the matching trigger name (``mention`` or ``reviewer_assigned``).
- Rejects closed, merged, draft, and fork PRs.
- Verifies actor attribution (``confirmed_by`` or ``saved_by``) is still an active workspace member
  with ``playbooks:execute`` permission — never falls back to a hardcoded user ID.
- Uses a PostgreSQL transaction-scoped advisory lock + SQL JSONB deduplication across
  ``(running, paused, finished)`` states for ``(repo, pull, commit)``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any, Dict, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from core.database.database import SessionLocal
from core.models.workflow_definitions import FINISHED, PAUSED, RUNNING, WorkflowDefinition, WorkflowRun
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.pr_review_bot import normalize_github_login
from services.pdlc.pr_review_runner import REVIEW_PR_WORKFLOW_NAME
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine import people, start, store
from services.workflow_engine.checks import checks_to_read, github as gh_checks
from services.workflow_engine.checks.base import CheckFailed
from services.workflow_engine.checks.github_review import (
    GET_FILE_CONTENT_ACTION,
    GET_PULL_REQUEST_ACTION,
    LIST_PR_REVIEW_THREADS_ACTION,
    REVIEW_CONFIG_PATH,
    _decode_review_config_payload,
)

logger = logging.getLogger(__name__)

TRIGGER_KIND_TO_NAME: Mapping[str, str] = {
    "github.issue_comment.created": "mention",
    "github.pull_request.review_requested": "reviewer_assigned",
}
PR_REVIEW_TRIGGER_KINDS = frozenset(TRIGGER_KIND_TO_NAME)
_ALLOWED_AUTHOR_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
_WEBHOOK_CREATOR_LABEL = "github_webhook"
_DEDUP_STATES = (RUNNING, PAUSED, FINISHED)


def _signal_meta(signal: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = signal.get("payload")
    if isinstance(payload, Mapping):
        return payload
    meta = signal.get("meta")
    return meta if isinstance(meta, Mapping) else {}


def _is_authorized_trigger_actor(kind: str, meta: Mapping[str, Any]) -> bool:
    if kind == "github.issue_comment.created":
        assoc = str(meta.get("author_association") or "").strip().upper()
        return assoc in _ALLOWED_AUTHOR_ASSOCIATIONS
    if kind == "github.pull_request.review_requested":
        rr_type = str(meta.get("requested_reviewer_type") or "").strip().lower()
        rr_login = str(meta.get("requested_reviewer_login") or "").strip().lower()
        return rr_type == "bot" or rr_login.endswith("[bot]")
    return False


def _extract_repo_and_pull(meta: Mapping[str, Any]) -> Optional[Tuple[str, int]]:
    try:
        clean_repo = validate_repo_slug(str(meta.get("repository") or "").strip())
    except GitGrantError:
        return None
    raw_pull = meta.get("pull_number")
    if isinstance(raw_pull, bool) or raw_pull is None:
        return None
    try:
        pull_num = int(raw_pull)
    except (TypeError, ValueError):
        return None
    return (clean_repo, pull_num) if pull_num >= 1 else None


def _resolve_authorized_starter(db: Session, workspace_id: UUID, runnable: Any) -> Optional[int]:
    candidate = getattr(runnable, "confirmed_by", None) or getattr(runnable, "saved_by", None)
    if isinstance(candidate, bool) or candidate is None:
        return None
    try:
        person_id = int(candidate)
    except (TypeError, ValueError):
        return None
    if person_id < 1:
        return None
    members = people.members_of(db, workspace_id, person_id)
    if not people.People(members, {}).may(person_id, "playbooks:execute"):
        return None
    return person_id


def _find_runnable_review_workflow(
    db: Session, workspace_id: UUID,
) -> Optional[Tuple[UUID, int]]:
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
    runnable = store.may_run(db, wf, checks_to_read(db, workspace_id))
    if runnable is None:
        return None
    starter_person = _resolve_authorized_starter(db, workspace_id, runnable)
    return (wf.id, starter_person) if starter_person is not None else None


def _parse_open_same_repo_pr(pull_data: Mapping[str, Any]) -> Optional[Tuple[str, str, str]]:
    if (
        str(pull_data.get("state") or "").strip().lower() != "open"
        or pull_data.get("merged") is True
        or pull_data.get("draft") is True
    ):
        return None
    head = pull_data.get("head") if isinstance(pull_data.get("head"), Mapping) else {}
    base = pull_data.get("base") if isinstance(pull_data.get("base"), Mapping) else {}
    head_repo = head.get("repo") if isinstance(head.get("repo"), Mapping) else {}
    base_repo = base.get("repo") if isinstance(base.get("repo"), Mapping) else {}
    head_full = str(head_repo.get("full_name") or "").strip().lower()
    base_full = str(base_repo.get("full_name") or "").strip().lower()
    if not head_full or not base_full or head_full != base_full:
        return None
    try:
        commit = validate_commit_sha(str(head.get("sha") or "").strip())
        branch = validate_branch_name(str(base.get("ref") or "").strip(), field="branch")
    except (SandboxError, AppYamlError):
        return None
    base_default_raw = str(base_repo.get("default_branch") or "").strip()
    default_branch = ""
    if base_default_raw:
        try:
            default_branch = validate_branch_name(base_default_raw, field="default_branch")
        except AppYamlError:
            return None
    return commit, branch, default_branch


async def _resolve_workspace_bot_login(
    executor: Any, workspace_id: UUID, owner: str, name: str, pull_num: int,
) -> str:
    fields = getattr(executor, "fields", None)
    if isinstance(fields, Mapping):
        for key in ("bot_login", "app_slug", "slug"):
            raw = str(fields.get(key) or "").strip()
            if raw:
                return raw
    try:
        resp = await executor.execute(
            action=LIST_PR_REVIEW_THREADS_ACTION,
            params={"owner": owner, "repo": name, "pull_number": pull_num, "first": 1},
            agent_id=0, workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
        )
    except Exception:  # noqa: BLE001 — fall back to strict automatos prefix check below
        return ""
    data = resp.get("data") if isinstance(resp, Mapping) and resp.get("success") else None
    viewer = data.get("viewer") if isinstance(data, Mapping) else None
    return str(viewer.get("login") or "").strip() if isinstance(viewer, Mapping) else ""


async def _matches_workspace_bot(
    executor: Any, workspace_id: UUID, owner: str, name: str, pull_num: int, requested_login: str,
) -> bool:
    norm_req = normalize_github_login(requested_login)
    if not norm_req:
        return False
    expected = await _resolve_workspace_bot_login(executor, workspace_id, owner, name, pull_num)
    if expected:
        return norm_req == normalize_github_login(expected)
    return norm_req.startswith("automatos")


async def _fetch_opted_in_pr_target(
    workspace_id: UUID,
    repo: str,
    pull_num: int,
    trigger_name: str,
    *,
    requested_reviewer_login: str = "",
) -> Optional[Tuple[str, str]]:
    owner, name = repo.split("/", 1)
    async with gh_checks._executor(workspace_id) as executor:
        pr_res = await executor.execute(
            action=GET_PULL_REQUEST_ACTION,
            params={"owner": owner, "repo": name, "pull_number": pull_num},
            agent_id=0, workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
        )
        if not isinstance(pr_res, Mapping) or not pr_res.get("success"):
            return None
        pr_data = pr_res.get("data") if isinstance(pr_res.get("data"), Mapping) else {}
        parsed_pr = _parse_open_same_repo_pr(pr_data)
        if parsed_pr is None:
            return None
        commit, branch, default_branch = parsed_pr

        if trigger_name == "reviewer_assigned" and not await _matches_workspace_bot(
            executor, workspace_id, owner, name, pull_num, requested_reviewer_login,
        ):
            return None

        # Load `.automatos-review.yaml` strictly from the repository's default branch (never
        # from an arbitrary PR base branch or PR head commit).
        cfg_params: Dict[str, Any] = {"owner": owner, "repo": name, "path": REVIEW_CONFIG_PATH}
        if default_branch:
            cfg_params["ref"] = default_branch
        cfg_res = await executor.execute(
            action=GET_FILE_CONTENT_ACTION,
            params=cfg_params,
            agent_id=0, workspace_id=workspace_id, app_name="GITHUB", skip_validation=True,
        )
        if not isinstance(cfg_res, Mapping) or not cfg_res.get("success"):
            return None
    try:
        cfg = _decode_review_config_payload(cfg_res.get("data"))
    except CheckFailed:
        return None
    if not cfg.enabled or trigger_name not in cfg.triggers:
        return None
    return commit, branch


def _acquire_pr_review_lock(
    db: Session, workspace_id: UUID, repo: str, pull_num: int, commit: str,
) -> None:
    if db.bind is None or db.bind.dialect.name != "postgresql":
        return
    digest = hashlib.sha256(
        f"pr-review:{workspace_id}:{repo.lower()}:{pull_num}:{commit.lower()}".encode("utf-8")
    ).digest()
    lock_key = int.from_bytes(digest[:8], "big", signed=True)
    db.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": lock_key})


def _find_existing_review_run(
    db: Session, workspace_id: UUID, definition_id: UUID, repo: str, pull_num: int, commit: str,
) -> Optional[WorkflowRun]:
    return (
        db.query(WorkflowRun)
        .filter(
            WorkflowRun.workspace_id == workspace_id,
            WorkflowRun.definition_id == definition_id,
            WorkflowRun.state.in_(_DEDUP_STATES),
            func.lower(WorkflowRun.facts["repo"].astext) == repo.lower(),
            WorkflowRun.facts["pull"].astext == str(pull_num),
            func.lower(WorkflowRun.facts["commit"].astext) == commit.lower(),
        )
        .order_by(WorkflowRun.started_at.desc(), WorkflowRun.id.desc())
        .first()
    )


def _lookup_workflow_short(workspace_id: UUID) -> Optional[Tuple[UUID, int]]:
    db = SessionLocal()
    try:
        return _find_runnable_review_workflow(db, workspace_id)
    finally:
        db.close()


def _dedup_and_start(
    db: Session,
    workspace_id: UUID,
    *,
    repo: str,
    pull_num: int,
    commit: str,
    branch: str,
    kind: str,
    delivery_id: Optional[str],
) -> Optional[UUID]:
    _acquire_pr_review_lock(db, workspace_id, repo, pull_num, commit)
    # Re-verify workflow & starter authorization inside the lock/transaction.
    found = _find_runnable_review_workflow(db, workspace_id)
    if found is None:
        return None
    wf_id, starter_person = found
    existing = _find_existing_review_run(db, workspace_id, wf_id, repo, pull_num, commit)
    if existing is not None:
        return existing.id
    facts = {"repo": repo, "pull": pull_num, "commit": commit, "branch": branch}
    run = start.start(
        db,
        workspace_id,
        wf_id,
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


def _dedup_and_start_short(
    workspace_id: UUID,
    *,
    repo: str,
    pull_num: int,
    commit: str,
    branch: str,
    kind: str,
    delivery_id: Optional[str],
) -> Optional[UUID]:
    db = SessionLocal()
    try:
        run_id = _dedup_and_start(
            db, workspace_id,
            repo=repo, pull_num=pull_num, commit=commit, branch=branch,
            kind=kind, delivery_id=delivery_id,
        )
        db.commit()
        return run_id
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def maybe_route_pr_review_signal(
    db: Optional[Session], workspace_id: UUID, signal: Mapping[str, Any],
) -> Optional[UUID]:
    """Optionally start a ``review-pull-request`` run from an authorized, opted-in GitHub signal.

    Pass ``db=None`` from async worker handlers so no DB session/transaction is held across
    outbound GitHub HTTP requests.
    """
    from services.connector_signals import allows_autonomous_webhook_triggers, is_actionable_signal

    if not allows_autonomous_webhook_triggers():
        return None
    kind = str(signal.get("kind") or "").strip().lower()
    trigger_name = TRIGGER_KIND_TO_NAME.get(kind)
    if trigger_name is None or not is_actionable_signal(signal):
        return None
    meta = _signal_meta(signal)
    if not _is_authorized_trigger_actor(kind, meta):
        return None
    target = _extract_repo_and_pull(meta)
    if target is None:
        return None
    clean_repo, pull_num = target
    ws_uuid = workspace_id if isinstance(workspace_id, UUID) else UUID(str(workspace_id))

    found = (
        _find_runnable_review_workflow(db, ws_uuid)
        if db is not None
        else await asyncio.to_thread(_lookup_workflow_short, ws_uuid)
    )
    if found is None:
        return None

    pr_state = await _fetch_opted_in_pr_target(
        ws_uuid,
        clean_repo,
        pull_num,
        trigger_name,
        requested_reviewer_login=str(meta.get("requested_reviewer_login") or "").strip(),
    )
    if pr_state is None:
        return None
    commit, branch = pr_state
    delivery_id = str(meta.get("delivery_id") or "").strip() or None

    if db is not None:
        return _dedup_and_start(
            db, ws_uuid,
            repo=clean_repo, pull_num=pull_num, commit=commit, branch=branch,
            kind=kind, delivery_id=delivery_id,
        )
    return await asyncio.to_thread(
        _dedup_and_start_short, ws_uuid,
        repo=clean_repo, pull_num=pull_num, commit=commit, branch=branch,
        kind=kind, delivery_id=delivery_id,
    )
