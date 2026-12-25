"""PRD-321 workflow checks: `app.check`, `app.container-build`, `app.risk`, `pdlc.approval-policy`, `pdlc.merge-policy`, `github.commit-check`."""

from __future__ import annotations

import asyncio
from typing import List, Optional
from uuid import UUID

from core.database.database import SessionLocal
from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.pdlc_approvals import PDLC_APPROVAL_POLICIES
from services.pdlc.app_check import (
    ALL_CHECK_OUTCOMES,
    AppCheckRunningError,
    cancel_run_check_sandboxes,
    execute_app_check,
)
from services.pdlc.approvals import read_approval_policy_rules
from services.pdlc.container_build import ALL_BUILD_OUTCOMES, execute_container_build
from services.pdlc.github_checks import (
    COMMIT_CHECK_PERMISSION,
    GithubCheckFailedError,
    GithubCheckTransientError,
    find_our_commit_check,
    post_commit_check,
    withdraw_commit_check,
)
from services.pdlc.merge_policy import evaluate_merge_policy
from services.pdlc.risk import RISK_TIERS, RiskEvaluationError, evaluate_pr_risk
from services.workflow_engine import cards, people
from services.workflow_engine.checks.base import Answer, Call, Check, CheckFailed, NoAnswer, NotYet
from services.workflow_engine.format.spec import CheckSpec


async def do_app_check(call: Call) -> Answer:
    """Run or resume polling an async run-owned sandbox check for ``(app, commit)``."""
    db = SessionLocal()
    try:
        return await execute_app_check(
            db,
            workspace_id=call.workspace_id,
            run_id=call.run_id,
            app_ref=str(call.inputs.get("app") or ""),
            commit=str(call.inputs.get("commit") or ""),
            is_fork=bool(call.inputs.get("is_fork", False)),
        )
    except AppCheckRunningError as exc:
        raise NotYet(str(exc)) from None
    finally:
        db.close()


async def take_back_app_check(call: Call) -> None:
    """Destroy active ``workflow_check`` sandboxes bound to ``call.run_id`` on stop/cancel."""
    await cancel_run_check_sandboxes(call.workspace_id, call.run_id)


async def do_container_build(call: Call) -> Answer:
    """Run or resume polling an async rootless container build for ``(app, commit)``."""
    try:
        return await execute_container_build(
            None,
            workspace_id=call.workspace_id,
            run_id=call.run_id,
            app_ref=str(call.inputs.get("app") or ""),
            commit=str(call.inputs.get("commit") or ""),
            is_fork=bool(call.inputs.get("is_fork", False)),
        )
    except AppCheckRunningError as exc:
        raise NotYet(str(exc)) from None


async def do_merge_policy(call: Call) -> Answer:
    """Evaluate the three D6 workflow PR merge gates off the event loop."""
    return await evaluate_merge_policy(call.workspace_id, str(call.inputs.get("app") or ""))


async def do_app_risk(call: Call) -> Answer:
    """Evaluate PR risk tier deterministically from diff, pinned commit, test counts, and sensitive paths."""
    raw_commit = str(call.inputs.get("commit") or "").strip() or None
    try:
        return await evaluate_pr_risk(
            call.workspace_id,
            app_ref=str(call.inputs.get("app") or ""),
            repo=str(call.inputs.get("repo") or ""),
            pull_number=int(call.inputs["pull"]),
            commit=raw_commit,
            tests_run=call.inputs.get("tests_run"),
            check_outcome=call.inputs.get("check_outcome"),
        )
    except RiskEvaluationError as exc:
        raise CheckFailed(str(exc)) from None


async def do_approval_policy(call: Call) -> Answer:
    """Read PDLC approval policy rules using the run's captured snapshot when present."""
    return await read_approval_policy_rules(call.workspace_id, run_id=call.run_id)


async def already_commit_check(call: Call) -> Optional[Answer]:
    try:
        return await find_our_commit_check(
            call.workspace_id,
            str(call.inputs["repo"]),
            str(call.inputs["commit"]),
            str(call.inputs["branch"]),
        )
    except GithubCheckFailedError as exc:
        raise CheckFailed(str(exc)) from None
    except GithubCheckTransientError as exc:
        raise NoAnswer(str(exc)) from None


def _resolve_run_approvers(workspace_id: UUID, run_id: UUID, fallback: str) -> str:
    """Resolve real approver display names from granted ApprovalGrant rows for ``run_id``."""
    db = SessionLocal()
    try:
        rows = (
            db.query(ApprovalGrant)
            .filter(
                ApprovalGrant.workspace_id == workspace_id,
                ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP,
                ApprovalGrant.subject_id.like(f"{run_id}:%"),
                ApprovalGrant.status == GrantStatus.GRANTED.value,
            )
            .order_by(ApprovalGrant.granted_at.asc(), ApprovalGrant.id.asc())
            .all()
        )
        ids: List[int] = []
        for card in rows:
            details = card.details if isinstance(card.details, dict) else {}
            if details.get("sort") != cards.APPROVAL:
                continue
            by = cards.answered_by(card)
            if by is not None and by not in ids:
                ids.append(by)
        if not ids:
            return fallback
        names = people.names(db, ids)
        resolved = [names.get(uid, f"user:{uid}") for uid in ids]
        return ", ".join(resolved) if resolved else fallback
    finally:
        db.close()


async def do_commit_check(call: Call) -> Answer:
    approvers = await asyncio.to_thread(
        _resolve_run_approvers,
        call.workspace_id,
        call.run_id,
        str(call.inputs["approvers"]),
    )
    try:
        return await post_commit_check(
            call.workspace_id,
            str(call.inputs["repo"]),
            str(call.inputs["commit"]),
            str(call.inputs["branch"]),
            approvers,
            run_id=call.run_id,
        )
    except GithubCheckFailedError as exc:
        raise CheckFailed(str(exc)) from None
    except GithubCheckTransientError as exc:
        raise NoAnswer(str(exc)) from None


async def take_back_commit_check(call: Call) -> None:
    try:
        await withdraw_commit_check(
            call.workspace_id,
            str(call.inputs["repo"]),
            str(call.inputs["commit"]),
            str(call.inputs["branch"]),
        )
    except GithubCheckFailedError as exc:
        raise CheckFailed(str(exc)) from None
    except GithubCheckTransientError as exc:
        raise NoAnswer(str(exc)) from None


APP_CHECK = Check(
    spec=CheckSpec(
        takes={"app": "text", "commit": "text", "is_fork": "yes/no"},
        gives={
            "outcome": {"one_of": list(ALL_CHECK_OUTCOMES)},
            "passed": "yes/no",
            "counted": "yes/no",
            "commit": "text",
            "tests_run": "number",
            "failed_count": "number",
            "failed_tests": "text",
            "main_failed_tests": "text",
            "new_failed_tests": "text",
            "log": "text",
        },
        changes=False,
    ),
    title="Run an app's checks",
    says="Run checks for {app} at commit {commit}",
    do=do_app_check,
    take_back=take_back_app_check,
    looks=False,
    timeout_seconds=120,
)

APP_CONTAINER_BUILD = Check(
    spec=CheckSpec(
        takes={"app": "text", "commit": "text", "is_fork": "yes/no"},
        gives={
            "outcome": {"one_of": list(ALL_BUILD_OUTCOMES)},
            "passed": "yes/no",
            "skipped": "yes/no",
            "commit": "text",
            "digest": "text",
            "oci_tar_sha256": "text",
            "dockerfile": "text",
            "context": "text",
            "log": "text",
        },
        changes=False,
    ),
    title="Build an app's container image (rootless)",
    says="Build container image for {app} at commit {commit}",
    do=do_container_build,
    take_back=take_back_app_check,
    looks=False,
    timeout_seconds=120,
)

PDLC_MERGE_POLICY = Check(
    spec=CheckSpec(
        takes={"app": "text"},
        gives={
            "allowed": "yes/no",
            "reason": "text",
            "repository": "text",
            "app_merge_enabled": "yes/no",
            "edition_allows": "yes/no",
            "repo_listed": "yes/no",
        },
        changes=False,
    ),
    title="Check whether workflow PR merge is allowed for an app",
    says="Check merge policy for {app}",
    do=do_merge_policy,
    looks=False,
    timeout_seconds=30,
)

APP_RISK = Check(
    spec=CheckSpec(
        takes={
            "app": "text",
            "repo": "text",
            "pull": "number",
            "commit": "text",
            "tests_run": "number",
            "check_outcome": "text",
        },
        gives={
            "tier": {"one_of": list(RISK_TIERS)},
            "is_sensitive": "yes/no",
            "reasons": "text",
            "changed_tests": "text",
        },
        changes=False,
    ),
    title="Evaluate pull request risk tier",
    says="Evaluate risk tier for pull request {pull} in {repo} ({app})",
    do=do_app_risk,
    looks=True,
    timeout_seconds=60,
)

PDLC_APPROVAL_POLICY = Check(
    spec=CheckSpec(
        takes={},
        gives={
            "policy": {"one_of": list(PDLC_APPROVAL_POLICIES)},
            "asker_may_approve_standard": "yes/no",
            "asker_may_approve_sensitive": "yes/no",
            "sensitive_approvals_needed": "number",
        },
        changes=False,
    ),
    title="Read the workspace PDLC approval policy",
    says="Read the workspace PDLC approval policy",
    do=do_approval_policy,
    looks=False,
    timeout_seconds=30,
)

GITHUB_COMMIT_CHECK = Check(
    spec=CheckSpec(
        takes={"repo": "text", "commit": "text", "branch": "text", "approvers": "text"},
        gives={
            "check_run_id": "number",
            "name": "text",
            "commit": "text",
            "branch": "text",
            "conclusion": "text",
            "html_url": "text",
        },
        changes=True,
    ),
    title="Post branch-scoped approval check on GitHub",
    says="Post GitHub approval check for {repo} ({branch}) at commit {commit}",
    do=do_commit_check,
    already=already_commit_check,
    take_back=take_back_commit_check,
    permission=COMMIT_CHECK_PERMISSION,
    timeout_seconds=60,
)
