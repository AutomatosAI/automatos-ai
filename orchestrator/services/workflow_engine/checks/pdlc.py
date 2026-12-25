"""PRD-321 Wave 1B workflow checks: `app.check`, `app.risk`, `pdlc.approval-policy`, `github.commit-check`."""

from __future__ import annotations

from typing import Optional

from core.database.database import SessionLocal
from core.models.pdlc_approvals import PDLC_APPROVAL_POLICIES
from services.pdlc.app_check import (
    ALL_CHECK_OUTCOMES,
    AppCheckRunningError,
    cancel_run_check_sandboxes,
    execute_app_check,
)
from services.pdlc.approvals import read_approval_policy_rules
from services.pdlc.github_checks import (
    COMMIT_CHECK_PERMISSION,
    GithubCheckFailedError,
    GithubCheckTransientError,
    find_our_commit_check,
    post_commit_check,
    withdraw_commit_check,
)
from services.pdlc.risk import RISK_TIERS, RiskEvaluationError, evaluate_pr_risk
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


async def do_app_risk(call: Call) -> Answer:
    """Evaluate PR risk tier deterministically from diff, test counts, and workspace sensitive paths."""
    try:
        return await evaluate_pr_risk(
            call.workspace_id,
            app_ref=str(call.inputs.get("app") or ""),
            repo=str(call.inputs.get("repo") or ""),
            pull_number=int(call.inputs["pull"]),
            tests_run=call.inputs.get("tests_run"),
            check_outcome=call.inputs.get("check_outcome"),
        )
    except RiskEvaluationError as exc:
        raise CheckFailed(str(exc)) from None


async def do_approval_policy(call: Call) -> Answer:
    """Read workspace PDLC approval policy rules for workflow branching."""
    return await read_approval_policy_rules(call.workspace_id)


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


async def do_commit_check(call: Call) -> Answer:
    try:
        return await post_commit_check(
            call.workspace_id,
            str(call.inputs["repo"]),
            str(call.inputs["commit"]),
            str(call.inputs["branch"]),
            str(call.inputs["approvers"]),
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

APP_RISK = Check(
    spec=CheckSpec(
        takes={"app": "text", "repo": "text", "pull": "number", "tests_run": "number", "check_outcome": "text"},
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
