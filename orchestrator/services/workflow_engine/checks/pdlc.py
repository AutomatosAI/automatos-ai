"""PRD-321 workflow checks: `app.check`, `app.container-build`, `app.verified-build`, `app.alert-rules-check`, `app.risk`, `pdlc.approval-policy`, `pdlc.merge-policy`, `pdlc.release-change`, `github.commit-check`."""

from __future__ import annotations

import asyncio
from typing import List, Mapping, Optional
from uuid import UUID

from core.database.database import SessionLocal
from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus
from core.models.pdlc_approvals import PDLC_APPROVAL_POLICIES
from core.models.workflow_definitions import WorkflowRun
from services.pdlc.alert_rules import ALL_ALERT_OUTCOMES, execute_alert_rules_check
from services.pdlc.app_check import (
    ALL_CHECK_OUTCOMES,
    AppCheckRunningError,
    cancel_run_check_sandboxes,
    execute_app_check,
    find_pdlc_app,
    settings_mark,
)
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.approvals import read_approval_policy_rules
from services.pdlc.build_provenance import ProvenanceVerificationError, verify_app_build_provenance
from services.pdlc.container_build import ALL_BUILD_OUTCOMES, execute_container_build
from services.pdlc.deploy_checks import (
    DEPLOY_PERMISSION,
    already_deploy_preview,
    already_promote_preview,
    do_deploy_preview,
    do_promote_preview,
)
from services.pdlc.site_checks import (
    SITE_CHECK_PERMISSION,
    already_commit_site_draft,
    already_merge_site_pr,
    do_commit_site_draft,
    do_merge_site_pr,
    do_site_approval_mode,
)
from services.pdlc.github_checks import (
    COMMIT_CHECK_PERMISSION,
    GithubCheckFailedError,
    GithubCheckTransientError,
    find_our_commit_check,
    post_commit_check,
    withdraw_commit_check,
)
from services.pdlc.merge_policy import evaluate_merge_policy
from services.pdlc.release_build import (
    RELEASE_PERMISSION,
    already_release_change,
    do_release_change,
    take_back_release_change,
)
from services.pdlc import sensitive_areas
from services.pdlc.risk import RISK_TIERS, RiskEvaluationError, evaluate_pr_risk
from services.pdlc.scorecard_checks import do_run_pr_review, emit_scorecard_for_run_best_effort, persist_run_sec08
from services.pdlc.spec_checks import do_compile_context_packet, do_load_living_spec
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine import cards, people
from services.workflow_engine.checks.base import Answer, Call, Check, CheckFailed, NoAnswer, NotYet
from services.workflow_engine.checks.github_pr import _fetch_branch_head_raw, _split_repo
from services.workflow_engine.format.spec import CheckSpec

_VERIFIED_PASS_STEPS = (
    "v1-pass-direct",
    "v1-pass-checked",
    "v2-pass-direct",
    "v2-pass-checked",
    "v3-pass-direct",
    "v3-pass-checked",
)
_FROM_VERIFIED_ROUND = "from-verified-round"
_TICKET_TO_MERGE_SOURCE = "pdlc_ticket_to_merge"


async def do_app_check(call: Call) -> Answer:
    """Run or resume polling an async run-owned sandbox check for ``(app, commit)``."""
    db, app_ref = SessionLocal(), str(call.inputs.get("app") or "")
    try:
        answer = await execute_app_check(
            db,
            workspace_id=call.workspace_id,
            run_id=call.run_id,
            app_ref=app_ref,
            commit=str(call.inputs.get("commit") or ""),
            is_fork=bool(call.inputs.get("is_fork", False)),
        )
        return {**answer, "settings": settings_mark(find_pdlc_app(db, call.workspace_id, app_ref))}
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


async def do_verified_build(call: Call) -> Answer:
    """Cryptographically verify build provenance for ``(app, commit, digest)`` (PRD-321 US-301)."""
    app_ref = str(call.inputs.get("app") or "")
    commit = str(call.inputs.get("commit") or "")
    digest = str(call.inputs.get("digest") or "")
    try:
        res = await verify_app_build_provenance(
            call.workspace_id, app_ref=app_ref, commit=commit, digest=digest,
        )
    except ProvenanceVerificationError as exc:
        return {
            "verified": False,
            "mode": "",
            "repository": "",
            "commit": commit,
            "digest": digest,
            "image_ref": "",
            "workflow_ref": "",
            "issuer": "",
            "why": str(exc),
        }
    return {
        "verified": bool(res["verified"]),
        "mode": str(res["mode"]),
        "repository": str(res["repository"]),
        "commit": str(res["commit"]),
        "digest": str(res["digest"]),
        "image_ref": str(res["image_ref"]),
        "workflow_ref": str(res["workflow_ref"]),
        "issuer": str(res["issuer"]),
        "why": str(res.get("why") or ""),
    }


async def do_alert_rules_check(call: Call) -> Answer:
    """Run or resume polling an alert-rules check inside a read-only sandbox (PRD-321 US-304)."""
    try:
        res = await execute_alert_rules_check(
            None,
            workspace_id=call.workspace_id,
            run_id=call.run_id,
            app_ref=str(call.inputs.get("app") or ""),
            commit=str(call.inputs.get("commit") or ""),
            is_fork=bool(call.inputs.get("is_fork", False)),
        )
    except AppCheckRunningError as exc:
        raise NotYet(str(exc)) from None
    return {k: v for k, v in res.items() if k != "config_fingerprint"}


async def do_merge_policy(call: Call) -> Answer:
    """Evaluate the three D6 workflow PR merge gates off the event loop."""
    res = await evaluate_merge_policy(call.workspace_id, str(call.inputs.get("app") or ""))
    await asyncio.to_thread(emit_scorecard_for_run_best_effort, call.workspace_id, call.run_id)
    return res


def _resolve_verified_round_commit(workspace_id: UUID, run_id: UUID) -> str:
    """Resolve the single verified commit SHA from completed ``v*-pass-*`` steps of ``run_id``."""
    db = SessionLocal()
    try:
        run = (
            db.query(WorkflowRun)
            .filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
            .first()
        )
        if run is None:
            raise CheckFailed("Workflow run not found while resolving verified commit.")
        record = run.record if isinstance(run.record, Mapping) else {}
        steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
        found: List[str] = []
        for sid in _VERIFIED_PASS_STEPS:
            entry = steps.get(sid)
            if not isinstance(entry, Mapping) or entry.get("state") != "done":
                continue
            ans = entry.get("answer") or entry.get("gave") or {}
            commit = str(ans.get("commit") or "").strip() if isinstance(ans, Mapping) else ""
            if commit:
                found.append(commit)
        distinct = {sha.lower(): sha for sha in found}
        if len(distinct) != 1:
            raise CheckFailed(
                f"Expected exactly 1 blind-verified commit across verification rounds, found {len(distinct)}."
            )
        only_sha = next(iter(distinct.values()))
        try:
            return validate_commit_sha(only_sha)
        except SandboxError as exc:
            raise CheckFailed(str(exc)) from None
    finally:
        db.close()


async def do_verified_head(call: Call) -> Answer:
    """Verify the live GitHub branch head still matches the exact blind-verified commit SHA."""
    _, owner, name = _split_repo(call.inputs.get("repo"))
    try:
        clean_branch = validate_branch_name(str(call.inputs.get("branch") or ""), field="branch")
    except AppYamlError as exc:
        raise CheckFailed(str(exc)) from None
    raw_expected = str(call.inputs.get("expected_commit") or "").strip()
    if raw_expected == _FROM_VERIFIED_ROUND:
        expected_sha = await asyncio.to_thread(_resolve_verified_round_commit, call.workspace_id, call.run_id)
    else:
        try:
            expected_sha = validate_commit_sha(raw_expected)
        except SandboxError as exc:
            raise CheckFailed(str(exc)) from None

    exists, live_sha = await _fetch_branch_head_raw(call.workspace_id, owner, name, clean_branch)
    if not exists:
        raise CheckFailed(f"Branch '{clean_branch}' does not exist on GitHub.")
    if live_sha.lower() != expected_sha.lower():
        raise CheckFailed(
            f"Branch head moved after blind verification (expected {expected_sha[:12]}, live {live_sha[:12]}); "
            "start a new run per PRD-321."
        )
    return {"commit": expected_sha, "branch": clean_branch, "exists": True}


def _is_ticket_to_merge_run(workspace_id: UUID, run_id: UUID) -> bool:
    db = SessionLocal()
    try:
        because = (
            db.query(WorkflowRun.because)
            .filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
            .scalar()
        )
        return isinstance(because, Mapping) and because.get("source") == _TICKET_TO_MERGE_SOURCE
    finally:
        db.close()


def _persist_run_authors(workspace_id: UUID, run_id: UUID, authors: List[str], pr_url: str) -> None:
    db = SessionLocal()
    try:
        run = (
            db.query(WorkflowRun)
            .filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id)
            .with_for_update()
            .first()
        )
        if run is None:
            return
        because = dict(run.because) if isinstance(run.because, Mapping) else {}
        because["authors"] = list(authors)
        if pr_url:
            because["pr_url"] = pr_url
        run.because = because
        db.commit()
    finally:
        db.close()


async def _refresh_ticket_run_authors(
    call: Call, repo: str, pull_number: int, raw_commit: Optional[str],
) -> None:
    """Populate authoritative PR & commit authors on ``run.because`` before approval cards open (§4.4)."""
    if not await asyncio.to_thread(_is_ticket_to_merge_run, call.workspace_id, call.run_id):
        return
    from services.pdlc.prove_pr import ProvePrError, fetch_pr_metadata

    try:
        meta = await fetch_pr_metadata(call.workspace_id, repo, pull_number)
    except ProvePrError as exc:
        raise CheckFailed(f"Could not verify pull request authors before approval: {exc}") from None
    if raw_commit and meta.commit.lower() != raw_commit.lower():
        raise CheckFailed(
            f"Pull request #{pull_number} head moved to {meta.commit[:12]} "
            f"(expected {raw_commit[:12]}) while verifying PR authorship."
        )
    await asyncio.to_thread(_persist_run_authors, call.workspace_id, call.run_id, list(meta.authors), meta.pr_url)


async def do_app_risk(call: Call) -> Answer:
    """Evaluate PR risk tier deterministically from diff, pinned commit, test counts, and sensitive paths."""
    raw_commit = str(call.inputs.get("commit") or "").strip() or None
    repo = str(call.inputs.get("repo") or "")
    pull_number = int(call.inputs["pull"])
    try:
        result = await evaluate_pr_risk(
            call.workspace_id,
            app_ref=str(call.inputs.get("app") or ""),
            repo=repo,
            pull_number=pull_number,
            commit=raw_commit,
            tests_run=call.inputs.get("tests_run"),
            check_outcome=call.inputs.get("check_outcome"),
        )
    except RiskEvaluationError as exc:
        raise CheckFailed(str(exc)) from None
    sec08 = result.pop("test_integrity", None)
    base_sha = result.pop("base_sha", None)
    await asyncio.to_thread(persist_run_sec08, call.workspace_id, call.run_id, base_sha, sec08)
    await _refresh_ticket_run_authors(call, repo, pull_number, raw_commit)
    # A run keeps its answer. One from before these were looked for doesn't name them, so no page says that they were.
    return {**result, "looked_for": "\n".join(sensitive_areas.LABELS)}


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
            "settings": "text",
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

APP_VERIFIED_BUILD = Check(
    spec=CheckSpec(
        takes={"app": "text", "commit": "text", "digest": "text"},
        gives={
            "verified": "yes/no",
            "mode": "text",
            "repository": "text",
            "commit": "text",
            "digest": "text",
            "image_ref": "text",
            "workflow_ref": "text",
            "issuer": "text",
            "why": "text",
        },
        changes=False,
    ),
    title="Verify cryptographic build provenance",
    says="Verify build provenance for {app} at commit {commit} ({digest})",
    do=do_verified_build,
    looks=True,
    timeout_seconds=60,
)

APP_ALERT_RULES_CHECK = Check(
    spec=CheckSpec(
        takes={"app": "text", "commit": "text", "is_fork": "yes/no"},
        gives={
            "outcome": {"one_of": list(ALL_ALERT_OUTCOMES)},
            "passed": "yes/no",
            "skipped": "yes/no",
            "commit": "text",
            "rules_checked": "number",
            "tests_run": "number",
            "runbook_found": "yes/no",
            "log": "text",
            "why": "text",
        },
        changes=False,
    ),
    title="Validate an app's alert rules",
    says="Validate alert rules for {app} at commit {commit}",
    do=do_alert_rules_check,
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
            "looked_for": "text",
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

PDLC_VERIFIED_HEAD = Check(
    spec=CheckSpec(
        takes={"repo": "text", "branch": "text", "expected_commit": "text"},
        gives={"commit": "text", "branch": "text", "exists": "yes/no"},
        changes=False,
    ),
    title="Verify branch head matches blind-verified commit",
    says="Verify branch {branch} in {repo} is still at commit {expected_commit}",
    do=do_verified_head,
    looks=True,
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

PDLC_RELEASE_CHANGE = Check(
    spec=CheckSpec(
        takes={
            "app": "text",
            "commit": "text",
            "digest": "text",
            "image_ref": "text",
            "source_run": "text",
        },
        gives={
            "release_id": "text",
            "change": "text",
            "digest": "text",
            "signed_by": "text",
            "status": "text",
        },
        changes=True,
        signed=True,
    ),
    title="Release a verified build via signed Executor change",
    says="Release verified build {digest} of {app} at commit {commit} once signed",
    do=do_release_change,
    already=already_release_change,
    take_back=take_back_release_change,
    permission=RELEASE_PERMISSION,
    timeout_seconds=60,
)

PDLC_DEPLOY_PREVIEW = Check(
    spec=CheckSpec(
        takes={
            "repo": "text",
            "commit": "text",
            "credential_id": "number",
            "channel_id": "text",
            "public_dir": "text",
            "expire_ttl": "text",
        },
        gives={
            "commit_sha": "text",
            "version_name": "text",
            "site_id": "text",
            "channel_id": "text",
            "preview_url": "text",
            "credential_id": "number",
            "content_manifest_sha256": "text",
        },
        changes=True,
    ),
    title="Deploy a commit-pinned preview to Firebase Hosting",
    says="Deploy {repo} at commit {commit} to preview channel {channel_id}",
    do=do_deploy_preview,
    already=already_deploy_preview,
    permission=DEPLOY_PERMISSION,
    timeout_seconds=180,
)

PDLC_PROMOTE_PREVIEW = Check(
    spec=CheckSpec(
        takes={
            "version_name": "text",
            "site_id": "text",
            "credential_id": "number",
            "commit_sha": "text",
            "preview_step_id": "text",
            "merge_step_id": "text",
            "approval_step_id": "text",
        },
        gives={
            "site_id": "text",
            "version_name": "text",
            "live_url": "text",
            "release_name": "text",
            "approval_grant_id": "number",
        },
        changes=True,
    ),
    title="Promote an approved preview version to live Firebase Hosting",
    says="Promote approved version {version_name} on site {site_id} to live",
    do=do_promote_preview,
    already=already_promote_preview,
    permission=DEPLOY_PERMISSION,
    timeout_seconds=60,
)

PDLC_COMMIT_SITE_DRAFT = Check(
    spec=CheckSpec(
        takes={
            "repo": "text",
            "branch": "text",
            "base": "text",
            "site_title": "text",
            "site_summary": "text",
            "public_dir": "text",
            "files_json": "text",
        },
        gives={"branch": "text", "commit_sha": "text", "files_committed": "text"},
        changes=True,
    ),
    title="Commit a static site draft to a task branch",
    says="Commit static site draft to {branch} in {repo}",
    do=do_commit_site_draft,
    already=already_commit_site_draft,
    permission=SITE_CHECK_PERMISSION,
    timeout_seconds=90,
)

PDLC_SITE_APPROVAL_MODE = Check(
    spec=CheckSpec(
        takes={},
        gives={
            "policy": {"one_of": list(PDLC_APPROVAL_POLICIES)},
            "active_members": "number",
            "org_lock": "text",
            "mode": {"one_of": ["solo", "independent"]},
            "approval_step_id": {"one_of": ["approve-live-solo", "approve-live-independent"]},
            "has_github_app": "yes/no",
        },
        changes=False,
    ),
    title="Evaluate runtime solo vs independent site approval posture",
    says="Evaluate runtime approval posture for site live deploy",
    do=do_site_approval_mode,
    looks=True,
    timeout_seconds=30,
)

PDLC_MERGE_SITE_PR = Check(
    spec=CheckSpec(
        takes={"repo": "text", "number": "number", "commit": "text", "into": "text"},
        gives={"merged_as": "text", "commit_sha": "text"},
        changes=True,
    ),
    title="Merge a zero-sandbox site pull request at a pinned commit",
    says="Merge site pull request {number} in {repo} into {into} at commit {commit}",
    do=do_merge_site_pr,
    already=already_merge_site_pr,
    permission=SITE_CHECK_PERMISSION,
    timeout_seconds=60,
)

PDLC_LOAD_LIVING_SPEC = Check(
    spec=CheckSpec(
        takes={},
        optional_takes={"deliverable_id": "text"},
        gives={
            "has_spec": "yes/no", "ok": "yes/no", "deliverable_id": "text", "spec_id": "text",
            "version": "number", "digest_sha256": "text", "ceremony_tier": "text", "risk_tier": "text",
            "acceptance-criteria": "text", "plan": "text", "verifier_checklist": "text",
            "rubric_markdown": "text", "spec_markdown": "text",
        },
        changes=False,
    ),
    title="Load and verify a workspace Living Spec Deliverable",
    says="Load and verify living spec {deliverable_id}",
    do=do_load_living_spec,
    looks=True,
    timeout_seconds=30,
)

PDLC_COMPILE_CONTEXT_PACKET = Check(
    spec=CheckSpec(
        takes={"spec_text": "text", "touched_files": "text", "base_ref": "text"},
        optional_takes={"files_json": "text", "focus_terms": "text", "token_budget": "number"},
        gives={
            "rendered": "text",
            "packet_sha256": "text",
            "total_tokens": "number",
            "token_budget": "number",
            "context_manifest_json": "text",
        },
        changes=False,
    ),
    title="Compile a hard-budgeted Context Packet",
    says="Compile context packet for {base_ref}",
    do=do_compile_context_packet,
    looks=True,
    timeout_seconds=60,
)

PDLC_RUN_PR_REVIEW = Check(
    spec=CheckSpec(
        takes={"repo": "text", "pull": "number", "head_sha": "text"},
        gives={"review_run_id": "text", "attestation_event_id": "text", "head_sha": "text", "blocking": "yes/no", "skipped": "yes/no"},
        changes=False,
    ),
    title="Run or link final-head PR review attestation",
    says="Link PRD-323 review attestation for {repo}#{pull} at {head_sha}",
    do=do_run_pr_review,
    looks=True,
    timeout_seconds=60,
)
