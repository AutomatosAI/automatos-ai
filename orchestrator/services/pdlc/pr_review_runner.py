"""PRD-323: Built-in ``review-pull-request`` workflow lifecycle helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.native_gitlab import GitLabConfigError, validate_gitlab_project_path
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.pr_review_bot import ReviewFinding, parse_review_findings
from services.pdlc.prove_pr import ProvePrError, WorkflowConfirmationRequiredError
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine import confirm, people, start, store
from services.workflow_engine.checks import checks_to_read

REVIEW_PR_WORKFLOW_NAME = "review-pull-request"
REVIEW_MR_WORKFLOW_NAME = "review-merge-request"
_REVIEW_WORKFLOW_NAMES = (REVIEW_PR_WORKFLOW_NAME, REVIEW_MR_WORKFLOW_NAME)
_WORKFLOW_FILE = Path(__file__).with_name("review-pull-request.yaml")
_MR_WORKFLOW_FILE = Path(__file__).with_name("review-merge-request.yaml")


class ReviewRunnerError(ProvePrError):
    """Raised when a ``review-pull-request`` workflow cannot be ensured or started."""


def review_pr_workflow_yaml(forge: str = "github") -> str:
    """Return the bundled ``review-pull-request.yaml`` (GitHub) or ``review-merge-request.yaml`` (GitLab)."""
    return _MR_WORKFLOW_FILE.read_text(encoding="utf-8") if forge == "gitlab" else _WORKFLOW_FILE.read_text(encoding="utf-8")


def _workflow_name_for_forge(forge: str) -> str:
    clean = (forge or "github").strip().lower()
    if clean == "gitlab":
        return REVIEW_MR_WORKFLOW_NAME
    if clean == "github":
        return REVIEW_PR_WORKFLOW_NAME
    raise ReviewRunnerError(f"Unsupported forge '{forge}'; expected 'github' or 'gitlab'.")


def _review_workflow_definition(
    db: Session, workspace_id: UUID, *, workflow_name: str = REVIEW_PR_WORKFLOW_NAME,
) -> Optional[WorkflowDefinition]:
    return (
        db.query(WorkflowDefinition)
        .filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == workflow_name,
            WorkflowDefinition.archived_at.is_(None),
        )
        .first()
    )


def _create_review_workflow(
    db: Session, workspace_id: UUID, *, saved_by: int, forge: str = "github",
) -> Tuple[Optional[WorkflowDefinition], bool]:
    wf_name = _workflow_name_for_forge(forge)
    try:
        with db.begin_nested():
            saved = store.create(
                db,
                workspace_id,
                review_pr_workflow_yaml(forge),
                saved_by=saved_by,
                note=f"Built-in Sovereign PR Review Bot workflow ({forge})",
            )
    except store.NameTaken:
        existing = (
            _review_workflow_definition(db, workspace_id)
            if wf_name == REVIEW_PR_WORKFLOW_NAME
            else _review_workflow_definition(db, workspace_id, workflow_name=wf_name)
        )
        if existing is not None:
            return existing, False
        raise ReviewRunnerError(
            f"The '{wf_name}' workflow is archived in this workspace. "
            "Restore it on the Workflows page first."
        ) from None
    except IntegrityError:
        return None, False
    return store.definition(db, workspace_id, saved.definition_id), True


def ensure_review_workflow(
    db: Session, workspace_id: UUID, *, saved_by: int, forge: str = "github", _retrying: bool = False,
) -> WorkflowDefinition:
    """Ensure ``review-pull-request`` (or ``review-merge-request`` for GitLab) exists and is runnable.

    Auto-confirms ONLY on a fresh seed when ``confirm.is_alone`` holds; otherwise raises
    ``WorkflowConfirmationRequiredError`` so a second person must confirm it first.
    """
    wf_name = _workflow_name_for_forge(forge)
    found = (
        _review_workflow_definition(db, workspace_id)
        if wf_name == REVIEW_PR_WORKFLOW_NAME
        else _review_workflow_definition(db, workspace_id, workflow_name=wf_name)
    )
    just_created = False
    if found is None:
        created, just_created = _create_review_workflow(db, workspace_id, saved_by=saved_by, forge=forge)
        if created is None:
            if not _retrying:
                return ensure_review_workflow(db, workspace_id, saved_by=saved_by, forge=forge, _retrying=True)
            raise ReviewRunnerError(f"Could not create the '{wf_name}' workflow concurrently.")
        found = created
    saved = store.version(db, found)

    checks = checks_to_read(db, workspace_id)
    if store.may_run(db, found, checks) is not None:
        return found

    if confirm.waits(saved, store.body_of(saved), checks):
        members = people.members_of(db, workspace_id)
        if just_created and confirm.is_alone(members, saved_by):
            store.let_run(db, workspace_id, found.id, saved.version, saved_by)
            return found
        raise WorkflowConfirmationRequiredError(
            f"The '{wf_name}' workflow requires a second person to confirm version "
            f"{saved.version} before runs can start.",
            definition_id=found.id,
            version=saved.version,
        )
    return found


def _validate_review_inputs(
    repo: str, pull: int, commit: str, branch: str, *, forge: str = "github",
) -> Tuple[str, int, str, str]:
    try:
        clean_repo = (
            validate_gitlab_project_path(str(repo or ""))
            if forge == "gitlab"
            else validate_repo_slug(str(repo or ""))
        )
    except (GitGrantError, GitLabConfigError) as exc:
        raise ReviewRunnerError(str(exc)) from None
    if isinstance(pull, bool) or not isinstance(pull, int) or pull < 1:
        raise ReviewRunnerError("Pull request number must be a positive integer.")
    try:
        clean_commit = validate_commit_sha(str(commit or ""))
    except SandboxError as exc:
        raise ReviewRunnerError(str(exc)) from None
    try:
        clean_branch = validate_branch_name(str(branch or "").strip(), field="branch")
    except AppYamlError as exc:
        raise ReviewRunnerError(str(exc)) from None
    return clean_repo, pull, clean_commit, clean_branch


def start_pr_review(
    db: Session,
    workspace_id: UUID,
    *,
    repo: str,
    pull: int,
    commit: str,
    branch: str,
    started_by: int,
    created_by: str,
    forge: str = "github",
    spec_rubric: str = "",
    spec_deliverable_id: str = "",
) -> WorkflowRun:
    """Validate inputs, ensure the forge review workflow is runnable, and start a review run."""
    clean_forge = (forge or "github").strip().lower()
    _workflow_name_for_forge(clean_forge)
    clean_repo, pull_num, clean_commit, clean_branch = _validate_review_inputs(
        repo, pull, commit, branch, forge=clean_forge,
    )
    defn = ensure_review_workflow(db, workspace_id, saved_by=started_by, forge=clean_forge)
    facts = {"repo": clean_repo, "pull": pull_num, "commit": clean_commit, "branch": clean_branch}
    run = start.start(db, workspace_id, defn.id, facts, start.Starter(person=started_by, created_by=created_by))
    clean_rubric = str(spec_rubric or "").strip()
    clean_spec_id = str(spec_deliverable_id or "").strip()
    if clean_rubric or clean_spec_id:
        record = dict(run.record) if isinstance(run.record, dict) else {}
        if clean_rubric:
            record["spec_rubric"] = clean_rubric
        if clean_spec_id:
            record["spec_deliverable_id"] = clean_spec_id
        run.record = record
    return run


def _step_answer(run: WorkflowRun, step_id: str) -> Mapping[str, Any]:
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    entry = steps.get(step_id)
    if not isinstance(entry, Mapping):
        return {}
    for key in ("gave", "answer", "so_far"):
        val = entry.get(key)
        if isinstance(val, Mapping) and val:
            return val
    return {}


def _coerce_bool(raw: Any) -> Optional[bool]:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0"):
            return False
    return None


def _coerce_int(raw: Any) -> int:
    if isinstance(raw, bool) or raw is None:
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _safe_parse_findings(raw_json: Any) -> Tuple[str, List[ReviewFinding]]:
    if not raw_json or not isinstance(raw_json, str):
        return "", []
    try:
        return parse_review_findings(raw_json)
    except (ValueError, TypeError, OverflowError):
        return "", []


def _optional_str(raw: Any) -> Optional[str]:
    text = str(raw or "").strip()
    return text or None


def project_review_run(
    run: WorkflowRun, *, include_findings: bool = False, forge: Optional[str] = None,
) -> Dict[str, Any]:
    """Project one ``review-pull-request`` / ``review-merge-request`` WorkflowRun into the API shape."""
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    review_ans = _step_answer(run, "review")
    post_ans = _step_answer(run, "post-review")
    check_ans = _step_answer(run, "review-check")

    parsed_summary, findings = _safe_parse_findings(review_ans.get("findings-json"))
    summary = _optional_str(review_ans.get("summary")) or _optional_str(parsed_summary)
    raw_pull = facts.get("pull")
    pull_num = _coerce_int(raw_pull) if raw_pull is not None else None
    resolved_forge = forge or _optional_str(facts.get("forge")) or "github"

    projected: Dict[str, Any] = {
        "run_id": str(run.id),
        "forge": resolved_forge,
        "state": run.state,
        "outcome": run.outcome,
        "repo": _optional_str(facts.get("repo")),
        "pull": pull_num,
        "commit": _optional_str(facts.get("commit")),
        "branch": _optional_str(facts.get("branch")),
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "ended_at": run.ended_at.isoformat() if run.ended_at else None,
        "summary": summary or "",
        "blocking": _coerce_bool(review_ans.get("blocking")) is True,
        "inline_count": _coerce_int(post_ans.get("inline_count")),
        "demoted_count": _coerce_int(post_ans.get("demoted_count")),
        "resolved_stale_count": _coerce_int(post_ans.get("resolved_stale_count")),
        "findings_count": len(findings),
        "review_url": _optional_str(post_ans.get("html_url")),
        "check_url": _optional_str(check_ans.get("html_url")),
        "event": _optional_str(post_ans.get("event")) or "",
        "attestation_event_id": _optional_str(post_ans.get("attestation_event_id")),
        "diff_sha256": _optional_str(post_ans.get("diff_sha256")),
    }
    if include_findings:
        projected["findings"] = [f.to_dict() for f in findings]
    return projected


def compute_review_metrics(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate PR review run metrics including inline anchor rate (None when no comments)."""
    total_inline = sum(_coerce_int(it.get("inline_count")) for it in items)
    total_demoted = sum(_coerce_int(it.get("demoted_count")) for it in items)
    denom = total_inline + total_demoted
    return {
        "total_reviews": len(items),
        "completed_reviews": sum(1 for it in items if it.get("state") == "finished"),
        "blocking_reviews": sum(1 for it in items if it.get("blocking") is True),
        "total_inline_comments": total_inline,
        "total_demoted_comments": total_demoted,
        "inline_anchor_rate": round(total_inline / denom, 4) if denom > 0 else None,
        "total_resolved_stale": sum(_coerce_int(it.get("resolved_stale_count")) for it in items),
    }


def _review_definition_forges(db: Session, workspace_id: UUID) -> Dict[UUID, str]:
    return {
        row.id: ("gitlab" if row.name == REVIEW_MR_WORKFLOW_NAME else "github")
        for row in db.query(WorkflowDefinition.id, WorkflowDefinition.name).filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name.in_(_REVIEW_WORKFLOW_NAMES),
        )
    }


def list_review_runs(
    db: Session, workspace_id: UUID, *, limit: int = 25, repo: Optional[str] = None,
) -> Dict[str, Any]:
    """List workspace-scoped PR/MR review runs newest-first with aggregate metrics."""
    defn_forges = _review_definition_forges(db, workspace_id)
    if not defn_forges:
        return {"runs": [], "metrics": compute_review_metrics(())}
    query = db.query(WorkflowRun).filter(
        WorkflowRun.workspace_id == workspace_id,
        WorkflowRun.definition_id.in_(list(defn_forges.keys())),
    )
    if repo:
        query = query.filter(func.lower(WorkflowRun.facts["repo"].astext) == repo.strip().lower())
    rows = query.order_by(WorkflowRun.started_at.desc(), WorkflowRun.id.desc()).limit(limit).all()
    runs = [project_review_run(r, forge=defn_forges.get(r.definition_id, "github")) for r in rows]
    return {"runs": runs, "metrics": compute_review_metrics(runs)}


def get_review_run(db: Session, workspace_id: UUID, run_id: UUID) -> Optional[Dict[str, Any]]:
    """Fetch one workspace-scoped PR/MR review run including parsed findings."""
    defn_forges = _review_definition_forges(db, workspace_id)
    if not defn_forges:
        return None
    run = (
        db.query(WorkflowRun)
        .filter(
            WorkflowRun.id == run_id,
            WorkflowRun.workspace_id == workspace_id,
            WorkflowRun.definition_id.in_(list(defn_forges.keys())),
        )
        .first()
    )
    if run is None:
        return None
    return project_review_run(run, include_findings=True, forge=defn_forges.get(run.definition_id, "github"))
