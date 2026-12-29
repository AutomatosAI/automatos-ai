"""PRD-323: Built-in ``review-pull-request`` workflow lifecycle helper."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from services.git_proxy.grants import GitGrantError, validate_repo_slug
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.prove_pr import ProvePrError, WorkflowConfirmationRequiredError
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.workflow_engine import confirm, people, start, store
from services.workflow_engine.checks import checks_to_read

REVIEW_PR_WORKFLOW_NAME = "review-pull-request"
_WORKFLOW_FILE = Path(__file__).with_name("review-pull-request.yaml")


class ReviewRunnerError(ProvePrError):
    """Raised when a ``review-pull-request`` workflow cannot be ensured or started."""


def review_pr_workflow_yaml() -> str:
    """Return the bundled ``review-pull-request.yaml`` workflow source."""
    return _WORKFLOW_FILE.read_text(encoding="utf-8")


def _review_workflow_definition(db: Session, workspace_id: UUID) -> Optional[WorkflowDefinition]:
    return (
        db.query(WorkflowDefinition)
        .filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == REVIEW_PR_WORKFLOW_NAME,
            WorkflowDefinition.archived_at.is_(None),
        )
        .first()
    )


def _create_review_workflow(
    db: Session, workspace_id: UUID, *, saved_by: int,
) -> Tuple[Optional[WorkflowDefinition], bool]:
    try:
        saved = store.create(
            db,
            workspace_id,
            review_pr_workflow_yaml(),
            saved_by=saved_by,
            note="Built-in Sovereign PR Review Bot workflow",
        )
    except store.NameTaken:
        existing = _review_workflow_definition(db, workspace_id)
        if existing is not None:
            return existing, False
        raise ReviewRunnerError(
            "The 'review-pull-request' workflow is archived in this workspace. "
            "Restore it on the Workflows page first."
        ) from None
    except IntegrityError:
        db.rollback()
        return None, False
    return store.definition(db, workspace_id, saved.definition_id), True


def ensure_review_workflow(
    db: Session, workspace_id: UUID, *, saved_by: int, _retrying: bool = False,
) -> WorkflowDefinition:
    """Ensure ``review-pull-request`` exists and is runnable.

    Auto-confirms ONLY on a fresh seed when ``confirm.is_alone`` holds; otherwise raises
    ``WorkflowConfirmationRequiredError`` so a second person must confirm it first.
    """
    found = _review_workflow_definition(db, workspace_id)
    just_created = False
    if found is None:
        created, just_created = _create_review_workflow(db, workspace_id, saved_by=saved_by)
        if created is None:
            if not _retrying:
                return ensure_review_workflow(db, workspace_id, saved_by=saved_by, _retrying=True)
            raise ReviewRunnerError("Could not create the 'review-pull-request' workflow concurrently.")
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
            f"The '{REVIEW_PR_WORKFLOW_NAME}' workflow requires a second person to confirm version "
            f"{saved.version} before runs can start.",
            definition_id=found.id,
            version=saved.version,
        )
    return found


def _validate_review_inputs(repo: str, pull: int, commit: str, branch: str) -> Tuple[str, int, str, str]:
    try:
        clean_repo = validate_repo_slug(str(repo or ""))
    except GitGrantError as exc:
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
) -> WorkflowRun:
    """Validate inputs, ensure ``review-pull-request`` is runnable, and start a review run."""
    clean_repo, pull_num, clean_commit, clean_branch = _validate_review_inputs(repo, pull, commit, branch)
    defn = ensure_review_workflow(db, workspace_id, saved_by=started_by)
    facts = {"repo": clean_repo, "pull": pull_num, "commit": clean_commit, "branch": clean_branch}
    return start.start(db, workspace_id, defn.id, facts, start.Starter(person=started_by, created_by=created_by))
