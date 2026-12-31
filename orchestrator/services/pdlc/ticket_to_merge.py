"""PRD-321 Wave 2C (US-201, US-203, US-204, US-205): Built-in ``Take a ticket to a merge`` workflow and starter.

Strictly DAG (no loops, §4.6) with explicit unrolled rounds obeying Rule 8 (max 2 check rounds,
max 3 review rounds), Rule 9 (stopping is a good answer), Rule 10 (fenced untrusted inputs),
US-201 (human agrees to acceptance criteria before any code is written), US-203 (blind second-agent
verification that never sees the coder's explanation), D5 (rootless container build), and D6
(safe merge gated by ``pdlc.merge-policy``).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple
from uuid import UUID, uuid4

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.models.core import BoardTask
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from core.workspaces.audit import AuditService
from services.git_proxy.grants import GitGrantError, validate_exact_branch
from services.pdlc.app_yaml import AppYamlError, validate_branch_name
from services.pdlc.prove_pr import (
    ProvePrError,
    WorkflowConfirmationRequiredError,
    is_pdlc_enabled,
)
from services.ticket_numbers import ticket_number
from services.workflow_engine import confirm, people, start, store
from services.workflow_engine.checks import checks_to_read
from services.workflow_engine.marks import resource

TICKET_TO_MERGE_NAME = "take-ticket-to-merge"
TICKET_TO_MERGE_TITLE = "Take a ticket to a merge"
TICKET_TO_MERGE_SOURCE = "pdlc_ticket_to_merge"
CODER_AGENT_NAME = "Coder"
VERIFIER_AGENT_NAME = "Verifier"

TICKET_TO_MERGE_WORKFLOW_YAML = Path(__file__).with_name("take-ticket-to-merge.yaml").read_text(encoding="utf-8")


class TicketToMergeError(ProvePrError):
    """Raised when a ticket-to-merge run cannot be validated or started."""


def _ticket_to_merge_definition(db: Session, workspace_id: UUID) -> Optional[WorkflowDefinition]:
    return (
        db.query(WorkflowDefinition)
        .filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == TICKET_TO_MERGE_NAME,
            WorkflowDefinition.archived_at.is_(None),
        )
        .first()
    )


def ensure_ticket_to_merge_workflow(
    db: Session, workspace_id: UUID, *, saved_by: int, _retrying: bool = False,
) -> Tuple[WorkflowDefinition, bool]:
    """Ensure ``take-ticket-to-merge`` exists; auto-confirm ONLY on fresh seed when ``confirm.is_alone`` holds."""
    found = _ticket_to_merge_definition(db, workspace_id)
    just_created = False
    if found is None:
        try:
            saved = store.create(
                db,
                workspace_id,
                TICKET_TO_MERGE_WORKFLOW_YAML,
                saved_by=saved_by,
                note="Built-in PDLC Take a ticket to a merge workflow",
            )
        except store.NameTaken:
            raise TicketToMergeError(
                "The 'Take a ticket to a merge' workflow is archived in this workspace. "
                "Restore it on the Workflows page first."
            ) from None
        except IntegrityError:
            db.rollback()
            if not _retrying:
                return ensure_ticket_to_merge_workflow(db, workspace_id, saved_by=saved_by, _retrying=True)
            raise
        found = store.definition(db, workspace_id, saved.definition_id)
        just_created = True
    else:
        saved = store.version(db, found)

    checks = checks_to_read(db, workspace_id)
    if store.may_run(db, found, checks) is not None:
        return found, False

    if confirm.waits(saved, store.body_of(saved), checks):
        members = people.members_of(db, workspace_id)
        if just_created and confirm.is_alone(members, saved_by):
            store.let_run(db, workspace_id, found.id, saved.version, saved_by)
            return found, False
        return found, True
    return found, False


def resolve_workspace_ticket(db: Session, workspace_id: UUID, ticket_id: int) -> Optional[BoardTask]:
    """Resolve a workspace-scoped ``BoardTask`` by board ``workspace_seq`` first (F241), then DB id."""
    by_seq = (
        db.query(BoardTask)
        .filter(BoardTask.workspace_id == workspace_id, BoardTask.workspace_seq == ticket_id)
        .first()
    )
    if by_seq is not None:
        return by_seq
    return (
        db.query(BoardTask)
        .filter(BoardTask.workspace_id == workspace_id, BoardTask.id == ticket_id)
        .first()
    )


def make_ticket_branch_name(ticket_id: int, *, run_short: Optional[str] = None) -> str:
    """Build and validate a deterministic ``automatos/task-<ticket>-<run_short>`` branch name."""
    suffix = (run_short or uuid4().hex[:8]).strip().lower()
    candidate = f"automatos/task-{int(ticket_id)}-{suffix}"
    try:
        return validate_exact_branch(candidate)
    except GitGrantError as exc:
        raise TicketToMergeError(f"Could not construct safe task branch name: {exc}") from None


def _validate_start_inputs(workspace_id: UUID, app: PdlcApp, ticket: BoardTask) -> Tuple[str, int]:
    if app.workspace_id != workspace_id:
        raise TicketToMergeError("PDLC app does not belong to this workspace.")
    if ticket.workspace_id != workspace_id:
        raise TicketToMergeError("Ticket does not belong to this workspace.")
    if not (app.check_command or "").strip():
        raise TicketToMergeError(
            f"App '{app.name}' has no command that runs its tests. Add one on the app's own page under Apps first."
        )
    try:
        base = validate_branch_name(str(app.default_branch or "main").strip(), field="base")
    except AppYamlError as exc:
        raise TicketToMergeError(f"App '{app.name}' has an invalid default_branch: {exc}") from None
    if ticket.workspace_seq is None:
        raise TicketToMergeError(
            f"Ticket {ticket.id} has no workspace ticket number and cannot be addressed by workflow checks."
        )
    return base, int(ticket.workspace_seq)


def _record_ticket_started_audit(
    db: Session,
    workspace_id: UUID,
    actor_id: int,
    run: WorkflowRun,
    app: PdlcApp,
    ticket: BoardTask,
    *,
    branch: str,
    base: str,
    ticket_label: str,
) -> None:
    AuditService(db).add(
        workspace_id,
        actor_id,
        "pdlc_change:ticket_started",
        **resource(run),
        details={
            "run_id": str(run.id),
            "app_id": str(app.id),
            "app_name": app.name,
            "repo": app.repository,
            "ticket_id": int(ticket.id),
            "ticket_seq": int(ticket.workspace_seq),
            "ticket_number": ticket_label,
            "branch": branch,
            "base": base,
        },
    )


def _attach_spec_reference(run: WorkflowRun, because: dict, spec_deliverable_id: Optional[str]) -> None:
    clean_spec_id = str(spec_deliverable_id or "").strip()
    if not clean_spec_id:
        return
    because["spec_deliverable_id"] = clean_spec_id
    record = dict(run.record) if isinstance(run.record, dict) else {}
    record["spec_deliverable_id"] = clean_spec_id
    run.record = record


def start_ticket_to_merge_run(
    db: Session,
    workspace_id: UUID,
    *,
    actor_id: int,
    created_by: str,
    app: PdlcApp,
    ticket: BoardTask,
    authors: Optional[List[str]] = None,
    spec_deliverable_id: Optional[str] = None,
) -> WorkflowRun:
    """Start a ``take-ticket-to-merge`` workflow run and record ``pdlc_change:ticket_started`` audit row."""
    base, ticket_seq = _validate_start_inputs(workspace_id, app, ticket)
    if not is_pdlc_enabled(db, workspace_id):
        raise TicketToMergeError("PDLC is not enabled for this workspace.")
    branch = make_ticket_branch_name(ticket.id)

    defn, waits_confirmation = ensure_ticket_to_merge_workflow(db, workspace_id, saved_by=actor_id)
    if waits_confirmation:
        raise WorkflowConfirmationRequiredError(
            "The 'Take a ticket to a merge' workflow requires a second person to confirm version "
            f"{defn.latest_version} before runs can start.",
            definition_id=defn.id,
            version=defn.latest_version,
        )

    facts = {"ticket": ticket_seq, "app": str(app.id), "repo": str(app.repository), "branch": branch, "base": base}
    run = start.start(db, workspace_id, defn.id, facts, start.Starter(person=actor_id, created_by=created_by))
    label = ticket_number(db, ticket) or f"#{ticket_seq}"
    because = {
        "source": TICKET_TO_MERGE_SOURCE, "ticket_id": int(ticket.id), "ticket_seq": ticket_seq,
        "ticket_number": label, "app_id": str(app.id), "branch": branch, "base": base,
        "authors": list(authors or []),
    }
    _attach_spec_reference(run, because, spec_deliverable_id)
    run.because = because
    _record_ticket_started_audit(
        db, workspace_id, actor_id, run, app, ticket, branch=branch, base=base, ticket_label=label,
    )
    db.flush()
    return run
