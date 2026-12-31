"""Sending a change back: one comment on its pull request, and a no on the approval that waits.

The comment is written while no database session is open, so the run is marked first (``SENDING``), and a second call at the same
time is told to wait. The mark runs out by itself if the server stops half-way. The row in the audit log is what says that a
version was sent back, and it is written only when GitHub has taken the comment."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, NamedTuple, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from core.workspaces.audit import AuditService
from services.pdlc import plain_checks
from services.pdlc.change_facts import SENT_BACK_ACTION, facts_in, pull_of
from services.pdlc.change_proof import PDLC_WORKFLOW_NAMES
from services.pdlc.change_words import Told, Viewer, failed_tests, key_of, sent_back_rows, told
from services.pdlc.plain_words import APPROVAL
from services.workflow_engine import answers
from services.workflow_engine.marks import resource

logger = logging.getLogger(__name__)

SENDING = "sending_back"
MARK_LASTS = timedelta(minutes=2)
MAX_NOTE = 1000
CLOSED = "It is closed on GitHub, so there is nothing to send back."
WAIT = "It is being sent back right now. Look again in a moment."


class NoChange(LookupError):
    """This workspace has no such change."""


class CannotSendBack(ValueError):
    """It may not be sent back. The message says why, to the person who asked."""


class Target(NamedTuple):
    repository: str
    number: int


class Letter(NamedTuple):
    """What goes to GitHub. ``body`` None: this version was sent back before, and nothing is written."""

    body: Optional[str]
    to: Optional[str] = None


def _run(db: Session, workspace_id: UUID, run_id: UUID, *, lock: bool = False) -> WorkflowRun:
    query = db.query(WorkflowRun).join(WorkflowDefinition, WorkflowRun.definition_id == WorkflowDefinition.id).filter(
        WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id, WorkflowDefinition.name.in_(PDLC_WORKFLOW_NAMES))
    run = (query.populate_existing().with_for_update(of=WorkflowRun) if lock else query).first()
    if run is None:
        raise NoChange("There is no such change here.")
    return run


def target(db: Session, workspace_id: UUID, run_id: UUID, viewer: Viewer) -> Optional[Target]:
    """The pull request to write on, or None when this version was sent back before. Refused before GitHub is asked."""
    run = _run(db, workspace_id, run_id)
    if _is_sent(db, run):
        return None
    _allowed(told(db, workspace_id, [run], viewer)[0])
    return Target(str(facts_in(run)["repo"]), int(pull_of(run) or 0))


def _is_sent(db: Session, run: WorkflowRun) -> bool:
    key = key_of(run)
    return key is not None and key in sent_back_rows(db, run.workspace_id, {key})


def _allowed(one: Told) -> Dict[str, Any]:
    back = plain_checks.send_back(one.facts, one.reader, one.said, failed_tests(one.run))
    if not back["may"]:
        raise CannotSendBack(back["why_not"])
    return back


def _is_marked(run: WorkflowRun, now: datetime) -> bool:
    until = (run.record or {}).get(SENDING)
    return bool(until) and datetime.fromisoformat(str(until)) > now


def begin(db: Session, workspace_id: UUID, run_id: UUID, viewer: Viewer, note: Optional[str], latest: Optional[str]) -> Letter:
    """Mark the run, and give what to write. The caller commits."""
    now = datetime.now(timezone.utc)
    run = _run(db, workspace_id, run_id, lock=True)
    if _is_sent(db, run):
        return Letter(None)
    if _is_marked(run, now):
        raise CannotSendBack(WAIT)
    one = told(db, workspace_id, [run], viewer, latest={run.id: latest})[0]
    back = _allowed(one)
    run.record = {**(run.record or {}), SENDING: (now + MARK_LASTS).isoformat()}
    return Letter(plain_checks.comment(one.facts, failed_tests(run), note), back["to"])


def _unmarked(run: WorkflowRun) -> None:
    run.record = {name: value for name, value in (run.record or {}).items() if name != SENDING}


def give_up(db: Session, workspace_id: UUID, run_id: UUID) -> None:
    """GitHub did not take it: nothing is left behind. The caller commits."""
    _unmarked(_run(db, workspace_id, run_id, lock=True))


def finish(db: Session, workspace_id: UUID, run_id: UUID, viewer: Viewer, letter: Letter, *, url: str, has_note: bool) -> None:
    """Note that it was sent. The caller commits."""
    run = _run(db, workspace_id, run_id, lock=True)
    _unmarked(run)
    AuditService(db).add(workspace_id, viewer.person, SENT_BACK_ACTION, **resource(run), details={
        "change": key_of(run), "to": letter.to, "comment_url": url, "has_note": has_note})


def say_no(db: Session, workspace_id: UUID, run_id: UUID, viewer: Viewer, to: Optional[str]) -> None:
    """Say no on the approval that waits, if this person may. The caller commits, apart from ``finish``: the comment is on GitHub
    already, so that is noted whatever happens here."""
    run = _run(db, workspace_id, run_id)
    one = told(db, run.workspace_id, [run], viewer)[0]
    card = one.reader.card
    if viewer.person is None or card is None or card.no is not None or one.facts.stage != APPROVAL:
        return
    try:
        answers.answer(db, run.workspace_id, card.id, viewer.person, answers.NO, run_id=run.id, reason=" ".join(("Sent back", *(["to", to] if to else ()))))
    except (answers.NotYours, answers.CannotAnswer, answers.NoCard) as problem:
        logger.info("[pdlc] run %s was sent back, and its approval stays open: %s", run.id, problem)


__all__ = ["CLOSED", "CannotSendBack", "Letter", "MAX_NOTE", "NoChange", "Target", "begin", "finish", "give_up", "say_no", "target"]
