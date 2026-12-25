"""PRD-320 US-201: a proposed file is kept as a draft against the version it changes. Auto and people both make drafts. Only a
person makes a version of one: ``save`` counts from a person, which the routes check, and no tool calls it.

A draft's file never changes. Another try is another draft, which replaces the first, so what a person saves is what they read.
Nothing here commits."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Optional
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session, defer

from config import config
from core.models.workflow_definitions import (
    DRAFT_OPEN, DRAFT_REPLACED, DRAFT_SAVED, DRAFT_THROWN_AWAY, WorkflowDefinition, WorkflowDraft, WorkflowVersion,
)
from services.workflow_engine import store
from services.workflow_engine.checks import checks_here
from services.workflow_engine.format import BadWorkflow, parse

MOST_OPEN = 200


class NoDraft(LookupError):
    """This workspace has no such draft."""


class DraftClosed(ValueError):
    """It was saved, thrown away or replaced."""


class NothingNew(ValueError):
    """The file is the same as the version that it would change."""


_CLOSED = {DRAFT_SAVED: "This draft was saved as version {version}.", DRAFT_THROWN_AWAY: "This draft was thrown away.",
           DRAFT_REPLACED: "There is a newer draft in place of this one."}


def make(
    db: Session, workspace_id: UUID, source: str, *, made_for: Optional[int], by_auto: bool, definition_id: Optional[UUID] = None,
    based_on: Optional[int] = None, note: Optional[str] = None, replaces: Optional[UUID] = None,
) -> WorkflowDraft:
    """Keep ``source``, once it is a good file. ``BadWorkflow`` has the line and the reason, for whoever wrote it."""
    parsed = parse(source, checks_here(db, workspace_id))
    before = _open(db, workspace_id, replaces) if replaces is not None else None
    if before is not None:
        definition_id, based_on = before.definition_id, before.based_on
    store.refuse_if_kept_elsewhere(db, workspace_id, store.definition(db, workspace_id, definition_id) if definition_id else None)
    if definition_id is None:
        store.name_is_free(db, workspace_id, parsed.body["name"])
        based_on = None
    else:
        found = store.definition(db, workspace_id, definition_id)
        based_on = based_on or found.latest_version
        _can_become_the_next(db, found, based_on, parsed.body["name"], parsed.digest)
    if before is not None and before.source == source:
        return before
    by_auto = by_auto or (before is not None and before.by_auto)  # a person who corrects a value did not write the rest
    draft = WorkflowDraft(workspace_id=workspace_id, definition_id=definition_id, based_on=based_on, title=parsed.body["title"],
                          source=source, note=note, by_auto=by_auto, made_for=made_for, state=DRAFT_OPEN,
                          writers=_writers(before, made_for))
    db.add(draft)
    db.flush()
    if before is not None:
        _close(before, DRAFT_REPLACED)
        before.replaced_by = draft.id
        db.flush()  # else the clean-up would still see it as open since it was made
    _tidy(db, workspace_id)
    db.flush()
    return draft


def _writers(before: Optional[WorkflowDraft], made_for: Optional[int]) -> List[int]:
    """Whoever wrote part of it. Someone who only changes a word in another person's draft does not take their place."""
    return sorted({*(before.writers if before is not None else ()), *([made_for] if made_for is not None else ())})


def _can_become_the_next(db: Session, found: WorkflowDefinition, based_on: int, name: str, digest: str) -> None:
    if name != found.name:
        raise BadWorkflow(f"this workflow is called {found.name}. A file with another name is another workflow", 1)
    if based_on != found.latest_version:
        raise store.OutOfDate(f"This changes version {based_on}, and version {found.latest_version} is there now. Start from that one.")
    if store.version(db, found).digest == digest:
        raise NothingNew(f"This is the same as version {based_on}, so there is nothing to save.")


def draft(db: Session, workspace_id: UUID, draft_id: UUID) -> WorkflowDraft:
    found = db.query(WorkflowDraft).filter(WorkflowDraft.id == draft_id, WorkflowDraft.workspace_id == workspace_id).first()
    if found is None:
        raise NoDraft("There is no such draft here.")
    return found


def drafts(db: Session, workspace_id: UUID, definition_id: Optional[UUID] = None) -> List[WorkflowDraft]:
    """The open ones, the latest first, without their files, because a list may have many."""
    query = db.query(WorkflowDraft).options(defer(WorkflowDraft.source)).filter(WorkflowDraft.workspace_id == workspace_id, WorkflowDraft.state == DRAFT_OPEN)
    if definition_id is not None:
        query = query.filter(WorkflowDraft.definition_id == definition_id)
    return query.order_by(WorkflowDraft.created_at.desc(), WorkflowDraft.id).limit(MOST_OPEN).all()


def save(db: Session, workspace_id: UUID, draft_id: UUID, person: int) -> WorkflowVersion:
    """Make it the next version. If a newer one was saved meanwhile, ``OutOfDate``, and the draft stays open."""
    found = _open(db, workspace_id, draft_id)
    wrote = {"draft": str(found.id), "written_by": "auto" if found.by_auto else "person"}
    writers = found.writers or ([found.made_for] if found.made_for is not None else [])
    if found.definition_id is None:
        saved = store.create(db, workspace_id, found.source, saved_by=person, note=found.note, writers=writers, **wrote)
    else:
        saved = store.save(db, workspace_id, found.definition_id, found.source, saved_by=person, based_on=found.based_on,
                           note=found.note, writers=writers, **wrote)
    _close(found, DRAFT_SAVED)
    found.definition_id, found.based_on, found.saved_version = saved.definition_id, found.based_on or 0, saved.version
    db.flush()
    return saved


def throw_away(db: Session, workspace_id: UUID, draft_id: UUID) -> WorkflowDraft:
    found = _open(db, workspace_id, draft_id)
    _close(found, DRAFT_THROWN_AWAY)
    db.flush()
    return found


def why_closed(found: WorkflowDraft) -> Optional[str]:
    said = _CLOSED.get(found.state)
    return said.format(version=found.saved_version) if said else None


def _open(db: Session, workspace_id: UUID, draft_id: UUID) -> WorkflowDraft:
    """The draft with its row locked, so that two clicks do not save it twice."""
    found = db.query(WorkflowDraft).filter(WorkflowDraft.id == draft_id, WorkflowDraft.workspace_id == workspace_id).with_for_update().first()
    if found is None:
        raise NoDraft("There is no such draft here.")
    if (closed := why_closed(found)) is not None:
        raise DraftClosed(closed)
    return found


def _close(found: WorkflowDraft, state: str) -> None:
    found.state, found.closed_at = state, datetime.now(timezone.utc)


def _tidy(db: Session, workspace_id: UUID) -> None:
    """Drafts go a while after they were closed, or after they were made if nobody did anything with them. What was saved from one
    is a version, and that stays."""
    before = func.now() - timedelta(days=config.WORKFLOW_DRAFTS_KEPT_DAYS)
    db.query(WorkflowDraft).filter(
        WorkflowDraft.workspace_id == workspace_id, func.coalesce(WorkflowDraft.closed_at, WorkflowDraft.created_at) < before,
    ).delete(synchronize_session=False)
