"""The versions of a workspace's own prompt (PRD-307 §4.3): save a draft, make it live, roll back, delete a draft.

The rules are the stored prompts' (``core.services.prompt_versions``), for one workspace's words:

* **Save** writes a draft and changes nothing the agent or the Playbook sends.
* **Make live** puts a draft's words where they are read, with a reason, in one transaction with its record. A draft
  with no finished test still goes live, recorded as such, unless the install asks for a passing test (``gate``).
* **Roll back** brings an earlier version's words back as a new live version, so every version keeps the record of
  its own change. It is never gated: those words were live before.
* **Delete** removes a draft only.

The history begins with the first draft or change: the words in use become version 1. When they were changed where
nothing records it, they become the live version here, before anything else is done (:func:`begun`). Each change
holds the agent's or the Playbook's row, as an edit of it does.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, List, Mapping, Optional
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Query, Session

from core.models.system_prompts import CHANGE_MAKE_LIVE, CHANGE_ROLL_BACK, VERSION_ARCHIVED, VERSION_DRAFT, VERSION_LIVE
from core.models.workspace_prompts import AGENT_PERSONA, WorkspacePromptTestRun, WorkspacePromptVersion, of_target
from core.services.prompt_check import BLANK_TEXT, PROMPT_TEXT_MAX_CHARS
from core.services.prompt_run_reads import close_stopped, draft_is_being_tested, finished_run
from core.services.prompt_versions import (
    CONCURRENT_CHANGE, CONFLICT, DRAFT_BEING_TESTED, NOT_FOUND, ONLY_A_DRAFT_GOES_LIVE, ONLY_A_DRAFT_IS_DELETED,
    ONLY_AN_EARLIER_VERSION, UNPROCESSABLE, VERSION_NOT_FOUND, PromptChangeRefused,
)
from services.workspace_prompts.capture import BEFORE_HISTORY, OUTSIDE_HISTORY
from services.workspace_prompts.gate import refusal_to_go_live
from services.workspace_prompts.targets import Target, find_target, put_in_place
from services.workspace_prompts.words import same_words

ROLLED_BACK_TO = "The words of version {number} again."


@dataclass(frozen=True)
class Prompt:
    """Which prompt a caller means: the workspace they act in, the kind and the id they gave."""

    workspace_id: Any
    kind: str
    target_id: str


def found(db: Session, prompt: Prompt) -> Target:
    """The prompt as it is now; 404 when the workspace has none."""
    return find_target(db, prompt.workspace_id, prompt.kind, prompt.target_id)


def held(db: Session, prompt: Prompt) -> Target:
    """The prompt, its row held for a change."""
    return find_target(db, prompt.workspace_id, prompt.kind, prompt.target_id, lock=True)


def versions_of(db: Session, target: Target) -> Query:
    """The target's versions, newest first."""
    return (db.query(WorkspacePromptVersion)
            .filter(*of_target(WorkspacePromptVersion, target.workspace_id, target.kind, target.target_id))
            .order_by(WorkspacePromptVersion.version_number.desc()))


def numbers_of(db: Session, target: Target) -> Mapping[UUID, int]:
    """Each version's number, by its id."""
    return {version.id: version.version_number for version in versions_of(db, target)}


def find_version(db: Session, target: Target, version_id: UUID) -> WorkspacePromptVersion:
    """Version ``version_id`` of the target; 404 when it is not one of its versions."""
    version = versions_of(db, target).filter(WorkspacePromptVersion.id == version_id).first()
    if version is None:
        raise PromptChangeRefused(NOT_FOUND, VERSION_NOT_FOUND)
    return version


def newest(db: Session, target: Target, status: str) -> Optional[WorkspacePromptVersion]:
    """The target's newest version with ``status``, or None."""
    return versions_of(db, target).filter(WorkspacePromptVersion.status == status).first()


def _add(db: Session, target: Target, **values: Any) -> WorkspacePromptVersion:
    """The target's next version, flushed. Only a caller that holds the target's row adds one."""
    highest = (db.query(func.max(WorkspacePromptVersion.version_number))
               .filter(*of_target(WorkspacePromptVersion, target.workspace_id, target.kind, target.target_id)).scalar())
    version = WorkspacePromptVersion(**target.key, version_number=(highest or 0) + 1, **values)
    db.add(version)
    db.flush()
    return version


def _archived(db: Session, version: Optional[WorkspacePromptVersion]) -> None:
    """The live version set aside first: the database holds one live version of a target at a time."""
    if version is not None:
        version.status = VERSION_ARCHIVED
        db.flush()


def begun(db: Session, target: Target) -> WorkspacePromptVersion:
    """The target's live version, which holds the words in use: made here when the history has not begun, or when
    the words were changed where nothing records it. The caller holds the row."""
    live = newest(db, target, VERSION_LIVE)
    if live is not None and same_words(live.content, target.words):
        return live
    _archived(db, live)
    note = BEFORE_HISTORY if live is None else OUTSIDE_HISTORY
    return _add(db, target, content=target.words, change_note=note, status=VERSION_LIVE)


def _checked(text: str) -> None:
    if not text.strip():
        raise PromptChangeRefused(UNPROCESSABLE, BLANK_TEXT)
    if len(text) > PROMPT_TEXT_MAX_CHARS:
        raise PromptChangeRefused(
            UNPROCESSABLE,
            f"This version is {len(text):,} characters long; a prompt holds at most {PROMPT_TEXT_MAX_CHARS:,}.")


def _committed(db: Session, version: WorkspacePromptVersion) -> WorkspacePromptVersion:
    db.commit()
    db.refresh(version)
    return version


def save_draft(db: Session, prompt: Prompt, content: str, change_note: Optional[str],
               user_id: Optional[int]) -> WorkspacePromptVersion:
    """A new draft of the prompt. Nothing the agent or the Playbook sends changes."""
    _checked(content)
    target = held(db, prompt)
    begun(db, target)
    return _committed(db, _add(db, target, content=content, change_note=change_note, status=VERSION_DRAFT,
                               created_by=user_id))


def _go_live(db: Session, target: Target, version: WorkspacePromptVersion, before: WorkspacePromptVersion,
             user_id: Optional[int], **record: Any) -> WorkspacePromptVersion:
    """``version`` live in place of ``before``, its record on it and its words where they are read; all or nothing."""
    try:
        _archived(db, before)
        now = {"status": VERSION_LIVE, "from_version": before.version_number, "made_live_by": user_id,
               "made_live_at": datetime.utcnow(), **record}
        for column, value in now.items():
            setattr(version, column, value)
        put_in_place(db, target, version.content)
        return _committed(db, version)
    except IntegrityError as clash:
        db.rollback()
        raise PromptChangeRefused(CONFLICT, CONCURRENT_CHANGE) from clash


def make_live(db: Session, prompt: Prompt, version_id: UUID, reason: str,
              user_id: Optional[int]) -> WorkspacePromptVersion:
    """A draft made live, with its reason. Refused (409) when the install asks for a passing test and this draft's
    latest finished one is not."""
    target = held(db, prompt)
    version = find_version(db, target, version_id)
    if version.status != VERSION_DRAFT:
        raise PromptChangeRefused(CONFLICT, ONLY_A_DRAFT_GOES_LIVE)
    _checked(version.content)
    run = finished_run(db, version.id, WorkspacePromptTestRun)
    refusal = refusal_to_go_live(run)
    if refusal is not None:
        raise PromptChangeRefused(CONFLICT, refusal)
    return _go_live(db, target, version, begun(db, target), user_id, action=CHANGE_MAKE_LIVE, reason=reason,
                    without_test=run is None)


def roll_back(db: Session, prompt: Prompt, version_id: UUID, reason: str,
              user_id: Optional[int]) -> WorkspacePromptVersion:
    """An earlier version's words live again, as a new version. An agent that had no persona has none again; a step
    is never left without a prompt."""
    target = held(db, prompt)
    earlier = find_version(db, target, version_id)
    if earlier.status != VERSION_ARCHIVED:
        raise PromptChangeRefused(CONFLICT, ONLY_AN_EARLIER_VERSION)
    if target.kind != AGENT_PERSONA:
        _checked(earlier.content)
    before = begun(db, target)
    again = _add(db, target, content=earlier.content, status=VERSION_DRAFT, created_by=user_id,
                 change_note=ROLLED_BACK_TO.format(number=earlier.version_number))
    return _go_live(db, target, again, before, user_id, action=CHANGE_ROLL_BACK, reason=reason, without_test=False)


def close_stopped_runs(db: Session, target: Target) -> None:
    """Fail the target's runs that no process is running any more. Commits, so it comes before the row is held."""
    close_stopped(db, WorkspacePromptTestRun,
                  *of_target(WorkspacePromptTestRun, target.workspace_id, target.kind, target.target_id))


def delete_draft(db: Session, prompt: Prompt, version_id: UUID) -> None:
    """Delete a draft. A live or archived version is history and stays; one being tested stays until its run ends."""
    close_stopped_runs(db, found(db, prompt))
    version = find_version(db, held(db, prompt), version_id)
    if version.status != VERSION_DRAFT:
        raise PromptChangeRefused(CONFLICT, ONLY_A_DRAFT_IS_DELETED)
    if draft_is_being_tested(db, version_id, WorkspacePromptTestRun):
        raise PromptChangeRefused(CONFLICT, DRAFT_BEING_TESTED)
    db.delete(version)
    db.commit()


def changes_of(db: Session, target: Target) -> List[WorkspacePromptVersion]:
    """The versions that went live by a change, the last one first: what the prompt's record of changes shows. A draft
    can go live after a version with a higher number."""
    went_live = versions_of(db, target).filter(WorkspacePromptVersion.action.isnot(None))
    return went_live.order_by(None).order_by(WorkspacePromptVersion.made_live_at.desc(),
                                             WorkspacePromptVersion.version_number.desc()).all()


__all__ = [
    "Prompt", "begun", "changes_of", "close_stopped_runs", "delete_draft", "find_version", "found", "held", "make_live",
    "newest", "numbers_of", "roll_back", "save_draft", "versions_of",
]
