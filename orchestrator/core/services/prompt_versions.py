"""Changing what a stored prompt sends, with a record (PRD-294 §4.3, §4.4).

* **Save** writes a new draft. Saving never makes a version live. The text is checked first
  (``prompt_check.refusal_for``): a refused text is never stored.
* **Make live** takes a draft, **Roll back** any archived version (any earlier one, not only the
  previous), **Reset to default** saves the contract's ``default`` as a new version and makes it live.
  Make live of a draft with no finished test run (§4.5) is allowed (D18): its change row has
  ``without_test`` set and its audit row says ``without_test: true``; after one, the audit row names that
  run (``test_run_id``). Where the install asks for a passing test (``PROMPT_REQUIRE_PASSING_EVAL``, PRD-307
  §4.3, off by default), a draft whose latest finished run did not pass every case is refused, a HARNESS one too.
  Each wants a reason, runs the same check on the text, and in one transaction archives the live
  version, makes the chosen one live, writes a ``system_prompt_changes`` row and one ``audit_logs`` row
  (``services/admin_audit.record``, which commits them together). When the audit row cannot be written
  the whole change is rolled back (``admin_audit``'s rule for a revocation lift): a prompt never goes
  live unrecorded, and the version live before stays live. The audit row holds the slug, the two
  version numbers and the reason; never the text.
* One live version per prompt is held by the database (``ONE_LIVE_INDEX``); a change that loses a race
  to another is refused, changing nothing.
* **Delete** removes a draft only: archived versions are history. A draft whose test run is queued or
  running is refused (409) until the run ends.
* **A HARNESS proposal** (PRD-294 §4.7) goes live through the same Make live, its change row's action
  ``harness`` and its audit action ``prompts:harness``, attributed to the system admin who approved it.
  It names the live version it was proposed over (:class:`Proposed`): under the prompt's lock, a proposal
  whose live version has moved is refused, and the proposer's own rows are written in the same transaction.

After a change commits, this process's registry forgets the slug (``prompt_registry.clear_cache``); every
other process reads it again within ``PROMPT_CACHE_SECONDS``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Tuple, Union
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.models.system_prompts import (
    CHANGE_HARNESS,
    CHANGE_MAKE_LIVE,
    CHANGE_RESET,
    CHANGE_ROLL_BACK,
    VERSION_ARCHIVED,
    VERSION_DRAFT,
    VERSION_LIVE,
    SystemPrompt,
    SystemPromptChange,
    SystemPromptVersion,
)
from core.services import prompt_registry
from core.services.prompt_check import NOT_READ, refusal_for
from core.services.prompt_contracts import CONTRACTS
from core.services.prompt_run_reads import close_stopped_runs, draft_is_being_tested, finished_run
from services import admin_audit

logger = logging.getLogger(__name__)

NOT_FOUND, CONFLICT, UNPROCESSABLE, UNAVAILABLE = 404, 409, 422, 503

AUDIT_ACTIONS = {
    CHANGE_MAKE_LIVE: "prompts:make_live",
    CHANGE_ROLL_BACK: "prompts:roll_back",
    CHANGE_RESET: "prompts:reset",
    CHANGE_HARNESS: "prompts:harness",
}
AUDIT_CLEAR_NOTE = "prompts:clear_note"
# Make live records a person's own change, or a HARNESS proposal a system admin approved (PRD-294 §4.7).
MAKE_LIVE_ACTIONS = (CHANGE_MAKE_LIVE, CHANGE_HARNESS)
AUDIT_RESOURCE = "system_prompt"
# What Make live's audit row says of the draft's test (D18): made live without a finished test run, or after one.
WITHOUT_TEST, TEST_RUN_ID = "without_test", "test_run_id"

PROMPT_NOT_FOUND = "Prompt not found."
VERSION_NOT_FOUND = "Version not found."
ONLY_A_DRAFT_GOES_LIVE = "Only a draft can be made live. To return to an earlier version, roll back to it."
ONLY_AN_EARLIER_VERSION = "Roll back returns to an earlier version: this one is live, or still a draft."
ONLY_A_DRAFT_IS_DELETED = "Only a draft can be deleted. Live and archived versions are the prompt's history."
ONLY_HARNESS_NOTE_CLEARED = "Only a note written by HARNESS can be cleared."
DRAFT_BEING_TESTED = "This draft is being tested, so it cannot be deleted until its test run ends."
CONCURRENT_CHANGE = "Someone changed this prompt at the same moment. Reload and try again."
CHANGE_NOT_RECORDED = "Nothing was changed: the change could not be recorded. Try again."
LIVE_VERSION_MOVED = "Another version was made live since this change was proposed. Nothing was changed."


class PromptChangeRefused(Exception):
    """A change that was not made, with the status and the sentence the route answers."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@dataclass(frozen=True)
class Proposed:
    """What a change proposed earlier and approved later (a HARNESS card, PRD-294 §4.7) adds to Make live
    and Roll back.

    ``over_version`` is the live version number the change was proposed over. Under the prompt's lock the
    change is refused (409, ``LIVE_VERSION_MOVED``) when another version is live by then, so an approval never
    replaces a version its card did not show. ``record`` writes the proposer's own rows in the change's
    transaction: they commit with the change or not at all. It answers False when it could not write them,
    and then nothing is changed."""

    over_version: int
    record: Callable[[Session], bool]


def find_prompt(db: Session, prompt_id: UUID, *, lock: bool = False) -> SystemPrompt:
    """The prompt ``prompt_id``, locked for the change when ``lock``; 404 when there is none."""
    query = db.query(SystemPrompt).filter(SystemPrompt.id == prompt_id)
    prompt = (query.with_for_update() if lock else query).first()
    if prompt is None:
        raise PromptChangeRefused(NOT_FOUND, PROMPT_NOT_FOUND)
    return prompt


def find_version(db: Session, prompt_id: UUID, version_id: UUID) -> SystemPromptVersion:
    """Version ``version_id`` of prompt ``prompt_id``; 404 when it is not one of its versions."""
    version = (db.query(SystemPromptVersion)
               .filter(SystemPromptVersion.id == version_id, SystemPromptVersion.prompt_id == prompt_id)
               .first())
    if version is None:
        raise PromptChangeRefused(NOT_FOUND, VERSION_NOT_FOUND)
    return version


def live_version(db: Session, prompt_id: UUID) -> Optional[SystemPromptVersion]:
    """The prompt's live version, or None."""
    return (db.query(SystemPromptVersion)
            .filter(SystemPromptVersion.prompt_id == prompt_id, SystemPromptVersion.status == VERSION_LIVE)
            .first())


def _still_over(db: Session, prompt: SystemPrompt, proposed: Optional[Proposed]) -> None:
    """Refuse a proposed change when the live version is no longer the one it was proposed over. The caller
    holds the prompt's lock, so no other change lands between this read and the swap."""
    if proposed is None:
        return
    live = live_version(db, prompt.id)
    if live is None or live.version_number != proposed.over_version:
        raise PromptChangeRefused(CONFLICT, LIVE_VERSION_MOVED)


def _checked(slug: str, text: str) -> None:
    refusal = refusal_for(slug, text)
    if refusal is not None:
        raise PromptChangeRefused(UNPROCESSABLE, refusal)


def _add_version(db: Session, prompt: SystemPrompt, content: str, change_note: Optional[str],
                 author: str, *, aim: Optional[Mapping[str, Any]] = None) -> SystemPromptVersion:
    highest = (db.query(func.max(SystemPromptVersion.version_number))
               .filter(SystemPromptVersion.prompt_id == prompt.id).scalar())
    version = SystemPromptVersion(prompt_id=prompt.id, version_number=(highest or 0) + 1, content=content,
                                  change_note=change_note, aim=dict(aim) if aim is not None else None,
                                  status=VERSION_DRAFT, created_by=author)
    db.add(version)
    db.flush()
    return version


def save_draft(db: Session, prompt_id: UUID, content: str, change_note: Optional[str],
               author: Union[int, str], *, aim: Optional[Mapping[str, Any]] = None) -> SystemPromptVersion:
    """A new draft of the prompt, checked first; nothing is stored when the text is refused. ``author`` is the
    person's ``users.id``, or a system author such as HARNESS's (``harness_prompt_evidence.HARNESS_AUTHOR``)."""
    prompt = find_prompt(db, prompt_id, lock=True)
    _checked(prompt.slug, content)
    try:
        version = _add_version(db, prompt, content, change_note, str(author), aim=aim)
        db.commit()
    except IntegrityError as clash:
        db.rollback()
        raise PromptChangeRefused(CONFLICT, CONCURRENT_CHANGE) from clash
    db.refresh(version)
    return version


def _swap_live(db: Session, prompt: SystemPrompt, target: SystemPromptVersion, action: str, reason: str,
               who: admin_audit.AdminRequest, without_test: bool) -> Tuple[Optional[int], int]:
    """Archive the live version, make ``target`` live and add the change row, unflushed past the index."""
    before = live_version(db, prompt.id)
    from_version = before.version_number if before is not None else None
    (db.query(SystemPromptVersion)
     .filter(SystemPromptVersion.prompt_id == prompt.id, SystemPromptVersion.status == VERSION_LIVE)
     .update({SystemPromptVersion.status: VERSION_ARCHIVED}, synchronize_session=False))
    (db.query(SystemPromptVersion).filter(SystemPromptVersion.id == target.id)
     .update({SystemPromptVersion.status: VERSION_LIVE}, synchronize_session=False))
    db.add(SystemPromptChange(prompt_id=prompt.id, to_version=target.version_number, from_version=from_version,
                              action=action, reason=reason, made_by=who.user_id, without_test=without_test))
    db.flush()
    return from_version, target.version_number


def _go_live(db: Session, prompt: SystemPrompt, target: SystemPromptVersion, action: str, reason: str,
             who: admin_audit.AdminRequest, test: Optional[Mapping[str, Any]] = None,
             proposed: Optional[Proposed] = None) -> SystemPromptVersion:
    """Make ``target`` live with its change row and audit row, all committed together, or nothing.

    ``test`` (Make live only) is what the record says of the draft's test: ``without_test`` and the finished
    run it was made live after (``test_run_id``), in the audit row's details; ``without_test`` on the change row.
    ``proposed`` (a HARNESS card) is checked against the live version first, and its own rows are written
    with the change.
    """
    _still_over(db, prompt, proposed)
    _checked(prompt.slug, target.content)
    slug, target_id = prompt.slug, target.id
    without_test = bool((test or {}).get(WITHOUT_TEST))
    try:
        from_version, to_version = _swap_live(db, prompt, target, action, reason, who, without_test)
    except IntegrityError as clash:
        db.rollback()
        raise PromptChangeRefused(CONFLICT, CONCURRENT_CHANGE) from clash
    if proposed is not None and not proposed.record(db):
        db.rollback()
        raise PromptChangeRefused(CONFLICT, CHANGE_NOT_RECORDED)
    details = {"slug": slug, "from_version": from_version, "to_version": to_version, "reason": reason, **(test or {})}
    entry = admin_audit.record(db, who, action=AUDIT_ACTIONS[action], resource_type=AUDIT_RESOURCE,
                               resource_id=prompt.id, details=details)
    if entry is None:
        logger.error("Prompt %s: version %s was not made live, the change could not be recorded", slug, to_version)
        raise PromptChangeRefused(UNAVAILABLE, CHANGE_NOT_RECORDED)
    prompt_registry.prompt_registry.clear_cache(slug)
    logger.info("Prompt %s: version %s made live (%s) by users.id=%s", slug, to_version, action, who.user_id)
    return db.query(SystemPromptVersion).filter(SystemPromptVersion.id == target_id).one()


def _test_record(db: Session, version_id: UUID) -> Mapping[str, Any]:
    """What Make live records of the draft's test (D18): its latest finished run, or that it had none. Refused
    when the install asks for a passing one and this is not one (PRD-307 §4.3)."""
    from services.workspace_prompts.gate import refusal_to_go_live

    run = finished_run(db, version_id)
    refusal = refusal_to_go_live(run)
    if refusal is not None:
        raise PromptChangeRefused(CONFLICT, refusal)
    return {WITHOUT_TEST: run is None, TEST_RUN_ID: str(run.id) if run is not None else None}


def make_live(db: Session, prompt_id: UUID, version_id: UUID, reason: str,
              who: admin_audit.AdminRequest, *, action: str = CHANGE_MAKE_LIVE,
              proposed: Optional[Proposed] = None) -> SystemPromptVersion:
    """Make a draft live. A draft with no finished test run still goes live, with its reason (D18), and the
    change row and the audit row say it was made live without a test.

    ``action`` is what the change row records: ``make_live`` for a person's own change, ``harness`` for a
    HARNESS proposal a system admin approved (``MAKE_LIVE_ACTIONS``). ``proposed`` is that proposal's part
    (:class:`Proposed`); a person's own Make live passes none and replaces whatever is live."""
    if action not in MAKE_LIVE_ACTIONS:
        raise ValueError(f"make_live records one of {MAKE_LIVE_ACTIONS}, not {action!r}")
    prompt = find_prompt(db, prompt_id, lock=True)
    target = find_version(db, prompt_id, version_id)
    if target.status != VERSION_DRAFT:
        raise PromptChangeRefused(CONFLICT, ONLY_A_DRAFT_GOES_LIVE)
    return _go_live(db, prompt, target, action, reason, who, _test_record(db, version_id), proposed)


def roll_back(db: Session, prompt_id: UUID, version_id: UUID, reason: str,
              who: admin_audit.AdminRequest, *, proposed: Optional[Proposed] = None) -> SystemPromptVersion:
    """Make an archived version live again: any earlier version, not only the previous one. ``proposed`` is
    a HARNESS rollback card's part (:class:`Proposed`)."""
    prompt = find_prompt(db, prompt_id, lock=True)
    target = find_version(db, prompt_id, version_id)
    if target.status != VERSION_ARCHIVED:
        raise PromptChangeRefused(CONFLICT, ONLY_AN_EARLIER_VERSION)
    return _go_live(db, prompt, target, CHANGE_ROLL_BACK, reason, who, proposed=proposed)


def reset_to_default(db: Session, prompt_id: UUID, reason: str,
                     who: admin_audit.AdminRequest) -> SystemPromptVersion:
    """Save the contract's default as a new version and make it live, in one transaction."""
    prompt = find_prompt(db, prompt_id, lock=True)
    contract = CONTRACTS.get(prompt.slug)
    if contract is None:
        raise PromptChangeRefused(UNPROCESSABLE, NOT_READ)
    try:
        target = _add_version(db, prompt, contract.default, reason, str(who.user_id))
    except IntegrityError as clash:
        db.rollback()
        raise PromptChangeRefused(CONFLICT, CONCURRENT_CHANGE) from clash
    return _go_live(db, prompt, target, CHANGE_RESET, reason, who)


def delete_draft(db: Session, prompt_id: UUID, version_id: UUID) -> None:
    """Delete a draft. A live or archived version is history and stays; a draft with a run queued or running
    stays until the run ends (deleting it would take the run's row with it while the runner still calls
    models). Runs that stopped are closed first; a start takes the same prompt lock, so none begins meanwhile."""
    close_stopped_runs(db, prompt_id)
    find_prompt(db, prompt_id, lock=True)
    version = find_version(db, prompt_id, version_id)
    if version.status != VERSION_DRAFT:
        raise PromptChangeRefused(CONFLICT, ONLY_A_DRAFT_IS_DELETED)
    if draft_is_being_tested(db, version_id):
        raise PromptChangeRefused(CONFLICT, DRAFT_BEING_TESTED)
    db.delete(version)
    db.commit()


def clear_harness_note(
    db: Session,
    prompt_id: UUID,
    version_id: UUID,
    who: admin_audit.AdminRequest,
) -> SystemPromptVersion:
    """Clear ``change_note`` and ``aim`` on a HARNESS-authored version (draft, live, or archived; PRD-317 US-105).

    Refuses any version whose ``created_by`` is not ``system:harness`` (including seeded versions, whose notes
    tell the seed not to reset a kept prompt). Writes an audit row with the slug and version number only—never
    the old note or aim text.
    """
    from services.harness_prompt_evidence import HARNESS_AUTHOR

    prompt = find_prompt(db, prompt_id, lock=True)
    version = find_version(db, prompt_id, version_id)
    if version.created_by != HARNESS_AUTHOR:
        raise PromptChangeRefused(CONFLICT, ONLY_HARNESS_NOTE_CLEARED)
    slug, version_number, target_id = prompt.slug, version.version_number, version.id
    version.change_note = None
    version.aim = None
    db.flush()
    details = {"slug": slug, "version_number": version_number}
    entry = admin_audit.record(db, who, action=AUDIT_CLEAR_NOTE, resource_type=AUDIT_RESOURCE,
                               resource_id=prompt.id, details=details)
    if entry is None:
        logger.error("Prompt %s: version %s note was not cleared, the change could not be recorded",
                     slug, version_number)
        raise PromptChangeRefused(UNAVAILABLE, CHANGE_NOT_RECORDED)
    logger.info("Prompt %s: cleared HARNESS note on version %s by users.id=%s", slug, version_number, who.user_id)
    return db.query(SystemPromptVersion).filter(SystemPromptVersion.id == target_id).one()


__all__ = [
    "AUDIT_ACTIONS", "AUDIT_CLEAR_NOTE", "AUDIT_RESOURCE", "DRAFT_BEING_TESTED", "LIVE_VERSION_MOVED",
    "MAKE_LIVE_ACTIONS", "ONLY_HARNESS_NOTE_CLEARED", "TEST_RUN_ID", "WITHOUT_TEST", "PromptChangeRefused",
    "Proposed", "clear_harness_note", "delete_draft", "find_prompt", "find_version",
    "live_version", "make_live", "reset_to_default", "roll_back", "save_draft",
]
