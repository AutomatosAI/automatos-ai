"""The ticket a failed re-test raises for a person (PRD-294 §4.6, US-302, D14).

When a re-test after a model change finishes with a failure (a case failed, or the run could not finish), or with
more failed cases than the live version failed on the old model, a ticket is filed in the install's default
workspace the way HARNESS files its evidence ticket (``services.harness_grants``): in Review for a person
(``EVIDENCE_STATUS``, ``EVIDENCE_REVIEW_MODE``), marked as the owner's decision, with no agent (never dispatched)
and no SLA, so it shows in Approvals. It names the prompt, the old and the new model and the cases that failed,
and links to the run's result in Settings. Nothing waits on it and nothing changes on its own: the prompt and the
model stay as they are until a person acts.

**One open ticket per prompt and route change.** The ticket's ``source_id`` is the change's key (the prompt and
both routes, hashed); a second re-test of the same change, while that ticket is open, files none. The key is
taken under a transaction-scoped advisory lock, so two verdicts at once file one ticket.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.models.system_prompts import RUN_FAILED
from core.services.prompt_route_check import RouteKey

logger = logging.getLogger(__name__)

TICKET_SOURCE = "prompt_retest"  # board_tasks.source_type, at most 30 characters
TICKET_TAG = "prompt-retest"
TICKET_ACTOR = "system:prompt-retest"
CLOSED_STATUSES = ("done", "failed", "cancelled", "closed")
SETTINGS_PROMPTS_PATH = "/settings/prompts"
RESULT_LINK = SETTINGS_PROMPTS_PATH + "?prompt={slug}&run={run_id}"
KEY_DIGEST_CHARS = 16
FAILED_CASES_LISTED = 20
TITLE_MAX_CHARS = 500  # board_tasks.title
NO_REASON = "no reason given"
DRAFT_ARM, LIVE_ARM = "draft", "live"  # a run result's two sides
_LOCK = text("SELECT pg_advisory_xact_lock(hashtext(:key))")


@dataclass(frozen=True)
class FailedCase:
    name: str
    why: str


@dataclass(frozen=True)
class Verdict:
    """A finished re-test, as the ticket reads it: plain values, never a session's row."""

    prompt_id: UUID
    slug: str
    display_name: str
    run_id: UUID
    run_state: str
    run_error: Optional[str]
    cases_run: int
    old: RouteKey
    new: RouteKey
    old_failed: int
    new_failed: int
    failed: Tuple[FailedCase, ...]


def needs_ticket(run_state: str, new_failed: int, old_failed: int) -> bool:
    """A re-test that could not finish, that failed a case, or that failed more cases than the old model (§4.6)."""
    return run_state == RUN_FAILED or new_failed > 0 or new_failed > old_failed


def change_key(slug: str, old: RouteKey, new: RouteKey) -> str:
    """The same text for the same prompt and route change, short enough for ``board_tasks.source_id``."""
    parts = "|".join(str(part or "") for part in (*old.as_dict().values(), *new.as_dict().values()))
    return f"{slug}:{hashlib.sha256(parts.encode()).hexdigest()[:KEY_DIGEST_CHARS]}"


def why_it_failed(answer: Mapping[str, Any]) -> str:
    """The first reason one version's answer to a case failed: its error, cut-off, else first failed check's line."""
    from core.services.prompt_answers import CUT_OFF_WHY

    if answer.get("error"):
        return str(answer["error"])
    if answer.get("cut"):
        return CUT_OFF_WHY
    reasons = [check.get("why") for check in answer.get("checks") or []
               if not check.get("passed") and check.get("why")]
    return str(reasons[0]) if reasons else NO_REASON


def failed_cases(results: Sequence[Mapping[str, Any]], arm: str = DRAFT_ARM) -> Tuple[FailedCase, ...]:
    """The cases ``arm`` failed in a run, in run order: by default its draft arm, which in a re-test is the live
    version (a re-test runs the live text as both arms)."""
    answers = ((entry, entry.get(arm)) for entry in results or ())
    return tuple(FailedCase(name=str(entry.get("name") or ""), why=why_it_failed(answer))
                 for entry, answer in answers if isinstance(answer, Mapping) and not answer.get("passed"))


def result_link(slug: str, run_id: UUID) -> str:
    """Where the re-test's result is read, in Settings."""
    return RESULT_LINK.format(slug=slug, run_id=run_id)


def ticket_title(verdict: Verdict) -> str:
    return f"Prompt “{verdict.display_name}” fails its test cases on {verdict.new.label()}"[:TITLE_MAX_CHARS]


def _case_lines(verdict: Verdict) -> List[str]:
    shown = verdict.failed[:FAILED_CASES_LISTED]
    lines = [f"- {case.name}: {case.why}" for case in shown]
    hidden = len(verdict.failed) - len(shown)
    return [*lines, *([f"- and {hidden} more"] if hidden > 0 else [])]


def ticket_text(verdict: Verdict) -> str:
    """The ticket's text: the prompt, both models, the cases that failed and the link to the result."""
    outcome = (f"The re-test could not finish: {verdict.run_error or NO_REASON}"
               if verdict.run_state == RUN_FAILED else
               f"{verdict.new_failed} of {verdict.cases_run} cases failed on the new model.")
    lines = [
        f"The model the prompt “{verdict.display_name}” ({verdict.slug}) runs on changed, so its test cases ran again.",
        "",
        f"- Old model: {verdict.old.label()} ({verdict.old_failed} cases failed on it)",
        f"- New model: {verdict.new.label()}",
        "",
        outcome,
        *(["", "Cases that failed:", *_case_lines(verdict)] if verdict.failed else []),
        "",
        "Nothing has changed: the prompt and the model stay as they are until you act.",
        f"The test result: {result_link(verdict.slug, verdict.run_id)}",
    ]
    return "\n".join(lines)


def open_ticket(db: Session, workspace_id: UUID, key: str, source: str = TICKET_SOURCE) -> Optional[int]:
    """The open ticket already filed for this change (``source`` and ``key`` name it), or None."""
    from core.models.core import BoardTask

    row = (db.query(BoardTask.id)
           .filter(BoardTask.workspace_id == workspace_id, BoardTask.source_type == source,
                   BoardTask.source_id == key, BoardTask.status.notin_(CLOSED_STATUSES)).first())
    return row[0] if row else None


def _new_ticket(db: Session, workspace_id: UUID, key: str, verdict: Verdict) -> int:
    """The ticket, filed as HARNESS files its evidence ticket (flushed for its id)."""
    from services.harness_metrics import HARNESS_TAG

    return new_ticket(db, workspace_id, title=ticket_title(verdict), description=ticket_text(verdict),
                      created_by_id=TICKET_ACTOR, source_type=TICKET_SOURCE, source_id=key,
                      tags=[HARNESS_TAG, TICKET_TAG])


def new_ticket(db: Session, workspace_id: UUID, **says: Any) -> int:
    """A ticket for a person's decision: in Review, with no agent and no deadline (flushed for its id)."""
    from core.models.core import BoardTask
    from modules.tools.discovery.approval_cards import OWNERS_DECISION
    from services.harness_grants import EVIDENCE_CREATED_BY, EVIDENCE_REVIEW_MODE, EVIDENCE_STATUS

    task = BoardTask(
        workspace_id=workspace_id, status=EVIDENCE_STATUS, review_mode=EVIDENCE_REVIEW_MODE, assigned_agent_id=None,
        sla_deadline=None, created_by_type=EVIDENCE_CREATED_BY, planning_data={OWNERS_DECISION: True}, **says)
    db.add(task)
    db.flush()
    return task.id


def one_at_a_time(db: Session, source: str, key: str) -> None:
    """Two verdicts about one thing take turns until this transaction ends, so they file one ticket."""
    db.execute(_LOCK, {"key": f"{source}:{key}"})


def file_ticket(db: Session, workspace_id: Union[str, UUID], verdict: Verdict) -> Optional[int]:
    """The ticket for ``verdict`` when it needs one and none is open for the same change; its id, or None. Commits."""
    if not needs_ticket(verdict.run_state, verdict.new_failed, verdict.old_failed):
        logger.info("[prompt-route] %s passed its re-test on %s; no ticket", verdict.slug, verdict.new.label())
        return None
    key, workspace = change_key(verdict.slug, verdict.old, verdict.new), UUID(str(workspace_id))
    one_at_a_time(db, TICKET_SOURCE, key)
    existing = open_ticket(db, workspace, key)
    if existing is not None:
        db.commit()
        logger.info("[prompt-route] %s: ticket %s is already open for this change", verdict.slug, existing)
        return None
    ticket_id = _new_ticket(db, workspace, key, verdict)
    db.commit()
    logger.info("[prompt-route] %s failed its re-test on %s: ticket %s filed", verdict.slug, verdict.new.label(),
                ticket_id)
    return ticket_id


__all__ = [
    "CLOSED_STATUSES", "DRAFT_ARM", "FailedCase", "LIVE_ARM", "RESULT_LINK", "SETTINGS_PROMPTS_PATH", "TICKET_ACTOR", "TICKET_SOURCE",
    "TICKET_TAG", "Verdict", "change_key", "failed_cases", "file_ticket", "needs_ticket", "new_ticket", "one_at_a_time", "open_ticket",
    "result_link", "ticket_text", "ticket_title", "why_it_failed",
]
