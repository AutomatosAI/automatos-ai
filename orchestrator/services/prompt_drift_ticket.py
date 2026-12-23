"""Has a prompt nobody changed begun to fail its test cases? And the ticket that says so (PRD-307 §4.3).

A model changes behind its name: the same words can stop doing what they did. The weekly sweep (``prompt_drift``)
runs a prompt's cases on the words in use, and this compares that run with the earlier ones of the same version,
case by case. A case has **drifted** when it passed the last time it was answered and fails now, unchanged since:

* the first run of a version has nothing to compare with, so it only sets where the version stands;
* a case whose call failed, or whose judge could not be asked, says nothing about the words and is left out;
* a case that was edited since (its input or its checks) is left out too.

A drifted prompt files one ticket in its workspace (the install's default workspace for a stored prompt), for a
person to decide: in Review, with no agent. While it is open no other is filed for that prompt. Nothing else changes.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import or_
from sqlalchemy.orm import Session

from core.models.system_prompts import RUN_DONE
from core.services.prompt_retest_ticket import (
    DRAFT_ARM, FAILED_CASES_LISTED, LIVE_ARM, TITLE_MAX_CHARS, FailedCase, new_ticket, one_at_a_time, open_ticket,
    why_it_failed,
)
from core.services.prompt_route_check import RouteKey, run_route
from core.services.prompt_test_checks import JUDGE_NOT_ASKED, UNREADABLE_JUDGE

logger = logging.getLogger(__name__)

TICKET_SOURCE = "prompt_drift"
TICKET_TAG = "prompt-drift"
TICKET_ACTOR = "system:prompt-drift"
EARLIER_RUNS_READ = 10  # how far back a case's last answer is looked for
_NO_VERDICT = (JUDGE_NOT_ASKED, UNREADABLE_JUDGE)


@dataclass(frozen=True)
class DriftedPrompt:
    """What the ticket names: the prompt, where it is read, and what its cases ran on."""

    key: str  # the same for the same prompt, whatever its version
    name: str
    link: str
    run_id: UUID
    cases_run: int
    model: RouteKey
    model_before: RouteKey
    cases: Tuple[FailedCase, ...]


def _answered(answer: Any) -> bool:
    """Whether one version's answer to a case says something about its words."""
    if not isinstance(answer, Mapping) or answer.get("error"):
        return False
    return not any(check.get("why") in _NO_VERDICT for check in answer.get("checks") or ())


def _asked(entry: Mapping[str, Any], arm: str) -> Tuple[Any, FrozenSet[Tuple[Any, Any]]]:
    """What a case asked: its input and its checks. Two equal ones are the same case, unedited."""
    checks = entry[arm].get("checks") or ()
    return dict(entry.get("input") or {}), frozenset((check.get("check"), check.get("text")) for check in checks)


def _answers(run: Any, version_id: UUID) -> Iterable[Tuple[str, str, Mapping[str, Any]]]:
    """(case id, arm, result) of each case ``version_id`` answered in ``run``."""
    arm = DRAFT_ARM if run.draft_version_id == version_id else LIVE_ARM
    return ((str(entry.get("case_id")), arm, entry) for entry in run.results or () if _answered(entry.get(arm)))


def earlier_runs(db: Session, run: Any) -> List[Any]:
    """The finished runs before ``run`` in which its version answered, newest first."""
    runs, version_id = type(run), run.draft_version_id
    return (db.query(runs)
            .filter(or_(runs.draft_version_id == version_id, runs.live_version_id == version_id),
                    runs.state == RUN_DONE, runs.started_at < run.started_at)
            .order_by(runs.started_at.desc()).limit(EARLIER_RUNS_READ).all())


def _last_answers(earlier: List[Any], version_id: UUID) -> Dict[str, Tuple[str, Mapping[str, Any], Any]]:
    """Each case's last answer before now: (arm, result, the run it was in), by case id."""
    last: Dict[str, Tuple[str, Mapping[str, Any], Any]] = {}
    for run in earlier:
        for case_id, arm, entry in _answers(run, version_id):
            last.setdefault(case_id, (arm, entry, run))
    return last


def drifted_cases(run: Any, earlier: List[Any]) -> List[Tuple[FailedCase, Any]]:
    """The cases of ``run`` that passed when they were last answered and fail now, unedited, each with the run it
    passed in."""
    last = _last_answers(earlier, run.draft_version_id)
    found = []
    for case_id, arm, entry in _answers(run, run.draft_version_id):
        before = last.get(case_id)
        if entry[arm].get("passed") or before is None:
            continue
        then_arm, then, then_run = before
        if then[then_arm].get("passed") and _asked(then, then_arm) == _asked(entry, arm):
            found.append((FailedCase(str(entry.get("name") or ""), why_it_failed(entry[arm])), then_run))
    return found


def drift_of(db: Session, run: Any, *, key: str, name: str, link: str) -> Optional[DriftedPrompt]:
    """What a finished run says of its prompt, or None when no case has drifted."""
    found = drifted_cases(run, earlier_runs(db, run))
    if not found:
        return None
    return DriftedPrompt(key=key, name=name, link=link, run_id=run.id, cases_run=int(run.cases_run or 0),
                         model=run_route(run), model_before=run_route(found[0][1]),
                         cases=tuple(case for case, _ in found))


def ticket_title(drifted: DriftedPrompt) -> str:
    """The ticket's title."""
    return f"“{drifted.name}” fails test cases it used to pass"[:TITLE_MAX_CHARS]


def _model_line(drifted: DriftedPrompt) -> str:
    now, before = drifted.model.label(), drifted.model_before.label()
    return f"Model: {now}, as before." if now == before else f"Model: {now}. When the cases passed it was {before}."


def ticket_text(drifted: DriftedPrompt) -> str:
    """The ticket's text: what failed and why, the model, and where to act."""
    shown = drifted.cases[:FAILED_CASES_LISTED]
    hidden = len(drifted.cases) - len(shown)
    return "\n".join([
        f"The weekly check ran the {drifted.cases_run} test cases of “{drifted.name}” again. Its words have not "
        f"changed, and {len(drifted.cases)} of the cases it used to pass failed:",
        "",
        *(f"- {case.name}: {case.why}" for case in shown),
        *([f"- and {hidden} more"] if hidden > 0 else []),
        "",
        _model_line(drifted),
        "",
        "Nothing has changed: the prompt stays as it is until you act. Edit it, test the draft and make it live, or "
        "close this ticket if the new answers are fine.",
        f"The prompt and its tests: {drifted.link}",
    ])


def ticket_key(key: str) -> str:
    """``key`` short enough for a ticket's ``source_id``, whatever the prompt is named."""
    return hashlib.sha256(key.encode()).hexdigest()


def file_drift_ticket(db: Session, workspace_id: UUID, drifted: DriftedPrompt) -> Optional[int]:
    """The ticket about ``drifted``, unless one about the same prompt is open; its id, or None. Commits."""
    key = ticket_key(drifted.key)
    one_at_a_time(db, TICKET_SOURCE, key)
    existing = open_ticket(db, workspace_id, key, TICKET_SOURCE)
    ticket_id = None if existing is not None else new_ticket(
        db, workspace_id, title=ticket_title(drifted), description=ticket_text(drifted), created_by_id=TICKET_ACTOR,
        source_type=TICKET_SOURCE, source_id=key, tags=[TICKET_TAG])
    db.commit()
    logger.info("[prompt-drift] %s: %d case(s) drifted; ticket %s", drifted.key, len(drifted.cases),
                ticket_id if ticket_id is not None else f"{existing} is already open")
    return ticket_id


__all__ = ["DriftedPrompt", "TICKET_SOURCE", "TICKET_TAG", "drift_of", "drifted_cases", "earlier_runs",
           "file_drift_ticket", "ticket_text", "ticket_title"]
