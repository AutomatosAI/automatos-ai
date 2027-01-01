"""The facts about a run that its words rest on (``plain_words``), read from the run's own record.

Pure functions over rows that ``change_words`` has loaded. A step that is missing, or that has an older shape, gives a missing
fact, never a good one."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple
from uuid import UUID

from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.models.change_proposals import ChangeProposal
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_releases import RELEASE_STATUS_RELEASED, RELEASE_STATUS_ROLLED_BACK, PdlcRelease
from core.models.workflow_definitions import FAILED, OPEN_STATES, STOPPED, WorkflowRun
from core.services.approval_grants import is_authorising
from core.workspaces.audit import AuditLog
from services.changes import states as release_states
from services.pdlc import plain_words as words
from services.pdlc.change_proof import (
    APPROVAL_STEP_IDS,
    _extract_check,
    _extract_merge,
    _extract_policy,
    _extract_risk,
    _resolve_pull,
    _step_answer,
    _step_entry,
    _workflow_kind,
)
from services.pdlc.change_proof_spec import extract_spec_projection
from services.pdlc.plain_text import MAX_NAME, plain, readable_test_name
from services.pdlc.plain_words import PROVE, RELEASE, TICKET, Asked, ChangeFacts, SentBack, Suite
from services.pdlc.scorecard import _merge_policy_allows_sync, read_blocks
from services.pdlc.test_integrity import VERDICT_ERROR
from services.workflow_engine import journal
from services.workflow_engine.people import person_in

PLAN_STEP = "agree-approval"
HELP_STEPS = ("ask-escalate-checks", "ask-escalate-review")
QUESTION_STEPS = (*APPROVAL_STEP_IDS, PLAN_STEP, *HELP_STEPS)
SENT_BACK_ACTION = "pdlc_change:sent_back"
US = "Automatos"
STOPPED_BY = "Stopped by "
_TWO_FOR_SENSITIVE = ("separate", "separate_when_sensitive")
_ACTIVE = (journal.WAITING, journal.WORKING)
_REFUSED_STEPS = ("note-cannot-do", "note-change-r1-incomplete", "note-head-r1-missing", "note-fix-check-cannot-do", "note-rv2-cannot-do",
                  "note-rv3-cannot-do")
# How a ticket's step is called, and where the run then stands. The first beginning that fits counts.
_TICKET_STAGES: Tuple[Tuple[str, str], ...] = (
    ("final-check", words.TESTING), ("final-head", words.REVIEWING), ("build", words.TESTING), ("alert-rules", words.TESTING),
    ("risk", words.LOOKING), ("github-check", words.AFTER_APPROVAL), ("merge", words.AFTER_APPROVAL), ("mark-ready", words.AFTER_APPROVAL),
    ("change-", words.BUILDING), ("fix-", words.FIXING), ("verify-", words.REVIEWING), ("diff-", words.REVIEWING), ("check-", words.TESTING),
    ("head-", words.TESTING), ("open-pr", words.TESTING), ("read-ticket", words.READING), ("policy", words.READING),
    ("load-spec", words.READING), ("agree", words.READING),
)


class LivePull(NamedTuple):
    """A pull request as GitHub knows it now."""

    commit: str
    is_open: bool = True
    is_merged: bool = False


@dataclass(frozen=True)
class Rows:
    """What the database says about one run, beside the run."""

    app: Optional[PdlcApp] = None
    # False: the run names a repository that several apps share, and not which of them it is about.
    is_app_clear: bool = True
    cards: Sequence[ApprovalGrant] = ()
    review: Optional[AuditLog] = None
    release: Optional[PdlcRelease] = None
    proposal: Optional[ChangeProposal] = None
    rollback: Optional[ChangeProposal] = None
    sent_back: Optional[AuditLog] = None
    source: Optional[WorkflowRun] = None
    # The check that took the place of this one.
    newest_check: Optional[UUID] = None
    test_copy: bool = False
    # The ticket that it was built from, or that its release is signed on: its id, and how it stands on the board.
    ticket: Optional[Tuple[int, str]] = None
    # ``pull`` None although GitHub was asked: it did not answer.
    asked_github: bool = False
    pull: Optional[LivePull] = None
    names: Mapping[int, str] = field(default_factory=dict)
    # A GitHub name, in small letters, and the member who has it.
    makers: Mapping[str, str] = field(default_factory=dict)
    maker_id: Optional[int] = None


def because_of(run: WorkflowRun) -> Mapping[str, Any]:
    return run.because if isinstance(run.because, Mapping) else {}


def facts_in(run: WorkflowRun) -> Mapping[str, Any]:
    return run.facts if isinstance(run.facts, Mapping) else {}


def pull_of(run: WorkflowRun) -> Optional[int]:
    try:
        return _resolve_pull(run, facts_in(run))
    except (TypeError, ValueError):
        return None


def state_of(run: WorkflowRun, step_id: str) -> Optional[str]:
    return _step_entry(run, step_id).get("state")


# --- what it is, and who made it ---------------------------------------------------------------------------------------------

def title_of(run: WorkflowRun, source: Optional[WorkflowRun] = None) -> str:
    """The change's own title. A run from before titles were kept has only its number."""
    kind, because = _workflow_kind(run), because_of(run)
    if kind == RELEASE:
        return f"{words.RELEASE_OF}{title_of(source) if source is not None and _workflow_kind(source) != RELEASE else 'a build'}"
    if kind == TICKET:
        number = because.get("ticket_number") or facts_in(run).get("ticket")
        return plain(_step_answer(_step_entry(run, "read-ticket")).get("title")) or f"Ticket {plain(number, 30) or 'without a number'}"
    return plain(because.get("title")) or (f"Change #{pull_of(run)}" if pull_of(run) else "A change without a title")


def github_maker(run: WorkflowRun) -> Optional[str]:
    """The GitHub name of whoever opened the pull request: the first of the authors."""
    authors = because_of(run).get("authors")
    first = authors[0] if isinstance(authors, (list, tuple)) and authors else None
    return plain(first, MAX_NAME) or None


def _maker(run: WorkflowRun, kind: str, rows: Rows) -> Optional[str]:
    if kind == TICKET:
        return US
    if kind == RELEASE:
        return rows.names.get(run.started_by) if run.started_by is not None else None
    login = github_maker(run)
    return rows.makers.get(login.lower(), login) if login else None


# --- where it stands -------------------------------------------------------------------------------------------------------------

def _active_steps(run: WorkflowRun) -> List[str]:
    return [step for step, entry in journal.steps(run).items() if isinstance(entry, Mapping) and entry.get("state") in _ACTIVE]


def stage_of(run: WorkflowRun, kind: str) -> str:
    """Where an open run stands. For one that ended with a no: where that no was said."""
    if run.state not in OPEN_STATES:
        return words.OVER
    active = _active_steps(run)
    if any(_step_entry(run, step).get("asked") for step in active):
        return words.ASKING
    if (stage := _question_stage(active)) is not None:
        return stage
    if any(state_of(run, step) == journal.DONE for step in APPROVAL_STEP_IDS):
        return words.AFTER_APPROVAL
    if kind == TICKET:
        return _ticket_stage(active)
    return words.TESTING if state_of(run, "check") != journal.DONE else words.LOOKING


def _question_stage(steps: Sequence[str]) -> Optional[str]:
    if any(step in HELP_STEPS for step in steps):
        return words.HELP
    if any(step in APPROVAL_STEP_IDS for step in steps):
        return words.APPROVAL
    return words.PLAN if PLAN_STEP in steps else None


def _ticket_stage(active: Sequence[str]) -> str:
    for start, stage in _TICKET_STAGES:
        if any(step.startswith(start) for step in active):
            return stage
    return words.READING if not active else words.TESTING


def _complete(run: WorkflowRun, kind: str) -> bool:
    """Every check of this kind of run was made, to its end."""
    if state_of(run, "risk") != journal.DONE:
        return False
    if kind == PROVE:
        return state_of(run, "check") == journal.DONE
    built = (state_of(run, step) in (journal.DONE, journal.OFF, None) for step in ("build", "alert-rules-check"))
    return state_of(run, "final-check") == journal.DONE and all(built)


# --- an answer that the engine has not come to yet ------------------------------------------------------------------------------------

def _cards_at(rows: Rows, stage: str) -> List[ApprovalGrant]:
    """The newest card of each yes that the question of this stage needs."""
    at_stage = [card for card in rows.cards if _question_stage([str(card.details.get("step"))]) == stage]
    return list({(card.details.get("step"), card.details.get("part"), card.details.get("number")): card for card in at_stage}.values())


def _said_yes(rows: Rows, stage: str) -> bool:
    """Every yes is there. The engine moves on in its next round, and until then the step itself still waits."""
    asked = _cards_at(rows, stage)
    return stage in (words.APPROVAL, words.PLAN) and bool(asked) and all(is_authorising(card) for card in asked)


# Where a run goes on after the yes.
_AFTER_YES: Mapping[str, str] = {words.APPROVAL: words.AFTER_APPROVAL, words.PLAN: words.BUILDING}


# --- what was found ------------------------------------------------------------------------------------------------------------------

def _number(raw: Any) -> int:
    return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else 0


def _tests(run: WorkflowRun) -> Tuple[Suite, Dict[str, Any]]:
    check = _extract_check(run)
    names = tuple(readable_test_name(one) for one in check["failed_tests"])
    return Suite(
        outcome=str(check["outcome"]) if check["outcome"] else None, ran=_number(check["tests_run"]),
        failed=max(_number(check["failed_count"]), len(check["failed_tests"])), names=names,
        on_main=len(check["main_failed_tests"]), log=check["log"].lstrip()[:200], settings=check["settings"]), check


def _blocks(run: WorkflowRun, read: Mapping[str, Any], check: Mapping[str, Any], *, is_open: bool) -> Tuple[str, ...]:
    """The scorecard's reasons. While the run goes on, a check that it has not come to yet is not a reason."""
    found = list(read["blocks"])
    if is_open and state_of(run, "risk") != journal.DONE and read["integrity"] == VERDICT_ERROR:
        found = [one for one in found if not one.startswith("test_integrity_")]
    if is_open and check["outcome"] is None:
        found = [one for one in found if not one.startswith("check_")]
    tested, now = str(check["commit"] or "").lower(), str(read["commit"] or "").lower()
    if check["outcome"] and tested != now:
        found.append("tested_another_version")
    return tuple(found)


def _review(read: Mapping[str, Any]) -> Tuple[str, int]:
    review, found, blocks = read["review"], read["review_found"] or {}, read["blocks"]
    if not review["present"]:
        return (words.REVIEW_MISSING if "review_attestation_missing" in blocks else words.REVIEW_NONE), 0
    if not review["verified"] or "review_attestation_invalid" in blocks:
        return words.REVIEW_INVALID, 0
    if not review["commit_matches"]:
        return words.REVIEW_STALE, 0
    if review["blocking"]:
        return words.REVIEW_BLOCKING, _number(found.get("blocking_count"))
    if not isinstance(found.get("findings_count"), int):
        return words.REVIEW_INVALID, 0
    return (words.REVIEW_NOTES, _number(found["findings_count"])) if found["findings_count"] else (words.REVIEW_CLEAN, 0)


def _asked(run: WorkflowRun, read: Mapping[str, Any]) -> Optional[Asked]:
    coverage = read["coverage"]
    if not coverage["expected"]:
        return None
    spec = extract_spec_projection(run) or {}
    texts = {str(one.get("id")): plain(one.get("text") or one.get("statement") or one.get("description"), 160)
             for one in spec.get("acceptance_criteria") or () if isinstance(one, Mapping)}
    left = [texts.get(one) or one for one in (*coverage["failed"], *coverage["missing"])]
    return Asked(len(coverage["expected"]), len(coverage["verified"]), tuple(left))


def _passed(run: WorkflowRun, step_id: str) -> Optional[bool]:
    """How the build, or the check of the alerts, ended. None when it was skipped or not made."""
    answer = _step_answer(_step_entry(run, step_id))
    if state_of(run, step_id) == journal.FAILED:
        return False
    if state_of(run, step_id) != journal.DONE or answer.get("skipped") is True:
        return None
    return answer.get("passed") is True


# --- how it ended ---------------------------------------------------------------------------------------------------------------------------

def _ending(run: WorkflowRun, rows: Rows) -> Dict[str, Any]:
    refused = next((card for card in rows.cards if card.status == GrantStatus.DENIED.value), None)
    stage = _question_stage([str(refused.details.get("step"))]) or words.OVER if refused is not None else words.OVER
    # A no ends the run in the engine's next round. A plan that is refused ends it as a failure, which it is not.
    if refused is not None and (run.state == STOPPED or stage in (words.APPROVAL, words.PLAN)):
        return {"ended": words.SAID_NO, "ended_by": rows.names.get(person_in(refused.revoked_by) or 0), "stage": stage,
                "ended_why": refused.details.get("reason")}
    if run.state in OPEN_STATES:
        return {}
    if run.state == STOPPED:
        said = str(run.outcome or "")
        return {"ended": words.BY_HAND, "ended_by": plain(said[len(STOPPED_BY):], MAX_NAME) if said.startswith(STOPPED_BY) else None}
    return {"ended": words.BROKE} if run.state == FAILED else {}


def _ended_early(run: WorkflowRun, *, complete: bool) -> Optional[str]:
    if run.state in OPEN_STATES or complete:
        return None
    agreed = _step_answer(_step_entry(run, "agree"))
    if agreed.get("cannot-do") is True or any(state_of(run, step) == journal.DONE for step in _REFUSED_STEPS):
        return words.CANNOT_DO
    return words.UNCLEAR if agreed.get("clear") is False else None


def _approvers(rows: Rows) -> Tuple[str, ...]:
    found = [person_in(card.granted_by) for card in rows.cards
             if card.status == GrantStatus.GRANTED.value and card.details.get("step") in APPROVAL_STEP_IDS]
    return tuple(dict.fromkeys(rows.names[one] for one in found if one is not None and one in rows.names))


def _needs(run: WorkflowRun, sensitive: Optional[bool]) -> Optional[int]:
    policy = _extract_policy(run)["policy"]
    if policy is None or sensitive is None:
        return None
    return 2 if sensitive and policy in _TWO_FOR_SENSITIVE else 1


def _utc(at: datetime) -> datetime:
    """The audit log keeps its times in UTC without saying so."""
    return at if at.tzinfo is not None else at.replace(tzinfo=timezone.utc)


def _sent_back(run: WorkflowRun, rows: Rows, maker: Optional[str]) -> Optional[SentBack]:
    """That this check was sent back. One that came after it looked at the same version again, so it is judged again."""
    row = rows.sent_back
    if row is None or (at := _utc(row.created_at)) < _utc(run.started_at):
        return None
    details = row.details if isinstance(row.details, Mapping) else {}
    by = rows.names.get(row.user_id) if row.user_id is not None else None
    return SentBack(at=at.isoformat(), to=plain(details.get("to"), MAX_NAME) or maker, by=by)


# --- a release -------------------------------------------------------------------------------------------------------------------------------------

def release_of(run: WorkflowRun, kind: str, rows: Rows) -> Optional[str]:
    """How far the release of this build, or of this change, has come."""
    if rows.release is not None:
        return _release_state(rows)
    if kind != RELEASE:
        return None
    entry = _step_entry(run, "verify-build")
    if entry.get("state") == journal.DONE:
        if _step_answer(entry).get("verified") is not True:
            return words.NOT_GENUINE
        return release_states.REQUESTED if run.state in OPEN_STATES else words.NOT_ASKED
    return words.VERIFYING if run.state in OPEN_STATES else words.NOT_VERIFIED


def _release_state(rows: Rows) -> str:
    """The same reading as ``release_state.read_release_live_state``, over rows that are loaded already."""
    release, proposal, rollback = rows.release, rows.proposal, rows.rollback
    if rollback is not None and rollback.state == release_states.VERIFIED:
        return release_states.ROLLED_BACK
    if proposal is None:
        return {RELEASE_STATUS_RELEASED: release_states.VERIFIED, RELEASE_STATUS_ROLLED_BACK: release_states.ROLLED_BACK}.get(
            release.status, "not_known")
    if proposal.state in (release_states.EXPIRED, release_states.DECLINED) and proposal.collected_at is not None:
        return words.PERHAPS_OUT
    return proposal.state


# --- all of it --------------------------------------------------------------------------------------------------------------------------------------

def _newer(rows: Rows, commit: Optional[str]) -> Optional[bool]:
    if rows.pull is None or not commit:
        return None
    return rows.pull.commit.lower() != commit.lower()


def _on_github(rows: Rows, commit: Optional[str]) -> Dict[str, Any]:
    pull = rows.pull
    return {"asked_github": rows.asked_github, "is_silent": rows.asked_github and pull is None, "newer_version": _newer(rows, commit),
            "merged_there": pull is not None and pull.is_merged, "closed": pull is not None and not pull.is_open and not pull.is_merged}


def facts_of(run: WorkflowRun, rows: Rows) -> ChangeFacts:
    kind = _workflow_kind(run)
    maker, base = _maker(run, kind, rows), {"kind": kind, "state": run.state, "what": title_of(run, rows.source)}
    ending = _ending(run, rows)
    if kind == RELEASE:
        return ChangeFacts(**{**base, "maker": maker, "release": release_of(run, kind, rows), "has_app": rows.app is not None, **ending})
    read, (tests, check) = read_blocks(run, rows.review), _tests(run)
    review, found = _review(read)
    risk, complete = _extract_risk(run), _complete(run, kind)
    stage = stage_of(run, kind)
    has_yes = _said_yes(rows, stage)
    approved = (has_yes and stage == words.APPROVAL) or any(state_of(run, step) == journal.DONE for step in APPROVAL_STEP_IDS)
    return ChangeFacts(**{
        **base, "maker": maker, "stage": _AFTER_YES[stage] if has_yes else stage, "stuck": any(isinstance(one, Mapping) and one.get("stuck") for one in run.waits or ()),
        "tests": tests, "blocks": _blocks(run, read, check, is_open=run.state in OPEN_STATES), "complete": complete,
        "review": review, "review_count": found, "asked": _asked(run, read), "sensitive": risk["is_sensitive"], "risks": tuple(risk["reasons"]),
        "looked_for": tuple(risk["looked_for"]),
        "build": _passed(run, "build"), "alerts": _passed(run, "alert-rules-check"),
        **_on_github(rows, read["commit"]), "newer_check": rows.newest_check is not None,
        "escalated": any(state_of(run, step) not in (None, journal.OFF) for step in ("escalate-checks", "escalate-review", *HELP_STEPS)),
        "needs": _needs(run, risk["is_sensitive"]), "approved": approved, "approved_by": _approvers(rows),
        "merges_itself": kind == TICKET and _merge_policy_allows_sync(rows.app, str(facts_in(run).get("repo") or "")),
        "merged": bool((_extract_merge(run, kind) or {}).get("merged")), "ended_early": _ended_early(run, complete=complete),
        "release": release_of(run, kind, rows), "test_copy": rows.test_copy, "has_pull": bool(facts_in(run).get("repo") and pull_of(run)),
        "has_app": rows.app is not None, "is_app_clear": rows.is_app_clear, "sent_back": (sent := _sent_back(run, rows, maker)),
        "sent_before": rows.sent_back is not None and sent is None, **ending,
    })


def at_of(run: WorkflowRun) -> str:
    """When something last happened to it."""
    ended = [str(entry["ended"]) for entry in journal.steps(run).values() if isinstance(entry, Mapping) and entry.get("ended")]
    if run.ended_at is not None:
        return run.ended_at.isoformat()
    return max(ended) if ended else run.started_at.isoformat()


__all__ = ["HELP_STEPS", "LivePull", "PLAN_STEP", "QUESTION_STEPS", "Rows", "SENT_BACK_ACTION", "US", "at_of", "because_of", "facts_in", "facts_of",
           "github_maker", "pull_of", "stage_of", "state_of", "title_of"]
