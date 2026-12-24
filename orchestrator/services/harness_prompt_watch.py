"""PRD-294 §4.7 Watch (US-306): HARNESS watches a change it made to a stored prompt, and suggests undoing it.

After a ``prompt_change`` goes live, HARNESS re-runs the prompt's cases once a week for
HARNESS_POST_CHANGE_MAX_WEEKS weeks: a run started by the system (``prompt_route_check.start_system_run``),
the version HARNESS made live as its draft arm and the version it replaced as its live arm, on the route the
prompt's call site takes now, booked as ``prompt_test`` (overhead, D15).

* **Queueing** (:func:`queue_watch_runs`, from the HARNESS prompt job, ``services.harness_prompt_jobs``): one
  run per applied change whose check is not over (``harness_post_change.post_weeks``), while the version it
  made live is still live, at most ``HARNESS_POST_CHANGE_MAX_WEEKS`` runs and none within ``WATCH_RUN_GAP`` of
  the last. A prompt with a run in progress is skipped this week.
* **Judging** (:func:`judge`, the post-change check's metric for the kind, through
  ``harness_post_change.judge_prompt_change``): the finished watch runs' passes, summed. Fewer passes by the
  version HARNESS made live than by the version it replaced is a fall: a ``prompt_rollback`` is suggested,
  its own Approvals card, unless an earlier one for the change is settled. No watch run finished yet, a
  version gone, or the version no longer live: nothing is judged, and the report line says why.

Reads, and the runs it starts; no platform action, no tool executor, no model call (FR-12).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.harness import LEDGER_APPLIED, HarnessTaskLedger
from core.models.system_prompts import (
    RUN_DONE,
    VERSION_LIVE,
    SystemPrompt,
    SystemPromptTestRun,
    SystemPromptVersion,
)
from services import harness_changes as hc

logger = logging.getLogger(__name__)

# One re-run a week: a tick that comes a day early still finds last week's run.
WATCH_RUN_GAP = timedelta(days=6)

GONE = "the prompt, or a version this change names, is no longer there"
NOT_LIVE = "version {applied} is no longer live, so there is nothing to judge"
WAITING = "no weekly re-run of its cases has finished yet"
NONE_JUDGED = "in {runs} weekly re-run(s), none of the {excluded} case run(s) could be judged"
HELD = ("in {runs} weekly re-run(s), version {applied} passed {applied_passed} of {cases} case runs and "
        "version {replaced}, which it replaced, passed {replaced_passed}: held up")
FELL = ("in {runs} weekly re-run(s), version {applied} passed {applied_passed} of {cases} case runs and "
        "version {replaced}, which it replaced, passed {replaced_passed}")
WATCH_NOTES = " ({applied_cut} cut off on version {applied}, {replaced_cut} on version {replaced}; {excluded} left out)"
SUGGESTED = "HARNESS suggests rolling it back to version {replaced} (see the suggested changes)"
SETTLED = "an earlier card to undo it is {state}"
EXPECTED = "{name} passes its cases as version {replaced} did"


@dataclass(frozen=True)
class Watched:
    """The prompt a change named, the version it made live and the version that one replaced."""

    prompt_id: Any
    slug: str
    name: str
    applied: SystemPromptVersion
    replaced: SystemPromptVersion


@dataclass(frozen=True)
class Tally:
    """The finished watch runs of one change, summed: counted case runs, passes, cut-offs and exclusions."""

    runs: int
    cases: int
    applied_passed: int
    replaced_passed: int
    applied_cut: int = 0
    replaced_cut: int = 0
    excluded: int = 0

    @property
    def fell(self) -> bool:
        return self.applied_passed < self.replaced_passed


def _naive_utc(moment: datetime) -> datetime:
    """A ledger moment as the runs table stores its own: naive, in UTC."""
    return moment.astimezone(timezone.utc).replace(tzinfo=None) if moment.tzinfo else moment


def _number(value: Any) -> Optional[int]:
    number = value.get(hc.VERSION_KEY) if isinstance(value, Mapping) else None
    return number if isinstance(number, int) and not isinstance(number, bool) else None


def _version(db: Session, prompt_id: Any, number: Optional[int]) -> Optional[SystemPromptVersion]:
    if number is None:
        return None
    return (db.query(SystemPromptVersion)
            .filter(SystemPromptVersion.prompt_id == prompt_id, SystemPromptVersion.version_number == number).first())


def watched_versions(db: Session, row: HarnessTaskLedger) -> Optional[Watched]:
    """The prompt and the two versions the change names; None when any of them is gone."""
    prompt = db.query(SystemPrompt).filter(SystemPrompt.slug == row.target_slug).first()
    if prompt is None:
        return None
    applied = _version(db, prompt.id, _number(row.proposed_value))
    replaced = _version(db, prompt.id, _number(row.prior_value))
    if applied is None or replaced is None:
        return None
    return Watched(prompt.id, prompt.slug, prompt.display_name, applied, replaced)


def watch_runs(db: Session, watched: Watched, since: datetime) -> List[SystemPromptTestRun]:
    """The system's runs of the applied version against the replaced one since the change applied, oldest
    first. HARNESS's own test of the draft, before it applied, is not one of them."""
    return (db.query(SystemPromptTestRun)
            .filter(SystemPromptTestRun.prompt_id == watched.prompt_id,
                    SystemPromptTestRun.draft_version_id == watched.applied.id,
                    SystemPromptTestRun.live_version_id == watched.replaced.id,
                    SystemPromptTestRun.started_by.is_(None),
                    SystemPromptTestRun.started_at >= _naive_utc(since))
            .order_by(SystemPromptTestRun.started_at).all())


def _score_entry(entry: Any) -> Tuple[int, int, int, int, int, int]:
    """(cases, applied_passed, replaced_passed, applied_cut, replaced_cut, excluded) for one result entry."""
    from core.services.prompt_answers import CUT, unusable_reason

    if not isinstance(entry, Mapping):
        return 0, 0, 0, 0, 0, 1
    draft, live = entry.get("draft"), entry.get("live")
    d_reason, l_reason = unusable_reason(draft), unusable_reason(live)
    if (d_reason not in (None, CUT)) or (l_reason not in (None, CUT)) or (d_reason == CUT and l_reason == CUT):
        return 0, 0, 0, 0, 0, 1
    if d_reason == CUT:
        return 1, 0, int(bool(live.get("passed"))), 1, 0, 0
    if l_reason == CUT:
        return 1, int(bool(draft.get("passed"))), 0, 0, 1, 0
    return 1, int(bool(draft.get("passed"))), int(bool(live.get("passed"))), 0, 0, 0


def tally(runs: List[SystemPromptTestRun]) -> Tally:
    """The finished runs' counted case runs, passes, one-sided cut-offs and exclusions (PRD-317 §5.1)."""
    done = [run for run in runs if run.state == RUN_DONE and ((run.cases_run or 0) > 0 or bool(run.results))]
    totals = [0, 0, 0, 0, 0, 0]
    for run in done:
        raw_results = getattr(run, "results", None)
        if not isinstance(raw_results, (list, tuple)) or len(raw_results) == 0:
            totals[0] += int(run.cases_run or 0)
            totals[1] += int(run.draft_passed or 0)
            totals[2] += int(run.live_passed or 0)
            continue
        for entry in raw_results:
            for idx, delta in enumerate(_score_entry(entry)):
                totals[idx] += delta
    return Tally(runs=len(done), cases=totals[0], applied_passed=totals[1], replaced_passed=totals[2],
                 applied_cut=totals[3], replaced_cut=totals[4], excluded=totals[5])


def _rollback(row: HarnessTaskLedger, watched: Watched, counted: Tally, why: str) -> hc.Proposal:
    """The rollback of the change: the version it replaced, live again."""
    applied, replaced = watched.applied.version_number, watched.replaced.version_number
    return hc.Proposal(
        target_id=None, target_slug=watched.slug, target_name=watched.name,
        current_value={hc.VERSION_KEY: applied},
        proposed_value={hc.VERSION_KEY: replaced, hc.ROLLBACK_RX_KEY: row.rx_id},
        rationale=why, expected_improvement=EXPECTED.format(name=watched.name, replaced=replaced),
        evidence={"rolls_back": row.rx_id, "metric": hc.PROMPT_PASS_RATE, "watch_runs": counted.runs,
                  "case_runs": counted.cases, "applied_passed": counted.applied_passed,
                  "replaced_passed": counted.replaced_passed},
    )


def judge(db: Session, row: HarnessTaskLedger, settled: Optional[str]) -> Any:
    """The post-change check's judgement of one applied prompt change: a ``PromptJudged``."""
    from services.harness_post_change import PromptJudged

    def judged(done: bool, why: str, rollback: Optional[hc.Proposal] = None) -> PromptJudged:
        return PromptJudged(row.rx_id, row.target_slug, row.applied_at, judged=done, why=why, rollback=rollback)

    watched = watched_versions(db, row)
    if watched is None:
        return judged(False, GONE)
    if watched.applied.status != VERSION_LIVE:
        return judged(False, NOT_LIVE.format(applied=watched.applied.version_number))
    counted = tally(watch_runs(db, watched, row.applied_at))
    if counted.runs == 0:
        return judged(False, WAITING)
    if counted.cases == 0:
        return judged(False, NONE_JUDGED.format(runs=counted.runs, excluded=counted.excluded))
    figures = {"runs": counted.runs, "cases": counted.cases, "applied": watched.applied.version_number,
               "replaced": watched.replaced.version_number, "applied_passed": counted.applied_passed,
               "replaced_passed": counted.replaced_passed, "applied_cut": counted.applied_cut,
               "replaced_cut": counted.replaced_cut, "excluded": counted.excluded}
    notes = (WATCH_NOTES.format(**figures)
             if (counted.applied_cut or counted.replaced_cut or counted.excluded) else "")
    if not counted.fell:
        return judged(True, HELD.format(**figures) + notes)
    fell = FELL.format(**figures) + notes
    if settled is not None:
        return judged(True, f"{fell}; {SETTLED.format(state=settled)}")
    return judged(True, f"{fell}; {SUGGESTED.format(replaced=figures['replaced'])}",
                  _rollback(row, watched, counted, fell))


# ------------------------------------------------------------------ the weekly re-runs


def _due(db: Session, row: HarnessTaskLedger, cur_week: str, max_weeks: int,
         now: datetime) -> Optional[Watched]:
    """The change's versions when a watch run of it is due now, else None."""
    from services.harness_post_change import post_weeks

    if post_weeks(row.applied_at, cur_week, max_weeks) is None:
        return None
    watched = watched_versions(db, row)
    if watched is None or watched.applied.status != VERSION_LIVE:
        return None
    runs = watch_runs(db, watched, row.applied_at)
    if len(runs) >= max_weeks or (runs and runs[-1].started_at > _naive_utc(now) - WATCH_RUN_GAP):
        return None
    return watched


def _start(db: Session, watched: Watched, workspace_id: str) -> bool:
    """One watch run on the route the prompt's call site takes now; False when none could start (logged)."""
    from core.services.prompt_route_check import SystemRun, route_now, start_system_run

    route = route_now(db, watched.slug, workspace_id)
    if route is None:
        logger.warning("[HARNESS] %s: its model is not set or not allowed; no weekly re-run", watched.slug)
        return False
    wanted = SystemRun(prompt_id=watched.prompt_id, slug=watched.slug, draft_version_id=watched.applied.id,
                       live_version_id=watched.replaced.id, route=route)
    return start_system_run(db, wanted, workspace_id, lambda _db, _run: None) is not None


def queue_watch_runs(db: Session, workspace_id: str, cur_week: str, max_weeks: int,
                     now: Optional[datetime] = None) -> int:
    """This week's re-run of each applied HARNESS prompt change in the workspace that is due one; how many
    started. One that cannot start is logged and the others still start."""
    moment = now or datetime.now(timezone.utc)
    rows = (db.query(HarnessTaskLedger)
            .filter(HarnessTaskLedger.workspace_id == UUID(str(workspace_id)), HarnessTaskLedger.kind == hc.PROMPT_CHANGE,
                    HarnessTaskLedger.state == LEDGER_APPLIED, HarnessTaskLedger.applied_at.isnot(None))
            .order_by(HarnessTaskLedger.id).all())
    started = 0
    for row in rows:
        try:
            watched = _due(db, row, cur_week, max_weeks, moment)
            started += int(watched is not None and _start(db, watched, workspace_id))
        except Exception:
            db.rollback()
            logger.exception("[HARNESS] The weekly re-run of %s (%s) could not start", row.target_slug, row.rx_id)
    return started


__all__ = ["Tally", "WATCH_RUN_GAP", "Watched", "judge", "queue_watch_runs", "tally", "watch_runs",
           "watched_versions"]
