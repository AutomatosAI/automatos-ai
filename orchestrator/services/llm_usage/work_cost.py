"""What the workspace's work cost, and what came of it (PRD-307 Wave 3).

Every model call of a period is placed on the piece of work that made it: a task (a board ticket), a Mission or a
Playbook run. The rows are the ones the Costs page sums (never the activity sync's copies), so the outcomes below
add up to that page's total:

- ``finished``: a ticket that is done, a Mission or a Playbook run that completed;
- ``failed``: work that failed, so its spend gave nothing back;
- ``stopped``: work that was cancelled, or a ticket closed without being done;
- ``open``: work still going, waiting for a review or not started again yet;
- ``other``: every call booked to no such work: chats, agents' check-ins, sessions opened in a terminal, embeddings,
  and work deleted since.

A Mission's planning, steps and checks belong to their Mission and a Playbook step's ticket to its run, so nothing is
counted twice.

**The cost of one finished piece of work** is everything spent on the work that has ended (finished, failed and
stopped) divided by the pieces that finished: a run that failed twice before it worked cost all three. A piece whose
every call ran on a subscription (a Claude Code session) has no dollar figure, so it is counted apart and never lowers
the average. With no finished piece that used an API, there is no average (None), never $0.

A piece that began before the period counts what it spent inside the period.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.llm.usage_tracker import TIER_SUBSCRIPTION
from services.llm_usage.reads import ACTIVITY_SYNC_REQUEST_TYPE
from services.llm_usage.shapes import FinishedWorkCost, PlaybookCost, WorkCost, WorkSpend
from services.playbook_stats import UNNAMED
from services.run_cancel import MISSION_CARD, MISSION_STEP, PLAYBOOK_CARD, PLAYBOOK_STEP_PREFIX

TASK, MISSION, PLAYBOOK, OTHER = "task", "mission", "playbook", "other"
FINISHED, FAILED, STOPPED, OPEN = "finished", "failed", "stopped", "open"
OUTCOMES = (FINISHED, FAILED, STOPPED, OPEN, OTHER)
ENDED = (FINISHED, FAILED, STOPPED)
# A ticket's status, a Mission's state and a Playbook run's status, as an outcome; any other one is still open.
OUTCOME_BY_STATUS = {"done": FINISHED, "completed": FINISHED, "failed": FAILED, "cancelled": STOPPED,
                     "closed": STOPPED}

# How ``llm_usage.execution_id`` names the thing that spent (a Playbook run is named by its own id alone).
TICKET_PREFIX = "board_task:"
MISSION_PREFIX = "mission:"
WORKFLOW_RUN_PREFIX = "workflow_run:"
HEARTBEAT_CARD = "heartbeat"
MISSION_SESSION_CARD = "mission"  # a Mission step's card that a session on someone's computer runs
# Tickets that are not a task someone asked for: another piece of work's card, or an agent's check-in.
NOT_A_TASK = (PLAYBOOK_CARD, MISSION_CARD, MISSION_STEP, MISSION_SESSION_CARD, HEARTBEAT_CARD)

PLAYBOOKS_SHOWN = 20  # the costliest ones; ``playbooks_total`` says how many there are
USD_DECIMALS = 6
PERCENT_DECIMALS = 1

# One row per kind of work, status and Playbook: the database does the adding up, whatever the number of calls.
_SPEND_BY_WORK = text("""
    WITH spend AS (
        SELECT execution_id, SUM(total_cost) AS cost_usd, SUM(total_tokens) AS tokens,
               COALESCE(SUM(total_tokens) FILTER (WHERE tier = :plan_tier), 0) AS plan_tokens,
               COUNT(*) FILTER (WHERE tier <> :plan_tier) AS api_calls
        FROM llm_usage
        WHERE workspace_id = CAST(:workspace_id AS uuid) AND created_at >= :since AND request_type <> :sync_copy
        GROUP BY execution_id
    ), traced AS (
        SELECT s.cost_usd, s.tokens, s.plan_tokens, s.api_calls,
               CASE WHEN COALESCE(card.orchestration_run_id, step.run_id) IS NOT NULL
                         THEN :mission_prefix || CAST(COALESCE(card.orchestration_run_id, step.run_id) AS text)
                    WHEN card.source_type = :playbook_card AND card.source_id LIKE :playbook_step_like
                         THEN split_part(card.source_id, :separator, 2)
                    WHEN card.source_type = :playbook_card THEN card.source_id
                    ELSE s.execution_id END AS work,
               CASE WHEN COALESCE(card.orchestration_run_id, step.run_id) IS NULL
                         AND card.source_type <> ALL(:not_a_task) THEN card.status END AS task_status
        FROM spend s
        LEFT JOIN board_tasks card ON card.workspace_id = CAST(:workspace_id AS uuid)
              AND s.execution_id = :ticket_prefix || CAST(card.id AS text)
        LEFT JOIN orchestration_tasks step ON step.id = card.orchestration_task_id
    ), pieces AS (
        SELECT work, MAX(task_status) AS task_status, SUM(cost_usd) AS cost_usd, SUM(tokens) AS tokens,
               SUM(plan_tokens) AS plan_tokens, SUM(api_calls) AS api_calls
        FROM traced GROUP BY work
    ), placed AS (
        SELECT p.cost_usd, p.tokens, p.plan_tokens, p.api_calls, run.recipe_id, playbook.name AS playbook_name,
               CASE WHEN mission.id IS NOT NULL OR wf_run.id IS NOT NULL THEN :mission
                    WHEN run.id IS NOT NULL THEN :playbook
                    WHEN p.task_status IS NOT NULL THEN :task ELSE :other END AS kind,
               COALESCE(
                   mission.state,
                   CASE WHEN wf_run.state = 'failed' THEN 'failed'
                        WHEN wf_run.state = 'stopped' THEN 'cancelled'
                        WHEN wf_run.state = 'finished' AND wf_run.outcome = 'failed' THEN 'failed'
                        WHEN wf_run.state = 'finished' THEN 'completed'
                        ELSE wf_run.state END,
                   run.status,
                   p.task_status
               ) AS status
        FROM pieces p
        LEFT JOIN orchestration_runs mission ON mission.workspace_id = CAST(:workspace_id AS uuid)
              AND p.work = :mission_prefix || CAST(mission.id AS text)
        LEFT JOIN workflow_runs wf_run ON wf_run.workspace_id = CAST(:workspace_id AS uuid)
              AND p.work = :workflow_run_prefix || CAST(wf_run.id AS text)
        LEFT JOIN recipe_executions run ON run.workspace_id = CAST(:workspace_id AS uuid) AND run.execution_id = p.work
        LEFT JOIN workflow_recipes playbook ON playbook.id = run.recipe_id
              AND playbook.workspace_id = CAST(:workspace_id AS uuid)
    )
    SELECT kind, status, recipe_id, playbook_name, COUNT(*) AS pieces,
           COUNT(*) FILTER (WHERE api_calls > 0) AS api_pieces, SUM(cost_usd) AS cost_usd, SUM(tokens) AS tokens,
           SUM(plan_tokens) AS plan_tokens
    FROM placed GROUP BY kind, status, recipe_id, playbook_name
""")


@dataclass(frozen=True)
class Spend:
    """What the pieces of work of one kind, outcome and Playbook spent; ``api_pieces`` made at least one API call."""

    kind: str
    outcome: str
    recipe_id: Optional[int]
    playbook_name: Optional[str]
    pieces: int
    api_pieces: int
    cost_usd: float
    tokens: int
    plan_tokens: int


def _spend(row: Any) -> Spend:
    outcome = OTHER if row.kind == OTHER else OUTCOME_BY_STATUS.get(row.status, OPEN)
    return Spend(kind=row.kind, outcome=outcome, recipe_id=row.recipe_id, playbook_name=row.playbook_name,
                 pieces=int(row.pieces), api_pieces=int(row.api_pieces), cost_usd=float(row.cost_usd or 0),
                 tokens=int(row.tokens or 0), plan_tokens=int(row.plan_tokens or 0))


def spend_by_work(db: Session, workspace_id: Any, since: datetime) -> List[Spend]:
    """The workspace's calls since ``since`` (naive UTC, as ``llm_usage.created_at``), placed on their work."""
    rows = db.execute(_SPEND_BY_WORK, {
        "workspace_id": str(workspace_id), "since": since, "sync_copy": ACTIVITY_SYNC_REQUEST_TYPE,
        "plan_tier": TIER_SUBSCRIPTION, "ticket_prefix": TICKET_PREFIX, "mission_prefix": MISSION_PREFIX,
        "workflow_run_prefix": WORKFLOW_RUN_PREFIX,
        "playbook_card": PLAYBOOK_CARD, "playbook_step_like": f"{PLAYBOOK_STEP_PREFIX}%", "separator": ":",
        "not_a_task": list(NOT_A_TASK), "task": TASK, "mission": MISSION, "playbook": PLAYBOOK, "other": OTHER,
    }).fetchall()
    return [_spend(row) for row in rows]


def _with(spends: Iterable[Spend], outcomes: Sequence[str]) -> List[Spend]:
    return [spend for spend in spends if spend.outcome in outcomes]


def _usd(spends: Iterable[Spend]) -> float:
    return round(sum(spend.cost_usd for spend in spends), USD_DECIMALS)


def _pieces(spends: Iterable[Spend]) -> int:
    return sum(spend.pieces for spend in spends)


def _cost_per_finished(spends: Sequence[Spend]) -> Optional[float]:
    """Everything spent on the work that ended, per finished piece that used an API; None when there is none."""
    finished = sum(spend.api_pieces for spend in _with(spends, (FINISHED,)))
    return round(_usd(_with(spends, ENDED)) / finished, USD_DECIMALS) if finished else None


def _finished_work(spends: Sequence[Spend]) -> FinishedWorkCost:
    finished = _with(spends, (FINISHED,))
    return FinishedWorkCost(finished=_pieces(finished),
                            finished_on_plan=sum(spend.pieces - spend.api_pieces for spend in finished),
                            ended_cost_usd=_usd(_with(spends, ENDED)), cost_per_finished_usd=_cost_per_finished(spends))


def _outcome_line(spends: Sequence[Spend], outcome: str) -> WorkSpend:
    of_it = _with(spends, (outcome,))
    return WorkSpend(outcome=outcome, pieces=None if outcome == OTHER else _pieces(of_it), cost_usd=_usd(of_it),
                     tokens=sum(spend.tokens for spend in of_it), plan_tokens=sum(spend.plan_tokens for spend in of_it))


def _playbook_line(recipe_id: int, spends: Sequence[Spend]) -> PlaybookCost:
    failed = _with(spends, (FAILED,))
    return PlaybookCost(
        recipe_id=recipe_id, name=spends[0].playbook_name or UNNAMED.format(id=recipe_id), runs=_pieces(spends),
        success_runs=_pieces(_with(spends, (FINISHED,))), failed_runs=_pieces(failed),
        plan_runs=sum(spend.pieces - spend.api_pieces for spend in spends), total_cost_usd=_usd(spends),
        cost_per_success_usd=_cost_per_finished(spends), failed_cost_usd=_usd(failed),
        failed_plan_runs=sum(spend.pieces - spend.api_pieces for spend in failed),
        tokens=sum(spend.tokens for spend in spends))


def _playbook_lines(runs: Sequence[Spend]) -> List[PlaybookCost]:
    """One line per Playbook, the costliest first, then the one that used most tokens."""
    by_playbook: Dict[int, List[Spend]] = {}
    for spend in runs:
        by_playbook.setdefault(spend.recipe_id, []).append(spend)
    lines = [_playbook_line(recipe_id, spends) for recipe_id, spends in by_playbook.items()]
    return sorted(lines, key=lambda line: (-line.total_cost_usd, -line.tokens, line.name))


def summed_up(spends: Sequence[Spend]) -> WorkCost:
    """``spends`` as the answer: the total, the cost of one finished piece of each kind, what failed, the split by
    outcome and the Playbooks."""
    total, failed = _usd(spends), _with(spends, (FAILED,))
    of_kind = {kind: [spend for spend in spends if spend.kind == kind] for kind in (TASK, MISSION, PLAYBOOK)}
    playbooks = _playbook_lines(of_kind[PLAYBOOK])
    return WorkCost(
        total_cost_usd=total,
        tasks=_finished_work(of_kind[TASK]),
        missions=_finished_work(of_kind[MISSION]),
        playbook_runs=_finished_work(of_kind[PLAYBOOK]),
        failed_cost_usd=_usd(failed),
        failed_tokens=sum(spend.tokens for spend in failed),
        wasted_spend_pct=round(_usd(failed) / total * 100, PERCENT_DECIMALS) if total > 0 else None,
        outcomes=[_outcome_line(spends, outcome) for outcome in OUTCOMES],
        playbooks=playbooks[:PLAYBOOKS_SHOWN],
        playbooks_total=len(playbooks))


def work_cost(db: Session, workspace_id: Any, since: datetime) -> WorkCost:
    """What the workspace's work since ``since`` (naive UTC) cost and what came of it. A failed read raises: the
    caller says so, and never answers $0."""
    return summed_up(spend_by_work(db, workspace_id, since))


__all__ = ["PLAYBOOKS_SHOWN", "Spend", "spend_by_work", "summed_up", "work_cost"]
