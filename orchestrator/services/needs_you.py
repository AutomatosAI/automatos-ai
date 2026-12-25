"""PRD-252 R5 — one "Needs you" number: what waits for the owner, counted once.

Five counters had five definitions. The Board tab badge counted every open
ticket; ATTENTION counted a grant-blocked ticket twice (the ticket and its
grant); the Needs you widget left out failures; Auto's pill counted questions
and "decisions", read from a super-admin-only endpoint. Needs you is now:

* tickets in Review that are the owner's to judge. A mission step in Review
  waits for its mission's own check. A mission's card in Review is the mission
  waiting for its plan's approval, so it is counted once, as an approval;
* open questions;
* pending approvals that can still be given: approval grants that have not
  lapsed, and missions waiting for their plan's approval (each with its card's
  number);
* stuck tickets: ones nothing will move until the owner does (F246);
* failed tickets, until the owner deals with them (a failed mission step is its
  mission's to handle).

F246 (night 7): Needs you missed whatever was not a plain Review or failed
card. A failure dropped out after a day though nobody had dealt with it;
approvals stayed after they lapsed or after their card was cancelled; mission
plans had no card number; and stuck cards were never counted.

F274 (night 7b): the rows did not say what they were. An approval named its
ticket's number as ``ticket_number`` where every other row says ``number``, so
#0188's plan and #0192's assignment read as having none; #0192's was titled with
the gate's policy sentence, not the ticket; and the steps a failed mission left
open carried no mission (#0176.9-.12), so one mission read as five decisions.
Every row now names its ticket as ``number``, a ticket's approval is titled with
the ticket, and a step whose mission ended carries that mission: it opens the
mission, where it is resumed or let go, and the widget lists its steps as one.

F293 (night 8): what waited for the owner was missed, and what didn't was counted.
- A mission that paused at its budget (#0356, #0383, #0400) or when the AI credit
  ran out (#0458) waits for the owner to raise it, or top up, and press Resume. It
  is stuck, and its row opens the mission.
- So is a step that failed its mission's check while the mission ran on with
  nothing moving (#0352.2, #0433's steps).
- A card nobody worked on is not a review: Auto made #0251 and #0386 straight into
  Review, with no run and no answer.
- A mission step's row names its mission (``mission_id``, its card's number and
  title), as a mission's own row does. What a row opens is said apart (``opens``):
  a step waiting for the owner's check opens the step, where it is approved or
  sent back; the mission's decisions open the mission.

Approval grants are decided by owners, admins and editors only (the grants API,
PRD-266 D16), so for a member or a viewer they are neither counted nor listed.
PRD-292: questions are answered by members too, so a member's number counts and
lists the open questions they answer: not a question card answered as an approval
(``approval_grants.answered_as_a_question``), which stays with the people who decide
approvals. A viewer reads them on the Questions tab but cannot answer
them, so a viewer's number leaves them out, as before (``Answers``). ``needs_you``
serves the count and the rows; ATTENTION and every badge read the same count.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

from services.workflow_engine import needs as workflow_needs

# Rows listed per kind: every one, in practice (F225: 25 listed 35 rows for 43). A
# kind with more says how many more; the count is always exact.
ROWS_PER_KIND = 200
KINDS = ("review", "question", "approval", "stuck", "failed")
# A card's bold, code and heading marks: a row's title is plain text.
_MARKDOWN_MARKS = re.compile(r"\*\*|`|^\s*#+\s")


class Answers(NamedTuple):
    """Which asks the reader may answer, so Needs you counts and lists them: open questions (an
    owner, admin, editor or member: PRD-292) and approval grants (an owner, admin or editor:
    PRD-266 D16). The default is both, as for the workspace's owner. PRD-320: ``person`` is the reader
    (``users.id``), who is asked what a workflow's cards name them for; None is asked none of them."""

    questions: bool = True
    approvals: bool = True
    person: Optional[int] = None


EVERY_ASK = Answers()
NO_ASK = Answers(questions=False, approvals=False)
# A mission's own card on the board (orchestration_board_bridge).
MISSION_CARD = "orchestration"
# A step card still waiting for its mission to run it.
OPEN_STEP_STATUSES = ["inbox", "assigned", "in_progress", "review", "blocked"]
# Why a stuck ticket is stuck: the `why` _STUCK_ROWS gives each one.
STUCK_NO_HOST = "no_host"                # a CLI agent's ticket, and no host that runs its CLI is online
STUCK_NO_AGENT = "no_agent"              # Assigned to nobody
STUCK_NOT_PICKED_UP = "not_picked_up"    # a playbook's card in Assigned: the board never runs one
STUCK_MISSION_ENDED = "mission_ended"    # a step whose mission ended without it
STUCK_STEP_FAILED = "step_failed"        # a step that failed its mission's check while the mission ran on
STUCK_OVER_BUDGET = "over_budget"        # a mission paused at its budget: raise it, or resume
STUCK_OUT_OF_CREDIT = "out_of_credit"    # a mission paused when the AI credit ran out: top up, then resume
STUCK_WORKFLOW = workflow_needs.WHY_STUCK  # a workflow's step that nobody can answer, or whose agent is not here (PRD-320)
STUCK_LIMIT_ASKS = "limit_asks"          # a mission the spending limit stopped at a step a person restarts (PRD-307)
# The stuck rows whose decision is their mission's: they open the mission.
MISSION_DECIDES = frozenset({STUCK_MISSION_ENDED, STUCK_STEP_FAILED, STUCK_OVER_BUDGET, STUCK_OUT_OF_CREDIT,
                             STUCK_LIMIT_ASKS})
# What a row opens (F293): the ticket in the board's viewer, or its mission.
OPENS_TICKET = "ticket"
OPENS_MISSION = "mission"

# Review, failed and mission-approval counts, scoped to the workspace. A failed
# ticket counts until it leaves Failed (F246: a '1d' window let #0003, #0004,
# #0050 and #0052 drop out though nobody had dealt with them).
_COUNTS = text("""
    SELECT
      (SELECT COUNT(*) FROM board_tasks bt
        WHERE bt.workspace_id = CAST(:ws AS uuid) AND bt.status = 'review'
          AND (bt.source_type IN ('orchestration_task', 'orchestration', 'mission') OR bt.started_at IS NOT NULL
               OR bt.completed_at IS NOT NULL OR COALESCE(btrim(bt.result), '') <> ''
               OR (bt.planning_data -> 'approval_action') IS NOT NULL)
          AND (bt.source_type NOT IN ('orchestration_task', 'orchestration')
               OR (bt.source_type = 'orchestration_task' AND bt.review_mode = 'human' AND NOT EXISTS (
                   SELECT 1 FROM orchestration_tasks ot JOIN orchestration_runs r ON r.id = ot.run_id
                    WHERE ot.id = bt.orchestration_task_id AND r.state = ANY(:ended))))) AS review,
      (SELECT COUNT(*) FROM orchestration_runs
        WHERE workspace_id = CAST(:ws AS uuid) AND state = 'awaiting_approval') AS mission_approval,
      (SELECT COUNT(*) FROM board_tasks
        WHERE workspace_id = CAST(:ws AS uuid) AND status = 'failed' AND source_type <> 'orchestration_task') AS failed
""")

# Open questions, or approvals that can still be given (``:questions`` picks the
# kind), newest first; ``of_all`` is the exact count whatever ``:limit`` lists.
# A question stays open past its expiry, as the Questions tab lists it. An
# approval past its expiry can no longer authorise anything (is_authorising), so
# it is not waiting for anyone (F246: #999 and #1000, lapsed six days). Neither
# counts once the ticket it is about is cancelled or closed (#1138 for #0093,
# #0144, #0166): the ticket a grant belongs to is the one grant_owners names.
# ``:plain_only`` keeps only the questions a member answers, as
# ``approval_grants.answered_as_a_question`` reads a row: on a ticket or a step,
# with none of the approving markers in ``details`` (PRD-292). ``:ids``, when
# given, keeps only those grants (PRD-315 2.1: ``waiting_approvals``).
_ASKS = text("""
    SELECT g.id, COUNT(*) OVER () AS of_all
      FROM approval_grants g
     WHERE g.workspace_id = CAST(:ws AS uuid) AND g.status = 'pending'
       AND g.subject_type <> 'workflow_step'  -- PRD-320: services.workflow_engine.needs says whose they are
       AND (CAST(:ids AS integer[]) IS NULL OR g.id = ANY(CAST(:ids AS integer[])))
       AND (COALESCE(g.kind, 'approval') = 'question') = CAST(:questions AS boolean)
       AND (NOT CAST(:plain_only AS boolean)
            OR (g.subject_type = ANY(CAST(:question_subjects AS text[]))
                AND NOT (COALESCE(g.details, CAST('{}' AS jsonb)) ?| CAST(:approving_markers AS text[]))))
       AND (COALESCE(g.kind, 'approval') = 'question' OR g.expires_at IS NULL OR g.expires_at > :now)
       AND NOT EXISTS (
         SELECT 1 FROM board_tasks gone
          WHERE gone.workspace_id = g.workspace_id AND gone.status IN ('cancelled', 'closed')
            AND ((g.subject_type = 'board_task' AND CAST(gone.id AS text) = g.subject_id)
              OR CAST(gone.id AS text) = g.details->>'board_task_id'
              OR (g.subject_type = 'tool_call' AND CAST(gone.orchestration_task_id AS text) = g.subject_id)))
  ORDER BY g.requested_at DESC NULLS LAST LIMIT :limit
""")

# A mission step in Review is its mission's to check, unless the owner asked to
# check it (F242: review_mode human, a step held for the owner while its mission
# waits). A step whose mission ended can no longer be let through: it is stuck. A
# card nobody worked on (never started or finished, no answer) has nothing to judge
# (F293), unless what it asks is an approval of its action (publish a post). A
# mission's ticket always counts: its mission waits on it.
_REVIEW_ROWS = text("""
    SELECT bt.id, bt.title, bt.workspace_seq, bt.source_type, bt.parent_task_id, bt.orchestration_run_id,
           a.name AS agent_name, COALESCE(bt.completed_at, bt.updated_at) AS at
      FROM board_tasks bt LEFT JOIN agents a ON a.id = bt.assigned_agent_id AND a.workspace_id = bt.workspace_id
     WHERE bt.workspace_id = CAST(:ws AS uuid) AND bt.status = 'review'
       AND (bt.source_type IN ('orchestration_task', 'orchestration', 'mission') OR bt.started_at IS NOT NULL
            OR bt.completed_at IS NOT NULL OR COALESCE(btrim(bt.result), '') <> ''
            OR (bt.planning_data -> 'approval_action') IS NOT NULL)
       AND (bt.source_type NOT IN ('orchestration_task', 'orchestration')
            OR (bt.source_type = 'orchestration_task' AND bt.review_mode = 'human' AND NOT EXISTS (
                SELECT 1 FROM orchestration_tasks ot JOIN orchestration_runs r ON r.id = ot.run_id
                 WHERE ot.id = bt.orchestration_task_id AND r.state = ANY(:ended))))
  ORDER BY at DESC NULLS LAST LIMIT :limit
""")
# A failed mission card opens its mission: its run id rides along.
_FAILED_ROWS = text("""
    SELECT bt.id, bt.title, bt.workspace_seq, bt.source_type, bt.orchestration_run_id, a.name AS agent_name,
           COALESCE(bt.completed_at, bt.updated_at) AS at, bt.planning_data
      FROM board_tasks bt LEFT JOIN agents a ON a.id = bt.assigned_agent_id AND a.workspace_id = bt.workspace_id
     WHERE bt.workspace_id = CAST(:ws AS uuid) AND bt.status = 'failed' AND bt.source_type <> 'orchestration_task'
  ORDER BY at DESC NULLS LAST LIMIT :limit
""")
# F246: a mission waiting for its plan's approval carries its card (#0031, #0126, #0176).
_MISSION_ROWS = text("""
    SELECT r.id, r.goal, r.updated_at, card.id AS card_id, card.workspace_seq
      FROM orchestration_runs r
      LEFT JOIN LATERAL (
        SELECT bt.id, bt.workspace_seq FROM board_tasks bt
         WHERE bt.workspace_id = r.workspace_id AND bt.orchestration_run_id = r.id AND bt.source_type = 'orchestration'
      ORDER BY bt.id LIMIT 1) card ON true
     WHERE r.workspace_id = CAST(:ws AS uuid) AND r.state = 'awaiting_approval'
  ORDER BY r.updated_at DESC NULLS LAST LIMIT :limit
""")
# F246: tickets nothing will move until the owner does, newest first; ``of_all``
# is the exact count. Assigned to nobody (#0067); a playbook's own card in
# Assigned, which the board never runs (#0070, #0149: rejected or re-briefed); a
# CLI agent's ticket while no host that runs its CLI is online (#0016, #0161,
# #0177: the line the board writes on it); a mission step still open after its
# mission ended (#0119.3, #0176.9-.12). A playbook step's session ticket
# ('recipe:<run>:<step>') is claimed by a CLI host, so only a no-host line stalls it.
# F274: a step's mission rides along, with its card's number and title. F293: a step
# that failed its mission's check while the mission runs on (#0352.2), and a
# mission's card while the mission is paused at its budget or for AI credit.
_STUCK_ROWS = text("""
    SELECT bt.id, bt.title, bt.workspace_seq, bt.source_type, bt.parent_task_id, bt.orchestration_run_id,
           a.name AS agent_name, bt.updated_at AS at, COUNT(*) OVER () AS of_all,
           CASE WHEN bt.source_type = 'orchestration_task' AND r.state = ANY(:ended) THEN :why_mission_ended
                WHEN bt.source_type = 'orchestration_task' THEN :why_step_failed
                WHEN bt.source_type = 'orchestration' AND r.stop_reason = :credit_pause THEN :why_out_of_credit
                WHEN bt.source_type = 'orchestration' AND r.stop_reason = :limit_pause THEN :why_limit_asks
                WHEN bt.source_type = 'orchestration' THEN :why_over_budget
                WHEN bt.blocked_reason = :no_host_line OR starts_with(bt.blocked_reason, :no_cli_host_prefix)
                  THEN :why_no_host
                WHEN bt.assigned_agent_id IS NULL THEN :why_no_agent
                ELSE :why_not_picked_up END AS why,
           r.id AS mission_run_id, card.workspace_seq AS mission_seq, COALESCE(card.title, r.goal) AS mission_title
      FROM board_tasks bt
      LEFT JOIN agents a ON a.id = bt.assigned_agent_id AND a.workspace_id = bt.workspace_id
      LEFT JOIN orchestration_tasks ot ON ot.id = bt.orchestration_task_id
      LEFT JOIN orchestration_runs r ON r.id = COALESCE(bt.orchestration_run_id, ot.run_id)
                                    AND r.workspace_id = bt.workspace_id
      LEFT JOIN board_tasks card ON card.id = bt.parent_task_id AND card.workspace_id = bt.workspace_id
     WHERE bt.workspace_id = CAST(:ws AS uuid)
       AND ((bt.status = 'assigned' AND bt.source_type NOT IN ('orchestration_task', 'orchestration')
             AND (bt.assigned_agent_id IS NULL
                  OR (bt.source_type = 'recipe' AND COALESCE(bt.source_id, '') NOT LIKE 'recipe:%')
                  OR bt.blocked_reason = :no_host_line OR starts_with(bt.blocked_reason, :no_cli_host_prefix)))
         OR (bt.source_type = 'orchestration_task' AND bt.status = ANY(:open_step) AND r.state = ANY(:ended))
         OR (bt.source_type = 'orchestration_task' AND bt.status = ANY(:open_step) AND ot.state = :failed_step
             AND r.state <> ALL(:ended))
         OR (bt.source_type = 'orchestration' AND bt.status = 'blocked' AND r.state = :paused
             AND r.stop_reason = ANY(:owner_pauses)))
  ORDER BY at DESC NULLS LAST LIMIT :limit
""")


def needs_you_counts(db: Session, workspace_id: Any, *, answers: Answers = EVERY_ASK) -> Dict[str, int]:
    """Each kind's count and their ``total``: the one Needs-you number. ``answers`` says which asks
    the reader may answer: questions they may not answer (a viewer, PRD-292) and approval grants
    they may not decide (a member or a viewer, PRD-266 D16) are left out."""
    return _counted(db, workspace_id, answers=answers, limit=1)[0]


def needs_you(db: Session, workspace_id: Any, *, answers: Answers = EVERY_ASK,
              person_id: Optional[int] = None) -> Dict[str, Any]:
    """The number and the rows behind it, newest first in each kind. ``answers`` as for
    ``needs_you_counts``. ``person_id`` is the caller (``users.id``), when a person: a card raised in a
    room is listed in its own words to its asker alone (PRD-289 §5.6, ``_grant_rows``)."""
    counts, listed = _counted(db, workspace_id, answers=answers, limit=ROWS_PER_KIND)
    workflows = listed["workflows"]
    params = {"ws": str(workspace_id), "limit": ROWS_PER_KIND, "ended": _ended_states()}
    rows: Dict[str, List[Dict[str, Any]]] = {
        "review": _with_missions(db, workspace_id, _numbered_rows(db, workspace_id,
                                                                  db.execute(_REVIEW_ROWS, params).all())),
        "question": _grant_rows(db, workspace_id, _grants_by_id(db, workspace_id, listed["question"]), person_id),
        "approval": (workflows.asks + _approval_rows(db, workspace_id, _grants_by_id(db, workspace_id, listed["approval"]),
                                                     params, person_id))[:ROWS_PER_KIND],
        "stuck": (workflows.stuck + _stuck_rows(db, workspace_id, listed["stuck"]))[:ROWS_PER_KIND],
        "failed": [{**_ticket_row(r), **workflow_needs.failed(r)} for r in db.execute(_FAILED_ROWS, params)],
    }
    return {"total": counts.pop("total"), "counts": counts, "rows": rows}


def _counted(
    db: Session, workspace_id: Any, *, answers: Answers, limit: int,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Every kind's exact count with ``total``, and the newest ``limit`` of the
    questions, approval grants and stuck tickets (one read gives both)."""
    row = db.execute(_COUNTS, {"ws": str(workspace_id), "ended": _ended_states()}).first()
    questions = (_asks(db, workspace_id, questions=True, limit=limit, plain_only=not answers.approvals)
                 if answers.questions else (0, []))
    approvals = _asks(db, workspace_id, questions=False, limit=limit) if answers.approvals else (0, [])
    stuck = stuck_tickets(db, workspace_id, limit=limit)
    workflows = workflow_needs.of_person(db, workspace_id, answers.person)  # PRD-320
    counts = {
        "review": _count(row, "review"),
        "question": questions[0],
        "approval": approvals[0] + _count(row, "mission_approval") + len(workflows.asks),
        "stuck": stuck[0] + len(workflows.stuck),
        "failed": _count(row, "failed"),
    }
    listed = {"question": questions[1], "approval": approvals[1], "stuck": stuck[1], "workflows": workflows}
    return {**counts, "total": sum(counts.values())}, listed


def _count(row: Any, name: str) -> int:
    return int(getattr(row, name, 0) or 0) if row is not None else 0


def _asks(db: Session, workspace_id: Any, *, questions: bool, limit: int,
          plain_only: bool = False, ids: Optional[List[int]] = None) -> Tuple[int, List[int]]:
    """How many open questions (``questions``) or approvals that can still be
    given there are, and the ids of the newest ``limit``. ``plain_only``: only the
    questions answered by the question rule (``answered_as_a_question``). ``ids``:
    only among those grants."""
    from core.models.approval_grants import APPROVING_MARKERS, QUESTION_SUBJECTS

    found = db.execute(_ASKS, {"ws": str(workspace_id), "questions": questions,
                               "now": datetime.now(timezone.utc), "limit": limit, "plain_only": plain_only,
                               "ids": ids, "question_subjects": list(QUESTION_SUBJECTS),
                               "approving_markers": list(APPROVING_MARKERS)}).all()
    return (int(found[0].of_all) if found else 0), [r.id for r in found]


def waiting_approvals(db: Session, workspace_id: Any, grant_ids: List[int]) -> Set[int]:
    """Which of ``grant_ids`` are approvals still waiting for a person: what the number counts, so the
    approvals list says the same of each (PRD-315 2.1, ``services.approvals_waiting``)."""
    return set(_asks(db, workspace_id, questions=False, limit=len(grant_ids), ids=list(grant_ids))[1])


def stuck_tickets(db: Session, workspace_id: Any, *, limit: int) -> Tuple[int, List[Any]]:
    """How many tickets are stuck, and the newest ``limit`` of them (each with its ``why``
    and ``at``, its last change). Auto's check-in reads them too (services.proactive.signals)."""
    from services.cli_ticket_lane import NO_CLI_HOST_PREFIX, NO_HOST_REASON

    found = db.execute(_STUCK_ROWS, {
        "ws": str(workspace_id), "limit": limit, "open_step": OPEN_STEP_STATUSES, "ended": _ended_states(),
        "no_host_line": NO_HOST_REASON, "no_cli_host_prefix": NO_CLI_HOST_PREFIX,
        "why_no_host": STUCK_NO_HOST, "why_no_agent": STUCK_NO_AGENT,
        "why_not_picked_up": STUCK_NOT_PICKED_UP, "why_mission_ended": STUCK_MISSION_ENDED,
        "why_step_failed": STUCK_STEP_FAILED, "why_over_budget": STUCK_OVER_BUDGET,
        "why_out_of_credit": STUCK_OUT_OF_CREDIT, "why_limit_asks": STUCK_LIMIT_ASKS, **_mission_states(),
    }).all()
    return (int(found[0].of_all) if found else 0), found


def _mission_states() -> Dict[str, Any]:
    """The mission and step states the stuck rows are read by: a failed step, a
    paused mission, and the pauses only the owner can lift (its budget, the AI
    credit, a step the spending limit stopped that may repeat work).
    A mission paused for the owner's check of a step is counted by that step; one the
    owner paused, by nobody."""
    from core.models.orchestration_enums import RunState, StopReason, TaskState

    return {"failed_step": TaskState.FAILED.value, "paused": RunState.PAUSED.value,
            "owner_pauses": [StopReason.BUDGET_EXHAUSTED.value, StopReason.OUT_OF_CREDIT.value,
                             StopReason.SPENDING_LIMIT_ASKS.value],
            "credit_pause": StopReason.OUT_OF_CREDIT.value,
            "limit_pause": StopReason.SPENDING_LIMIT_ASKS.value}


def _ended_states() -> List[str]:
    """A mission's ended states: it runs none of its steps again."""
    from core.models.orchestration_enums import TERMINAL_RUN_STATES

    return sorted(state.value for state in TERMINAL_RUN_STATES)


def _grants_by_id(db: Session, workspace_id: Any, ids: List[int]) -> List[Any]:
    """The grants ``ids`` names, in that order."""
    from core.models.approval_grants import ApprovalGrant

    if not ids:
        return []
    found = {g.id: g for g in db.query(ApprovalGrant).filter(
        ApprovalGrant.workspace_id == workspace_id, ApprovalGrant.id.in_(ids)).all()}
    return [found[i] for i in ids if i in found]


def _grant_rows(db: Session, workspace_id: Any, grants: List[Any],
                person_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Question and approval grants as rows: the ticket each opens in, named by its
    number as every row is (PRD-252 R4), and who asked (F091-E1). PRD-289 §5.6: a card
    raised in a room is its asker's to read (``services.rooms.approvals.seen_in_full``);
    for anyone else its row is counted as before and says only that a card waits
    (``_room_card_row``)."""
    from services.grant_owners import grant_owners
    from services.rooms.approvals import rooms_of, seen_in_full

    owners = grant_owners(db, workspace_id, grants)
    missions = _missions_of(db, workspace_id, [(o.get("ticket") or {}).get("id") for o in owners.values()])
    rooms = rooms_of(db, grants)
    return [_grant_row(g, owners.get(g.id) or {}, missions) if seen_in_full(g, rooms.get(g.id), person_id)
            else _room_card_row(g, owners.get(g.id) or {}) for g in grants]


def _room_card_row(grant: Any, owner: Dict[str, Any]) -> Dict[str, Any]:
    """A room's card for anyone but its asker: that it waits, the agent that raised it and when, with a fixed
    title (``ROOM_CARD_TITLE``); none of its words, and no ticket or mission to open."""
    from services.rooms.approvals import ROOM_CARD_TITLE

    return {"source": "grant", "id": str(grant.id), "title": ROOM_CARD_TITLE, "ticket_id": None, "number": None,
            "agent_name": (owner.get("agent") or {}).get("name"), "at": _iso(grant.requested_at)}


def _grant_row(grant: Any, owner: Dict[str, Any], missions: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """F293: a question or approval on a mission's step names that mission too."""
    ticket = owner.get("ticket") or {}
    return {
        "source": "grant",
        "id": str(grant.id),
        "title": _grant_title(grant, ticket),
        "ticket_id": ticket.get("id"),
        "number": ticket.get("number"),
        "agent_name": (owner.get("agent") or {}).get("name"),
        "at": _iso(grant.requested_at),
        **missions.get(ticket.get("id"), {}),
    }


def _first_line(markdown: Optional[str]) -> str:
    """The first line with words in it, without its bold, code and heading marks."""
    lines = (_MARKDOWN_MARKS.sub("", line).strip() for line in (markdown or "").splitlines())
    return next((line for line in lines if line), "")


def _grant_title(grant: Any, ticket: Dict[str, Any]) -> Optional[str]:
    """A question in its own words. Approving a ticket lets the ticket go ahead, so
    the row is titled with the ticket, never the gate's policy sentence (F274:
    #0192's read "board task requires approval under 'always_ask' policy"). Any
    other approval says what it is for: the first line of what its card asks
    (PRD-315 7.1), and the gate's own sentence only when the card asks nothing."""
    from core.models.approval_grants import KIND_QUESTION, SUBJECT_BOARD_TASK

    if grant.kind == KIND_QUESTION:
        return grant.question_md
    if grant.subject_type == SUBJECT_BOARD_TASK and ticket.get("title"):
        return ticket["title"]
    return _first_line(grant.question_md) or grant.reason or grant.tool_name or "Approval"


def _approval_rows(db: Session, workspace_id: Any, grants: List[Any], params: Dict[str, Any],
                   person_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """Approval grants and missions waiting for their plan's approval, newest
    first. A mission's row opens its plan and names its card by number (F246)."""
    from services.ticket_numbers import format_number

    missions = [
        {"source": "mission", "id": str(r.id), "title": r.goal, "ticket_id": r.card_id,
         "number": format_number(r.workspace_seq), "agent_name": None, "at": _iso(r.updated_at)}
        for r in db.execute(_MISSION_ROWS, params)
    ]
    merged = _grant_rows(db, workspace_id, grants, person_id) + missions
    return sorted(merged, key=lambda row: row["at"] or "", reverse=True)[:ROWS_PER_KIND]


def _stuck_rows(db: Session, workspace_id: Any, rows: List[Any]) -> List[Dict[str, Any]]:
    """A stuck ticket, named by its number (a mission step's is its card's: #0176.9),
    with why it is stuck. It opens itself, unless its decision is its mission's: a
    step whose mission ended or that failed its mission's check, and a mission
    paused for its owner. The board runs no mission's step, so the row opens the
    mission, where it is resumed, retried or let go (``_deciding_mission``)."""
    return [{**row, "why": r.why, **_deciding_mission(row, r)}
            for row, r in zip(_numbered_rows(db, workspace_id, rows), rows)]


def _deciding_mission(row: Dict[str, Any], r: Any) -> Dict[str, Any]:
    """For a row whose decision is its mission's: the mission's id and its card's
    number and title (the widget lists an ended mission's steps under them), and
    that the row opens the mission. F274: #0176.9-.12 carried no mission, so one
    failed mission read as five decisions. A mission's own card is its own card."""
    from services.ticket_numbers import format_number

    if r.why not in MISSION_DECIDES or r.mission_run_id is None:
        return {}
    own_card = r.source_type == MISSION_CARD
    return {"mission_id": str(r.mission_run_id), "opens": OPENS_MISSION,
            "mission_number": row.get("number") if own_card else format_number(r.mission_seq),
            "mission_title": row.get("title") if own_card else r.mission_title}


def _numbered_rows(db: Session, workspace_id: Any, rows: List[Any]) -> List[Dict[str, Any]]:
    """Ticket rows named by their numbers, a mission step's being its card's (#0139.2)."""
    from services.ticket_numbers import ticket_numbers

    numbers = ticket_numbers(db, workspace_id, rows)
    return [{**_ticket_row(r), "number": numbers.get(r.id)} for r in rows]


def _iso(value: Any) -> Any:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _ticket_row(r: Any) -> Dict[str, Any]:
    """A ticket opens in the board's viewer; a mission's own card opens its mission
    (so does a stuck step of a mission that ended, ``_stuck_rows``). A session-run
    mission step also carries the run id, and opens itself."""
    from services.ticket_numbers import format_number

    mission = str(r.orchestration_run_id) if r.source_type == MISSION_CARD and r.orchestration_run_id else None
    return {"ticket_id": r.id, "number": format_number(r.workspace_seq), "title": r.title,
            "agent_name": r.agent_name, "mission_id": mission, "at": _iso(r.at),
            "opens": OPENS_MISSION if mission else OPENS_TICKET}


# F293: the mission a ticket belongs to (a step's, through its task; a mission's own
# card's, its own run), with its card's number and title.
_MISSIONS_OF = text("""
    SELECT bt.id, bt.source_type, bt.workspace_seq, bt.title, r.id AS mission_run_id,
           card.workspace_seq AS mission_seq, COALESCE(card.title, r.goal) AS mission_title
      FROM board_tasks bt
      LEFT JOIN orchestration_tasks ot ON ot.id = bt.orchestration_task_id
      JOIN orchestration_runs r ON r.id = COALESCE(bt.orchestration_run_id, ot.run_id)
                               AND r.workspace_id = bt.workspace_id
      LEFT JOIN board_tasks card ON card.id = bt.parent_task_id AND card.workspace_id = bt.workspace_id
     WHERE bt.workspace_id = CAST(:ws AS uuid) AND bt.id = ANY(:ids)
""")


def _missions_of(db: Session, workspace_id: Any, ticket_ids: List[Any]) -> Dict[int, Dict[str, Any]]:
    """Each ticket's mission by ticket id: the mission's id and its card's number and
    title. A ticket that belongs to no mission is left out."""
    from services.ticket_numbers import format_number

    ids = sorted({int(i) for i in ticket_ids if i is not None})
    if not ids:
        return {}
    found = db.execute(_MISSIONS_OF, {"ws": str(workspace_id), "ids": ids}).all()
    return {r.id: {"mission_id": str(r.mission_run_id),
                   "mission_number": format_number(r.workspace_seq if r.source_type == MISSION_CARD else r.mission_seq),
                   "mission_title": r.title if r.source_type == MISSION_CARD else r.mission_title}
            for r in found}


def _with_missions(db: Session, workspace_id: Any, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Review rows, each mission step's naming its mission (#0214.2, #0237.1 and
    #0324.1 read ``mission_id`` null). The row still opens the step: the owner
    approves it or sends it back on the board."""
    missions = _missions_of(db, workspace_id, [row["ticket_id"] for row in rows])
    return [{**row, **missions[row["ticket_id"]]} if row["ticket_id"] in missions and not row["mission_id"] else row
            for row in rows]
