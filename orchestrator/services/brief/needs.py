"""PRD-268 §6.11.2 — the brief's "Needs you": ``needs_you()``'s rows, with W1's status and next step.

Needs-you is never recounted (PRD-252 R5): the count is ``needs_you()``'s ``total``, the
number every badge shows, and the rows are its rows in its kinds' order, each with the
``display_state`` and ``next_step`` W1 gives it (``needs_you_with_status``) in the person's
language. ``answers`` (``services.needs_you.Answers``) says which asks the person may answer: a
question row only when they may answer questions (an owner, admin, editor or member, PRD-292), an
approval row only when they may decide approvals (an owner, admin or editor, PRD-266 D16).
``needs_you()`` leaves out the asks they may not answer, and the Missions waiting for their plan's
approval, which it still counts, are left out here for anyone who may not decide approvals, since
they can't approve a plan (``missions:update``). The count stays the badge's; the fold counts
``seen``, only the rows the person may see, so "Show N more" never counts a plan left out.

``answers_of_person`` reads the same two rules for a person by ``users.id`` (the push recipients'
rule for a question and for any other ask), for the briefs built without a request.

A row opens what its needs-you row opens: a question or approval grant opens the grant
(``question``), a Mission waiting for its plan's approval and a row whose decision is its
Mission's open the Mission, any other row its ticket. A question's action is Answer; any
other row's, Open.
"""
from __future__ import annotations

from itertools import islice
from typing import Any, List, Mapping, NamedTuple, Optional

from sqlalchemy.orm import Session

from services.brief.model import BriefOpens, BriefRow
from services.brief.rows import ROWS_READ, WHY_CHARS, action, cut, opens, title_of
from services.needs_you import KINDS, OPENS_MISSION, Answers, needs_you
from services.proactive.display_state import GRANT, MISSION, WORKFLOW, needs_you_with_status

__all__ = ["Needs", "answers_of_person", "needs_rows"]

KIND_QUESTION = "question"
KIND_APPROVAL = "approval"


class Needs(NamedTuple):
    """Needs you for one person: ``total`` is the badge's number (``counts.needs_you``), ``seen``
    how many of it they may see (what the fold counts), ``rows`` the first ``ROWS_READ`` of those."""

    total: int
    seen: int
    rows: List[BriefRow]


def answers_of_person(db: Session, workspace_id: Any, user_id: int) -> Answers:
    """Which asks the person ``user_id`` may answer in the workspace, read by ``users.id``: the push
    recipients' rule for a question (``QUESTION_EVENT``) and for every other ``needs_answer`` ask."""
    from services.push.payload import NEEDS_ANSWER, QUESTION_EVENT
    from services.push.recipients import recipients

    return Answers(questions=user_id in recipients(db, workspace_id, NEEDS_ANSWER, user_id, event_type=QUESTION_EVENT),
                   approvals=user_id in recipients(db, workspace_id, NEEDS_ANSWER, user_id), person=user_id)


def _kinds_listed(answers: Answers) -> tuple:
    """The needs-you kinds the person sees rows of: a question only if they answer questions, an
    approval (a grant or a Mission's plan) only if they decide approvals."""
    hidden = {KIND_QUESTION: not answers.questions, KIND_APPROVAL: not answers.approvals}
    return tuple(kind for kind in KINDS if not hidden.get(kind, False))


def needs_rows(db: Session, workspace_id: Any, language: str, *, answers: Answers) -> Needs:
    """The Needs-you number, how many of it the person may see, and the first of those rows."""
    found = needs_you_with_status(needs_you(db, workspace_id, answers=answers), language)
    kinds = _kinds_listed(answers)
    listed = ((kind, row) for kind in kinds for row in found["rows"].get(kind, []))
    seen = sum(int(found["counts"].get(kind, 0)) for kind in kinds)
    return Needs(int(found["total"]), seen, [_row(kind, row, language) for kind, row in islice(listed, ROWS_READ)])


def _native(row: Mapping[str, Any]) -> Any:
    """The id the row is: a grant's, a Mission's or a workflow's ask's own, else its ticket's."""
    return row.get("id") if row.get("source") in (GRANT, MISSION, WORKFLOW) and row.get("id") else row.get("ticket_id")


def _opens(row: Mapping[str, Any]) -> Optional[BriefOpens]:
    source = row.get("source")
    if source == GRANT:
        return opens("question", row.get("id"))
    if source == MISSION:
        return opens("mission", row.get("id"))
    if row.get("opens") == OPENS_MISSION and row.get("mission_id"):
        return opens("mission", row["mission_id"])
    return opens("ticket", row.get("ticket_id"))


def _row(kind: str, row: Mapping[str, Any], language: str) -> BriefRow:
    return BriefRow(
        id=f"{kind}:{_native(row)}",
        title=title_of(row.get("title") or row.get("number"), language),
        why=cut(row.get("next_step"), WHY_CHARS),
        at=row.get("at"),
        number=row.get("number"),
        display_state=row.get("display_state"),
        opens=_opens(row),
        action=action("answer" if kind == KIND_QUESTION else "open", language),
    )
