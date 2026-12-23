"""PRD-292 (owner's decision, 4 Dec 2026): what a question card shows someone who does not decide approvals.

Every workspace role reads the agents' questions (``GET /api/v1/approval-grants?kind=question``), and a
member answers them too. The people who decide approvals (owner, admin, editor) read a card as before; a
member or a viewer reads its own words and state only: the question, its options and answer, who asked, the
ticket it holds and the work behind it. A card's delivery records (``channel_refs``), its stored context
(``details``) and an approval's own fields (tool, risk, reason, cost, oversight) are left out.
"""
from __future__ import annotations

from typing import Any, Dict, List

from core.auth import workspace_admin

QUESTION_READER_FIELDS = (
    "id", "kind", "status", "subject_type", "subject_id", "agent_id", "asked_by_agent_id", "question_md",
    "options", "answer_text", "answered_at", "requested_at", "expires_at", "cascade", "owner",
    "answered_by_approvers",  # a card answered as an approval: a member reads it and does not answer it
)


def as_a_question_reader_sees_them(db: Any, ctx: Any, payloads: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``payloads`` (question cards) as the caller may read them: whole for someone who decides approvals,
    else only ``QUESTION_READER_FIELDS``."""
    if workspace_admin.may_answer_workspace_approvals(db, ctx):  # read through the module: one rule, one place
        return payloads
    return [{key: payload[key] for key in QUESTION_READER_FIELDS if key in payload} for payload in payloads]
