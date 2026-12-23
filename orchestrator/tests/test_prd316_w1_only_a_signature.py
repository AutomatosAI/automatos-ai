"""PRD-316 Wave 1 (§5): a change's approval card can be declined anywhere, and approved nowhere but by a signature.

Every way Automatos turns an approval into a yes is tried here on a change's card: the inbox's button, the shared
service every button uses, the compare-and-set under it, the answer to a question, and the tool-call hand-back. A new
place that writes ``granted`` fails ``test_no_other_place_writes_a_yes`` until somebody has looked at it.
"""
# ruff: noqa: F811 -- the fixtures are imported, then named as arguments
from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.models.approval_grants import GrantStatus
from core.services.approval_grants import SIGN_IT, NeedsASignature, answer_pending_grant, approval_values, grant_grant
from services.changes.records import utc_now
from tests.helpers_prd316 import GRANTS, board, db_session  # noqa: F401

ORCH = Path(__file__).resolve().parents[1]
CODE = ("api", "channels", "consumers", "core", "modules", "services")
WRITES_A_YES = re.compile(r"""(?:status["']?\s*[:=]\s*|\.status\s*=\s*)(?:GrantStatus\.GRANTED|["']granted["'])""")
# Each of these was read for PRD-316. None of them can approve a change.
KNOWN = {
    "core/services/approval_grants.py": "approval_values refuses a change, and answer_pending_grant leaves its card alone",
    "api/approval_grants.py": "an answered question's row, kept in step with answer_pending_grant's statement",
    "modules/tools/execution/tool_grants.py": "gives back a tool call's grant that its own run had used up",
    "services/rooms/approval_followup.py": "reads the cards that were granted; it writes none",
}


@pytest.fixture
def card(board):
    """A change's pending approval card."""
    return board.card(board.drafted(board.editor, board.owner))


def test_the_inbox_button_says_to_sign_it(board, card):
    answer = board.client(board.owner).post(f"{GRANTS}/{card.id}/grant")
    assert (answer.status_code, answer.json()["detail"]) == (422, SIGN_IT)
    assert board.db.get(type(card), card.id).status == GrantStatus.PENDING.value


def test_the_services_every_other_button_uses_refuse_it(board, card):
    from api.approval_grants import _cas_grant

    with pytest.raises(NeedsASignature):
        approval_values(card, granted_by="user:1", now=utc_now())
    with pytest.raises(NeedsASignature):
        grant_grant(card, granted_by="user:1")
    with pytest.raises(NeedsASignature):
        _cas_grant(board.db, card, actor="user:1", now=utc_now())
    assert card.status == GrantStatus.PENDING.value


def test_no_words_approve_it(board, card):
    assert answer_pending_grant(board.db, card.id, answer_text="yes, go ahead", answered_by="user:1") is False
    answer = board.client(board.owner).post(f"{GRANTS}/{card.id}/answer", json={"answer_text": "yes"})
    assert answer.status_code == 422
    board.db.expire_all()
    assert board.db.get(type(card), card.id).status == GrantStatus.PENDING.value


def test_it_is_in_the_one_list_of_approvals_and_says_it_needs_a_signature(board, card):
    [listed] = [g for g in board.client(board.owner).get(GRANTS).json()["grants"] if g["id"] == card.id]
    assert (listed["subject_type"], listed["details"]["needs_signature"]) == ("change_proposal", True)
    assert listed["details"]["board_task_id"] == board.ticket.id
    assert "It needs your signature" in listed["reason"]


def test_no_other_place_writes_a_yes():
    found = set()
    for folder in CODE:
        for path in (ORCH / folder).rglob("*.py"):
            if WRITES_A_YES.search(path.read_text(encoding="utf-8")):
                found.add(path.relative_to(ORCH).as_posix())
    assert found == set(KNOWN), "read the new place for PRD-316 (§5), then add it here with what it can reach"
