"""PRD-316 Wave 1: what a change says when two things happen to it at once, or in an order nobody planned.

A read that ends a change must not write over a report that came in meanwhile. An approval the Executor has collected
may be too late to take back, and the ticket says so. A removed key takes its signatures with it. One key speaks for
one Executor. None of this can approve a change: ``test_prd316_w1_signing`` holds that.
"""
# ruff: noqa: F811 -- the fixtures are imported, then named as arguments
from __future__ import annotations

import time
import uuid
from datetime import timedelta

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from core.models.approval_grants import GrantStatus
from core.models.change_proposals import ChangeProposal
from services.changes.approvals import approval_id
from services.changes.asking import MAX_OPEN_HERE, MAX_OPEN_ON_A_TICKET, TOO_MANY
from services.changes.executors import ANOTHER_KEY
from services.changes.records import NOT_HEARD, NOT_IN_TIME, TAKEN_BACK, TAKEN_BACK_LATE, settle, utc_now
from services.changes.signing import ASKED_FOR_IT, KEY_REMOVED, KEY_REMOVED_LATE
from tests.helpers_prd316 import CHANGES, EXECUTOR, GRANTS, KEYS, board, db_session, draft_of, template  # noqa: F401


def _signed(board, *, collected: bool = False) -> str:
    change_id = board.drafted(board.editor, board.owner)
    assert board.sign(board.owner, change_id).json()["change"]["state"] == "signed"
    if collected:
        assert [item["change_id"] for item in board.work()["approved"]] == [change_id]
    return change_id


def _last(board, change_id: str) -> dict:
    return board.row(change_id).history[-1]


# ── a read never writes over what came in meanwhile ───────────────────────────


@pytest.fixture
def locks(board):
    """The statements this session has sent that hold a row, as Postgres would read them."""
    seen = []

    def note(state) -> None:
        if state.is_select:
            text = str(state.statement.compile(dialect=postgresql.dialect()))
            seen.extend([text] if "FOR UPDATE" in text else [])

    sa.event.listen(board.db, "do_orm_execute", note)
    yield seen
    sa.event.remove(board.db, "do_orm_execute", note)


def test_a_read_that_would_end_a_change_reads_it_again_and_holds_it_first(board, locks):
    change_id = _signed(board)
    read_before = board.row(change_id)
    assert read_before.state == "signed"
    # The Executor's report commits on another connection after that read.
    board.db.execute(sa.update(ChangeProposal).where(ChangeProposal.id == uuid.UUID(change_id)).values(state="verified")
                     .execution_options(synchronize_session=False))
    locks.clear()
    after = settle(board.db, read_before, utc_now() + timedelta(hours=2))
    assert (after.state, [step["state"] for step in after.history][-1]) == ("verified", "signed")
    assert len(locks) == 1 and "change_proposals" in locks[0]


def test_a_read_with_nothing_to_write_holds_nothing(board, locks):
    change_id = _signed(board)
    locks.clear()
    assert board.read(board.owner, change_id)["state"] == "signed" and locks == []


# ── taken back, or out of time, after the Executor had it ─────────────────────


@pytest.mark.parametrize("collected, says", [(False, TAKEN_BACK), (True, TAKEN_BACK_LATE)])
@pytest.mark.parametrize("where", ["ticket", "inbox"])
def test_taking_an_approval_back_says_whether_it_was_in_time(board, where, collected, says):
    change_id = _signed(board, collected=collected)
    route = f"{CHANGES}/{change_id}/decline" if where == "ticket" else f"{GRANTS}/{board.card(change_id).id}/revoke"
    assert board.client(board.owner).post(route).status_code == 200
    seen = board.read(board.owner, change_id)
    assert (seen["state"], seen["collected"], seen["history"][-1]["detail"]) == ("declined", collected, says)
    assert board.work()["approved"] == []


@pytest.mark.parametrize("collected, says", [(False, NOT_IN_TIME), (True, NOT_HEARD)])
def test_an_approval_that_runs_out_never_says_nothing_changed_once_it_was_collected(board, collected, says):
    change_id = _signed(board, collected=collected)
    row = settle(board.db, board.row(change_id), utc_now() + timedelta(hours=2))
    assert (row.state, row.outcome_detail) == ("expired", says)


def test_collecting_is_kept_once(board):
    change_id = _signed(board, collected=True)
    first = board.row(change_id).collected_at
    assert board.work()["approved"] and board.row(change_id).collected_at == first
    assert board.audited().count("change:collected") == 1


# ── asking again ──────────────────────────────────────────────────────────────


def test_asking_again_after_a_no_in_the_inbox_files_a_new_change(board):
    change_id = board.drafted(board.editor, board.owner)
    assert board.client(board.owner).post(f"{GRANTS}/{board.card(change_id).id}/deny").status_code == 200
    again = board.ask(board.editor)
    assert again != change_id and board.row(change_id).state == "declined"
    assert [item["change_id"] for item in board.work()["requests"]] == [again]


def test_only_so_many_changes_wait_for_people_at_once(board, monkeypatch):
    board.introduce()
    for number in range(MAX_OPEN_ON_A_TICKET):
        board.ask(board.editor, blast_radius=f"Change {number}.")
    asks = board.client(board.editor)
    full = asks.post(CHANGES, json=board.wanted())
    assert (full.status_code, full.json()["detail"]) == (
        409, TOO_MANY.format(count=MAX_OPEN_ON_A_TICKET, where="on this ticket"))
    assert asks.post(CHANGES, json=board.wanted(blast_radius="Change 1.")).status_code == 201  # it is open already
    monkeypatch.setattr("services.changes.asking.MAX_OPEN_HERE", MAX_OPEN_ON_A_TICKET)
    elsewhere = board._ticket(board.ws)
    full = asks.post(CHANGES, json=board.wanted(task_id=elsewhere.id))
    assert full.status_code == 409 and full.json()["detail"].endswith("before asking for more.")
    assert MAX_OPEN_HERE > MAX_OPEN_ON_A_TICKET


# ── a removed key ─────────────────────────────────────────────────────────────


def _remove_key(board, person) -> None:
    [key] = board.client(person).get(KEYS).json()["keys"]
    answer = board.client(person).delete(f"{KEYS}/{key['id']}")
    assert answer.status_code in (200, 204), answer.text


@pytest.mark.parametrize("collected, says", [(False, KEY_REMOVED), (True, KEY_REMOVED_LATE)])
def test_a_removed_key_takes_back_what_it_signed(board, collected, says):
    change_id = _signed(board, collected=collected)
    _remove_key(board, board.owner)
    assert (board.row(change_id).state, _last(board, change_id)["detail"]) == ("declined", says)
    assert board.card(change_id).status == GrantStatus.REVOKED.value and board.work()["approved"] == []


def test_a_removed_keys_first_signature_no_longer_counts_towards_two(board):
    second = board.person("admin")
    change_id = board.drafted(board.editor, board.owner, second, risk="high")
    board.sign(board.owner, change_id)
    first_text = board.row(change_id).payload
    _remove_key(board, board.owner)
    row = board.row(change_id)
    assert (row.state, row.signatures, row.payload) == ("drafted", [], None)
    answer = board.sign(second, change_id)
    assert (answer.json()["change"]["state"], len(answer.json()["change"]["signatures"])) == ("drafted", 1)
    assert board.row(change_id).payload != first_text and board.work()["approved"] == []


# ── who asked ─────────────────────────────────────────────────────────────────


def test_whoever_filed_the_ticket_an_agent_works_on_cannot_approve_its_change_alone(board):
    from modules.tools.discovery.handlers_changes import _propose

    board.ticket.created_by_type, board.ticket.created_by_id = "user", board.owner.clerk_id
    board.db.commit()
    board.register(board.owner)
    board.introduce(board.owner, templates=[template(risk="medium")])
    wanted = board.wanted()
    said = {**{k: v for k, v in wanted.items() if k != "params"}, "values": wanted["params"], "_agent_id": 7}
    change_id = _propose(board.db, board.ws, said)["change"]["id"]
    board.draft(change_id, "medium")
    answer = board.sign(board.owner, change_id)
    assert (answer.status_code, answer.json()["detail"]) == (403, ASKED_FOR_IT.format(risk="medium"))


def test_a_person_named_by_email_is_named_and_their_email_stays_here(board):
    """On a local install a card records whoever answered it by email."""
    change_id = board.drafted(board.editor, board.owner)
    card = board.card(change_id)
    card.status, card.revoked_by = GrantStatus.DENIED.value, f"user:{board.owner.email}"
    board.db.commit()
    step = board.read(board.editor, change_id)["history"][-1]
    assert (step["by"], step["name"]) == (f"user:{board.owner.pk}", board.owner.name)


# ── one key speaks for one Executor ───────────────────────────────────────────


def test_another_key_cannot_answer_for_an_executor_while_its_own_key_works(board):
    from core.models.sdk_api_keys import SdkApiKey

    change_id = _signed(board, collected=True)
    own, board.api_key = board.api_key, board._server_key(board.ws)
    said = ANOTHER_KEY.format(name=EXECUTOR)
    calls = board.client()
    report = {"executor_id": EXECUTOR, "grant_id": approval_id(change_id), "status": "verified", "code": None,
              "detail": None, "at": int(time.time())}
    for answer in (calls.get(f"{CHANGES}/work", params={"executor_id": EXECUTOR, "hello": board.hello}),
                   calls.post(f"{CHANGES}/{change_id}/report", json=report)):
        assert (answer.status_code, answer.json()["detail"]) == (403, said)
    assert board.row(change_id).state == "signed"
    board.db.query(SdkApiKey).filter(SdkApiKey.id == own).update({"is_active": False})
    board.db.commit()
    assert board.report(change_id, "verified").json() == {"state": "verified"}


def test_people_are_told_once_when_a_draft_is_sent_twice(board):
    board.introduce()
    change_id = board.ask(board.editor)
    [asked] = board.work()["requests"]
    body = {"executor_id": EXECUTOR, "document": draft_of(asked)}
    for _ in range(2):
        assert board.client().post(f"{CHANGES}/{change_id}/draft", json=body).json() == {"state": "drafted"}
    assert len(board.told) == 1


def test_the_approval_view_offers_only_a_refusal(board):
    from services.approval_views import grant_view

    change_id = board.drafted(board.editor, board.owner)
    assert grant_view(board.db, board.ws, board.card(change_id).id, "en")["answers"] == ["refuse"]


