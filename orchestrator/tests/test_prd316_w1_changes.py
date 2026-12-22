"""PRD-316 Wave 1: a change from the ask to the last report, on the real routes, against Postgres.

* The whole path: a person asks on a ticket, the Executor writes the exact change, somebody signs it, the Executor
  collects the signed approval and reports what it did. Each step is on the change and in the audit trail.
* What cannot be asked for: a ticket elsewhere, a template or a value the Executor does not allow, or anything at all
  where no Executor is connected.
* A change ends when it is declined, when its approval card is declined or taken back anywhere else, and when time
  runs out. A change declined after it was collected still takes the Executor's report of what happened.
"""
# ruff: noqa: F811 -- the fixtures are imported, then named as arguments
from __future__ import annotations

import base64
import json
from datetime import timedelta

import pytest

from core.models.approval_grants import GrantStatus
from services.changes import states
from services.changes.approvals import PAYLOAD_TYPE, approval_id, challenge_of
from services.changes.passkeys import read_signature, signature_problem
from tests.helpers_prd316 import CHANGES, EXECUTOR, GRANTS, SITE, board, db_session  # noqa: F401


# ── the whole path ────────────────────────────────────────────────────────────


def test_a_change_is_asked_for_written_signed_collected_and_reported(board):
    change_id = board.drafted(board.editor, board.owner)
    [notice] = board.told
    assert (notice["event_type"], notice["link_type"]) == ("approval_pending", "approval_grant")
    assert notice["link_id"] == str(board.card(change_id).id) and "needs your signature" in notice["title"]
    seen = board.read(board.owner, change_id)
    assert (seen["state"], seen["risk"], seen["signers_needed"]) == ("drafted", "low", 1)
    assert seen["signing"]["why_not"] is None and [k["problem"] for k in seen["signing"]["keys"]] == [None]
    assert board.work() == {"hello_wanted": False, "requests": [], "approved": []}

    answer = board.sign(board.owner, change_id)
    assert (answer.status_code, answer.json()["change"]["state"]) == (200, "signed"), answer.text
    card = board.card(change_id)
    assert (card.status, card.granted_by) == (GrantStatus.GRANTED.value, f"user:{board.owner.pk}")

    [approved] = board.work()["approved"]
    assert (approved["change_id"], approved["grant_id"]) == (change_id, approval_id(change_id))
    assert approved["document"] == seen["document"]
    _the_envelope_is_the_owners(board, approved)

    for status in ("applying", "applied", "held", "verified"):
        assert board.report(change_id, status).json() == {"state": status}
    assert board.work()["approved"] == []
    row = board.row(change_id)
    assert [step["state"] for step in row.history] == [
        "requested", "drafted", "signed", "applying", "applied", "held", "verified"]
    assert board.audited() == [
        "change:executor_hello", "change:asked", "change:drafted", "change:signed", "change:collected", "change:applying", "change:applied",
        "change:held", "change:verified"]


def _the_envelope_is_the_owners(board, approved) -> None:
    """What the Executor collects carries a signature that verifies with the owner's own public key."""
    envelope = json.loads(approved["envelope"])
    [entry] = envelope["signatures"]
    payload = base64.b64decode(envelope["payload"]).decode()
    assert envelope["payloadType"] == PAYLOAD_TYPE and entry["keyid"] == board.owner.key.keyid
    assert json.loads(payload)["approver"] == f"user:{board.owner.pk}"
    assert signature_problem(read_signature(entry), public_key=board.owner.key.public_key,
                             challenge=challenge_of(payload), site=SITE) is None


def test_the_ticket_lists_its_changes_newest_first_and_a_viewer_reads_them_without_signing(board):
    first = board.drafted(board.editor, board.owner)
    board.sign(board.owner, first)
    second = board.ask(board.editor, blast_radius="Another change.")
    viewer = board.person("viewer")
    listed = board.client(viewer).get(CHANGES, params={"task_id": board.ticket.id}).json()["changes"]
    assert {change["id"] for change in listed} == {first, second}
    assert board.read(viewer, first)["signing"] is None
    assert board.client(viewer).post(CHANGES, json=board.wanted()).status_code == 403
    assert board.client(viewer).post(f"{CHANGES}/{second}/decline").status_code == 403


def test_asking_for_the_same_change_twice_answers_the_one_that_is_open(board):
    board.introduce()
    first = board.ask(board.editor)
    assert board.ask(board.editor) == first
    assert board.ask(board.owner) != first  # the document names who asked, so this is another change
    assert board.ask(board.editor, window_seconds=601) != first
    assert len(board.work()["requests"]) == 3


def test_the_options_say_what_can_be_asked_for(board):
    assert board.client(board.editor).get(f"{CHANGES}/options").json() == {"executors": []}
    board.introduce()
    [executor] = board.client(board.editor).get(f"{CHANGES}/options").json()["executors"]
    assert (executor["id"], executor["quiet"], executor["paused"]) == (EXECUTOR, False, False)
    assert [t["name"] for t in executor["templates"]] == ["scale-service"]


# ── what cannot be asked for ──────────────────────────────────────────────────


@pytest.mark.parametrize("wrong, says", [
    ({"template": "drop-database"}, "no template called drop-database"),
    ({"resource": "acme/other"}, "covers only: acme/payments"),
    ({"params": {"replicas": 6}}, "takes exactly these values"),
    ({"params": {"replicas": 600, "service": "payments-api", "tag": "v1"}}, "replicas must be a whole number from 2 to 20"),
    ({"params": {"replicas": 6, "service": "ledger", "tag": "v1"}}, "service must be one of payments-api"),
    ({"executor_id": "staging"}, "no Executor called staging"),
])
def test_what_the_executor_does_not_allow_is_refused_at_once(board, wrong, says):
    board.introduce()
    answer = board.client(board.editor).post(CHANGES, json=board.wanted(**wrong))
    assert answer.status_code == 422 and says in answer.json()["detail"], answer.text


def test_a_change_needs_a_ticket_here_and_an_executor_whose_key_works(board):
    asks = board.client(board.editor)
    assert "No Executor is connected" in asks.post(CHANGES, json=board.wanted()).json()["detail"]
    board.introduce()
    elsewhere = board._ticket(board._workspace())
    assert asks.post(CHANGES, json=board.wanted(task_id=elsewhere.id)).status_code == 404
    from core.models.sdk_api_keys import SdkApiKey

    board.db.query(SdkApiKey).filter(SdkApiKey.id == board.api_key).update({"is_active": False})
    board.db.commit()
    assert asks.post(CHANGES, json=board.wanted()).status_code == 409


def test_another_workspace_sees_and_moves_nothing(board):
    change_id = board.drafted(board.editor, board.owner)
    other = board._workspace()
    stranger = board.person("owner", other)
    theirs = board.client(stranger, workspace_id=other)
    assert theirs.get(f"{CHANGES}/{change_id}").status_code == 404
    assert theirs.post(f"{CHANGES}/{change_id}/decline").status_code == 404
    assert theirs.get(CHANGES, params={"task_id": board.ticket.id}).json() == {"changes": []}
    assert board.client(stranger).get(f"{CHANGES}/{change_id}").status_code == 403
    assert board.row(change_id).state == states.DRAFTED


# ── how it ends ───────────────────────────────────────────────────────────────


def test_a_declined_change_is_never_handed_to_the_executor(board):
    change_id = board.drafted(board.editor, board.owner)
    assert board.client(board.owner).post(f"{CHANGES}/{change_id}/decline").json()["change"]["state"] == "declined"
    assert board.card(change_id).status == GrantStatus.DENIED.value
    assert board.sign(board.owner, change_id, payload="{}").status_code == 409
    assert board.work() == {"hello_wanted": False, "requests": [], "approved": []}


def test_a_signed_change_can_be_taken_back_before_it_is_collected(board):
    change_id = board.drafted(board.editor, board.owner)
    board.sign(board.owner, change_id)
    assert board.client(board.owner).post(f"{CHANGES}/{change_id}/decline").status_code == 200
    assert board.card(change_id).status == GrantStatus.REVOKED.value
    assert board.work()["approved"] == []


@pytest.mark.parametrize("signed_first, verb", [(False, "deny"), (True, "revoke")])
def test_a_card_declined_or_taken_back_in_the_inbox_ends_its_change(board, signed_first, verb):
    change_id = board.drafted(board.editor, board.owner)
    if signed_first:
        board.sign(board.owner, change_id)
    assert board.client(board.owner).post(f"{GRANTS}/{board.card(change_id).id}/{verb}").status_code == 200
    assert board.work()["approved"] == []
    seen = board.read(board.owner, change_id)
    assert seen["state"] == "declined"
    # The card names whoever answered it by their sign-in id; the history gives their name.
    assert (seen["history"][-1]["state"], seen["history"][-1]["name"]) == ("declined", board.owner.name)


def test_a_change_nobody_signs_and_one_the_executor_does_not_collect_both_expire(board, monkeypatch):
    unsigned = board.drafted(board.editor, board.owner)
    signed = board.ask(board.editor, blast_radius="A second one.")
    board.draft(signed)
    board.sign(board.owner, signed)
    _later(monkeypatch, hours=2)
    assert board.work()["approved"] == []
    assert board.read(board.owner, signed)["state"] == "expired"
    assert board.read(board.owner, unsigned)["state"] == "drafted"
    _later(monkeypatch, hours=200)
    assert board.read(board.owner, unsigned)["state"] == "expired"
    assert board.card(unsigned).status == GrantStatus.EXPIRED.value


def _later(monkeypatch, *, hours: int) -> None:
    """Move the routes' clock on."""
    import api.changes as people
    import api.changes_executor as executor
    from services.changes.records import utc_now

    for module in (people, executor):
        monkeypatch.setattr(module, "utc_now", lambda: utc_now() + timedelta(hours=hours))


def test_what_the_executor_did_stands_even_when_the_change_was_declined_meanwhile(board):
    change_id = board.drafted(board.editor, board.owner)
    board.sign(board.owner, change_id)
    assert board.work()["approved"]
    board.client(board.owner).post(f"{CHANGES}/{change_id}/decline")
    assert board.report(change_id, "applied").json() == {"state": "applied"}
    assert board.report(change_id, "rolling_back", code="verify_failed", detail="Errors rose to 3%.").status_code == 200
    seen = board.read(board.owner, change_id)
    assert (seen["state"], seen["outcome"]) == ("rolling_back", {"code": "verify_failed", "detail": "Errors rose to 3%."})


def test_two_people_sign_a_high_risk_change_and_the_second_signs_the_same_text(board):
    second = board.person("admin")
    change_id = board.drafted(board.editor, board.owner, second, risk="high")
    assert board.read(board.owner, change_id)["signers_needed"] == 2
    first = board.sign(board.owner, change_id).json()["change"]
    assert (first["state"], len(first["signatures"]), first["signers_needed"]) == ("drafted", 1, 2)
    assert board.work()["approved"] == [] and board.card(change_id).status == GrantStatus.PENDING.value
    assert board.sign(board.owner, change_id).status_code == 403
    done = board.sign(second, change_id)
    assert (done.status_code, done.json()["change"]["state"]) == (200, "signed"), done.text
    [approved] = board.work()["approved"]
    assert [s["keyid"] for s in json.loads(approved["envelope"])["signatures"]] == [board.owner.key.keyid, second.key.keyid]
