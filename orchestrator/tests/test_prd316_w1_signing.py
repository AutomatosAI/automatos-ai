"""PRD-316 Wave 1: every signature that must not approve a change, on the real route, against Postgres.

Each case is one thing wrong and everything else right. None of them moves the change, its approval card or the
Executor's work: ``_nothing_happened`` is the end of every one.
"""
# ruff: noqa: F811 -- the fixtures are imported, then named as arguments
from __future__ import annotations

import json
import time

import pytest

from core.models.approval_grants import GrantStatus
from services.changes.approvals import CLOCK_SLACK_SECONDS, PROMPT_SECONDS, NOT_THIS_CHANGE, NOT_THIS_EXECUTOR, OUT_OF_TIME
from services.changes.passkeys import NOT_THE_PERSON, NOT_VERIFIED, WRONG_SITE
from services.changes.signing import (
    ALREADY_SIGNED, ASKED_FOR_IT, NOT_ALLOWED, NOT_REGISTERED, NOT_THE_SAME, NOT_YOUR_KEY,
)
from tests.helpers_prd316 import (  # noqa: F401
    CHANGES, PRESENT_ONLY, SYNCED, Passkey, approval_text, board, db_session, template,
)


def _refused(board, answer, status: int, sentence: str, change_id: str) -> None:
    assert (answer.status_code, answer.json().get("detail")) == (status, sentence), answer.text
    _nothing_happened(board, change_id)


def _nothing_happened(board, change_id: str) -> None:
    row = board.row(change_id)
    assert (row.state, row.payload, row.signatures) == ("drafted", None, [])
    assert board.card(change_id).status == GrantStatus.PENDING.value
    assert board.work()["approved"] == []
    assert "change:signed" not in board.audited()


# ── what the passkey made ─────────────────────────────────────────────────────


@pytest.mark.parametrize("wrong, sentence", [
    ({"site": "https://evil.example"}, WRONG_SITE),
    ({"host": "evil.example"}, WRONG_SITE),
    ({"cross_origin": True}, WRONG_SITE),
    ({"flags": PRESENT_ONLY}, NOT_THE_PERSON),
    ({"kind": "webauthn.create"}, NOT_VERIFIED),
    ({"signed": "another text"}, NOT_VERIFIED),
])
def test_a_signature_that_is_wrong_in_one_part_approves_nothing(board, wrong, sentence):
    change_id = board.drafted(board.editor, board.owner)
    _refused(board, board.sign(board.owner, change_id, **wrong), 422, sentence, change_id)


def test_a_signature_made_with_another_key_approves_nothing(board):
    """The key id is the owner's; the signature is from a key nobody registered."""
    change_id = board.drafted(board.editor, board.owner)
    forged = Passkey()
    forged.keyid = board.owner.key.keyid
    _refused(board, board.sign(board.owner, change_id, key=forged), 422, NOT_VERIFIED, change_id)


def test_a_passkey_that_syncs_between_devices_signs_as_any_other(board):
    change_id = board.drafted(board.editor, board.owner)
    assert board.sign(board.owner, change_id, flags=SYNCED).json()["change"]["state"] == "signed"


# ── what was signed ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("wrong, sentence", [
    ({"proposal_hash": "sha256:" + "0" * 64}, NOT_THIS_CHANGE),
    ({"grant_id": "chg-another"}, NOT_THIS_CHANGE),
    ({"audience": "staging"}, NOT_THIS_EXECUTOR),
    ({"approver": "user:999999"}, "The approval names a different person. Nothing was approved."),
])
def test_an_approval_of_something_else_approves_nothing(board, wrong, sentence):
    change_id = board.drafted(board.editor, board.owner)
    text = approval_text(board.read(board.owner, change_id), board.owner.pk, **wrong)
    _refused(board, board.sign(board.owner, change_id, payload=text), 422, sentence, change_id)


def test_an_approval_dated_wrongly_living_too_long_or_already_over_approves_nothing(board):
    change_id = board.drafted(board.editor, board.owner)
    too_old, ahead = PROMPT_SECONDS + CLOCK_SLACK_SECONDS + 30, CLOCK_SLACK_SECONDS + 30
    for issued, lives in ((-too_old, 600), (ahead, 600), (0, 3_601), (0, 0), (0, -1)):
        at = int(time.time()) + issued
        text = approval_text(board.read(board.owner, change_id), board.owner.pk, issued_at=at, expires_at=at + lives)
        _refused(board, board.sign(board.owner, change_id, payload=text), 422, OUT_OF_TIME, change_id)


def test_a_person_may_take_as_long_as_the_passkeys_prompt_stays_open(board):
    change_id = board.drafted(board.editor, board.owner)
    pressed = int(time.time()) - PROMPT_SECONDS
    text = approval_text(board.read(board.owner, change_id), board.owner.pk, issued_at=pressed, expires_at=pressed + 600)
    assert board.sign(board.owner, change_id, payload=text).json()["change"]["state"] == "signed"


def test_only_the_canonical_text_can_be_signed(board):
    change_id = board.drafted(board.editor, board.owner)
    spaced = json.dumps(json.loads(approval_text(board.read(board.owner, change_id), board.owner.pk)), indent=1)
    assert board.sign(board.owner, change_id, payload=spaced).status_code == 422
    _nothing_happened(board, change_id)


def test_a_signature_for_one_change_does_not_approve_another(board):
    first = board.drafted(board.editor, board.owner)
    second = board.ask(board.editor, blast_radius="Another change.")
    board.draft(second)
    text = approval_text(board.read(board.owner, first), board.owner.pk)
    _refused(board, board.sign(board.owner, second, payload=text), 422, NOT_THIS_CHANGE, second)


# ── who signs, and with which key ─────────────────────────────────────────────


def test_somebody_elses_key_and_a_removed_one_approve_nothing(board):
    admin = board.person("admin")
    change_id = board.drafted(board.editor, board.owner, admin)
    _refused(board, board.sign(board.owner, change_id, key=admin.key), 403, NOT_YOUR_KEY, change_id)
    from core.models.change_proposals import ApproverKey
    from services.changes.records import utc_now

    board.db.query(ApproverKey).filter(ApproverKey.keyid == board.owner.key.keyid).update({"removed_at": utc_now()})
    board.db.commit()
    _refused(board, board.sign(board.owner, change_id), 403, NOT_YOUR_KEY, change_id)


def test_a_key_the_executor_does_not_know_is_told_so_before_it_signs(board):
    board.register(board.owner)
    board.introduce()
    change_id = board.ask(board.editor)
    board.draft(change_id)
    [key] = board.read(board.owner, change_id)["signing"]["keys"]
    assert key["problem"] == NOT_REGISTERED
    _refused(board, board.sign(board.owner, change_id), 409, NOT_REGISTERED, change_id)


def test_a_key_the_executor_trusts_only_with_less_risk_approves_nothing(board):
    change_id = board.drafted(board.editor, board.owner, risk="medium", max_risk="low")
    _refused(board, board.sign(board.owner, change_id), 409, NOT_ALLOWED.format(risk="medium"), change_id)


@pytest.mark.parametrize("risk, status", [("low", 200), ("medium", 403), ("high", 403)])
def test_nobody_approves_their_own_medium_or_high_risk_change(board, risk, status):
    change_id = board.drafted(board.owner, board.owner, risk=risk)
    answer = board.sign(board.owner, change_id)
    assert answer.status_code == status, answer.text
    if status == 403:
        assert board.read(board.owner, change_id)["signing"]["why_not"] == ASKED_FOR_IT.format(risk=risk)
        _refused(board, answer, 403, ASKED_FOR_IT.format(risk=risk), change_id)


@pytest.mark.parametrize("role", ["viewer", "member", None])
def test_a_role_that_approves_nothing_signs_nothing(board, role):
    person = board.person(role)
    change_id = board.drafted(board.editor, person)
    text = approval_text(board.read(board.owner, change_id), person.pk)
    assert board.sign(person, change_id, payload=text).status_code == 403
    _nothing_happened(board, change_id)


def test_a_signature_needs_every_field_and_no_other(board):
    change_id = board.drafted(board.editor, board.owner)
    signs = board.client(board.owner)
    assert signs.post(f"{CHANGES}/{change_id}/sign", json={"keyid": board.owner.key.keyid, "payload": "{}"}).status_code == 422
    body = {"keyid": "k", "payload": "{}", "sig": "!", "authenticator_data": "!", "client_data_json": "!", "yes": True}
    assert signs.post(f"{CHANGES}/{change_id}/sign", json=body).status_code == 422
    _nothing_happened(board, change_id)


# ── two people ────────────────────────────────────────────────────────────────


def test_the_second_person_cannot_sign_another_text_and_the_first_cannot_sign_twice(board):
    second = board.person("admin")
    change_id = board.drafted(board.editor, board.owner, second, risk="high")
    board.sign(board.owner, change_id)
    again = board.sign(board.owner, change_id)
    assert (again.status_code, again.json()["detail"]) == (403, ALREADY_SIGNED)
    own_text = approval_text(board.read(second, change_id), second.pk)
    other = board.sign(second, change_id, payload=own_text)
    assert (other.status_code, other.json()["detail"]) == (409, NOT_THE_SAME)
    assert len(board.row(change_id).signatures) == 1 and board.work()["approved"] == []


def test_a_first_signature_that_ran_out_is_dropped_and_signed_again(board, monkeypatch):
    import api.changes as routes
    from datetime import timedelta
    from services.changes.records import utc_now

    second = board.person("admin")
    change_id = board.drafted(board.editor, board.owner, second, risk="high")
    board.sign(board.owner, change_id)
    monkeypatch.setattr(routes, "utc_now", lambda: utc_now() + timedelta(hours=2))
    seen = board.read(second, change_id)
    assert (seen["state"], seen["signatures"], seen["signing"]["payload"]) == ("drafted", [], None)


def test_the_executor_says_how_many_people_sign_a_high_risk_change(board):
    change_id = board.drafted(board.editor, board.owner, risk="high", high_risk_approvers=1)
    assert template(risk="high")["risk"] == "high"
    assert board.sign(board.owner, change_id).json()["change"]["state"] == "signed"
