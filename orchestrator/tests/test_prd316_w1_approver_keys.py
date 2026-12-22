"""PRD-316 Wave 1 (§4.2, §11.5): a person's own approval keys, on the real routes, against Postgres.

Adding one takes a statement the new passkey signed, naming this workspace, this person, this key and the time, and
a sign-in from the last few minutes. Every route acts on the caller's own keys. Nothing here can use a key: the
Executor's own configuration decides which ones count.
"""
# ruff: noqa: F811 -- the fixtures are imported, then named as arguments
from __future__ import annotations

import time

import pytest

from services.changes.keys import (
    MAX_KEYS, NO_SUCH_KEY, NOT_PROVED, SOMEONE_ELSES, TOO_MANY, TOO_OLD, WAS_REMOVED, NewKey, statement_challenge,
)
from services.changes.passkeys import NOT_THE_PERSON, WRONG_SITE
from tests.helpers_prd316 import EXECUTOR, KEYS, PRESENT_ONLY, SITE, SYNCED, Passkey, board, db_session  # noqa: F401

# tests/test_prd261_c1_wire.py holds every route that asks for a recent sign-in.
APPROVER_KEY_STEP_UP_ROUTES = {("POST", KEYS), ("DELETE", f"{KEYS}/{{key_id}}")}


def _body(board, person, key, *, name="Work laptop", seconds=0, workspace=None, subject=None, signed_name=None, **wrong):
    """What the browser sends for a new passkey; each argument is one thing to get wrong."""
    at = int(time.time()) + seconds
    said = NewKey(name=signed_name or name, public_key=key.public_key, credential_id=key.credential_id, issued_at=at, parts={})
    challenge = statement_challenge(workspace or board.ws, subject or person.pk, said)
    return {"name": name, "public_key": key.public_key, "credential_id": key.credential_id, "issued_at": at,
            **key.sign(challenge, **wrong)}


def _client(board, person):
    """The routes as ``person``, with the sign-in just confirmed."""
    from api import approver_keys

    client = board.client(person)
    client.app.dependency_overrides[approver_keys.STEP_UP] = lambda: None
    return client


def test_a_person_adds_reads_and_removes_their_own_key(board):
    board.introduce(board.owner)
    owner, key = _client(board, board.owner), board.owner.key
    added = owner.post(KEYS, json=_body(board, board.owner, key))
    assert added.status_code == 201, added.text
    shown = added.json()["key"]
    assert (shown["keyid"], shown["subject"], shown["synced"]) == (key.keyid, f"user:{board.owner.pk}", False)
    assert (shown["public_key"], shown["known_to"]) == (key.public_key, [EXECUTOR])
    listed = owner.get(KEYS).json()
    assert ([k["id"] for k in listed["keys"]], listed["site"], listed["workspace"]) == ([shown["id"]], SITE, str(board.ws))
    assert _client(board, board.editor).get(KEYS).json()["keys"] == []

    assert owner.delete(f"{KEYS}/{shown['id']}").json() == {"removed": key.keyid}
    assert owner.get(KEYS).json()["keys"] == []
    again = owner.post(KEYS, json=_body(board, board.owner, key))
    assert (again.status_code, again.json()["detail"]) == (409, WAS_REMOVED)
    assert board.audited()[-2:] == ["approver_key:added", "approver_key:removed"]


def test_a_synced_passkey_is_kept_as_one_and_adding_a_key_twice_keeps_one(board):
    owner = _client(board, board.owner)
    first = owner.post(KEYS, json=_body(board, board.owner, board.owner.key, flags=SYNCED)).json()["key"]
    second = owner.post(KEYS, json=_body(board, board.owner, board.owner.key, flags=SYNCED)).json()["key"]
    assert first["synced"] is True and first["id"] == second["id"] and first["known_to"] == []


@pytest.mark.parametrize("wrong, sentence", [
    ({"seconds": -400}, TOO_OLD), ({"seconds": 400}, TOO_OLD),
    ({"workspace": "00000000-0000-4000-8000-000000000009"}, NOT_PROVED), ({"subject": 999_999}, NOT_PROVED),
    ({"signed_name": "Another name"}, NOT_PROVED), ({"site": "https://evil.example"}, WRONG_SITE),
    ({"flags": PRESENT_ONLY}, NOT_THE_PERSON), ({"kind": "webauthn.create"}, NOT_PROVED),
])
def test_a_key_that_does_not_prove_itself_is_not_added(board, wrong, sentence):
    answer = _client(board, board.owner).post(KEYS, json=_body(board, board.owner, board.owner.key, **wrong))
    assert (answer.status_code, answer.json()["detail"]) == (422, sentence)
    assert _client(board, board.owner).get(KEYS).json()["keys"] == []


def test_a_key_is_one_persons_and_a_person_has_only_so_many(board):
    owner, editor = _client(board, board.owner), _client(board, board.editor)
    mine = owner.post(KEYS, json=_body(board, board.owner, board.owner.key)).json()["key"]
    taken = editor.post(KEYS, json=_body(board, board.editor, board.owner.key))
    assert (taken.status_code, taken.json()["detail"]) == (409, SOMEONE_ELSES)
    theirs = editor.delete(f"{KEYS}/{mine['id']}")
    assert (theirs.status_code, theirs.json()["detail"]) == (404, NO_SUCH_KEY)
    for _ in range(MAX_KEYS - 1):
        assert owner.post(KEYS, json=_body(board, board.owner, Passkey())).status_code == 201
    full = owner.post(KEYS, json=_body(board, board.owner, Passkey()))
    assert (full.status_code, full.json()["detail"]) == (409, TOO_MANY)


def test_adding_and_removing_a_key_need_a_recent_sign_in_and_reading_does_not():
    from api import approver_keys
    from core.auth.step_up import STEP_UP_MARKER_ATTR

    stepped = {(method, route.path) for route in approver_keys.router.routes for method in route.methods
               if any(getattr(d.dependency, STEP_UP_MARKER_ATTR, None) for d in route.dependencies)}
    assert stepped == APPROVER_KEY_STEP_UP_ROUTES
    assert {method for route in approver_keys.router.routes for method in route.methods} == {"GET", "POST", "DELETE"}


def test_a_stranger_reads_no_keys(board):
    assert board.client(board.person(None)).get(KEYS).status_code == 403
