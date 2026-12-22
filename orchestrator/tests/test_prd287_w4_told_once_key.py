"""PRD-287 Wave 4, US-406 (D11): a key in use that goes from ``works`` to ``refused`` tells the workspace's
owners and admins once.

* The change is claimed by one compare-and-set (``model_notice.claim_refusal``): it writes the refusal only
  over ``works``, so the first detection changes the row and every later one changes nothing.
* Each writer of a key's state tells only when its own claim changed the row: the daily check and the second
  check after a refused call (both ``key_refusals.check_and_record``) and Test (``user_api_keys._record_test``).
  A second detection, by the same writer or another, tells nobody.
* A key not in use is told to nobody: its workspace's "use my key" switch is off, or the key is inactive.
* What is said: the provider's label and the key's name, a link to Settings -> Models; never the key and
  never the provider's words. Only the workspace's owners and admins are sent it, one by one.
* A notice that fails is logged and the key stays refused.

Real Postgres (CI): ``user_api_keys``, ``workspaces`` and its people, rolled back with the test. The provider
check and the dispatcher are faked.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from core.llm import key_check, key_refusals, model_notice
from core.models.model_catalog_columns import KEY_REFUSED, KEY_WORKS
from tests.helpers_prd287_w4_notice import (
    PROVIDER_SAID, RAW_KEY, Borrowed, dispatched, key_row, key_status, member, no_local_operator, owner, switch,
)

REFUSED = key_check.ApiKeyValidation(valid=False, message=PROVIDER_SAID, failure=key_check.FAILED_KEY)


@pytest.fixture
def told(monkeypatch):
    """The dispatcher's record; keys read on this install; no local operator."""
    monkeypatch.setattr("core.llm.key_resolver.own_keys_readable", lambda: True)
    monkeypatch.setattr("core.credentials.encryption.get_encryption_service",
                        lambda: SimpleNamespace(decrypt=lambda stored: stored))
    monkeypatch.setattr(key_refusals, "_check_within_deadline", lambda *_args: REFUSED)
    no_local_operator(monkeypatch)
    return dispatched(monkeypatch)


@pytest.fixture
def workspace(db_session, seed_workspace):
    """A workspace switched on for OpenAI, with an owner, an admin, an editor and a viewer."""
    ws = seed_workspace()
    switch(db_session, ws, "openai", True)
    people = {"owner": owner(db_session, ws), "admin": member(db_session, ws, "admin"),
              "editor": member(db_session, ws, "editor"), "viewer": member(db_session, ws, "viewer")}
    return ws, people


def _values(key) -> dict:
    return {"check_status": KEY_REFUSED, "checked_at": None, "check_message": "refused", "id": key.id,
            "workspace_id": key.workspace_id}


# ── the compare-and-set ─────────────────────────────────────────────────────


def test_the_claim_changes_a_working_key_once(db_session, seed_workspace):
    key = key_row(db_session, seed_workspace())

    assert model_notice.claim_refusal(db_session, _values(key)) is True
    assert model_notice.claim_refusal(db_session, _values(key)) is False
    assert key_status(db_session, key.id) == (KEY_REFUSED, "refused")


@pytest.mark.parametrize("status", ["refused", "not_checked"])
def test_the_claim_never_changes_a_key_that_did_not_work(db_session, seed_workspace, status):
    key = key_row(db_session, seed_workspace(), status=status)

    assert model_notice.claim_refusal(db_session, _values(key)) is False
    assert key_status(db_session, key.id)[0] == status


def test_the_claim_never_changes_another_workspaces_key(db_session, seed_workspace):
    key = key_row(db_session, seed_workspace())

    assert model_notice.claim_refusal(db_session, {**_values(key), "workspace_id": seed_workspace()}) is False
    assert key_status(db_session, key.id) == (KEY_WORKS, None)


# ── the daily check and the second check after a refused call ──────────────


def test_the_check_that_refuses_a_working_key_tells_its_owners_and_admins_once(db_session, workspace, told):
    ws, people = workspace
    key = key_row(db_session, ws)
    db = Borrowed(db_session)

    assert key_refusals.check_and_record(db, key) == KEY_REFUSED
    assert key_refusals.check_and_record(db, key) == KEY_REFUSED, "the second check still writes its state"

    assert sorted(said["user_id"] for _ws, said in told.calls) == sorted([people["owner"], people["admin"]])
    assert {sent_to for sent_to, _said in told.calls} == {ws}
    assert key_status(db_session, key.id)[0] == KEY_REFUSED


def test_a_check_that_finds_the_key_working_tells_nobody(db_session, workspace, told, monkeypatch):
    ws, _people = workspace
    key = key_row(db_session, ws, status="refused")
    monkeypatch.setattr(key_refusals, "_check_within_deadline",
                        lambda *_args: key_check.ApiKeyValidation(valid=True, message=key_check.KEY_VALID))

    assert key_refusals.check_and_record(Borrowed(db_session), key) == KEY_WORKS
    assert told.calls == []


def test_a_key_whose_switch_is_off_is_refused_and_nobody_is_told(db_session, workspace, told):
    ws, _people = workspace
    switch(db_session, ws, "openai", False)
    key = key_row(db_session, ws)

    assert key_refusals.check_and_record(Borrowed(db_session), key) == KEY_REFUSED
    assert key_status(db_session, key.id)[0] == KEY_REFUSED
    assert told.calls == []


def test_an_inactive_key_is_refused_and_nobody_is_told(db_session, workspace, told):
    ws, _people = workspace
    key = key_row(db_session, ws, active=False)

    assert key_refusals.check_and_record(Borrowed(db_session), key) == KEY_REFUSED
    assert told.calls == []


def test_a_key_another_provider_switch_covers_is_not_in_use(db_session, workspace, told):
    ws, _people = workspace
    key = key_row(db_session, ws, provider="anthropic")

    key_refusals.check_and_record(Borrowed(db_session), key)

    assert told.calls == [], "the workspace's switch is on for OpenAI, not Anthropic"


# ── Test ────────────────────────────────────────────────────────────────────


def _test_once(db_session, key, ws) -> None:
    from api import user_api_keys as uak
    from core.models.core import UserApiKey

    row = db_session.get(UserApiKey, key.id)
    under_test = uak._KeyUnderTest(row=row, raw_key=RAW_KEY, provider="openai", base_url=None,
                                   provider_workspace_id=None, was_active=True)
    uak._record_test(Borrowed(db_session), under_test, REFUSED, ws)


def test_a_test_that_refuses_a_working_key_tells_once_and_a_second_test_tells_nobody(db_session, workspace, told):
    ws, people = workspace
    key = key_row(db_session, ws)

    _test_once(db_session, key, ws)
    _test_once(db_session, key, ws)

    assert sorted(said["user_id"] for _ws, said in told.calls) == sorted([people["owner"], people["admin"]])
    assert key_status(db_session, key.id)[0] == KEY_REFUSED


def test_a_check_after_a_test_already_refused_the_key_tells_nobody_again(db_session, workspace, told):
    ws, _people = workspace
    key = key_row(db_session, ws)

    _test_once(db_session, key, ws)
    first = len(told.calls)
    key_refusals.check_and_record(Borrowed(db_session), key)

    assert first == 2 and len(told.calls) == first


# ── what is said ────────────────────────────────────────────────────────────


def test_the_notice_names_the_provider_and_the_key_never_the_key_or_the_providers_words(
        db_session, workspace, told):
    ws, _people = workspace
    key = key_row(db_session, ws, name="Team key")

    key_refusals.check_and_record(Borrowed(db_session), key)

    _ws, said = told.calls[0]
    assert said["event_type"] == "model_stopped_working" and said["status"] == "action_required"
    assert said["title"] == "Your OpenAI key stopped working"
    assert said["message"] == ('OpenAI refused the key "Team key". Replace it in Settings → Models so your '
                               "agents can use OpenAI again.")
    assert (said["link_type"], said["link_id"]) == ("model_key", "openai")
    words = said["title"] + said["message"]
    assert RAW_KEY not in words and "Incorrect API key" not in words
    assert key_status(db_session, key.id)[1], "the provider's words stay in check_message, for key managers"


def test_a_key_with_no_name_is_called_your_saved_key():
    notice = model_notice.key_notice("openai", None)

    assert notice.message.startswith("OpenAI refused your saved key.")


# ── a notice that fails ─────────────────────────────────────────────────────


def test_a_notice_that_fails_is_logged_and_the_key_stays_refused(db_session, workspace, told, caplog):
    ws, _people = workspace
    key = key_row(db_session, ws)
    told.fails = RuntimeError("the bell is down")

    with caplog.at_level(logging.ERROR, logger="core.llm.model_notice"):
        assert key_refusals.check_and_record(Borrowed(db_session), key) == KEY_REFUSED

    assert key_status(db_session, key.id)[0] == KEY_REFUSED
    assert "notice to workspace" in caplog.text and "was not sent" in caplog.text
    assert any(record.exc_info for record in caplog.records), "logged with its traceback"
    assert RAW_KEY not in caplog.text
