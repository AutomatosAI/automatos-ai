"""PRD-287 Wave 1 (US-102, R4): a workspace's key has a state, ``works``, ``refused`` or ``not_checked``.

* The key check says why it failed: the provider refused the key itself (HTTP 401 or 403 on the SDK's
  typed error, or on the error a plain sentence was raised from), a plain sentence that says the key may
  not be at fault, or any other error. A key saved without a check is never claimed as checked. None of
  this changes the check's answer on the wire.
* Save and Test write the state; Test switches a key that passes back on, with its provider's override.
  A Test that cannot tell whether the key is at fault writes nothing. The provider's words are kept for a
  refused key, without the key.
* ``ApiKeyOut`` carries the state; a row saved before it existed shows ``not_checked``.
* A call refused for the workspace's own key hands that key to a second check, only for a 401 or 403 on
  a call that ran on the workspace's own key. On Postgres: the second check writes ``refused`` only when
  the provider refuses the key again, ``works`` when it passes, nothing on any other failure, and never
  touches another workspace's row.
"""
from __future__ import annotations

import asyncio
import json
import threading
from datetime import datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import text

import api.user_api_keys as uak
from core.llm import key_check, key_refusals, key_state
from core.llm.endpoint_check import KeyCheckFailed
from core.models.model_catalog_columns import CHECK_MESSAGE_LENGTH, KEY_NOT_CHECKED, KEY_REFUSED, KEY_WORKS

RAW_KEY = "sk-prd287-example-key-0000"
PROVIDER = "openai"


class _SdkError(Exception):
    """What a provider SDK raises: the HTTP status on ``status_code``, the key repeated in its words."""

    def __init__(self, status: int, said: str = f"Incorrect API key provided: {RAW_KEY}"):
        super().__init__(f"Error code: {status} - {said}")
        self.status_code = status


def _raising(exc: BaseException):
    def _check(*_args):
        raise exc
    return _check


def _validate(monkeypatch, check) -> key_check.ApiKeyValidation:
    monkeypatch.setattr(key_check, "live_check_for", lambda _provider: check)
    return asyncio.run(key_check.validate_provider_key(PROVIDER, RAW_KEY))


def _refused_sentence() -> KeyCheckFailed:
    try:
        raise KeyCheckFailed("Your model server refused this key.") from _SdkError(401)
    except KeyCheckFailed as exc:
        return exc


# ── the check says why it failed ────────────────────────────────────────────


@pytest.mark.parametrize("status", [401, 403])
def test_a_provider_refusing_the_key_is_a_key_failure(monkeypatch, status):
    validation = _validate(monkeypatch, _raising(_SdkError(status)))
    assert (validation.valid, validation.failure) == (False, key_check.FAILED_KEY)


@pytest.mark.parametrize("exc", [_SdkError(429), _SdkError(500), ConnectionError("unreachable"),
                                 Exception("401 Unauthorized: invalid_api_key")])
def test_any_other_error_is_not_read_as_a_refused_key(monkeypatch, exc):
    """No message text is read: a status of 401 in the words alone is no typed refusal."""
    validation = _validate(monkeypatch, _raising(exc))
    assert (validation.valid, validation.failure) == (False, key_check.FAILED_ERROR)
    assert validation.message.startswith("Invalid key: ")


def test_a_plain_sentence_says_the_key_may_not_be_at_fault_unless_raised_from_a_refusal(monkeypatch):
    plain = _validate(monkeypatch, _raising(KeyCheckFailed("The address did not answer.")))
    assert (plain.failure, plain.message) == (key_check.FAILED_CHECK, "The address did not answer.")
    refused = _validate(monkeypatch, _raising(_refused_sentence()))
    assert refused.failure == key_check.FAILED_KEY


def test_a_key_saved_without_a_check_is_never_claimed_as_checked(monkeypatch):
    assert _validate(monkeypatch, lambda *_a: key_check.KEY_VALID).checked is True
    assert _validate(monkeypatch, lambda *_a: key_check.NO_MODELS_LIST).checked is False
    nothing = asyncio.run(key_check.validate_provider_key("cohere", RAW_KEY))
    assert (nothing.valid, nothing.checked) == (True, False)


def test_the_checks_answer_on_the_wire_is_unchanged(monkeypatch):
    validation = _validate(monkeypatch, _raising(_SdkError(401)))
    assert set(validation.model_dump()) == {"valid", "message", "tested_at"}


# ── which state a check writes ──────────────────────────────────────────────


def _v(valid=True, checked=True, failure=None, message="m") -> key_check.ApiKeyValidation:
    return key_check.ApiKeyValidation(valid=valid, message=message, tested_at=datetime(2026, 12, 2),
                                      checked=checked, failure=failure)


@pytest.mark.parametrize("validation, person, background", [
    (_v(), KEY_WORKS, KEY_WORKS),
    (_v(checked=False), KEY_NOT_CHECKED, KEY_NOT_CHECKED),
    (_v(valid=False, failure=key_check.FAILED_KEY), KEY_REFUSED, KEY_REFUSED),
    (_v(valid=False, failure=key_check.FAILED_ERROR), KEY_REFUSED, None),
    (_v(valid=False, failure=key_check.FAILED_CHECK), None, None),
])
def test_a_person_reads_any_failure_and_nobody_watching_only_a_refusal(validation, person, background):
    assert key_state.state_after_a_persons_check(validation) == person
    assert key_state.state_after_a_background_check(validation) == background


def test_the_providers_words_are_kept_short_and_without_the_key():
    lead = "Incorrect API key provided: "
    said = key_state.said(f"{lead}{RAW_KEY}. " + "x" * 400, RAW_KEY)
    # The provider's first CHECK_MESSAGE_LENGTH characters are kept, with the key in them cut out (key_cut).
    assert said == f"{lead}{key_state.KEY_CUT}. " + "x" * (CHECK_MESSAGE_LENGTH - len(lead) - len(RAW_KEY) - 2)
    assert RAW_KEY not in said and len(said) <= CHECK_MESSAGE_LENGTH
    assert key_state.state_values(KEY_WORKS, _v(message="API key is valid"), RAW_KEY)["check_message"] is None


# ── Save and Test write the state ───────────────────────────────────────────


class _Workspaces:
    def __init__(self, workspace):
        self._workspace = workspace

    def get(self, _id):
        return self._workspace


class _KeysDB:
    """The routes' session: one workspace, one saved row, the commits counted."""

    def __init__(self, row=None):
        self.workspace = SimpleNamespace(settings={})
        self.row, self.added, self.commits, self.executed = row, [], 0, []

    def execute(self, _statement, params):
        """Test's claim of a refusal (PRD-287 US-406): the row held ``works`` when it was written."""
        self.executed.append(params)
        return SimpleNamespace(rowcount=1)

    def query(self, _model):
        return self

    def filter(self, *_criteria):
        return self

    def first(self):
        return self.row

    def get(self, _id):
        return self.workspace

    def add(self, row):
        row.id, row.created_at = 1, datetime.utcnow()
        self.added.append(row)

    def commit(self):
        self.commits += 1

    def refresh(self, _row):
        pass


@pytest.fixture
def routes(monkeypatch):
    """The key routes with their check this test's to give, keys stored as they are."""
    answer = {}

    async def _check(*_args, **_kwargs):
        return answer["validation"]

    monkeypatch.setattr(uak, "current_install_policy", lambda: None)
    monkeypatch.setattr(uak, "validate_provider_key", _check)
    monkeypatch.setattr(uak, "clear_cache", lambda: None)
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda *a, **k: None)  # a plain workspace
    monkeypatch.setattr(uak, "get_encryption_service", lambda: SimpleNamespace(
        encrypt=lambda s: s, decrypt=lambda s: s))
    answer["told"] = []  # PRD-287 US-406: who Test told that a key stopped working
    monkeypatch.setattr(uak.model_notice, "tell_key_refused",
                        lambda db, key_id, workspace_id: answer["told"].append((key_id, workspace_id)))
    return answer


def _save(answer, validation):
    answer["validation"] = validation
    db = _KeysDB()
    body = uak.ApiKeyCreate(provider=PROVIDER, api_key=RAW_KEY)
    out = asyncio.run(uak.add_api_key(body, ctx=SimpleNamespace(workspace_id="ws-1"), db=db))
    return db, out


@pytest.mark.parametrize("validation, state", [
    (_v(message=key_check.KEY_VALID), KEY_WORKS),
    (_v(checked=False, message=key_check.NO_LIVE_CHECK), KEY_NOT_CHECKED),
    (_v(valid=False, failure=key_check.FAILED_KEY, message=f"Invalid key: {RAW_KEY}"), KEY_REFUSED),
    (_v(valid=False, failure=key_check.FAILED_ERROR, message="Invalid key: boom"), KEY_REFUSED),
    (_v(valid=False, failure=key_check.FAILED_CHECK, message="The address did not answer."), KEY_NOT_CHECKED),
])
def test_save_writes_the_keys_state(routes, validation, state):
    db, out = _save(routes, validation)
    row = db.added[0]
    assert (row.check_status, row.checked_at) == (state, validation.tested_at)
    assert (out.check_status, out.checked_at) == (state, validation.tested_at)
    assert row.is_active is validation.valid


def test_save_keeps_a_refused_keys_words_without_the_key(routes):
    db, out = _save(routes, _v(valid=False, failure=key_check.FAILED_KEY, message=f"Invalid key: {RAW_KEY}"))
    assert db.added[0].check_message == f"Invalid key: {key_state.KEY_CUT}" == out.check_message


def _saved_row(**state):
    values = {"check_status": KEY_REFUSED, "checked_at": datetime(2026, 11, 1), "check_message": "Invalid key: old",
              "is_active": False}
    return SimpleNamespace(id=1, provider=PROVIDER, encrypted_key=RAW_KEY, base_url=None, provider_workspace_id=None,
                           last_used_at=None, **{**values, **state})


def _test(answer, validation, row):
    answer["validation"] = validation
    db = _KeysDB(row)
    result = asyncio.run(uak.test_api_key(key_id=1, ctx=SimpleNamespace(workspace_id="ws-1"), db=db))
    return db, result


def test_a_key_that_passes_test_works_again_and_is_switched_back_on(routes):
    row = _saved_row()
    db, result = _test(routes, _v(message=key_check.KEY_VALID), row)
    assert result.valid is True and db.commits == 1
    assert (row.check_status, row.check_message, row.checked_at) == (KEY_WORKS, None, datetime(2026, 12, 2))
    assert row.is_active is True and row.last_used_at == datetime(2026, 12, 2)
    assert db.workspace.settings == {"byok_overrides": {PROVIDER: True}}


def test_a_key_that_test_refuses_is_refused_in_the_providers_words(routes):
    row = _saved_row(check_status=KEY_WORKS, check_message=None, is_active=True)
    db, result = _test(routes, _v(valid=False, failure=key_check.FAILED_KEY, message=f"Invalid key: {RAW_KEY}"), row)
    assert result.valid is False and db.commits == 1
    assert (row.check_status, row.check_message) == (KEY_REFUSED, f"Invalid key: {key_state.KEY_CUT}")
    assert db.workspace.settings == {}
    assert routes["told"] == [(1, "ws-1")]  # PRD-287 US-406: the claim changed a key that worked


def test_a_test_that_cannot_tell_whether_the_key_is_at_fault_writes_nothing(routes):
    row = _saved_row(check_status=KEY_WORKS, check_message=None, is_active=True)
    db, _result = _test(routes, _v(valid=False, failure=key_check.FAILED_CHECK, message="No answer."), row)
    assert db.commits == 0 and (row.check_status, row.checked_at) == (KEY_WORKS, datetime(2026, 11, 1))


def test_a_row_saved_before_the_state_existed_shows_not_checked():
    row = SimpleNamespace(id=1, provider=PROVIDER, display_name=None, encrypted_key=RAW_KEY, is_active=True,
                          last_used_at=None, usage_count=0, created_at=datetime(2026, 1, 1))
    out = uak._row_to_out(row, SimpleNamespace(decrypt=lambda s: s))
    assert (out.check_status, out.checked_at, out.check_message) == (KEY_NOT_CHECKED, None, None)


# ── a refused call hands the key to a second check ──────────────────────────


def _manager(is_byok=True, workspace_id="ws-1", provider=PROVIDER):
    return SimpleNamespace(_tracking_ctx={"workspace_id": workspace_id, "is_byok": is_byok},
                           config=SimpleNamespace(provider=SimpleNamespace(value=provider)))


@pytest.fixture
def handed(monkeypatch):
    calls = []
    monkeypatch.setattr(key_refusals, "_submit", lambda *found: calls.append(found))
    return calls


def test_the_manager_hands_a_call_refused_for_the_workspaces_own_key_to_a_second_check(handed):
    from core.llm.manager import LLMManager

    LLMManager._remember_refusal(_manager(), _SdkError(401))
    assert handed == [("ws-1", PROVIDER)]


def test_the_key_is_looked_up_under_the_name_it_is_saved_under(handed):
    """A call names its provider by ``LLMProvider`` value; a key is saved under the registry's slug. The
    one that differs, Bedrock (``aws_bedrock`` against ``bedrock``), is looked up as it is saved."""
    from core.llm.clients.base import LLMProvider

    key_refusals.note_failed_call(_manager(provider=LLMProvider.AWS_BEDROCK.value), _SdkError(403))
    key_refusals.note_failed_call(_manager(workspace_id="ws-2"), _SdkError(401))
    assert handed == [("ws-1", "bedrock"), ("ws-2", PROVIDER)]


@pytest.mark.parametrize("manager, exc", [
    (_manager(is_byok=False), _SdkError(401)),       # the install's key: not the workspace's to mark
    (_manager(workspace_id=None), _SdkError(401)),
    (_manager(), _SdkError(429)),
    (_manager(), _SdkError(500)),
    (_manager(), TimeoutError("timed out")),
])
def test_no_other_failure_is_handed_on(handed, manager, exc):
    key_refusals.note_failed_call(manager, exc)
    assert handed == []


def test_handing_on_never_raises_into_the_failing_call(monkeypatch):
    def _broken(*_found):
        raise RuntimeError("no threads left")

    monkeypatch.setattr(key_refusals, "_submit", _broken)
    assert key_refusals.note_failed_call(_manager(), _SdkError(401)) is None


def test_one_key_is_checked_by_one_thread_at_a_time(monkeypatch):
    release, ran = threading.Event(), []

    def _recheck(workspace_id, provider):
        ran.append((workspace_id, provider))
        release.wait(5)
        return KEY_REFUSED

    monkeypatch.setattr(key_refusals, "recheck_key", _recheck)
    first = key_refusals._submit("ws-dedupe", PROVIDER)
    assert key_refusals._submit("ws-dedupe", PROVIDER) is None
    release.set()
    assert first.result(timeout=5) == KEY_REFUSED and ran == [("ws-dedupe", PROVIDER)]
    second = key_refusals._submit("ws-dedupe", PROVIDER)  # free again once the first is done
    assert second is not None and second.result(timeout=5) == KEY_REFUSED


def test_a_failed_second_check_is_logged_and_never_raised(monkeypatch, caplog):
    def _broken(*_args):
        raise RuntimeError("database gone")

    monkeypatch.setattr(key_refusals, "recheck_key", _broken)
    assert key_refusals._guarded_recheck("ws-broken", PROVIDER) is None
    assert "second check" in caplog.text


# ── the second check, on Postgres (CI) ──────────────────────────────────────


class _Borrowed:
    """The second check opens its own session; here it borrows the test's, which rolls back."""

    def __init__(self, session):
        self._session = session

    def __getattr__(self, name):
        return getattr(self._session, name)

    def commit(self):
        self._session.flush()

    def rollback(self):
        pass

    def close(self):
        pass


@pytest.fixture
def pg(db_session, seed_workspace, monkeypatch):
    """Two workspaces, each with its own override on and its own key for the provider."""
    from core.database import database
    from core.llm import model_policy_install

    monkeypatch.setattr(database, "SessionLocal", lambda: _Borrowed(db_session))
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr("core.credentials.encryption.get_encryption_service",
                        lambda: SimpleNamespace(decrypt=lambda stored: stored))
    first, second = seed_workspace(), seed_workspace()
    for workspace_id in (first, second):
        db_session.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:id AS uuid)"),
                           {"s": json.dumps({"byok_overrides": {PROVIDER: True}}), "id": workspace_id})
        db_session.execute(text(
            "INSERT INTO user_api_keys (workspace_id, provider, encrypted_key, is_active, check_status) "
            "VALUES (CAST(:ws AS uuid), :p, :k, TRUE, 'works')"), {"ws": workspace_id, "p": PROVIDER, "k": RAW_KEY})
    return SimpleNamespace(db=db_session, first=first, second=second)


def _state(db, workspace_id) -> tuple:
    return tuple(db.execute(text(
        "SELECT check_status, check_message FROM user_api_keys WHERE workspace_id = CAST(:ws AS uuid)"),
        {"ws": workspace_id}).one())


def _second_check(monkeypatch, check) -> list:
    asked = []

    def _counted(*args):
        asked.append(args[0])
        return check(*args)

    monkeypatch.setattr(key_check, "live_check_for", lambda _provider: _counted)
    return asked


def test_a_second_refusal_writes_refused_for_that_workspace_only(pg, monkeypatch):
    asked = _second_check(monkeypatch, _raising(_SdkError(401)))

    assert key_refusals.recheck_key(pg.first, PROVIDER) == KEY_REFUSED

    assert asked == [PROVIDER]
    status, message = _state(pg.db, pg.first)
    assert status == KEY_REFUSED and RAW_KEY not in message and key_state.KEY_CUT in message
    assert _state(pg.db, pg.second) == (KEY_WORKS, None)


def test_a_second_check_that_passes_writes_works(pg, monkeypatch):
    pg.db.execute(text("UPDATE user_api_keys SET check_status = 'not_checked' WHERE workspace_id = CAST(:ws AS uuid)"),
                  {"ws": pg.first})
    _second_check(monkeypatch, lambda *_a: key_check.KEY_VALID)

    assert key_refusals.recheck_key(pg.first, PROVIDER) == KEY_WORKS
    assert _state(pg.db, pg.first) == (KEY_WORKS, None)


@pytest.mark.parametrize("exc", [ConnectionError("unreachable"), _SdkError(500), KeyCheckFailed("No answer.")])
def test_a_second_check_that_fails_any_other_way_writes_nothing(pg, monkeypatch, exc):
    _second_check(monkeypatch, _raising(exc))

    assert key_refusals.recheck_key(pg.first, PROVIDER) is None
    assert _state(pg.db, pg.first) == (KEY_WORKS, None)


def test_a_key_already_refused_or_switched_off_is_not_checked_again(pg, monkeypatch):
    asked = _second_check(monkeypatch, _raising(_SdkError(401)))
    pg.db.execute(text("UPDATE user_api_keys SET check_status = 'refused' WHERE workspace_id = CAST(:ws AS uuid)"),
                  {"ws": pg.first})
    pg.db.execute(text("UPDATE user_api_keys SET is_active = FALSE WHERE workspace_id = CAST(:ws AS uuid)"),
                  {"ws": pg.second})

    assert key_refusals.recheck_key(pg.first, PROVIDER) is None
    assert key_refusals.recheck_key(pg.second, PROVIDER) is None
    assert asked == [] and _state(pg.db, pg.second) == (KEY_WORKS, None)


def test_under_an_install_lock_no_workspace_key_is_read(pg, monkeypatch):
    from core.llm import model_policy_install

    asked = _second_check(monkeypatch, _raising(_SdkError(401)))
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: SimpleNamespace())

    assert key_refusals.recheck_key(pg.first, PROVIDER) is None
    assert asked == [] and _state(pg.db, pg.first) == (KEY_WORKS, None)
