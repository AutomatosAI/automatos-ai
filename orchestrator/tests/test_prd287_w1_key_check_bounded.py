"""PRD-287 Wave 1 fix round: a key check nobody watches is bounded, and leaves nothing open.

* Every key check closes the SDK client it built when the check ends, pass or fail: OpenAI's,
  Anthropic's, the OpenAI-compatible providers', Azure's (and the pinned HTTP client of a key's own
  Azure endpoint), and the models list a server's address is asked for. (Google's check already closes
  its client: ``test_1169_google_genai_sdk``.)
* A check nobody watches (the daily check, the second check after a refused call: both go through
  ``key_refusals.check_and_record``) has ``KEY_CHECK_DEADLINE_SECONDS`` to answer. Past it the check could
  not run: nothing is written, as for a provider that cannot be reached. (Azure's check is held to the
  check's own limits on total time and answer size: ``test_prd285_w4_call_limits``.)
"""
from __future__ import annotations

import sys
import threading
import types
from types import SimpleNamespace

import pytest

from core.llm import key_check, key_refusals

RAW_KEY = "sk-prd287-bounded-example-0000"
AZURE_RESOURCE = "https://example.openai.azure.com"


class _Refused(Exception):
    def __init__(self, status: int):
        super().__init__(f"Error code: {status}")
        self.status_code = status


class _Client:
    """An SDK client: ``models.list`` answers or raises; ``close`` is counted."""

    built: list = []
    fails = False

    def __init__(self, **kwargs):
        self.kwargs, self.closed = kwargs, 0
        self.models = SimpleNamespace(list=self._list)
        _Client.built.append(self)

    def _list(self):
        if _Client.fails:
            raise _Refused(401)
        return SimpleNamespace(data=[])

    def close(self):
        self.closed += 1


@pytest.fixture
def sdk(monkeypatch):
    """Fake ``openai`` and ``anthropic`` modules whose clients are ``_Client``."""
    monkeypatch.setattr(_Client, "built", [])
    monkeypatch.setattr(_Client, "fails", False)
    openai_module = types.ModuleType("openai")
    openai_module.OpenAI = _Client
    anthropic_module = types.ModuleType("anthropic")
    anthropic_module.Anthropic = _Client
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    monkeypatch.setitem(sys.modules, "anthropic", anthropic_module)
    return _Client


def _run(check, provider: str, base_url=None, fails: bool = False):
    _Client.fails = fails
    if fails:
        with pytest.raises(_Refused):
            check(provider, RAW_KEY, base_url)
        return None
    return check(provider, RAW_KEY, base_url)


@pytest.mark.parametrize("fails", [False, True], ids=["passes", "fails"])
@pytest.mark.parametrize("check, provider", [
    (key_check._check_openai, "openai"),
    (key_check._check_anthropic, "anthropic"),
    (key_check._check_openai_compatible, "openrouter"),
])
def test_each_check_closes_the_sdk_client_it_built(sdk, check, provider, fails):
    answer = _run(check, provider, fails=fails)
    assert answer in (None, key_check.KEY_VALID)
    assert len(sdk.built) == 1 and sdk.built[0].closed >= 1


@pytest.mark.parametrize("fails", [False, True], ids=["passes", "fails"])
def test_the_azure_check_of_the_installs_endpoint_closes_its_client(sdk, monkeypatch, fails):
    monkeypatch.setattr(key_check.config, "AZURE_OPENAI_ENDPOINT", AZURE_RESOURCE)
    _run(key_check._check_azure, "azure", fails=fails)
    assert len(sdk.built) == 1 and sdk.built[0].closed >= 1


@pytest.mark.parametrize("fails", [False, True], ids=["passes", "fails"])
def test_the_azure_check_of_a_keys_own_endpoint_closes_the_pinned_client_too(sdk, monkeypatch, fails):
    from core.llm import byok_endpoint

    pinned = SimpleNamespace(closed=0)
    pinned.close = lambda: setattr(pinned, "closed", pinned.closed + 1)
    monkeypatch.setattr(byok_endpoint, "endpoint_http_client", lambda timeout, guarded=None, limits=None: pinned)

    _run(key_check._check_azure, "azure", base_url=AZURE_RESOURCE, fails=fails)

    assert sdk.built[0].kwargs["http_client"] is pinned
    assert sdk.built[0].closed >= 1 and pinned.closed >= 1


@pytest.mark.parametrize("fails", [False, True], ids=["passes", "fails"])
def test_the_models_list_a_servers_address_is_asked_for_closes_its_client(sdk, fails):
    from core.llm.clients.models_list import fetch_model_list

    _Client.fails = fails
    if fails:
        with pytest.raises(_Refused):
            fetch_model_list("https://models.example.com/v1", RAW_KEY, 5.0)
    else:
        assert fetch_model_list("https://models.example.com/v1", RAW_KEY, 5.0).data == []
    assert len(sdk.built) == 1 and sdk.built[0].closed >= 1


# ── a check nobody watches has a deadline ───────────────────────────────────


class _WritesDB:
    def __init__(self):
        self.executed, self.commits = [], 0

    def execute(self, *args):
        """Each write recorded; a refusal's write over ``works`` changed the row (PRD-287 US-406)."""
        self.executed.append(args)
        return SimpleNamespace(rowcount=1)

    def commit(self):
        self.commits += 1


def _saved_row():
    return SimpleNamespace(id=7, workspace_id="ws-deadline", provider="openai", encrypted_key=RAW_KEY,
                           base_url=None, provider_workspace_id=None)


@pytest.fixture
def stored_as_is(monkeypatch):
    monkeypatch.setattr("core.credentials.encryption.get_encryption_service",
                        lambda: SimpleNamespace(decrypt=lambda stored: stored))


def test_a_check_past_its_deadline_writes_nothing(monkeypatch, stored_as_is):
    release = threading.Event()

    async def _stuck(*_args, **_kwargs):
        release.wait(5)  # a provider that does not answer; released when the test ends
        return key_check.ApiKeyValidation(valid=False, message="Invalid key: refused", failure=key_check.FAILED_KEY)

    monkeypatch.setattr(key_check, "validate_provider_key", _stuck)
    monkeypatch.setattr(key_refusals, "KEY_CHECK_DEADLINE_SECONDS", 0.05)
    db = _WritesDB()
    try:
        assert key_refusals.check_and_record(db, _saved_row()) is None
    finally:
        release.set()
    assert db.executed == [] and db.commits == 0


def test_a_check_inside_its_deadline_writes_its_state(monkeypatch, stored_as_is):
    async def _refused(*_args, **_kwargs):
        return key_check.ApiKeyValidation(valid=False, message="Invalid key: refused", failure=key_check.FAILED_KEY)

    monkeypatch.setattr(key_check, "validate_provider_key", _refused)
    told = []
    monkeypatch.setattr("core.llm.model_notice.tell_key_refused", lambda db, key_id, ws: told.append((key_id, ws)))
    db = _WritesDB()

    assert key_refusals.check_and_record(db, _saved_row()) == "refused"
    ((_statement, values),) = db.executed
    assert (values["id"], values["workspace_id"], values["check_status"]) == (7, "ws-deadline", "refused")
    assert db.commits == 1
    assert told == [(7, "ws-deadline")]  # PRD-287 US-406: the refusal changed a key that worked
