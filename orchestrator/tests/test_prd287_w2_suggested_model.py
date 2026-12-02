"""PRD-287 Wave 2 (US-205, R12): one suggested model for each provider.

* Setting a provider's suggested model unmarks the one before and marks the new one in one transaction;
  clearing puts the provider back on the release's suggestion (none when the release names none, or its row
  is not active), and a refresh after it applies the same name, so it never undoes a clear. The model must be an active row of the install on that provider:
  a retired row, a row of another provider, a workspace's own row and an unknown provider are refused, and
  under an install lock nothing is changed here.
* At most one for each serving provider, in the code and in the database: the same model served by two
  providers can be suggested by each, and a second marked row of one provider is refused by the index.
* A catalogue refresh never moves or removes a mark on an active row: the OpenRouter projection, the NVIDIA
  list and the Anthropic list each rewrite a suggested row and leave it suggested.
* Under an install lock the lock's default model is its provider's suggested model, for a Bedrock lock and
  a lock on the install's own model server, and it moves when the lock's default moves.

Real Postgres (CI) for every row; the provider lists, the key resolver and the lock's settings are stubbed.
Each test unmarks, inside its own transaction, whatever the test database already marks for the providers
it uses.
"""
from __future__ import annotations

import logging
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from core.llm import model_policy_install
from core.llm import suggested_models as suggested
from core.llm.model_policy_install import policy_from_values
from core.models.core import LLMModel
from core.services.provider_catalog_sync import ProviderCatalogSync

INDEX = "uq_llm_models_one_suggested_per_provider"


@pytest.fixture
def db(db_session, monkeypatch):
    """The real ``llm_models``; the cache and sync-job tables as temp tables (test_829's fixture). No lock."""
    from sqlalchemy.schema import CreateTable

    from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob

    for model in (OpenRouterModelCache, OpenRouterSyncJob):
        ddl = str(CreateTable(model.__table__).compile(dialect=db_session.bind.dialect))
        db_session.execute(text(ddl.replace("CREATE TABLE", "CREATE TEMP TABLE", 1)))
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    return db_session


def _name() -> str:
    return f"prd287-w2-{uuid4().hex[:10]}"


def _unmark(db, *providers: str) -> None:
    """Whatever the test database already marks for these providers, unmarked inside the test's transaction."""
    for provider in providers:
        db.execute(text("UPDATE llm_models SET is_suggested = false WHERE serving_provider = :p"), {"p": provider})


def _row(db, provider: str, model_id: str, status: str = "active", workspace_id=None) -> LLMModel:
    row = LLMModel(provider=provider, serving_provider=provider, model_id=model_id, display_name=model_id,
                   context_window=1000, max_output_tokens=100, status=status, workspace_id=workspace_id)
    db.add(row)
    db.flush()
    return row


def _marked(db, provider: str) -> list:
    return list(db.execute(text("SELECT model_id FROM llm_models WHERE serving_provider = :p AND is_suggested"),
                           {"p": provider}).scalars())


# ── set and clear ───────────────────────────────────────────────────────────


def test_setting_marks_the_model_and_unmarks_the_one_before(db):
    _unmark(db, "openai")
    first, second = _row(db, "openai", _name()), _row(db, "openai", _name())

    suggested.set_suggested(db, "openai", first.model_id)
    assert _marked(db, "openai") == [first.model_id]

    out = suggested.set_suggested(db, "OpenAI", second.model_id)  # any name the provider is stored under
    assert out.id == second.id
    assert _marked(db, "openai") == [second.model_id]


def test_the_log_line_names_the_stored_model_never_what_the_request_sent(monkeypatch, caplog):
    from types import SimpleNamespace

    stored = SimpleNamespace(model_id="gpt-287-a", serving_provider="openai")
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr(suggested, "active_install_row", lambda db, provider, model_id: stored)
    monkeypatch.setattr(suggested, "_in_one_transaction", lambda db, provider, change: None)

    with caplog.at_level(logging.INFO, logger=suggested.__name__):
        assert suggested.set_suggested(None, "openai", "gpt-287-a\nforged line") is stored

    assert "The suggested model for openai is now gpt-287-a" in caplog.text
    assert "forged line" not in caplog.text


def test_setting_the_same_model_again_keeps_it(db):
    _unmark(db, "openai")
    row = _row(db, "openai", _name())
    suggested.set_suggested(db, "openai", row.model_id)
    suggested.set_suggested(db, "openai", row.model_id)
    assert _marked(db, "openai") == [row.model_id]


def test_clearing_lands_on_the_release_name_and_says_so(db, monkeypatch):
    _unmark(db, "google")
    admins, release = _row(db, "google", _name()), _row(db, "google", _name())
    monkeypatch.setattr(suggested, "RELEASE_SUGGESTED_MODELS", (("google", release.model_id),))
    suggested.set_suggested(db, "google", admins.model_id)

    now = suggested.clear_provider_suggested(db, "google")

    assert now.id == release.id
    assert _marked(db, "google") == [release.model_id]
    assert suggested.clear_provider_suggested(db, "google").id == release.id  # again: allowed, the same


def test_clearing_where_the_release_name_is_not_active_leaves_none(db, monkeypatch):
    _unmark(db, "google")
    admins, retired = _row(db, "google", _name()), _row(db, "google", _name(), status="deprecated")
    monkeypatch.setattr(suggested, "RELEASE_SUGGESTED_MODELS", (("google", retired.model_id),))
    suggested.set_suggested(db, "google", admins.model_id)

    assert suggested.clear_provider_suggested(db, "google") is None
    assert _marked(db, "google") == []


def test_clearing_a_provider_the_release_names_nothing_for_leaves_none(db, monkeypatch):
    _unmark(db, "deepseek")
    admins = _row(db, "deepseek", _name())
    monkeypatch.setattr(suggested, "RELEASE_SUGGESTED_MODELS", ())
    suggested.set_suggested(db, "deepseek", admins.model_id)

    assert suggested.clear_provider_suggested(db, "deepseek") is None
    assert _marked(db, "deepseek") == []


def test_a_refresh_after_a_clear_does_not_undo_it(db, monkeypatch):
    """What a refresh would apply is what the clear already applied."""
    _unmark(db, "google")
    admins, release = _row(db, "google", _name()), _row(db, "google", _name())
    monkeypatch.setattr(suggested, "RELEASE_SUGGESTED_MODELS", (("google", release.model_id),))
    suggested.set_suggested(db, "google", admins.model_id)
    suggested.clear_provider_suggested(db, "google")

    assert suggested.suggest_after_refresh(db, "google", {"status": "completed", "models_synced": 2}) == suggested.KEPT
    assert _marked(db, "google") == [release.model_id]


@pytest.mark.parametrize("case", ["retired", "other_provider", "workspace_row", "missing"])
def test_only_an_active_row_of_the_install_on_that_provider_may_be_suggested(db, seed_workspace, case):
    _unmark(db, "openai", "openrouter")
    name = _name()
    if case == "retired":
        _row(db, "openai", name, status="deprecated")
    elif case == "other_provider":
        _row(db, "openrouter", name)
    elif case == "workspace_row":
        _row(db, "openai", name, workspace_id=UUID(seed_workspace()))

    with pytest.raises(suggested.SuggestedModelRefused) as refused:
        suggested.set_suggested(db, "openai", name)

    assert refused.value.reason == suggested.NOT_ACTIVE
    assert _marked(db, "openai") == [] and _marked(db, "openrouter") == []


@pytest.mark.parametrize("provider", ["not-a-provider", "cohere"])  # cohere has no chat client
def test_a_provider_that_is_not_a_chat_provider_is_refused(db, provider):
    with pytest.raises(suggested.SuggestedModelRefused) as refused:
        suggested.set_suggested(db, provider, "anything")
    assert refused.value.reason == suggested.UNKNOWN_PROVIDER


def test_under_an_install_lock_neither_a_set_nor_a_clear_changes_anything(db, monkeypatch):
    _unmark(db, "openai")
    row = _row(db, "openai", _name())
    suggested.set_suggested(db, "openai", row.model_id)
    lock = policy_from_values("bedrock", "amazon.nova-lite-v1:0", "amazon.nova-lite-v1:0", "", "")
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: lock)
    other = _row(db, "openai", _name())

    for change in (lambda: suggested.set_suggested(db, "openai", other.model_id),
                   lambda: suggested.clear_provider_suggested(db, "openai")):
        with pytest.raises(suggested.SuggestedModelRefused) as refused:
            change()
        assert refused.value.reason == suggested.LOCKED
    assert _marked(db, "openai") == [row.model_id]


class _SessionTheIndexRefuses:
    """A session whose commit meets the one-per-provider index, as a second admin's change at the same moment."""

    def __init__(self, calls: list) -> None:
        self.calls = calls

    def commit(self) -> None:
        raise IntegrityError("UPDATE llm_models", {}, Exception(INDEX))

    def rollback(self) -> None:
        self.calls.append("rollback")


def test_a_change_the_index_refuses_is_rolled_back_and_said_plainly():
    """Two admins at once: the second commit meets the index. Nothing is half applied."""
    calls = []

    with pytest.raises(suggested.SuggestedModelRefused) as refused:
        suggested._in_one_transaction(_SessionTheIndexRefuses(calls), "openai", lambda: calls.append("change"))

    assert refused.value.reason == suggested.CHANGED_MEANWHILE
    assert calls == ["change", "rollback"]
    assert INDEX not in str(refused.value)  # no internals in what a person reads


# ── at most one for each provider ───────────────────────────────────────────


def test_one_model_served_by_two_providers_is_suggested_by_each_on_its_own(db):
    _unmark(db, "anthropic", "openrouter")
    name = _name()
    direct, routed = _row(db, "anthropic", name), _row(db, "openrouter", name)

    suggested.set_suggested(db, "anthropic", name)
    suggested.set_suggested(db, "openrouter", name)

    assert _marked(db, "anthropic") == [name] and _marked(db, "openrouter") == [name]
    assert {direct.id, routed.id} == {r.id for r in db.query(LLMModel).filter(LLMModel.is_suggested.is_(True),
                                                                              LLMModel.model_id == name)}


def test_the_database_refuses_a_second_suggested_model_of_one_provider(db):
    _unmark(db, "openai")
    first, second = _row(db, "openai", _name()), _row(db, "openai", _name())
    suggested.set_suggested(db, "openai", first.model_id)

    with pytest.raises(IntegrityError, match=INDEX):
        with db.begin_nested():
            second.is_suggested = True
            db.flush()

    db.expire_all()
    assert _marked(db, "openai") == [first.model_id]


# ── a refresh never changes it ──────────────────────────────────────────────


def _cache(db, model_id: str) -> None:
    from core.models.openrouter_cache import OpenRouterModelCache

    db.add(OpenRouterModelCache(model_id=model_id, display_name=f"{model_id} renamed", provider=model_id.split("/")[0],
                                prompt_cost=0.000003, completion_cost=0.000015, context_length=200_000,
                                max_completion_tokens=64_000, supports_tools=True, status="active"))
    db.flush()


def _suggested_row(db, provider: str, model_id: str) -> tuple:
    return tuple(db.execute(text(
        "SELECT is_suggested, display_name, status FROM llm_models WHERE serving_provider = :p AND model_id = :m "
        "AND workspace_id IS NULL"), {"p": provider, "m": model_id}).one())


def test_the_openrouter_projection_leaves_the_suggested_model_suggested(db):
    _unmark(db, "openrouter")
    model_id = f"vendor/{_name()}"
    _row(db, "openrouter", model_id)
    suggested.set_suggested(db, "openrouter", model_id)
    _cache(db, model_id)

    ProviderCatalogSync(db).project_openrouter_cache()

    assert _suggested_row(db, "openrouter", model_id) == (True, f"{model_id} renamed", "active")


def test_the_nvidia_list_leaves_the_suggested_model_suggested(db, monkeypatch):
    _unmark(db, "nvidia")
    model_id = f"vendor/{_name()}"
    _row(db, "nvidia", model_id)
    suggested.set_suggested(db, "nvidia", model_id)
    monkeypatch.setattr(ProviderCatalogSync, "_fetch_nvidia_ids", staticmethod(lambda api_key: [model_id]))

    assert ProviderCatalogSync(db).sync_nvidia()["status"] == "completed"

    assert _suggested_row(db, "nvidia", model_id)[0] is True


@pytest.mark.parametrize("own_key", [True, False])  # a workspace's own key, then the install's
def test_the_anthropic_list_leaves_the_suggested_model_suggested(db, monkeypatch, own_key):
    from core.llm import key_resolver
    from core.services import anthropic_catalog_sync as acs

    _unmark(db, "anthropic")
    model_id = _name()
    _row(db, "anthropic", model_id)
    suggested.set_suggested(db, "anthropic", model_id)
    monkeypatch.setattr(key_resolver, "resolve_provider_key", lambda db, provider, workspace_id=None, agent_name="":
                        key_resolver.ResolvedKey(api_key="k-287", source="byok" if own_key else "env",
                                                 is_byok=own_key, provider=provider))
    page = {"data": [{"type": "model", "id": model_id, "display_name": "Listed"}], "has_more": False}
    real_client = httpx.Client
    monkeypatch.setattr(acs.httpx, "Client", lambda timeout=None: real_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=page)), timeout=timeout))

    ProviderCatalogSync(db).sync("anthropic", workspace_id=uuid4())

    assert _suggested_row(db, "anthropic", model_id) == (True, "Listed", "active")


def test_a_row_a_refresh_adds_is_not_suggested(db):
    model_id = f"vendor/{_name()}"
    _cache(db, model_id)
    ProviderCatalogSync(db).project_openrouter_cache()
    assert _suggested_row(db, "openrouter", model_id)[0] is False


# ── under an install lock ───────────────────────────────────────────────────


BEDROCK_LITE, BEDROCK_PRO = "amazon.nova-lite-v1:0", "amazon.nova-pro-v1:0"  # test_prd284's lock models


def _bedrock_lock(default: str):
    return policy_from_values("bedrock", f"{BEDROCK_LITE},{BEDROCK_PRO}", default, default,
                              "amazon.titan-embed-text-v2:0")


def test_a_bedrock_lock_makes_its_default_the_suggested_model_and_moves_it_with_the_default(db):
    from core.llm.bedrock_catalog import sync_locked_bedrock_catalog

    _unmark(db, "bedrock", "openai")
    outside = _row(db, "openai", _name())
    suggested.set_suggested(db, "openai", outside.model_id)

    sync_locked_bedrock_catalog(db, _bedrock_lock(BEDROCK_LITE))
    assert _marked(db, "bedrock") == [BEDROCK_LITE]
    assert _marked(db, "openai") == []  # set inactive by the lock, so no provider's suggested model

    sync_locked_bedrock_catalog(db, _bedrock_lock(BEDROCK_PRO))
    assert _marked(db, "bedrock") == [BEDROCK_PRO]


def test_a_lock_on_the_installs_own_server_makes_its_default_the_suggested_model(db):
    from core.llm.own_server_lock import sync_locked_own_server_catalog

    _unmark(db, "own_server")
    first, second = _row(db, "own_server", _name()), _row(db, "own_server", _name())
    lock = policy_from_values("own_server", f"{first.model_id},{second.model_id}", second.model_id,
                              second.model_id, "")

    sync_locked_own_server_catalog(db, lock)
    assert _marked(db, "own_server") == [second.model_id]

    moved = policy_from_values("own_server", f"{first.model_id},{second.model_id}", first.model_id,
                               first.model_id, "")
    sync_locked_own_server_catalog(db, moved)
    assert _marked(db, "own_server") == [first.model_id]
