"""PRD-287 Wave 2 (US-205, R12): a catalogue refresh applies this release's suggested model when its row arrives.

* After a refresh of a provider that brought models, ``ProviderCatalogSync.sync`` (the one door every refresh
  comes through: the sync route, a key's Save and the daily job) applies the release's name for that provider
  by the seed's rule (``suggested_models.seed_one``): marked where the provider has no suggested model, or
  its one is no longer active; an active one is kept; nothing when the named row is not in the catalogue.
* A refresh that fails, is skipped or brings nothing applies nothing. A failure while applying the name is
  logged and the refresh stands, with its answer as it was. Under an install lock nothing is applied.
* The lists lane's refreshes (the four keyed lists, and Bedrock's own list) never move or remove a mark
  on an active row, with a workspace's own key or the install's, and never mark a row they add unless it is
  the release's name.

The release's names are replaced for a test where the test needs a name its fake list carries; the real
names are left as they are. Real Postgres (CI) where a row is written; the lists are answered by the lists
lane's own fakes (``test_prd287_w2_lists_read_with_a_key``, ``test_prd287_w2_bedrock_own_list``).
"""
from __future__ import annotations

import logging
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import text

from core.llm import model_policy_install
from core.llm import suggested_models as suggested
from core.llm.model_policy_install import InstallModelPolicy
from core.services.provider_catalog_sync import ProviderCatalogSync
from tests.test_prd287_w2_bedrock_own_list import LISTED as BEDROCK_LISTED
from tests.test_prd287_w2_bedrock_own_list import FakeBedrock
from tests.test_prd287_w2_bedrock_own_list import answering as bedrock_answering
from tests.test_prd287_w2_lists_read_with_a_key import CASES, DEEPSEEK_BASE, _answering, _key, _Recorded

KEYED = list(CASES)
A_LOCK = InstallModelPolicy(provider="bedrock", allowed_models=("m",), default_model="m", system_model="m",
                            embedding_model="e")


# ── fixtures and helpers ────────────────────────────────────────────────────


@pytest.fixture
def catalog(db_session, monkeypatch):
    """The real llm_models; the cache and sync-job tables as temp tables (test_829's fixture); no lock;
    DeepSeek's address and the install's region fixed for the test."""
    from sqlalchemy.schema import CreateTable

    from config import config
    from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob

    for model in (OpenRouterModelCache, OpenRouterSyncJob):
        ddl = str(CreateTable(model.__table__).compile(dialect=db_session.bind.dialect))
        db_session.execute(text(ddl.replace("CREATE TABLE", "CREATE TEMP TABLE", 1)))
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr(config, "DEEPSEEK_BASE_URL", DEEPSEEK_BASE)
    monkeypatch.setattr(config, "AWS_REGION", "eu-west-1")
    return db_session


def _names(monkeypatch, **named: str) -> None:
    """This release's names, for the test: ``provider=model_id``."""
    monkeypatch.setattr(suggested, "RELEASE_SUGGESTED_MODELS", tuple(named.items()))


def _unmark(db, provider: str) -> None:
    """Whatever the test database already marks for this provider, unmarked inside the test's transaction."""
    db.execute(text("UPDATE llm_models SET is_suggested = false WHERE serving_provider = :p"), {"p": provider})


def _route(db, provider: str, model_id: str, status: str = "active", marked: bool = False) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, is_suggested) VALUES (:p, :p, :m, 'Old name', 1000, 100, :s, :k)"),
        {"p": provider, "m": model_id, "s": status, "k": marked})


def _marked(db, provider: str) -> list:
    return sorted(db.execute(text(
        "SELECT model_id FROM llm_models WHERE serving_provider = :p AND is_suggested"), {"p": provider}).scalars())


def _refresh(catalog, monkeypatch, slug: str, own: bool, handler=None) -> dict:
    _answering(monkeypatch, handler or CASES[slug][0])
    _key(monkeypatch, own=own)
    return ProviderCatalogSync(catalog).sync(slug, workspace_id=uuid4() if own else None)


# ── a refresh applies the release's name ────────────────────────────────────


@pytest.mark.parametrize("own", [True, False])  # a workspace's own key, then the install's
def test_a_first_refresh_marks_the_release_name_where_the_catalogue_had_no_row(catalog, monkeypatch, own):
    _unmark(catalog, "openai")
    _names(monkeypatch, openai="gpt-287-b")

    result = _refresh(catalog, monkeypatch, "openai", own=own)

    assert result["status"] == "completed"
    assert _marked(catalog, "openai") == ["gpt-287-b"]


def test_the_real_release_name_lands_when_its_list_brings_it(catalog, monkeypatch):
    """No name replaced: OpenAI's release name, listed by the install's key, is marked by the refresh."""
    named = suggested.release_model_id("openai")
    _unmark(catalog, "openai")
    listing = {"object": "list", "data": [{"id": named, "object": "model"}]}

    _refresh(catalog, monkeypatch, "openai", own=False, handler=lambda r: httpx.Response(200, json=listing))

    assert _marked(catalog, "openai") == [named]


def test_a_refresh_leaves_an_admins_active_choice_alone(catalog, monkeypatch):
    _unmark(catalog, "openai")
    _route(catalog, "openai", "gpt-287-admins", marked=True)  # not in the list: an own key keeps it active
    _names(monkeypatch, openai="gpt-287-a")

    _refresh(catalog, monkeypatch, "openai", own=True)

    assert _marked(catalog, "openai") == ["gpt-287-admins"]


def test_a_refresh_replaces_a_choice_that_was_retired(catalog, monkeypatch):
    _unmark(catalog, "openai")
    _route(catalog, "openai", "gpt-287-retired", status="deprecated", marked=True)
    _names(monkeypatch, openai="gpt-287-a")

    _refresh(catalog, monkeypatch, "openai", own=True)

    assert _marked(catalog, "openai") == ["gpt-287-a"]


def test_a_refresh_whose_list_lacks_the_name_marks_nothing(catalog, monkeypatch):
    _unmark(catalog, "openai")
    _names(monkeypatch, openai="gpt-287-not-listed")

    _refresh(catalog, monkeypatch, "openai", own=True)

    assert _marked(catalog, "openai") == []


# ── a refresh that brings nothing applies nothing ───────────────────────────


def _no_apply(monkeypatch) -> list:
    applied = []
    monkeypatch.setattr(suggested, "apply_release_suggestion", lambda db, provider: applied.append(provider))
    return applied


def test_a_failed_refresh_applies_nothing(monkeypatch):
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    applied = _no_apply(monkeypatch)
    _answering(monkeypatch, lambda r: httpx.Response(500, json={}))
    _key(monkeypatch, own=False)

    with pytest.raises(Exception):
        ProviderCatalogSync(_Recorded()).sync("openai")

    assert applied == []


def test_an_empty_list_applies_nothing(catalog, monkeypatch):
    _unmark(catalog, "openai")
    _route(catalog, "openai", "gpt-287-a")
    _names(monkeypatch, openai="gpt-287-a")
    applied = _no_apply(monkeypatch)

    result = _refresh(catalog, monkeypatch, "openai", own=False, handler=lambda r: httpx.Response(
        200, json={"data": []}))

    assert result["models_synced"] == 0 and applied == []
    assert _marked(catalog, "openai") == []


class _Untouched:
    """A session that refuses every read and write."""

    def __getattr__(self, name):
        raise AssertionError(f"the catalogue was touched ({name})")


@pytest.mark.parametrize("result", [
    None, {}, {"status": "skipped", "models_synced": 0}, {"status": "completed", "models_synced": 0},
    {"status": "failed", "models_synced": 3},
])
def test_only_a_refresh_that_brought_models_applies_anything(result):
    assert suggested.suggest_after_refresh(_Untouched(), "openai", result) == suggested.NOTHING_REFRESHED


def test_a_provider_the_release_names_nothing_for_is_not_touched(monkeypatch):
    _names(monkeypatch, openai="gpt-287-a")
    done = {"status": "completed", "models_synced": 2}
    assert suggested.suggest_after_refresh(_Untouched(), "deepseek", done) == suggested.NOT_NAMED


# ── a failure while marking never fails the refresh ─────────────────────────


def test_a_failure_while_marking_is_logged_and_the_refresh_stands(catalog, monkeypatch, caplog):
    _unmark(catalog, "openai")
    _names(monkeypatch, openai="gpt-287-a")

    def broken(db, provider):
        raise RuntimeError("the mark could not be written")

    monkeypatch.setattr(suggested, "apply_release_suggestion", broken)

    with caplog.at_level(logging.ERROR, logger=suggested.__name__):
        result = _refresh(catalog, monkeypatch, "openai", own=True)

    assert (result["status"], result["models_synced"]) == ("completed", len(CASES["openai"][3]))
    landed = catalog.execute(text("SELECT count(*) FROM llm_models WHERE serving_provider = 'openai' "
                                  "AND model_id LIKE 'gpt-287-%'")).scalar_one()
    assert landed == len(CASES["openai"][3])  # the refresh's rows are kept
    assert _marked(catalog, "openai") == []
    assert any(record.exc_info and "could not be applied" in record.getMessage() for record in caplog.records)


def test_a_mark_the_index_refuses_after_a_refresh_is_rolled_back_and_answers_kept(catalog, monkeypatch, caplog):
    _unmark(catalog, "openai")
    _names(monkeypatch, openai="gpt-287-a")
    first, second = f"gpt-287-{uuid4().hex[:8]}", f"gpt-287-{uuid4().hex[:8]}"

    def racing(db, provider):
        """The other refresh's mark lands while this one writes its own: the index refuses the second."""
        _route(db, "openai", first, marked=True)
        _route(db, "openai", second, marked=True)
        return suggested.SET

    monkeypatch.setattr(suggested, "apply_release_suggestion", racing)

    with caplog.at_level(logging.WARNING, logger=suggested.__name__):
        outcome = suggested.suggest_after_refresh(catalog, "openai", {"status": "completed", "models_synced": 1})

    assert outcome == suggested.KEPT
    assert _marked(catalog, "openai") == []  # this refresh's savepoint is rolled back, nothing half written
    warned = [record for record in caplog.records if "marked the suggested model for openai first" in
              record.getMessage()]
    assert warned and warned[0].levelno == logging.WARNING and not warned[0].exc_info


class _SessionThatCannotCommit:
    """The refresh committed before; only the mark's commit fails."""

    def __init__(self) -> None:
        self.rollbacks = 0

    def commit(self) -> None:
        raise RuntimeError("the database went away")

    def rollback(self) -> None:
        self.rollbacks += 1


def test_a_failure_to_commit_the_mark_is_logged_and_rolled_back(caplog):
    db = _SessionThatCannotCommit()

    with caplog.at_level(logging.ERROR, logger=suggested.__name__):
        assert suggested._commit_the_mark(db, "openai", suggested.SET) == suggested.FAILED

    assert db.rollbacks == 1
    assert any(record.exc_info and "could not be saved" in record.getMessage() for record in caplog.records)


# ── under an install lock ───────────────────────────────────────────────────


def test_under_an_install_lock_nothing_is_applied(catalog, monkeypatch):
    _unmark(catalog, "openai")
    _route(catalog, "openai", "gpt-287-a")
    _names(monkeypatch, openai="gpt-287-a")
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: A_LOCK)

    outcome = suggested.suggest_after_refresh(catalog, "openai", {"status": "completed", "models_synced": 1})

    assert outcome == suggested.LOCKED
    assert _marked(catalog, "openai") == []


# ── the lists lane's refreshes keep a mark and add none of their own ───────


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("slug", KEYED)
def test_each_keyed_list_leaves_an_existing_mark_alone_and_marks_no_row_it_adds(catalog, monkeypatch, slug, own):
    chat_ids = CASES[slug][3]
    kept = chat_ids[0]  # listed, so the install's key keeps it active too
    _unmark(catalog, slug)
    _route(catalog, slug, kept, marked=True)

    result = _refresh(catalog, monkeypatch, slug, own=own)

    assert result["status"] == "completed"
    assert _marked(catalog, slug) == [kept]


@pytest.mark.parametrize("slug", KEYED)
def test_each_keyed_list_marks_a_row_it_adds_only_when_it_is_the_release_name(catalog, monkeypatch, slug):
    chat_ids = CASES[slug][3]
    _unmark(catalog, slug)

    _names(monkeypatch)  # the release names nothing for this provider
    _refresh(catalog, monkeypatch, slug, own=True)
    assert _marked(catalog, slug) == []

    _names(monkeypatch, **{slug: chat_ids[-1]})  # it names one the list brings
    _refresh(catalog, monkeypatch, slug, own=True)
    assert _marked(catalog, slug) == [chat_ids[-1]]


def test_bedrocks_list_leaves_an_existing_mark_alone_and_marks_no_row_it_adds(catalog, monkeypatch):
    _unmark(catalog, "bedrock")
    _route(catalog, "bedrock", BEDROCK_LISTED[0], marked=True)
    bedrock_answering(monkeypatch, FakeBedrock())

    result = ProviderCatalogSync(catalog).sync("bedrock")

    assert result["status"] == "completed" and result["models_synced"] == len(BEDROCK_LISTED)
    assert _marked(catalog, "bedrock") == [BEDROCK_LISTED[0]]


def test_bedrocks_list_marks_a_row_it_adds_only_when_it_is_the_release_name(catalog, monkeypatch):
    _unmark(catalog, "bedrock")
    assert suggested.release_model_id("bedrock") is None  # the real release names none for Bedrock
    bedrock_answering(monkeypatch, FakeBedrock())

    ProviderCatalogSync(catalog).sync("bedrock")
    assert _marked(catalog, "bedrock") == []

    _names(monkeypatch, bedrock=BEDROCK_LISTED[-1])
    ProviderCatalogSync(catalog).sync("bedrock")
    assert _marked(catalog, "bedrock") == [BEDROCK_LISTED[-1]]
