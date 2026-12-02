"""PRD-287 Wave 2 (US-203, D13): Bedrock's built-in list on an install with no lock, for its region.

* The built-in list in ``core.llm.bedrock_catalog`` is one more list of the catalogue refresh, read with no
  network call: every chat model of it (embeddings left out), as the install region's geographic inference
  profile (``eu.…`` in an ``eu-*`` region), as written in a region no geography names.
* It adds rows and retires nothing: a row the catalogue holds keeps its state, and a Bedrock row the list
  does not name is not touched.
* Under any install lock it does nothing, so a locked install's catalogue is exactly the lock's seeding.
* The daily refresh takes Bedrock where the install can call it, the pod's own role included.

Real Postgres where a row is written (``llm_models``; the sync-job table as a temp table, as test_829
makes it).
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.llm import bedrock_catalog
from core.llm.bedrock_catalog import EMBEDDINGS_CATEGORY, builtin_chat_model_ids, builtin_route_values
from core.llm.model_policy_install import InstallModelPolicy, profile_prefix_for_region
from core.services.provider_catalog_sync import ProviderCatalogSync

CHAT_ENTRIES = [base for base, meta in bedrock_catalog._CATALOG_ENTRIES.items()
                if meta.category != EMBEDDINGS_CATEGORY]


# ── the list, for the install's region ──────────────────────────────────────


@pytest.mark.parametrize("region, prefix", [
    ("eu-west-1", "eu."), ("eu-central-1", "eu."), ("us-east-1", "us."), ("us-west-2", "us."),
    ("ap-southeast-2", "apac."), ("ap-northeast-1", "apac."), ("ca-central-1", None), ("", None), (None, None),
])
def test_the_regions_geography(region, prefix):
    assert profile_prefix_for_region(region) == prefix


def test_the_list_is_every_chat_model_as_the_regions_profile():
    ids = builtin_chat_model_ids("eu-west-1")
    assert ids == [f"eu.{base}" for base in CHAT_ENTRIES]
    assert not any("embed" in model_id for model_id in ids)
    assert len(CHAT_ENTRIES) == len(bedrock_catalog._CATALOG_ENTRIES) - 1  # the one embeddings model


def test_a_region_no_geography_names_lists_the_ids_as_written():
    assert builtin_chat_model_ids("ca-central-1") == CHAT_ENTRIES


def test_a_rows_state_is_only_a_new_rows_and_its_facts_are_the_lists():
    from datetime import datetime

    values, insert_only = builtin_route_values("eu.amazon.nova-pro-v1:0", datetime(2026, 12, 2))
    meta = bedrock_catalog.resolve_bedrock_model_metadata("eu.amazon.nova-pro-v1:0")
    assert "status" not in values and insert_only["status"] == "active"
    assert values["display_name"] == meta.display_name and "(Bedrock EU)" in values["display_name"]
    assert (values["context_window"], values["input_cost_per_1k_tokens"]) == (
        meta.context_window, meta.input_cost_per_1k_tokens)
    assert "supports_reasoning" not in values  # the list does not say: left empty, never False


# ── on Postgres (CI) ────────────────────────────────────────────────────────


@pytest.fixture
def catalog(db_session, monkeypatch):
    """The real llm_models, the sync-job table as a temp table; no lock; the install in ``eu-west-1``."""
    from sqlalchemy.schema import CreateTable

    from config import config
    from core.llm import model_policy_install
    from core.models.openrouter_cache import OpenRouterSyncJob

    ddl = str(CreateTable(OpenRouterSyncJob.__table__).compile(dialect=db_session.bind.dialect))
    db_session.execute(text(ddl.replace("CREATE TABLE", "CREATE TEMP TABLE", 1)))
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr(config, "AWS_REGION", "eu-west-1")
    return db_session


def _route(db, model_id: str, status: str) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status) VALUES ('aws_bedrock', 'bedrock', :m, 'Old name', 1000, 100, :s)"),
        {"m": model_id, "s": status})


def _status(db, model_id: str):
    return db.execute(text("SELECT status FROM llm_models WHERE serving_provider = 'bedrock' AND model_id = :m "
                           "AND workspace_id IS NULL"), {"m": model_id}).scalar()


def test_bedrock_is_syncable_and_says_when_it_ran(catalog):
    from api.llm_marketplace import sync_status

    assert "bedrock" in sync_status(db=catalog)["syncable"]
    assert sync_status(db=catalog)["last_synced"]["bedrock"] is None
    ProviderCatalogSync(catalog).sync("bedrock")
    assert sync_status(db=catalog)["last_synced"]["bedrock"] is not None


def test_an_install_with_no_lock_gets_the_built_in_list_for_its_region(catalog):
    result = ProviderCatalogSync(catalog).sync("bedrock")

    expected = [f"eu.{base}" for base in CHAT_ENTRIES]
    assert (result["status"], result["models_synced"], result["deprecated"]) == ("completed", len(expected), 0)
    assert result["region"] == "eu-west-1"
    assert all(_status(catalog, model_id) == "active" for model_id in expected)
    nova = catalog.execute(text(
        "SELECT display_name, input_cost_per_1k_tokens, sourcing FROM llm_models "
        "WHERE serving_provider = 'bedrock' AND model_id = 'eu.amazon.nova-pro-v1:0'")).mappings().first()
    meta = bedrock_catalog.resolve_bedrock_model_metadata("eu.amazon.nova-pro-v1:0")
    assert (nova["display_name"], nova["input_cost_per_1k_tokens"], nova["sourcing"]) == (
        meta.display_name, meta.input_cost_per_1k_tokens, "direct")
    assert catalog.execute(text("SELECT status FROM openrouter_sync_jobs WHERE job_type = 'bedrock_sync' "
                                "ORDER BY id DESC LIMIT 1")).scalar() == "completed"


def test_the_list_adds_rows_and_changes_no_rows_state(catalog):
    listed = f"eu.{CHAT_ENTRIES[0]}"
    _route(catalog, listed, "inactive")                    # a row a former lock deactivated
    _route(catalog, "bedrock-287-not-in-the-list", "active")

    ProviderCatalogSync(catalog).sync("bedrock")

    assert _status(catalog, listed) == "inactive"          # never brought back
    assert _status(catalog, "bedrock-287-not-in-the-list") == "active"  # never retired
    refreshed = catalog.execute(text("SELECT display_name FROM llm_models WHERE serving_provider = 'bedrock' "
                                     "AND model_id = :m"), {"m": listed}).scalar()
    assert refreshed == bedrock_catalog.resolve_bedrock_model_metadata(listed).display_name  # facts refresh


class _Untouched:
    """A session that refuses every read and write."""

    def __getattr__(self, name):
        raise AssertionError(f"a locked install's catalogue was touched ({name})")


@pytest.mark.parametrize("locked_to", ["bedrock", "own_server"])
def test_under_any_install_lock_the_list_does_nothing(monkeypatch, locked_to):
    from core.llm import model_policy_install

    lock = InstallModelPolicy(provider=locked_to, allowed_models=("m",), default_model="m", system_model="m",
                              embedding_model="e")
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: lock)

    result = ProviderCatalogSync(_Untouched()).sync("bedrock")

    assert (result["status"], result["models_synced"]) == ("skipped", 0)


def test_a_failure_writes_nothing_and_records_a_failed_job(monkeypatch):
    from core.llm import model_policy_install
    from core.services import bedrock_list_sync

    def _broken(_region):
        raise RuntimeError("the list could not be read")

    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr(bedrock_list_sync, "builtin_chat_model_ids", _broken)
    jobs = []
    db = NS(add=jobs.append, commit=lambda: None, rollback=lambda: None)

    with pytest.raises(RuntimeError):
        ProviderCatalogSync(db).sync("bedrock")
    assert (jobs[-1].job_type, jobs[-1].status) == ("bedrock_sync", "failed")


# ── the daily refresh takes Bedrock where the install can call it ───────────


@pytest.mark.parametrize("source, api_key, can", [
    ("workload_identity", "", True),   # the pod's own role: no key, and the install can call Bedrock
    ("env", "", False),                # an empty key is no key
    ("env", "AKIA-test", True),
])
def test_the_install_can_refresh_bedrock_on_its_own_role(monkeypatch, source, api_key, can):
    from core.llm import key_resolver
    from core.services import catalog_refresh

    monkeypatch.setattr(key_resolver, "resolve_provider_key", lambda db, provider, **_k: key_resolver.ResolvedKey(
        api_key=api_key, source=source, is_byok=False, provider=provider))
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: NS(close=lambda: None))

    assert catalog_refresh.install_can_refresh("bedrock") is can
