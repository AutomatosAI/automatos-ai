"""One bad row never loses an OpenRouter sync, and a model with no price of its own shows none.

* A model Postgres refuses is reported; every other model of the fetch is kept and the job completes.
* A sync that fails says so on its job row, whatever state the failure left the transaction in.
* OpenRouter lists its router models (``openrouter/auto``) at -1 a token, because the price is the
  picked model's: the catalogue stores no price for them, never minus a thousand dollars.

Real Postgres, in a transaction rolled back at the end; the cache and job tables are made from their models.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.schema import CreateTable

from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob
from core.services.openrouter_sync_service import OpenRouterSyncService
from core.services.provider_catalog_sync import ProviderCatalogSync
from tests import helpers_prd288_w1_modules as h


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    for model in (OpenRouterModelCache, OpenRouterSyncJob):
        ddl = str(CreateTable(model.__table__).compile(dialect=session.bind.dialect))
        session.execute(text(ddl.replace("CREATE TABLE", "CREATE TEMP TABLE", 1)))
    session.commit()
    yield session
    finish()


def _listed(model_id: str, name: str = "A model", prompt: str = "0.000001", completion: str = "0.000002") -> dict:
    return {"id": model_id, "name": name, "context_length": 8000, "pricing": {"prompt": prompt, "completion": completion}}


def _service(db, monkeypatch, models: list) -> OpenRouterSyncService:
    service = OpenRouterSyncService(db)
    monkeypatch.setattr(service, "_fetch_models", lambda: models)
    return service


def _cached(db, model_id: str):
    return db.query(OpenRouterModelCache).filter(OpenRouterModelCache.model_id == model_id).first()


def _jobs(db) -> list:
    return [row.status for row in db.execute(text("SELECT status FROM openrouter_sync_jobs"))]


def test_a_model_postgres_refuses_leaves_the_others_and_completes_the_job(db, monkeypatch):
    models = [_listed("test/first"), _listed("test/refused", name="n" * 300), _listed("test/last")]

    result = _service(db, monkeypatch, models).run_full_sync()

    assert (result["status"], result["models_synced"], result["errors_count"]) == ("completed", 2, 1)
    assert _cached(db, "test/first") is not None and _cached(db, "test/last") is not None
    assert _cached(db, "test/refused") is None
    assert _jobs(db) == ["completed"]


def test_a_failed_sync_never_leaves_its_job_running(db, monkeypatch):
    service = _service(db, monkeypatch, [_listed("test/first")])
    monkeypatch.setattr(service, "_delist_missing", lambda *_a: db.execute(text("SELECT 1 / 0")))

    result = service.run_full_sync()

    assert (result["status"], result["models_synced"]) == ("failed", 0)
    assert _jobs(db) == ["failed"]


def test_a_sync_whose_commit_fails_reports_nothing_changed(db, monkeypatch):
    service = _service(db, monkeypatch, [_listed("test/first")])
    commit, commits = db.commit, []

    def refuse_the_second():  # the first commit saves the job row, the second the models
        commits.append(None)
        if len(commits) == 2:
            raise RuntimeError("the database went away")
        commit()

    monkeypatch.setattr(db, "commit", refuse_the_second)
    monkeypatch.setattr(service, "_delist_missing", lambda *_a: (3, False))

    result = service.run_full_sync()

    assert (result["status"], result["models_synced"], result["models_delisted"]) == ("failed", 0, 0)
    assert _cached(db, "test/first") is None
    assert _jobs(db) == ["failed"]


def test_a_router_model_has_no_price(db, monkeypatch):
    _service(db, monkeypatch, [
        _listed("openrouter/auto", prompt="-1", completion="-1"),
        _listed("test/free", prompt="0", completion="0"),
        _listed("test/paid"),
    ]).run_full_sync()

    router = _cached(db, "openrouter/auto")
    assert (router.prompt_cost, router.completion_cost, router.tier) == (None, None, None)
    assert router.category != "free"
    assert _catalogue_price(router) == (None, None)
    assert _catalogue_price(_cached(db, "test/free")) == (0.0, 0.0)
    assert _catalogue_price(_cached(db, "test/paid")) == pytest.approx((0.001, 0.002))


def test_a_negative_price_an_earlier_sync_stored_is_not_projected(db, monkeypatch):
    _service(db, monkeypatch, [_listed("openrouter/auto")]).run_full_sync()
    row = _cached(db, "openrouter/auto")
    stored = SimpleNamespace(**{c.key: getattr(row, c.key) for c in OpenRouterModelCache.__mapper__.column_attrs})
    stored.prompt_cost = stored.completion_cost = -1.0

    assert _catalogue_price(stored) == (None, None)


def _catalogue_price(cached) -> tuple:
    values = ProviderCatalogSync._values_from_cache(cached)
    return values["input_cost_per_1k_tokens"], values["output_cost_per_1k_tokens"]
