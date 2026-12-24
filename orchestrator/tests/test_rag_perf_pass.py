"""PRD-157 S4 — retrieval perf pass (instrumentation).

Pure tests proving the costly parts of a query happen once, or off its path:
* RAG settings load in a single session, kept for a minute (was up to 7 SessionLocal()s);
* the document backend is built off the event loop, one for the workspace that asks
  (what it keeps between queries: test_a_document_search_keeps_its_vector_client.py);
* document-access tracking is offloaded, never blocking the retrieve path.

The p50 latency benchmark (integration) needs the live stack and pytest-benchmark.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

import modules.rag.service as svc


class _FakeQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *_clauses):
        return self

    def all(self):
        return self._rows


class _FakeDB:
    def __init__(self, rows):
        self._rows = rows

    def query(self, *args, **kwargs):
        return _FakeQuery(self._rows)

    def close(self):
        pass


class TestRagConfigCaching:
    def test_settings_loaded_once_and_memoized(self, monkeypatch):
        svc.reset_rag_settings_cache()
        calls = {"n": 0}

        def fake_sessionlocal():
            calls["n"] += 1
            return _FakeDB([("max_tokens", "3000"), ("min_similarity", "0.4")])

        monkeypatch.setattr("core.database.database.SessionLocal", fake_sessionlocal)

        first = svc._load_rag_settings()
        second = svc._load_rag_settings()

        assert calls["n"] == 1                # one session, not seven
        assert first is second                # memoized object
        assert first["max_tokens"] == "3000"
        assert svc._get_rag_setting_int("max_tokens", 2000) == 3000
        assert svc._get_rag_setting_float("min_similarity", 0.5) == 0.4
        svc.reset_rag_settings_cache()

    def test_failure_does_not_poison_cache(self, monkeypatch):
        svc.reset_rag_settings_cache()

        def boom():
            raise RuntimeError("db down")

        monkeypatch.setattr("core.database.database.SessionLocal", boom)
        assert svc._load_rag_settings() == {}          # falls back to defaults
        assert svc._get_rag_setting_int("max_tokens", 2000) == 2000  # default
        # nothing cached, so a later healthy read still works
        monkeypatch.setattr("core.database.database.SessionLocal", lambda: _FakeDB([("max_tokens", "9")]))
        assert svc._load_rag_settings()["max_tokens"] == "9"
        svc.reset_rag_settings_cache()


class TestSettingsAreReadAgain:
    @pytest.fixture
    def clock(self, monkeypatch):
        """The service's clock, moved by the test."""
        now = {"t": 1000.0}
        monkeypatch.setattr(svc, "_time", SimpleNamespace(monotonic=lambda: now["t"]))
        svc.reset_rag_settings_cache()
        yield now
        svc.reset_rag_settings_cache()

    def _stored(self, monkeypatch, value):
        monkeypatch.setattr("core.database.database.SessionLocal", lambda: _FakeDB([("max_tokens", value)]))

    def test_a_changed_setting_is_read_after_a_minute(self, monkeypatch, clock):
        self._stored(monkeypatch, "3000")
        assert svc._get_rag_setting_int("max_tokens", 2000) == 3000
        self._stored(monkeypatch, "9000")
        clock["t"] += svc.RAG_SETTINGS_SECONDS - 1
        assert svc._get_rag_setting_int("max_tokens", 2000) == 3000
        clock["t"] += 1
        assert svc._get_rag_setting_int("max_tokens", 2000) == 9000

    def test_an_unreadable_database_keeps_the_settings_last_read(self, monkeypatch, clock):
        self._stored(monkeypatch, "3000")
        svc._load_rag_settings()

        def boom():
            raise RuntimeError("db down")

        monkeypatch.setattr("core.database.database.SessionLocal", boom)
        clock["t"] += svc.RAG_SETTINGS_SECONDS
        assert svc._get_rag_setting_int("max_tokens", 2000) == 3000

    def test_the_shared_service_is_built_again_with_the_settings(self, monkeypatch, clock):
        built = []

        def build():
            built.append(object())
            return built[-1]

        monkeypatch.setattr(svc, "RAGService", build)
        monkeypatch.setattr(svc, "_rag_service", None)
        monkeypatch.setattr(svc, "_rag_service_built_at", 0.0)

        first = svc.get_rag_service()
        clock["t"] += svc.RAG_SETTINGS_SECONDS - 1
        assert svc.get_rag_service() is first
        clock["t"] += 1
        assert svc.get_rag_service() is not first
        assert len(built) == 2


class TestTheDocumentBackend:
    @pytest.mark.asyncio
    async def test_each_workspace_gets_its_own_built_off_the_loop(self, monkeypatch):
        constructed, threads = [], []

        class FakeBackend:
            def __init__(self, workspace_id):
                constructed.append(workspace_id)
                threads.append(threading.get_ident())

            async def initialize(self):
                pass

        import config as config_mod
        monkeypatch.setattr(config_mod.config, "S3_VECTORS_ENABLED", True, raising=False)
        monkeypatch.setattr(
            "modules.search.vector_store.backends.s3_vectors_backend.S3VectorsBackend",
            FakeBackend,
        )

        rag = svc.RAGService.__new__(svc.RAGService)  # bypass __init__ (no DB)

        assert await rag._get_doc_backend("ws1") is not await rag._get_doc_backend("ws2")
        assert constructed == ["ws1", "ws2"]
        assert threading.get_ident() not in threads


class TestAccessTrackingOffloaded:
    def test_runs_inline_without_loop(self, monkeypatch):
        rag = svc.RAGService.__new__(svc.RAGService)
        called = {"n": 0}
        rag._track_document_access = lambda chunks, ws: called.__setitem__("n", called["n"] + 1)

        rag._schedule_access_tracking([{"document_id": 1}], "ws")  # no running loop
        assert called["n"] == 1

    @pytest.mark.asyncio
    async def test_offloaded_to_thread_in_loop(self):
        rag = svc.RAGService.__new__(svc.RAGService)
        ran = threading.Event()
        main_thread = threading.get_ident()
        ran_thread = {}

        def fake_track(chunks, ws):
            ran_thread["id"] = threading.get_ident()
            ran.set()

        rag._track_document_access = fake_track
        rag._schedule_access_tracking([{"document_id": 1}], "ws")

        for _ in range(40):
            if ran.is_set():
                break
            await asyncio.sleep(0.02)

        assert ran.is_set()                     # the offloaded work ran
        assert ran_thread["id"] != main_thread  # on a worker thread, off the loop


@pytest.mark.integration
@pytest.mark.benchmark
def test_retrieval_p50_benchmark(request):
    """p50 retrieval latency on a seeded corpus — needs the live stack + S3.

    Run with: pytest -m benchmark --benchmark-only (with DATABASE_URL + S3 set).
    The before/after p50 goes in the PR per the S4 acceptance.

    Guard runs BEFORE the ``benchmark`` fixture is requested: importorskip can't
    sit alongside a ``benchmark`` parameter (pytest resolves fixtures at setup,
    so a missing pytest-benchmark errors before the body). Resolve it lazily.
    """
    pytest.importorskip("pytest_benchmark")
    benchmark = request.getfixturevalue("benchmark")
    from modules.rag.service import get_rag_service

    rag = get_rag_service()

    def _run():
        return asyncio.get_event_loop().run_until_complete(
            rag.retrieve("benchmark query", max_chunks=8, workspace_id=None)
        )

    benchmark(_run)
