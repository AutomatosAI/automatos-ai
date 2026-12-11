"""A failed intake step stores a fixed sentence in the profile's quality notes, not the error text.

Members read ``quality_findings`` back over REST and through Auto, so the site-map failure, each page
that could not be read and a stopped run each store a sentence from ``modules.intake.quality_notes``;
the progress events and the scan route's error detail answer the same sentences, and the error
itself goes to the server log. Every boundary is a stand-in, as in
test_prd203_os2_intake_pipeline.py: Firecrawl, the document manager, the graph builder, progress
events and the database session.
"""
from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from modules.intake.firecrawl_client import FirecrawlError
from modules.intake.quality_notes import MAP_FAILED_NOTE, PAGE_FAILED_NOTE, PIPELINE_FAILED_NOTE

_ERROR_TEXT = "upstream answered 403 Forbidden for acme.io"


class _Firecrawl:
    """``map`` always fails; ``scrape`` fails for the URLs in ``fail_urls``."""

    def __init__(self, fail_urls=()):
        self.fail_urls = set(fail_urls)

    async def map(self, domain):
        raise FirecrawlError(_ERROR_TEXT)

    async def scrape(self, url, schema=None):
        if url in self.fail_urls:
            raise FirecrawlError(_ERROR_TEXT)
        return {"url": url, "markdown": "# About Acme\n" + ("content " * 60),
                "extract": {"company_name": "Acme"}, "metadata": {}}


def _profile():
    return SimpleNamespace(company_name=None, sectors=None, brands=None, standards=None,
                           voice_notes=None, quality_findings=None, status="scraping", domain="acme.io")


def _session_ctx(profile):
    class _Ctx:
        def __enter__(self):
            db = MagicMock()
            db.query.return_value.filter.return_value.first.return_value = profile
            return db

        def __exit__(self, *a):
            return False

    return lambda: _Ctx()


def _install_fakes(monkeypatch, wiz_mod, firecrawl, profile):
    monkeypatch.setattr(wiz_mod, "_firecrawl_client", lambda: firecrawl)
    monkeypatch.setattr(wiz_mod, "progress_emit", AsyncMock())
    monkeypatch.setattr(wiz_mod, "progress_clear", AsyncMock())
    monkeypatch.setattr(wiz_mod, "record_error", MagicMock())
    monkeypatch.setattr(wiz_mod, "get_db_session", _session_ctx(profile))
    fake_documents = types.ModuleType("api.documents")
    fake_documents.get_document_manager = lambda ws: SimpleNamespace(upload_document=AsyncMock())
    monkeypatch.setitem(sys.modules, "api.documents", fake_documents)
    fake_graph = types.ModuleType("modules.knowledge.graph_service")

    class _Graphify:
        async def build_graph(self, ws):
            return {"node_count": 1, "edge_count": 0, "community_count": 1}

    fake_graph.GraphifyService = _Graphify
    monkeypatch.setitem(sys.modules, "modules.knowledge.graph_service", fake_graph)


def _run_pipeline(wiz_mod, urls):
    asyncio.run(wiz_mod._run_scrape_pipeline(
        profile_id=str(uuid4()), workspace_id=str(uuid4()), domain="acme.io",
        archetype_slug="saas_app", selected_urls=urls, user_goals=[],
    ))


def test_a_failed_site_map_stores_a_fixed_sentence(monkeypatch):
    from api import wizard as wiz_mod

    profile = _profile()
    _install_fakes(monkeypatch, wiz_mod, _Firecrawl(), profile)
    monkeypatch.setattr(wiz_mod, "_get_profile_or_404", lambda db, pid, ws: profile)

    with pytest.raises(HTTPException):
        asyncio.run(wiz_mod.scan_domain(str(uuid4()), SimpleNamespace(workspace_id=uuid4()), MagicMock()))

    assert profile.quality_findings == {"errors": [MAP_FAILED_NOTE]}


def test_a_page_that_could_not_be_read_is_noted_by_its_address_only(monkeypatch):
    from api import wizard as wiz_mod

    bad = "https://acme.io/broken"
    profile = _profile()
    _install_fakes(monkeypatch, wiz_mod, _Firecrawl(fail_urls={bad}), profile)

    _run_pipeline(wiz_mod, ["https://acme.io/about", bad])

    errors = profile.quality_findings["errors"]
    assert f"{bad}: {PAGE_FAILED_NOTE}" in errors
    assert not any(_ERROR_TEXT in e for e in errors)


def test_a_run_that_stops_stores_a_fixed_sentence(monkeypatch):
    from api import wizard as wiz_mod

    profile = _profile()
    _install_fakes(monkeypatch, wiz_mod, _Firecrawl(), profile)
    monkeypatch.setattr(wiz_mod, "_firecrawl_client", MagicMock(side_effect=RuntimeError(_ERROR_TEXT)))

    _run_pipeline(wiz_mod, ["https://acme.io/about"])

    assert profile.status == "failed"
    assert profile.quality_findings == {"errors": [PIPELINE_FAILED_NOTE]}


def _emitted(wiz_mod):
    """Every progress event the run sent, as (message, meta) pairs."""
    return [(c.args[2], c.kwargs.get("meta") or {}) for c in wiz_mod.progress_emit.await_args_list]


def test_a_failed_site_map_answers_the_fixed_sentence_in_its_event_and_error_detail(monkeypatch):
    from api import wizard as wiz_mod

    profile = _profile()
    _install_fakes(monkeypatch, wiz_mod, _Firecrawl(), profile)
    monkeypatch.setattr(wiz_mod, "_get_profile_or_404", lambda db, pid, ws: profile)

    with pytest.raises(HTTPException) as raised:
        asyncio.run(wiz_mod.scan_domain(str(uuid4()), SimpleNamespace(workspace_id=uuid4()), MagicMock()))

    assert raised.value.detail == MAP_FAILED_NOTE
    assert _emitted(wiz_mod)[-1][0] == MAP_FAILED_NOTE
    assert not any(_ERROR_TEXT in repr(event) for event in _emitted(wiz_mod))


def test_a_page_that_could_not_be_read_sends_the_fixed_sentence_in_its_event(monkeypatch):
    from api import wizard as wiz_mod

    bad = "https://acme.io/broken"
    profile = _profile()
    _install_fakes(monkeypatch, wiz_mod, _Firecrawl(fail_urls={bad}), profile)

    _run_pipeline(wiz_mod, ["https://acme.io/about", bad])

    failed = [meta for _, meta in _emitted(wiz_mod) if meta.get("url") == bad and "error" in meta]
    assert [meta["error"] for meta in failed] == [PAGE_FAILED_NOTE]
    assert not any(_ERROR_TEXT in repr(event) for event in _emitted(wiz_mod))


def test_a_run_that_stops_sends_the_fixed_sentence_as_its_last_event(monkeypatch):
    from api import wizard as wiz_mod

    profile = _profile()
    _install_fakes(monkeypatch, wiz_mod, _Firecrawl(), profile)
    monkeypatch.setattr(wiz_mod, "_firecrawl_client", MagicMock(side_effect=RuntimeError(_ERROR_TEXT)))

    _run_pipeline(wiz_mod, ["https://acme.io/about"])

    assert _emitted(wiz_mod)[-1][0] == PIPELINE_FAILED_NOTE
    assert not any(_ERROR_TEXT in repr(event) for event in _emitted(wiz_mod))
