"""The intake wizard stores and says a plain sentence for a failed map or pipeline, never the crawler's text.

``quality_findings`` is read by every member (GET /api/wizard/profile/{profile_id}) and by Auto
(``platform_get_intake_status``), so a failed map (``MAP_FAILED_NOTE``, also the 502's detail) and a failed pipeline
(``PIPELINE_FAILED_NOTE``) are stored and put on the progress feed as one fixed sentence; the detail goes to the log.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

RAW = "Firecrawl /map returned 401: the account acme-42 has no credits left"


def _profile():
    return SimpleNamespace(id=uuid4(), domain="acme.io", status="started", quality_findings=None)


def test_a_failed_map_stores_and_answers_one_plain_sentence(monkeypatch):
    from fastapi import HTTPException

    from api import wizard as wiz_mod
    from modules.intake.firecrawl_client import FirecrawlError
    from modules.intake.progress import STAGE_FAILED
    from modules.intake.quality_notes import MAP_FAILED_NOTE

    profile = _profile()

    class _MapFails:
        async def map(self, domain):
            raise FirecrawlError(RAW)

    emits = AsyncMock()
    monkeypatch.setattr(wiz_mod, "_get_profile_or_404", lambda db, pid, ws: profile)
    monkeypatch.setattr(wiz_mod, "_firecrawl_client", lambda: _MapFails())
    monkeypatch.setattr(wiz_mod, "progress_clear", AsyncMock())
    monkeypatch.setattr(wiz_mod, "progress_emit", emits)
    ctx = SimpleNamespace(workspace_id=uuid4())
    with pytest.raises(HTTPException) as failed:
        asyncio.run(wiz_mod.scan_domain(profile_id=str(profile.id), ctx=ctx, db=MagicMock()))
    assert (failed.value.status_code, failed.value.detail) == (502, MAP_FAILED_NOTE)
    assert (profile.status, profile.quality_findings) == ("failed", {"errors": [MAP_FAILED_NOTE]})
    assert emits.await_args.args == (str(profile.id), STAGE_FAILED, MAP_FAILED_NOTE)


def test_a_failed_pipeline_stores_and_says_one_plain_sentence(monkeypatch):
    from api import wizard as wiz_mod
    from modules.intake.progress import STAGE_FAILED
    from modules.intake.quality_notes import PIPELINE_FAILED_NOTE

    profile = _profile()

    class _Session:
        def __enter__(self):
            db = MagicMock()
            db.query.return_value.filter.return_value.first.return_value = profile
            return db

        def __exit__(self, *exc):
            return False

    def _no_crawler():
        raise RuntimeError(RAW)

    emits = AsyncMock()
    monkeypatch.setattr(wiz_mod, "_firecrawl_client", _no_crawler)
    monkeypatch.setattr(wiz_mod, "get_db_session", lambda: _Session())
    monkeypatch.setattr(wiz_mod, "progress_emit", emits)
    asyncio.run(wiz_mod._run_scrape_pipeline(profile_id=str(profile.id), workspace_id=str(uuid4()), domain="acme.io",
                                             archetype_slug=None, selected_urls=["https://acme.io/"], user_goals=[]))
    assert (profile.status, profile.quality_findings) == ("failed", {"errors": [PIPELINE_FAILED_NOTE]})
    assert emits.await_args.args == (str(profile.id), STAGE_FAILED, PIPELINE_FAILED_NOTE)


def test_a_page_that_could_not_be_read_says_one_plain_sentence_on_the_progress_feed(monkeypatch, caplog):
    """Each page's failure event (the crawler's error and any other) carries ``PAGE_FAILED_NOTE`` in its message and
    ``meta.error``; the exception's text is in the log."""
    import logging

    from api import wizard as wiz_mod
    from modules.intake.firecrawl_client import FirecrawlError
    from modules.intake.progress import STAGE_SCRAPE
    from modules.intake.quality_notes import PAGE_FAILED_NOTE

    profile = _profile()
    pages = ["https://acme.io/pricing", "https://acme.io/about"]

    class _PagesFail:
        async def scrape(self, url, schema=None):
            raise (FirecrawlError(RAW) if url == pages[0] else RuntimeError(RAW))

    class _Session:
        def __enter__(self):
            db = MagicMock()
            db.query.return_value.filter.return_value.first.return_value = profile
            return db

        def __exit__(self, *exc):
            return False

    async def _ingest_stops(*args, **kwargs):
        raise RuntimeError("the test stops the pipeline after the pages")

    emits = AsyncMock()
    monkeypatch.setattr(wiz_mod, "_firecrawl_client", lambda: _PagesFail())
    monkeypatch.setattr(wiz_mod, "_ingest_scrape_results_to_rag", _ingest_stops)
    monkeypatch.setattr(wiz_mod, "get_db_session", lambda: _Session())
    monkeypatch.setattr(wiz_mod, "progress_emit", emits)
    caplog.set_level(logging.WARNING, logger=wiz_mod.logger.name)
    asyncio.run(wiz_mod._run_scrape_pipeline(profile_id=str(profile.id), workspace_id=str(uuid4()), domain="acme.io",
                                             archetype_slug=None, selected_urls=pages, user_goals=[]))
    failed = [c for c in emits.await_args_list if c.args[1] == STAGE_SCRAPE and c.kwargs.get("level") == "warn"]
    assert [c.kwargs["meta"]["url"] for c in failed] == pages
    assert all(c.kwargs["meta"]["error"] == PAGE_FAILED_NOTE for c in failed)
    assert f"FAILED {pages[0]}: {PAGE_FAILED_NOTE}" in failed[0].args[2]
    assert RAW not in repr(emits.await_args_list)
    assert caplog.text.count(RAW) >= 2
