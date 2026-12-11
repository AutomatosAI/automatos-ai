"""The intake wizard stores and says a plain sentence for a failed map or pipeline, never the crawler's text.

``quality_findings`` is read by every member (GET /api/wizard/profile/{profile_id}) and by Auto
(``platform_get_intake_status``), so a failed map (``SITE_NOT_MAPPED``, also the 502's detail) and a failed pipeline
(``PIPELINE_FAILED``) are stored and put on the progress feed as one fixed sentence; the detail goes to the log.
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
    from modules.intake.wizard_steps import SITE_NOT_MAPPED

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
    assert (failed.value.status_code, failed.value.detail) == (502, SITE_NOT_MAPPED)
    assert (profile.status, profile.quality_findings) == ("failed", {"errors": [SITE_NOT_MAPPED]})
    assert emits.await_args.args == (str(profile.id), STAGE_FAILED, SITE_NOT_MAPPED)


def test_a_failed_pipeline_stores_and_says_one_plain_sentence(monkeypatch):
    from api import wizard as wiz_mod
    from modules.intake.progress import STAGE_FAILED
    from modules.intake.wizard_steps import PIPELINE_FAILED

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
    assert (profile.status, profile.quality_findings) == ("failed", {"errors": [PIPELINE_FAILED]})
    assert emits.await_args.args == (str(profile.id), STAGE_FAILED, PIPELINE_FAILED)
