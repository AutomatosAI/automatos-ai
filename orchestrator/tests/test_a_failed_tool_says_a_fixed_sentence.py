"""A tool call that fails on an exception answers a fixed sentence, never the exception's text.

These handlers logged the exception and then also put its text (``str(e)``) in the answer,
and a click whose resume raised stored it on the approval card (``failed_summary``). That
text can carry a database host, a bucket or a driver's message. Each now answers, and the
card stores, a fixed sentence; the detail stays in the log. A reason the code wrote itself
(a refusal, a ValueError's plain sentence) is kept as it was.
"""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

DETAIL = "could not connect to example-host:5432 as example-user"


def _raises(*args, **kwargs):
    raise RuntimeError(DETAIL)


def _run(coro):
    return asyncio.run(coro)


# ── the approval card ────────────────────────────────────────────────────────

def test_a_resume_that_raised_stores_a_fixed_sentence():
    from services.click_results import NOT_RUN, failed_summary

    stored = failed_summary(RuntimeError(DETAIL))

    assert stored["success"] is False and stored["error"] == NOT_RUN


def test_a_reason_the_code_wrote_is_kept():
    from services.click_results import failed_summary

    assert failed_summary("grant carries no stored action to resume")["error"] == (
        "grant carries no stored action to resume")


# ── memory ───────────────────────────────────────────────────────────────────

@pytest.fixture
def no_memory_service(monkeypatch):
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", _raises)


@pytest.mark.parametrize("module, name, params, said", [
    ("handlers_search", "search_memory", {"query": "oat milk"}, "Memory search error: the memory service failed."),
    ("handlers_search", "browse_memories", {}, "Memory service unavailable."),
    ("handlers_search", "delete_memory", {"memory_id": "mem-1"}, "Memory service unavailable."),
    ("handlers_workspace", "get_memory_stats", {}, "Memory service error: the stats could not be read."),
    ("handlers_workspace", "store_memory", {"content": "The cafe opens at 8."},
     "Memory NOT saved — the memory service failed. Tell the owner it was not stored."),
], ids=["search", "browse", "delete", "stats", "store"])
def test_a_memory_tool_that_fails_says_a_fixed_sentence(no_memory_service, module, name, params, said):
    import importlib

    handler = getattr(importlib.import_module(f"modules.tools.discovery.{module}"), name)

    answer = _run(handler(None, uuid4(), dict(params)))

    assert answer == {"success": False, "error": said}


# ── settings ─────────────────────────────────────────────────────────────────

class _FailingDb:
    def __init__(self):
        self.rolled_back = False

    def query(self, *args, **kwargs):
        raise RuntimeError(DETAIL)

    def rollback(self):
        self.rolled_back = True


def test_a_workspace_setting_that_cannot_be_saved_says_so_plainly():
    from modules.tools.discovery.handlers_workspace import update_workspace_settings

    db = _FailingDb()
    answer = _run(update_workspace_settings(db, uuid4(), {"key": "default_notification_channel", "value": "slack"}))

    assert answer == {"success": False, "error": "The workspace setting could not be saved."} and db.rolled_back


def test_system_settings_that_cannot_be_read_say_so_plainly():
    from modules.tools.discovery.handlers_workspace import list_system_settings

    answer = _run(list_system_settings(_FailingDb(), uuid4(), {}))

    assert answer == {"success": False, "error": "The system settings could not be read."}


# ── missions ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name, said", [
    ("pause_mission", "Failed to pause mission."),
    ("cancel_mission", "Failed to cancel mission."),
])
def test_a_mission_change_that_fails_says_a_fixed_sentence(monkeypatch, name, said):
    from modules.tools.discovery import handlers_missions

    class _Coordinator:
        def __getattr__(self, attr):
            return _raises

    monkeypatch.setattr(handlers_missions, "_resolve_run", lambda db, ws, params: (NS(id=uuid4()), None))
    monkeypatch.setattr("services.coordinator_service.CoordinatorService", _Coordinator)
    handler = inspect.unwrap(getattr(handlers_missions, name))  # the handler itself, past its card numbering

    answer = _run(handler(None, uuid4(), {"mission_id": str(uuid4())}))

    assert answer == {"success": False, "error": said}


def test_a_mission_refusal_the_code_wrote_is_kept(monkeypatch):
    from modules.tools.discovery import handlers_missions

    def _refused(*args, **kwargs):
        raise ValueError("Mission is not running")

    monkeypatch.setattr(handlers_missions, "_resolve_run", lambda db, ws, params: (NS(id=uuid4()), None))
    monkeypatch.setattr("services.coordinator_service.CoordinatorService",
                        lambda: NS(pause_mission=_refused))

    answer = _run(inspect.unwrap(handlers_missions.pause_mission)(None, uuid4(), {"mission_id": str(uuid4())}))

    assert answer == {"success": False, "error": "Mission is not running"}


# ── documents ────────────────────────────────────────────────────────────────

class _DocDb:
    def __init__(self, doc):
        self.doc, self.deleted = doc, []

    def query(self, *args, **kwargs):
        return self

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self.doc

    def delete(self, row):
        self.deleted.append(row)

    def flush(self):
        pass


def _doc():
    return NS(id=12, original_filename="menu.md", filename="menu.md", file_path="s3://example-bucket/ws/menu.md")


def test_a_document_clean_up_that_fails_is_noted_without_its_detail(monkeypatch):
    from modules.search.vector_store.backends import s3_vectors_backend
    from modules.tools.discovery.handlers_documents import delete_document

    monkeypatch.setattr("core.storage.get_s3_client", _raises, raising=False)
    monkeypatch.setattr(s3_vectors_backend, "S3VectorsBackend", _raises)
    db = _DocDb(_doc())

    answer = _run(delete_document(db, uuid4(), {"document_id": 12}))

    assert answer["success"] is True and db.deleted == [db.doc]
    assert answer["cleanup"] == ["S3 cleanup failed", "Vector cleanup failed", "Database record deleted"]


def test_a_reprocess_whose_file_cannot_be_read_says_so_plainly(monkeypatch):
    from modules.tools.discovery.handlers_documents import reprocess_document

    monkeypatch.setattr("core.storage.get_s3_client", _raises, raising=False)

    answer = _run(reprocess_document(_DocDb(_doc()), uuid4(), {"document_id": 12}))

    assert answer == {"success": False, "error": "S3 file not accessible"}
