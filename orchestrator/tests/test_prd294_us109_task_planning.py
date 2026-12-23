"""PRD-294 Wave 1 (US-109, rows 20 and 21): Task planning sends the stored prompts' live text.

* "task-plan-questions" (``POST /api/v1/tasks/plan``) and "task-plan-refine" (``POST /api/v1/tasks/plan/refine``):
  a saved live version is the first system message the route sends, a JSON example's braces as written.
* With no live version, or with the store down, it is the text the route sent before: the default.
* The store is read in a worker thread, never on the event loop.

PURE: the store read, the model and the planning pack are replaced; no database.
"""
from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from sqlalchemy.exc import OperationalError

from api import board_tasks
from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import get_contract
from core.services.prompt_registry import PromptRegistry

SLUGS = ("task-plan-questions", "task-plan-refine")
SAVED = 'Ask two questions about the Task. Return JSON only: {"questions": [], "suggested_title": "t"}'


def _model(sent: list) -> type:
    """A stand-in for ``LLMManager`` that adds each call's messages to ``sent``."""

    class _Model:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def generate_response(self, messages):
            sent.append(messages)
            return SimpleNamespace(content=json.dumps({"questions": [], "title": "t"}))

    return _Model


@pytest.fixture
def store(monkeypatch):
    """The store: a slug in the returned dict has that text live as version 2; any other has none.
    Each read records the thread it ran on."""
    texts, threads = {}, []

    def _load(slug):
        threads.append(threading.get_ident())
        return (texts[slug], 2) if slug in texts else None

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    monkeypatch.setattr(registry_module, "_load_live_version", _load)
    return SimpleNamespace(texts=texts, threads=threads)


@pytest.fixture
def store_down(monkeypatch):
    def _down(slug):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    monkeypatch.setattr(registry_module, "_load_live_version", _down)


def _system_sent(slug: str) -> str:
    """Call the route that sends ``slug`` and return the first system message it sent."""
    request = MagicMock()
    request.json = AsyncMock(return_value={"raw_prompt": "Build a lead list",
                                           "answers": [{"question": "Scope?", "answer": "UK"}]})
    route = board_tasks.plan_task if slug == "task-plan-questions" else board_tasks.refine_task
    sent = []
    with patch.object(board_tasks, "_board_planning_context", AsyncMock(return_value="")), \
            patch("core.llm.manager.LLMManager", _model(sent)):
        asyncio.run(route(request=request, ctx=SimpleNamespace(workspace_id=uuid4()), db=MagicMock()))
    first = sent[0][0]
    assert first["role"] == "system"
    return first["content"]


@pytest.mark.parametrize("slug", SLUGS)
def test_a_saved_version_is_the_system_prompt_with_its_braces_as_written(slug, store):
    store.texts[slug] = SAVED

    assert _system_sent(slug) == SAVED


@pytest.mark.parametrize("slug", SLUGS)
def test_with_no_live_version_the_default_is_sent(slug, store):
    assert _system_sent(slug) == get_contract(slug).default


@pytest.mark.parametrize("slug", SLUGS)
def test_with_the_store_down_the_default_is_sent(slug, store_down):
    assert _system_sent(slug) == get_contract(slug).default


@pytest.mark.parametrize("slug", SLUGS)
def test_the_store_is_read_in_a_worker_thread(slug, store):
    _system_sent(slug)

    assert len(store.threads) == 1 and store.threads[0] != threading.get_ident()
