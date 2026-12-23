"""PRD-294 Wave 1 (US-109, rows 17 and 18): Mission planning sends the stored prompts' live text.

* "task-decomposer" (decompose) and "mission-replanner" (replan): a saved live version is the system
  prompt the planner sends, with the range of Tasks the validator enforces filled in, and a JSON
  example's braces sent as written.
* The planner's output schema is still appended by code, last in the user prompt, after a saved
  version that does not hold it.
* With no live version, or with the store down, the system prompt is the text the planner sent
  before: the filled default.
* The store is read once per plan, in a worker thread, never on the event loop.

PURE: the store read and the model are replaced; no database.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy.exc import OperationalError

from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import fill_prompt, get_contract
from core.services.prompt_registry import PromptRegistry
from modules.coordination import planner

SLUGS = ("task-decomposer", "mission-replanner")
SAVED = 'Plan between {min_tasks} and {max_tasks} tasks. Answer {"tasks": []} and nothing else.'


class _Model:
    """Answers no plan, so every attempt is made; keeps each attempt's messages."""

    def __init__(self) -> None:
        self.calls = []

    async def generate_response(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content="No plan today.", finish_reason="stop")


@pytest.fixture
def model(monkeypatch):
    fake = _Model()
    monkeypatch.setattr(planner, "create_llm_manager", lambda **kwargs: fake)
    monkeypatch.setattr(planner, "match_template", lambda goal: None)
    monkeypatch.setattr(planner, "record_error", lambda **kwargs: None)
    return fake


@pytest.fixture
def store(monkeypatch):
    """The store: a slug in the returned dict has that text live as version 3; any other has none.
    Each read records the slug and the thread it ran on."""
    texts, reads = {}, []

    def _load(slug):
        reads.append((slug, threading.get_ident()))
        return (texts[slug], 3) if slug in texts else None

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    monkeypatch.setattr(registry_module, "_load_live_version", _load)
    return SimpleNamespace(texts=texts, reads=reads)


@pytest.fixture
def store_down(monkeypatch):
    def _down(slug):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    monkeypatch.setattr(registry_module, "_load_live_version", _down)


def _plan(slug: str) -> None:
    """Run the planner that sends ``slug``; every attempt fails, as the fake model answers no plan."""
    if slug == "task-decomposer":
        run = planner.MissionPlanner.decompose(goal="Draft the club newsletter", workspace_id=UUID(int=1), agents=[])
    else:
        run = planner.MissionPlanner.replan(goal="Draft the club newsletter", workspace_id=UUID(int=1), agents=[],
                                            completed_outputs=[], failed_task_title="Draft", failed_task_reason="cut")
    with pytest.raises(planner.PlanValidationError):
        asyncio.run(run)


def _filled_default(slug: str) -> str:
    """The system prompt the planner sent before it read the store."""
    return fill_prompt(slug, get_contract(slug).default, min_tasks=planner.MIN_TASKS, max_tasks=planner.MAX_TASKS)


@pytest.mark.parametrize("slug", SLUGS)
def test_a_saved_version_is_the_system_prompt_with_its_braces_as_written(slug, model, store):
    store.texts[slug] = SAVED

    _plan(slug)

    sent = f'Plan between {planner.MIN_TASKS} and {planner.MAX_TASKS} tasks. Answer {{"tasks": []}} and nothing else.'
    assert [call[0] for call in model.calls] == [{"role": "system", "content": sent}] * planner.MAX_PLAN_RETRIES


@pytest.mark.parametrize("slug", SLUGS)
def test_the_output_schema_is_still_appended_last_after_a_saved_version(slug, model, store):
    store.texts[slug] = SAVED

    _plan(slug)

    first_user_prompt = model.calls[0][1]["content"]
    assert planner._OUTPUT_SCHEMA_INSTRUCTIONS not in SAVED
    assert first_user_prompt.endswith(planner._OUTPUT_SCHEMA_INSTRUCTIONS)


@pytest.mark.parametrize("slug", SLUGS)
def test_with_no_live_version_the_filled_default_is_sent(slug, model, store):
    _plan(slug)

    assert model.calls[0][0]["content"] == _filled_default(slug)


@pytest.mark.parametrize("slug", SLUGS)
def test_with_the_store_down_the_filled_default_is_sent(slug, model, store_down):
    _plan(slug)

    assert model.calls[0][0]["content"] == _filled_default(slug)


@pytest.mark.parametrize("slug", SLUGS)
def test_the_store_is_read_once_per_plan_in_a_worker_thread(slug, model, store):
    _plan(slug)

    assert [read_slug for read_slug, _ in store.reads] == [slug]
    assert store.reads[0][1] != threading.get_ident()
