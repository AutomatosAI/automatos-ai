"""PRD-294 Wave 1 (US-115, §4.4): a change applies within seconds, and a usage row names the version it sent.

* The registry's cache life is ``PROMPT_CACHE_SECONDS``, 5 seconds. With a fake clock: a second registry
  (another process) still sends the old text just inside the life after a change, and the new text once
  it ends; the registry that served the change clears the slug and sends the new text at once.
* Every read is noted with its version. The model call that follows books it on its ``llm_usage`` row as
  ``prompt_versions`` (``LLMManager._record_usage`` takes the reads, on the caller's context, and
  ``UsageTracker.track`` writes them); the next call books none.
* A read made in a worker thread or a gathered task, inside a scope made above it
  (``collect_prompt_reads``), reaches the model call made back on the caller's task.

PURE: the store read and the usage write are replaced; no database.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from core.llm import usage_tracker
from core.services import prompt_registry as registry_module
from core.services.prompt_registry import (
    PROMPT_CACHE_SECONDS,
    PromptRegistry,
    collect_prompt_reads,
    take_prompt_versions,
)

SLUG = "routing-classifier"
WS = str(uuid4())


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def store(monkeypatch):
    """The store's live text and version of ``SLUG``; the test changes them as a save would."""
    state = NS(text="Route {message} among {available_routes}{semantic_hint}", version=1)
    monkeypatch.setattr(registry_module, "_load_live_version", lambda slug: (state.text, state.version))
    return state


@pytest.fixture
def no_scope():
    """No scope of reads in force when the test starts; the one before is put back after."""
    token = registry_module._reads_var.set(None)
    yield
    registry_module._reads_var.reset(token)


@pytest.fixture
def booked(monkeypatch, no_scope):
    """Each usage write's arguments, with the process registry fresh."""
    rows = []
    monkeypatch.setattr(usage_tracker.UsageTracker, "track", staticmethod(lambda **kw: rows.append(kw)))
    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())
    return rows


def _manager():
    from core.llm.manager import LLMManager

    manager = LLMManager.__new__(LLMManager)
    manager._tracking_ctx = {"workspace_id": WS}
    manager.config = NS(model="anthropic/claude-sonnet-4.5", provider=NS(value="openrouter"))
    manager.service_name = "orchestrator"
    manager._log_cost_audit = lambda **kwargs: None
    return manager


def _call(manager) -> None:
    """A model call's usage write, as ``generate_response`` makes it after the answer."""
    manager._track_usage(NS(usage={"input_tokens": 10, "output_tokens": 2}), time.monotonic())


# --------------------------------------------------------------------------- the cache life


def test_the_cache_life_is_five_seconds():
    assert PROMPT_CACHE_SECONDS == 5.0
    assert PromptRegistry()._cache_seconds == PROMPT_CACHE_SECONDS


def test_another_process_sends_a_change_within_the_cache_life(store):
    clock = _Clock()
    serving, other = PromptRegistry(clock=clock), PromptRegistry(clock=clock)
    assert serving.live(SLUG).version == other.live(SLUG).version == 1

    store.text, store.version = store.text + " Answer at once.", 2
    serving.clear_cache(SLUG)  # the routes do this in the process that served the change
    assert serving.live(SLUG).version == 2

    clock.now += PROMPT_CACHE_SECONDS - 0.01
    assert other.live(SLUG).version == 1
    clock.now += 0.01
    assert other.live(SLUG) == registry_module.LivePrompt(slug=SLUG, text=store.text, version=2)


# --------------------------------------------------------------------------- the usage row


def test_the_usage_row_carries_the_version_that_was_read_and_the_next_call_none(store, booked):
    manager = _manager()
    registry_module.live_prompt(SLUG)
    _call(manager)
    _call(manager)

    assert [row["prompt_versions"] for row in booked] == [{SLUG: 1}, {}]


def test_a_default_sent_for_want_of_a_stored_version_is_booked_as_none(monkeypatch, booked):
    monkeypatch.setattr(registry_module, "_load_live_version", lambda slug: None)
    registry_module.live_prompt("auto-plan-mode")
    _call(_manager())

    assert booked[0]["prompt_versions"] == {"auto-plan-mode": None}


def test_reads_in_worker_threads_and_gathered_tasks_reach_the_call_on_the_callers_task(store, booked):
    manager = _manager()

    async def _section(slug):
        return registry_module.live_prompt(slug)

    async def turn():
        with collect_prompt_reads():
            await asyncio.to_thread(registry_module.live_prompt, SLUG)
            await asyncio.gather(_section("auto-tools"), _section("auto-plan-mode"))
            _call(manager)

    asyncio.run(turn())

    assert booked[0]["prompt_versions"] == {SLUG: 1, "auto-tools": 1, "auto-plan-mode": 1}


def test_a_scope_inside_a_scope_shares_the_outer_reads_and_ends_with_it(no_scope):
    with collect_prompt_reads():
        outer = registry_module._reads_var.get()
        assert outer is not None
        with collect_prompt_reads():
            assert registry_module._reads_var.get() is outer
    assert registry_module._reads_var.get() is None
    assert take_prompt_versions() == {}


def test_the_usage_writer_puts_the_versions_on_the_row(monkeypatch):
    added = []

    class _Session:
        def add(self, row):
            added.append(row)

        def commit(self):
            pass

        def close(self):
            pass

    import core.database.database as database

    monkeypatch.setattr(database, "SessionLocal", _Session)
    usage_tracker.UsageTracker.track(workspace_id=WS, model_id="m", provider="openrouter", input_tokens=1,
                                     output_tokens=1, cost_override=(0.0, 0.0), prompt_versions={SLUG: 3})
    usage_tracker.UsageTracker.track(workspace_id=WS, model_id="m", provider="openrouter", input_tokens=1,
                                     output_tokens=1, cost_override=(0.0, 0.0))

    assert [row.prompt_versions for row in added] == [{SLUG: 3}, None]
