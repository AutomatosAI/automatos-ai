"""PRD-294 Wave 1 (US-104): the registry returns a stored prompt's live text with its version.

* A live version in the store is returned with its version number, unfilled.
* When the store cannot be read, the call site gets the contract's default (version None) and a
  warning names the slug; the same when the store holds no live version of it.
* A slug with no contract raises ``KeyError``.
* Each process keeps a read for ``PROMPT_CACHE_SECONDS``: within it the store is not read again; after
  it, or after ``clear_cache``, it is.
* A read that went to the store before a change and returns after the change cleared the cache answers its own
  caller but never writes its old text into the cache: two reads interleaved on two threads.

PURE: the store read is replaced; no database.
"""
from __future__ import annotations

import logging
import threading
from types import SimpleNamespace as NS

import pytest
from sqlalchemy.exc import OperationalError

from core.services import prompt_registry as registry_module
from core.services.prompt_contracts import get_contract
from core.services.prompt_registry import PROMPT_CACHE_SECONDS, LivePrompt, PromptRegistry

SLUG = "routing-classifier"
SAVED = 'Route {message} among {available_routes}{semantic_hint} and answer {"agent_id": 1}'


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def reads(monkeypatch):
    """The store answers SAVED as version 4; each read is counted."""
    calls = []

    def _load(slug):
        calls.append(slug)
        return SAVED, 4

    monkeypatch.setattr(registry_module, "_load_live_version", _load)
    return calls


def test_the_live_version_is_returned_with_its_number(reads):
    prompt = PromptRegistry().live(SLUG)

    assert prompt == LivePrompt(slug=SLUG, text=SAVED, version=4)
    assert reads == [SLUG]


def test_a_store_that_cannot_be_read_gives_the_default_and_a_warning(monkeypatch, caplog):
    def _down(slug):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(registry_module, "_load_live_version", _down)

    with caplog.at_level(logging.WARNING, logger=registry_module.logger.name):
        prompt = PromptRegistry().live(SLUG)

    assert prompt == LivePrompt(slug=SLUG, text=get_contract(SLUG).default, version=None)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and SLUG in r.getMessage()]
    assert warnings, "a failed read is logged at warning, naming the slug"


def test_a_slug_with_no_live_version_gives_the_default_and_a_warning(monkeypatch, caplog):
    monkeypatch.setattr(registry_module, "_load_live_version", lambda slug: None)

    with caplog.at_level(logging.WARNING, logger=registry_module.logger.name):
        prompt = PromptRegistry().live("auto-plan-mode")

    assert prompt.text == get_contract("auto-plan-mode").default and prompt.version is None
    assert any(r.levelno == logging.WARNING and "auto-plan-mode" in r.getMessage() for r in caplog.records)


def test_a_slug_with_no_contract_is_refused(reads):
    with pytest.raises(KeyError):
        PromptRegistry().live("agent-selector")
    assert reads == []


def test_a_read_is_kept_for_the_cache_life_then_read_again(reads):
    clock = _Clock()
    registry = PromptRegistry(clock=clock)

    registry.live(SLUG)
    clock.now += PROMPT_CACHE_SECONDS - 1
    registry.live(SLUG)
    assert reads == [SLUG]

    clock.now += 1
    registry.live(SLUG)
    assert reads == [SLUG, SLUG]


def test_clearing_a_slug_reads_it_again_and_keeps_the_others(reads):
    registry = PromptRegistry(clock=_Clock())
    registry.live(SLUG)
    registry.live("auto-plan-mode")

    registry.clear_cache(SLUG)
    registry.live(SLUG)
    registry.live("auto-plan-mode")
    assert reads == [SLUG, "auto-plan-mode", SLUG]

    registry.clear_cache()
    registry.live("auto-plan-mode")
    assert reads == [SLUG, "auto-plan-mode", SLUG, "auto-plan-mode"]


def test_live_prompt_reads_through_the_process_registry(reads, monkeypatch):
    monkeypatch.setattr(registry_module, "prompt_registry", PromptRegistry())

    assert registry_module.live_prompt(SLUG).version == 4


OLD, NEW = ("Route {message} among {available_routes}{semantic_hint}. Old.", 1), (
    "Route {message} among {available_routes}{semantic_hint}. New.", 2)
WAIT_SECONDS = 5


@pytest.fixture
def slow_store(monkeypatch):
    """The store holds ``state.saved``; the read on the thread named ``early`` answers what was saved when it
    began, and returns only once ``state.release`` is set (it went to the store before a change committed)."""
    state = NS(saved=OLD, loads=[], in_store=threading.Event(), release=threading.Event())

    def _load(slug):
        seen = state.saved
        state.loads.append((threading.current_thread().name, seen))
        if threading.current_thread().name == "early":
            state.in_store.set()
            assert state.release.wait(WAIT_SECONDS), "the early read was never released"
        return seen

    monkeypatch.setattr(registry_module, "_load_live_version", _load)
    return state


def _early_read(registry, answers):
    reader = threading.Thread(target=lambda: answers.append(registry.live(SLUG)), name="early")
    reader.start()
    return reader


def _change(state, registry):
    """A change committed and this process cleared the slug, as ``prompt_versions`` does after a commit."""
    assert state.in_store.wait(WAIT_SECONDS), "the early read never reached the store"
    state.saved = NEW
    registry.clear_cache(SLUG)


def test_a_read_in_flight_across_a_change_does_not_overwrite_a_fresh_read(slow_store):
    registry, answers = PromptRegistry(clock=_Clock()), []
    early = _early_read(registry, answers)
    _change(slow_store, registry)

    fresh = registry.live(SLUG)  # the second read starts after the clear and caches the new text
    slow_store.release.set()
    early.join(WAIT_SECONDS)

    assert [a.version for a in answers] == [1] and fresh.version == 2
    assert registry.live(SLUG) == LivePrompt(slug=SLUG, text=NEW[0], version=2)
    assert len(slow_store.loads) == 2, "the new text came from the cache: the early read did not replace it"


def test_a_read_in_flight_across_a_change_leaves_the_cache_empty(slow_store):
    registry, answers = PromptRegistry(clock=_Clock()), []
    early = _early_read(registry, answers)
    _change(slow_store, registry)
    slow_store.release.set()
    early.join(WAIT_SECONDS)

    assert [a.text for a in answers] == [OLD[0]]
    assert registry.live(SLUG).version == 2
    assert [seen for _thread, seen in slow_store.loads] == [OLD, NEW], "the next read went to the store"
