"""PRD-294 (AGENTS.md: no blocking work on the event loop): a stored prompt is never read from the store on the
event loop.

* ``prompts_read_off_loop`` reads its slugs in a worker thread; inside the block ``live_prompt`` answers each from
  that read, with no store read, and notes it as a read; outside the block the registry reads again.
* Auto's chat identity (``IdentitySection.render`` with ``personality``, which builds Auto's prompt with
  ``AutomatosPersonality`` on the event loop) reads every one of its stored prompts in a worker thread, even when
  the cache's life ends between that read and the build: before, the build's own reads went to the store on the
  event loop.
* The memory-profile eval's live run builds its prompts with "memory-distill" read once, off the event loop.

PURE: the store read is replaced and records the thread it ran on; the registry's clock is the test's.
"""
from __future__ import annotations

import asyncio
import itertools
import threading
from types import SimpleNamespace

import pytest

from core.services import prompt_registry as registry_module
from core.services.prompt_registry import (
    PROMPT_CACHE_SECONDS,
    PromptRegistry,
    live_prompt,
    prompts_read_off_loop,
    take_prompt_versions,
)
from modules.context.sections import identity
from modules.context.sections.base import SectionContext
from modules.context.sections.identity import IdentitySection
from tests.helpers_prd294_store import replace_store_read

SLUGS = ("auto-tools", "auto-plan-mode")


@pytest.fixture
def store(monkeypatch):
    """Every slug is live as ``"<slug> v3"``, version 3; each read is kept with its thread. The registry's clock
    moves past the cache's life on every reading of it, so no read is ever served from the cache."""
    reads = []

    def _load(slug):
        reads.append((slug, threading.get_ident()))
        return f"{slug} v3", 3

    ticks = itertools.count()
    replace_store_read(monkeypatch, _load)
    monkeypatch.setattr(registry_module, "prompt_registry",
                        PromptRegistry(clock=lambda: next(ticks) * (PROMPT_CACHE_SECONDS + 1)))
    return SimpleNamespace(reads=reads)


def _on_the_loop(store) -> list:
    return [slug for slug, thread in store.reads if thread == threading.get_ident()]


def test_inside_the_block_each_slug_is_answered_from_the_read_made_off_the_loop(store):
    async def _turn():
        async with prompts_read_off_loop(SLUGS) as read:
            inside = [live_prompt(slug) for slug in SLUGS]
            reads_inside = list(store.reads)
            noted = take_prompt_versions()
        return read, inside, reads_inside, noted

    read, inside, reads_inside, noted = asyncio.run(_turn())

    assert [prompt.text for prompt in inside] == ["auto-tools v3", "auto-plan-mode v3"]
    assert tuple(read) == SLUGS and [read[slug] for slug in SLUGS] == inside
    assert [slug for slug, _ in reads_inside] == list(SLUGS), "the block's answers made no store read"
    assert _on_the_loop(store) == []
    assert {slug: noted.get(slug) for slug in SLUGS} == {"auto-tools": 3, "auto-plan-mode": 3}

    live_prompt("auto-tools")
    assert [slug for slug, _ in store.reads] == [*SLUGS, "auto-tools"], "outside the block the registry reads"


def _chat_identity() -> str:
    agent = SimpleNamespace(id=9, name="Auto", slug="auto-other", is_system_agent=False, workspace_id="ws-1",
                            use_custom_persona=False, custom_persona_prompt=None, persona=None, description=None)
    ctx = SectionContext(agent=agent, workspace_id="ws-1", workspace_name="Galway Roasters",
                         kwargs={"personality": True, "agent_name": "Auto", "user_name": "Sam",
                                 "orchestrator_settings": {"personality_mode": "friendly",
                                                           "communication_style": "balanced"}})
    return asyncio.run(IdentitySection().render(ctx))


def test_autos_chat_identity_reads_no_stored_prompt_on_the_event_loop_when_the_cache_expires(store):
    built = _chat_identity()

    assert _on_the_loop(store) == [], "a stored prompt was read on the event loop"
    read = [slug for slug, _ in store.reads]
    assert sorted(read) == sorted(identity._CHAT_SLUGS), "each of Auto's chat prompts is read once"
    assert "auto-tools v3" in built and built.rstrip().endswith("auto-execution-policy v3")


def test_the_memory_profile_eval_reads_the_distill_prompt_once_off_the_loop(store):
    from evals import memory_profiles

    built = asyncio.run(memory_profiles.live_prompts())

    assert set(built) == {exchange.profile for exchange in memory_profiles.EXCHANGES}
    assert all("memory-distill v3" in prompt for arms in built.values() for prompt in arms.values())
    assert [slug for slug, _ in store.reads] == ["memory-distill"] and _on_the_loop(store) == []
