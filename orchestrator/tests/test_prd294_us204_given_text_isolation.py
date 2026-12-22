"""PRD-294 §4.5 (US-204): a draft given to one build of Auto's prompt never reaches another build or a chat turn.

The seam is ``given_prompt_text`` (``core.services.prompt_registry``): a context variable, set for one block and
reset when it ends. The build's own tasks and the worker threads it starts with ``asyncio.to_thread`` see the given
text; every other context sees the store's live text, and the registry's cache never holds a draft.

* Two renders of the same section at once, each held inside its block until both are, each send their own draft
  and never the other's; a chat turn built at that moment sends the live text.
* After the renders, the live text is read, from the cache, and nothing is still given.
* A worker thread the build starts sees the draft; a thread started outside the build's context does not.
* A given text is reset when its block ends, also when the block raises; a slug with no contract is refused.

PURE: the store, the session and the workspace's reads are replaced (``tests/helpers_prd294_renderers.py``).
"""
from __future__ import annotations

import asyncio
import threading

import pytest

from core.services import prompt_registry as registry_module
from core.services.prompt_registry import NO_GIVEN_TEXTS, given_prompt_text, live_prompt
from core.services.prompt_renderers import render_case
from modules.context.sections.base import SectionContext
from modules.context.sections.identity import IdentitySection
from tests.helpers_prd294_renderers import (  # noqa: F401 - fixtures used by name
    WORKSPACE,
    auto_row,
    content,
    draft_text,
    live_text,
    offline,
    store,
)

SLUG = "auto-base"
DRAFT_A = draft_text(SLUG).replace("DRAFT[", "DRAFT-A[")
DRAFT_B = draft_text(SLUG).replace("DRAFT[", "DRAFT-B[")
MESSAGE = {"message": "What should I restock this week?"}


async def _chat_turn(barrier: asyncio.Barrier) -> str:
    """Auto's identity as a chat turn builds it, once both renders are inside their blocks."""
    await barrier.wait()
    section = SectionContext(agent=auto_row(), workspace_id=str(WORKSPACE), kwargs={"personality": True,
                                                                                     "agent_name": "Auto"})
    return await IdentitySection().render(section)


async def _at_once(offline) -> tuple:  # noqa: F811
    barrier = asyncio.Barrier(3)
    offline.gate = barrier.wait  # each render waits here, inside its block, until all three are waiting
    return await asyncio.gather(
        render_case(SLUG, DRAFT_A, MESSAGE, workspace_id=WORKSPACE),
        render_case(SLUG, DRAFT_B, MESSAGE, workspace_id=WORKSPACE),
        _chat_turn(barrier),
    )


def test_two_renders_at_once_each_send_their_own_draft_and_a_chat_turn_sends_the_live_text(offline):  # noqa: F811
    first, second, chat_identity = asyncio.run(_at_once(offline))

    assert "DRAFT-A[auto-base]" in content(first.messages) and "DRAFT-B[" not in content(first.messages)
    assert "DRAFT-B[auto-base]" in content(second.messages) and "DRAFT-A[" not in content(second.messages)
    assert "LIVE[auto-base]" not in content(first.messages) + content(second.messages)
    assert "LIVE[auto-base]" in chat_identity
    assert "DRAFT" not in chat_identity
    assert len(offline.tools_asked) == 2, "both renders were held inside their blocks together"


def test_after_the_renders_the_cache_holds_the_live_text_and_nothing_is_given(offline):  # noqa: F811
    asyncio.run(_at_once(offline))
    reads_before = len(offline.store.reads)

    assert live_prompt(SLUG).text == live_text(SLUG)
    assert live_prompt(SLUG).version == 3
    assert len(offline.store.reads) == reads_before, "read from the cache: the cache holds the live text"
    assert registry_module._given_texts_var.get() is NO_GIVEN_TEXTS


def test_a_worker_thread_of_the_build_sees_the_draft_and_an_outside_thread_does_not(store):  # noqa: F811
    seen_outside: list = []

    def _outside() -> None:
        seen_outside.append(live_prompt(SLUG).text)

    async def _build() -> str:
        with given_prompt_text(SLUG, DRAFT_A):
            outside = threading.Thread(target=_outside)
            outside.start()
            outside.join()
            return (await asyncio.to_thread(live_prompt, SLUG)).text

    assert asyncio.run(_build()) == DRAFT_A
    assert seen_outside == [live_text(SLUG)]


def test_a_given_text_is_reset_when_its_block_ends_also_when_it_raises(store):  # noqa: F811
    with given_prompt_text(SLUG, DRAFT_A):
        with given_prompt_text("auto-tools", DRAFT_B):
            assert (live_prompt(SLUG).text, live_prompt("auto-tools").text) == (DRAFT_A, DRAFT_B)
        assert live_prompt("auto-tools").text == live_text("auto-tools")
        assert live_prompt(SLUG).version is None, "a given text is no stored version"

    with pytest.raises(RuntimeError):
        with given_prompt_text(SLUG, DRAFT_A):
            raise RuntimeError("the build failed")

    assert live_prompt(SLUG).text == live_text(SLUG)
    assert registry_module._given_texts_var.get() is NO_GIVEN_TEXTS


def test_a_given_text_for_a_slug_with_no_contract_is_refused(store):  # noqa: F811
    with pytest.raises(KeyError):
        with given_prompt_text("no-such-prompt", "text"):
            pass

    assert registry_module._given_texts_var.get() is NO_GIVEN_TEXTS
