"""Lean turns keep a read-only product's voice free of Auto's operator boilerplate (PRD-274 Wave 2).

- Read-only lean turns (e.g. ``session_tool_groups: []``, which only hold the read-only core
  actions) skip Auto's claim-recovery loop, ``claims_in_place`` rewrites, and ``fresh_reply``'s
  not-done-line trim.
- Write-capable lean turns (e.g. granted ``platform_submit_social_post`` or
  ``platform_execute_playbook``) keep all three write-claim guards intact so they cannot claim
  unperformed work to end users.
- All lean turns render domain memory plain (no Auto database-figure rule or ``From an earlier
  conversation on …`` prefix), with ``SmartMemoryManager._get_cache_key`` separating lean and full
  cached contexts, and bypass Auto's ``in_owner_words`` snake_case scrubber and F205's
  re-prompt after a failed call, so domain IDs stream and stay untouched. Non-lean (Auto) turns
  remain unchanged.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from consumers.chatbot.lean_turn import no_claim_loop_on_a_lean_turn
from consumers.chatbot.owner_words import internal_names, internal_vocabulary
from core.llm.clients.base import LLMResponse
from core.llm.fresh_reply import opening_for
from core.llm.owner_words_stream import in_owner_words
from core.llm.screen_watch import WATCHER
from core.llm.usage_context import LANE_CHAT, usage_scope
from core.security.lean_grants import lean_grants, lean_reads_only, reads_only_grants
from modules.context.earlier_conversations import EARLIER, labels_the_bundle, recalled_block
from modules.context.remembered_figures import REMEMBERED_RULE, labels_what_is_remembered
from modules.tools.execution.claims_in_place import in_place

READ_ONLY_CORE = ["platform_search_memory", "platform_search_documents", "platform_read_document"]
WRITE_GRANTS = [*READ_ONLY_CORE, "platform_submit_social_post"]


def test_reads_only_grants_distinguishes_read_only_write_and_unknown_actions():
    assert reads_only_grants(None) is False
    assert reads_only_grants(READ_ONLY_CORE) is True
    assert reads_only_grants([*READ_ONLY_CORE, "platform_query_data"]) is True
    assert reads_only_grants(WRITE_GRANTS) is False
    assert reads_only_grants([*READ_ONLY_CORE, "platform_execute_playbook"]) is False
    assert reads_only_grants([*READ_ONLY_CORE, "unknown_partner_action"]) is False  # fail-closed

    assert lean_reads_only() is False
    with lean_grants(READ_ONLY_CORE):
        assert lean_reads_only() is True
    with lean_grants(WRITE_GRANTS):
        assert lean_reads_only() is False


def test_first_reply_claim_loop_skips_read_only_lean_and_keeps_write_capable_lean_and_auto():
    called = []

    @no_claim_loop_on_a_lean_turn
    async def check(chat, *_args):
        called.append(chat._lean_actions)
        return True

    read_only_lean = SimpleNamespace(_lean_actions=READ_ONLY_CORE)
    write_lean = SimpleNamespace(_lean_actions=WRITE_GRANTS)
    full_chat = SimpleNamespace(_lean_actions=None)

    assert asyncio.run(check(read_only_lean)) is False
    assert called == []
    assert asyncio.run(check(write_lean)) is True
    assert asyncio.run(check(full_chat)) is True
    assert called == [WRITE_GRANTS, None]


def test_claims_in_place_skips_read_only_lean_and_guards_write_capable_lean_and_auto():
    loop = SimpleNamespace(tracker=SimpleNamespace(outcomes=[]), promises=None, read_ahead=False)
    reply = SimpleNamespace(content="I submitted the post for approval.", tool_calls=None)

    with lean_grants(READ_ONLY_CORE):
        assert in_place(loop, reply) is None

    with lean_grants(WRITE_GRANTS):
        write_rewritten = in_place(loop, reply)
    assert write_rewritten is not None
    assert "Just to be clear:" in write_rewritten.content

    auto_rewritten = in_place(loop, reply)
    assert auto_rewritten is not None
    assert "Just to be clear:" in auto_rewritten.content


def test_remembered_figures_rule_is_skipped_on_lean_turns_and_kept_for_auto():
    @labels_what_is_remembered
    async def build(_ctx):
        return "## What You Know About This User\n- Mira runs the Prancing Pony."

    ctx = SimpleNamespace(context_mode="chatbot")
    with lean_grants(READ_ONLY_CORE):
        lean_block = asyncio.run(build(ctx))
    assert REMEMBERED_RULE not in lean_block
    assert "Mira runs the Prancing Pony." in lean_block

    auto_block = asyncio.run(build(ctx))
    assert REMEMBERED_RULE in auto_block


def test_earlier_conversations_label_is_skipped_on_lean_turns_and_kept_for_auto():
    memories = [{"memory": "Old Weir sold the Vigil Bell to Corvus Marle.", "created_at": "2026-12-06T08:00:00Z"}]

    with lean_grants(READ_ONLY_CORE):
        lean_text = recalled_block(memories, None)
    assert EARLIER not in lean_text
    assert "  - Old Weir sold the Vigil Bell to Corvus Marle." in lean_text

    auto_text = recalled_block(memories, None)
    assert f"{EARLIER} on 6 Dec: Old Weir sold the Vigil Bell to Corvus Marle." in auto_text


def test_labels_the_bundle_skips_lean_turns_and_labels_auto():
    @dataclass
    class FakeBundle:
        long_term_memories: tuple

    class FakeSection:
        @labels_the_bundle
        def fmt(self, bundle, _ctx):
            return bundle.long_term_memories[0]["memory"]

    bundle = FakeBundle(long_term_memories=({"memory": "Petra found a cold coin.", "created_at": "2026-12-06T08:00:00Z"},))
    section = FakeSection()

    with lean_grants(READ_ONLY_CORE):
        assert section.fmt(bundle, SimpleNamespace()) == "Petra found a cold coin."
    assert EARLIER in section.fmt(bundle, SimpleNamespace())


def test_fresh_reply_opening_gates_not_done_trim_on_read_only_and_back_ref_on_lean():
    messages = [{"role": "user", "content": "Where did we leave off?"}]
    copied_line = "Just to be clear: I haven't sent anything in this reply. Ask me again if you want it done. Hello!"

    with lean_grants(READ_ONLY_CORE):
        assert opening_for(messages, reprompt=False, streams=True) is None
        assert opening_for(messages, reprompt=True, streams=True) is not None

    with lean_grants(WRITE_GRANTS):
        write_opening = opening_for(messages, reprompt=False, streams=True)
    assert write_opening is not None
    assert write_opening.trim(copied_line) == "Hello!"
    assert write_opening.trim("As I said, Mira runs the inn.") == "As I said, Mira runs the inn."

    auto_opening = opening_for(messages, reprompt=False, streams=True)
    assert auto_opening is not None
    assert auto_opening.trim("As I said, Mira runs the inn.") == "Mira runs the inn."


def test_smart_memory_cache_key_separates_lean_and_full_turns():
    from consumers.chatbot.smart_memory import SmartMemoryManager

    mgr = object.__new__(SmartMemoryManager)
    full_key = mgr._get_cache_key("ws-1", 7, "who is Mira?")
    with lean_grants(READ_ONLY_CORE):
        lean_key = mgr._get_cache_key("ws-1", 7, "who is Mira?")
    assert full_key != lean_key
    assert ":lean:" in lean_key and ":lean:" not in full_key


_DOMAIN_DELTAS = (
    "Spawn `goblin_",
    "king` and goblin_king alongside `wisp_1` / wisp_1 with target_id and `target_id`.",
)
_DOMAIN_TEXT = "".join(_DOMAIN_DELTAS)
_OFFERED_TARGET_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "platform_inspect_entity",
            "parameters": {"type": "object", "properties": {"target_id": {"type": "string"}}},
        },
    }
]


def _run_owner_words_stream(deltas, grants, *, watch=False):
    seen = []
    watched_calls = []

    class _Recorder:
        def ended(self, response, said):
            watched_calls.append((response, said))

        def restated(self, response, copy, said):
            pass

        def corrected(self, response, copy):
            pass

    async def stream(_messages, _tools, on_delta=None):
        for delta in deltas:
            await on_delta("text", delta)
        return LLMResponse(content="".join(deltas), streamed=True)

    async def on_delta(kind, text):
        seen.append((kind, text))

    async def run():
        token = WATCHER.set(_Recorder()) if watch else None
        try:
            messages = [{"role": "user", "content": "Describe the encounter."}]
            with usage_scope(request_type=LANE_CHAT, execution_id="chat:lean-owner-words"), lean_grants(grants):
                return await in_owner_words(stream, messages, _OFFERED_TARGET_TOOL, on_delta)
        finally:
            if token is not None:
                WATCHER.reset(token)

    response = asyncio.run(run())
    return seen, response, watched_calls


@pytest.mark.parametrize("grants", [READ_ONLY_CORE, WRITE_GRANTS, []])
def test_in_owner_words_passes_domain_ids_untouched_on_lean_turns(grants):
    seen, response, watched_calls = _run_owner_words_stream(_DOMAIN_DELTAS, grants, watch=True)

    assert [text for _kind, text in seen] == list(_DOMAIN_DELTAS)
    assert "".join(text for _kind, text in seen) == _DOMAIN_TEXT
    assert response.content == _DOMAIN_TEXT
    assert len(watched_calls) == 1 and watched_calls[0][1] == _DOMAIN_TEXT


def test_in_owner_words_still_scrubs_on_non_lean_turns():
    seen, response, _watched = _run_owner_words_stream(_DOMAIN_DELTAS, None)
    expected = "Spawn goblin king and goblin_king alongside wisp 1 / wisp_1 with target id and target id."

    assert "".join(text for _kind, text in seen) == expected
    assert response.content == expected


_AFTER_A_FAILED_CALL = "The goblin_king slips past; `target_id` wisp_1 was out of reach."


@pytest.mark.parametrize("grants", [READ_ONLY_CORE, WRITE_GRANTS, []])
def test_f205_names_nothing_on_lean_turns(grants):
    vocabulary = internal_vocabulary(_OFFERED_TARGET_TOOL)
    assert "target_id" in vocabulary
    with lean_grants(grants):
        assert internal_names(_AFTER_A_FAILED_CALL, vocabulary, "Attack the goblin king.") == []


def test_f205_still_names_platform_words_on_non_lean_turns():
    vocabulary = internal_vocabulary(_OFFERED_TARGET_TOOL)
    with lean_grants(None):
        assert internal_names(_AFTER_A_FAILED_CALL, vocabulary, "Attack the goblin king.") == ["target_id"]
