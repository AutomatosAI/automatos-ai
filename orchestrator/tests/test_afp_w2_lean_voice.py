"""Lean turns keep the product's voice free of Auto's workspace-operator boilerplate (PRD-274 Wave 2).

A lean agent answers inside another product (customer support, tabletop GM, coach). Auto's
workspace-operator guards — bouncing first replies into the claim loop on verbs like "sent" or
"shared", splicing "Just to be clear: I haven't sent anything in this reply" into prose, nudging
announced steps, rewriting fresh openings into "In an earlier conversation", and prepending
Auto's database-figure disclaimer ("count it again before you give it... From an earlier
conversation on …") — must stay off on lean turns while remaining unchanged on Auto's own turns.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace

from consumers.chatbot.lean_turn import no_claim_loop_on_a_lean_turn
from core.llm.fresh_reply import opening_for
from core.security.lean_grants import lean_grants
from modules.context.earlier_conversations import EARLIER, labels_the_bundle, recalled_block
from modules.context.remembered_figures import REMEMBERED_RULE, labels_what_is_remembered
from modules.tools.execution.claims_in_place import in_place
from modules.tools.execution.nudges import announced_step


def test_first_reply_claim_loop_is_skipped_on_a_lean_turn():
    called = []

    @no_claim_loop_on_a_lean_turn
    async def check(chat, *_args):
        called.append(True)
        return True

    lean_chat = SimpleNamespace(_lean_actions=["platform_search_memory"])
    full_chat = SimpleNamespace(_lean_actions=None)

    assert asyncio.run(check(lean_chat)) is False
    assert called == []
    assert asyncio.run(check(full_chat)) is True
    assert called == [True]


def test_claims_in_place_leaves_lean_prose_alone_and_still_guards_auto():
    loop = SimpleNamespace(tracker=SimpleNamespace(outcomes=[]), promises=None, read_ahead=False)
    reply = SimpleNamespace(content="I sent the bell down the road in his wagon.", tool_calls=None)

    with lean_grants(["platform_search_memory"]):
        assert in_place(loop, reply) is None

    rewritten = in_place(loop, reply)
    assert rewritten is not None
    assert "Just to be clear:" in rewritten.content


def test_announced_step_is_skipped_on_a_lean_turn_and_still_fires_for_auto():
    text = "I will now send the notice:"

    with lean_grants(["platform_search_memory"]):
        assert announced_step(text, outcomes=[]) is None

    assert announced_step(text, outcomes=[]) == text


def test_remembered_figures_rule_is_skipped_on_lean_turns_and_kept_for_auto():
    @labels_what_is_remembered
    async def build(ctx):
        return "## What You Know About This User\n- Mira runs the Prancing Pony."

    lean_ctx = SimpleNamespace(context_mode="lean")
    chat_ctx = SimpleNamespace(context_mode="chatbot")

    lean_by_mode = asyncio.run(build(lean_ctx))
    assert REMEMBERED_RULE not in lean_by_mode
    assert "Mira runs the Prancing Pony." in lean_by_mode

    with lean_grants(["platform_search_memory"]):
        lean_by_scope = asyncio.run(build(chat_ctx))
    assert REMEMBERED_RULE not in lean_by_scope

    auto_block = asyncio.run(build(chat_ctx))
    assert REMEMBERED_RULE in auto_block


def test_earlier_conversations_label_is_skipped_on_lean_turns_and_kept_for_auto():
    memories = [{"memory": "Old Weir sold the Vigil Bell to Corvus Marle.", "created_at": "2026-12-06T08:00:00Z"}]

    with lean_grants(["platform_search_memory"]):
        lean_text = recalled_block(memories, None)
    assert EARLIER not in lean_text
    assert "  - Old Weir sold the Vigil Bell to Corvus Marle." in lean_text

    auto_text = recalled_block(memories, None)
    assert f"{EARLIER} on 6 Dec: Old Weir sold the Vigil Bell to Corvus Marle." in auto_text


def test_labels_the_bundle_skips_lean_context_and_labels_auto():
    @dataclass
    class FakeBundle:
        long_term_memories: tuple

    class FakeSection:
        @labels_the_bundle
        def fmt(self, bundle, ctx):
            return bundle.long_term_memories[0]["memory"]

    bundle = FakeBundle(long_term_memories=({"memory": "Petra found a cold coin.", "created_at": "2026-12-06T08:00:00Z"},))
    section = FakeSection()

    assert section.fmt(bundle, SimpleNamespace(context_mode="lean")) == "Petra found a cold coin."
    with lean_grants(["platform_search_memory"]):
        assert section.fmt(bundle, SimpleNamespace(context_mode="chatbot")) == "Petra found a cold coin."
    assert EARLIER in section.fmt(bundle, SimpleNamespace(context_mode="chatbot"))


def test_fresh_reply_opening_leaves_lean_turns_alone_and_still_guards_auto():
    messages = [{"role": "user", "content": "Where did we leave off?"}]

    with lean_grants(["platform_search_memory"]):
        assert opening_for(messages, reprompt=False, streams=True) is None
        assert opening_for(messages, reprompt=True, streams=True) is not None

    auto_opening = opening_for(messages, reprompt=False, streams=True)
    assert auto_opening is not None
    assert auto_opening.trim("As I said, Mira runs the inn.") == "Mira runs the inn."


def test_smart_memory_cache_key_separates_lean_and_full_turns():
    from consumers.chatbot.smart_memory import SmartMemoryManager

    mgr = object.__new__(SmartMemoryManager)
    full_key = mgr._get_cache_key("ws-1", 7, "who is Mira?")
    with lean_grants(["platform_search_memory"]):
        lean_key = mgr._get_cache_key("ws-1", 7, "who is Mira?")
    assert full_key != lean_key
    assert ":lean:" in lean_key and ":lean:" not in full_key
