"""A short (ATOM) chat turn: what it looks up before its first model call, and what it no longer waits for.

* The dispatcher is offered at once; the ranking that names a few actions for the prompt's late line runs beside the
  rest and is collected just before that line. A greeting, a thank-you or a goodbye is not ranked; a proactive opener
  holds no tools and ranks nothing.
* The product facts, the memory and the tools are read at the same time; the reads on the turn's own session stay one
  after the other.
* A thank-you or a goodbye keeps the owner's standing rules and recalls nothing. A greeting still recalls.

The registry, the ranking and every read are stand-ins. No database, no model.
"""
from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace as NS

import pytest

from consumers.chatbot import atom_tools as short, service as svc
from consumers.chatbot.small_talk import is_small_talk, only_thanks_or_bye
from modules.tools import turn_narrowing

QUESTION = "how many cards are waiting?"
RANKED = (["platform_list_tasks", "platform_get_task"], None, False)


@pytest.mark.parametrize("message", ["hi", "Hello!", "hey Auto", "Good morning Sam.", "thanks", "Thank you!", "bye",
                                     "good night", "Goodnight.", "cheers", "see you"])
def test_a_greeting_a_thank_you_or_a_goodbye_is_small_talk(message):
    assert is_small_talk(message)


@pytest.mark.parametrize("message", ["yes", "no", "ok", "sure", "got it", "", None, [{"type": "text", "text": "hi"}],
                                     "thanks, now email Sam", "hi, what needs me?", "what's up", "later",
                                     "good morning, send the report", "bye bye to the old plan"])
def test_an_answer_or_anything_more_than_small_talk_is_not(message):
    assert not is_small_talk(message) and not only_thanks_or_bye(message)


def test_a_greeting_is_not_a_goodbye():
    assert only_thanks_or_bye("Thanks Sam!") and only_thanks_or_bye("see ya") and not only_thanks_or_bye("hello")


# --------------------------------------------------------------------------- the dispatcher and its late line


class _Registry:
    def __init__(self):
        self.built = []

    def to_dispatcher_schema(self, *, allowed_names=None, **_given):
        self.built.append(allowed_names)
        if allowed_names:
            turn_narrowing.publish_narrowed_actions(allowed_names)
        return {"type": "function", "function": {"name": "platform_execute"}}


@pytest.fixture
def platform(monkeypatch):
    """``ranked``: the messages ranked. ``rank``: what the ranking does (awaited), changed by a test."""
    world = NS(ranked=[], registry=_Registry(), stable=True, rank=None)

    async def narrow(query, is_admin, is_super_admin):
        world.ranked.append(query)
        return RANKED if world.rank is None else await world.rank()

    monkeypatch.setattr("modules.tools.tool_router._narrow_dispatcher_actions_async", narrow)
    monkeypatch.setattr("modules.tools.discovery.action_registry.get_action_registry", lambda: world.registry)
    monkeypatch.setattr(turn_narrowing, "enum_is_cache_stable", lambda: world.stable)
    return world


async def _turn(message, *, text_only=False):
    """The turn's tools, and the prompt's late line once its ranking has been collected."""
    turn_narrowing.publish_narrowed_actions(["an_earlier_turns_action"])
    atom = await short.atom_tools(NS(), message, is_super_admin=False, text_only=text_only)
    await short.names_the_ranked_actions(atom)
    return [tool["function"]["name"] for tool in atom.tools], turn_narrowing.narrowed_actions_prompt_line()


def test_a_question_is_still_told_its_most_relevant_actions(platform):
    tools, line = asyncio.run(_turn(QUESTION))
    assert tools == ["platform_execute"] and platform.ranked == [QUESTION]
    assert "`platform_list_tasks`, `platform_get_task`" in line


def test_the_tools_do_not_wait_for_the_ranking(platform):
    async def scenario():
        slow = asyncio.Event()

        async def rank():
            await slow.wait()
            return RANKED

        platform.rank = rank
        atom = await asyncio.wait_for(short.atom_tools(NS(), QUESTION, is_super_admin=False, text_only=False), 5)
        assert atom.tools and atom.ranking.running       # offered while the ranking is still being made
        slow.set()
        await short.names_the_ranked_actions(atom)
        assert turn_narrowing.narrowed_actions() == RANKED[0]

    asyncio.run(scenario())


def test_small_talk_is_not_ranked_and_keeps_the_dispatcher(platform):
    assert asyncio.run(_turn("hello")) == (["platform_execute"], "")
    assert platform.ranked == []                         # and the line of an earlier turn is not repeated


def test_an_opener_holds_no_tools_and_ranks_nothing(platform):
    assert asyncio.run(_turn(QUESTION, text_only=True)) == ([], "")
    assert platform.ranked == [] and platform.registry.built == []


def test_a_ranking_that_fails_costs_only_the_line(platform, caplog):
    async def breaks():
        raise RuntimeError("the embedding provider is down")

    platform.rank = breaks
    with caplog.at_level(logging.ERROR, logger=short.logger.name):
        assert asyncio.run(_turn(QUESTION)) == (["platform_execute"], "")
    assert "could not be ranked" in caplog.text


def test_when_the_ranking_is_the_action_list_itself_the_turn_waits_for_it(platform):
    platform.stable = False
    asyncio.run(_turn("hello"))
    assert platform.registry.built == [RANKED[0]]        # one build, already narrowed


# --------------------------------------------------------------------------- the reads before the prompt


@pytest.fixture
def lane(monkeypatch):
    """A bare service whose reads note when they begin and end, in ``ran``."""
    ran, recalled_with = [], []

    async def read(name, answer):
        ran.append(f"{name} begins")
        await asyncio.sleep(0.01)
        ran.append(f"{name} ends")
        return answer

    async def memory(orchestrator, messages, **_given):
        recalled_with.append(orchestrator)
        return await read("memory", "\n\nREMEMBERED\n")

    monkeypatch.setattr(svc, "atom_memory_block", memory)
    monkeypatch.setattr(svc, "todays_line_off_loop", lambda db, ws: read("today", "TODAY"))
    monkeypatch.setattr("modules.context.sections.product_facts.product_facts_off_loop",
                        lambda db, ws, **_given: read("facts", "FACTS"))
    monkeypatch.setattr("modules.tools.first_class_tools.with_first_class", lambda tools, ws, db: tools)
    monkeypatch.setattr("modules.tools.data_routes.with_data_routes", lambda tools, ws, db: read("tools", tools))
    monkeypatch.setattr(svc, "atom_system_prompt", lambda metadata, *, identity, memory_block, facts, today:
                        " ".join((facts, memory_block.strip(), today)))
    chat = NS(workspace_id="ws", db=object(), widget_mode=False, prompt_analyzer=NS(
        convert_to_llm_messages=lambda messages, system_prompt, **_given: [system_prompt]))

    def prepare(message, **given):
        ran.clear()
        prompt, tools, _none = asyncio.run(svc.StreamingChatService._prepare_atom_path(
            chat, [{"role": "user", "content": message}], NS(agent_id=7, metadata=NS(name="Auto")),
            NS(orchestrator="recall", get_user_name=lambda: None), atom_tools=["the dispatcher"], **given))
        return prompt[0], tools

    return NS(prepare=prepare, ran=ran, recalled_with=recalled_with)


def test_the_facts_the_memory_and_the_tools_are_read_at_the_same_time(lane):
    assert lane.prepare(QUESTION) == ("FACTS REMEMBERED TODAY", ["the dispatcher"])
    first_end = next(i for i, step in enumerate(lane.ran) if step.endswith("ends"))
    assert set(lane.ran[:first_end]) == {"facts begins", "memory begins", "tools begins"}


def test_the_two_reads_on_the_turns_session_never_overlap(lane):
    lane.prepare(QUESTION)
    assert lane.ran.index("tools ends") < lane.ran.index("today begins")


@pytest.mark.parametrize("message, recalls", [(QUESTION, "recall"), ("hello", "recall"), ("yes", "recall"),
                                              ("thanks!", None), ("bye", None)])
def test_only_a_thank_you_or_a_goodbye_recalls_nothing(lane, message, recalls):
    lane.prepare(message)
    assert lane.recalled_with == [recalls]               # the standing rules are asked for either way


def test_an_opener_reads_no_memory(lane):
    assert lane.prepare("", force_text_only=True)[0] == "FACTS  TODAY"
    assert lane.recalled_with == []
