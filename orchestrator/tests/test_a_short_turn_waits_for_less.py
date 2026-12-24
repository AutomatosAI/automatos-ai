"""A short (ATOM) chat turn: what it looks up before its first model call, and what it no longer waits for.

* The dispatcher is offered at once; the ranking that names a few actions for the prompt's late line runs beside the
  rest and is collected just before that line. A greeting, a thank-you or a goodbye is not ranked; a proactive opener
  holds no tools and ranks nothing.
* The product facts, the memory and the tools are read at the same time; the reads on the turn's own session stay one
  after the other.
* The owner's standing rules and the recalled memories are read at the same time. A Stop waits for the read of
  today's date to end before it closes the turn's session.
* A thank-you or a goodbye keeps the owner's standing rules and recalls nothing. A greeting still recalls.

The registry, the ranking and every read are stand-ins. No database, no model.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from types import SimpleNamespace as NS

import pytest

from consumers.chatbot import atom_prompt, atom_tools as short, service as svc
from consumers.chatbot.small_talk import is_small_talk, only_thanks_or_bye
from modules.tools import turn_narrowing

QUESTION = "how many cards are waiting?"
WORKSPACE = "5d1c2f9e-0000-4000-8000-000000000001"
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

    def get_all(self):
        return []

    def to_dispatcher_schema(self, *, allowed_names=None, **_given):
        self.built.append(allowed_names)
        if allowed_names:
            turn_narrowing.publish_narrowed_actions(allowed_names)
        return {"type": "function", "function": {"name": "platform_execute"}}


@pytest.fixture
def platform(monkeypatch):
    """``ranked``: the messages ranked; ``ranked_for``: for which workspace.
    ``rank``: what the ranking does (awaited), changed by a test."""
    world = NS(ranked=[], ranked_for=[], registry=_Registry(), stable=True, rank=None)

    async def narrow(query, is_admin, is_super_admin, workspace_id=None):
        world.ranked.append(query)
        world.ranked_for.append(workspace_id)
        return RANKED if world.rank is None else await world.rank()

    monkeypatch.setattr("modules.tools.tool_router._narrow_dispatcher_actions_async", narrow)
    monkeypatch.setattr("modules.tools.discovery.action_registry.get_action_registry", lambda: world.registry)
    monkeypatch.setattr(turn_narrowing, "enum_is_cache_stable", lambda: world.stable)
    return world


async def _turn(message, *, text_only=False):
    """The turn's tools, and the prompt's late line once its ranking has been collected."""
    turn_narrowing.publish_narrowed_actions(["an_earlier_turns_action"])
    atom = await short.atom_tools(message, is_super_admin=False, text_only=text_only, workspace_id=WORKSPACE)
    await short.names_the_ranked_actions(atom)
    return [tool["function"]["name"] for tool in atom.tools], turn_narrowing.narrowed_actions_prompt_line()


def test_a_question_is_still_told_its_most_relevant_actions(platform):
    tools, line = asyncio.run(_turn(QUESTION))
    assert tools == ["platform_execute"] and platform.ranked == [QUESTION]
    assert "`platform_list_tasks`, `platform_get_task`" in line


@pytest.mark.parametrize("stable", [True, False], ids=["ranked beside the turn", "the ranking is the list"])
def test_the_question_is_ranked_for_the_chats_workspace(platform, stable):
    platform.stable = stable
    asyncio.run(_turn(QUESTION))
    assert platform.ranked_for == [WORKSPACE]


def test_the_tools_do_not_wait_for_the_ranking(platform):
    async def scenario():
        slow = asyncio.Event()

        async def rank():
            await slow.wait()
            return RANKED

        platform.rank = rank
        atom = await asyncio.wait_for(
            short.atom_tools(QUESTION, is_super_admin=False, text_only=False, workspace_id=WORKSPACE), 5)
        assert atom.tools and not atom.ranking.done()       # offered while the ranking is still being made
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
    monkeypatch.setattr("modules.tools.first_class_tools.with_first_class", lambda tools: tools)
    monkeypatch.setattr(svc, "within_the_plan", lambda tools, ws, db: tools)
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


def test_the_standing_rules_and_the_recall_are_read_at_the_same_time(monkeypatch):
    """Each read ends only once the other has begun; the rules still stand first."""
    rules_begun, recall_begun = asyncio.Event(), asyncio.Event()

    async def rules(_workspace_id, **_given):
        rules_begun.set()
        await asyncio.wait_for(recall_begun.wait(), 5)
        return "THE RULES"

    async def recall(**_given):
        recall_begun.set()
        await asyncio.wait_for(rules_begun.wait(), 5)
        return NS(formatted_context="WHAT WAS SAID", memories=[{}])

    monkeypatch.setattr("modules.context.sections.memory.standing_rules_block", rules)
    block = asyncio.run(atom_prompt.atom_memory_block(
        NS(memory_manager=NS(retrieve_memories=recall)), [{"role": "user", "content": QUESTION}],
        workspace_id=WORKSPACE, agent_id=7, widget_mode=False, viewer_subject_id="user:7"))

    assert block.index("THE RULES") < block.index("WHAT WAS SAID")


def test_a_stop_waits_for_the_read_of_todays_date(monkeypatch):
    """The read is on the turn's own session, which the turn closes as soon as it has stopped."""
    begun, let_go, read = threading.Event(), threading.Event(), []

    def today_line(_db, _workspace_id):
        begun.set()
        let_go.wait(5)
        read.append("ended")
        return "TODAY"

    monkeypatch.setattr("services.todays_date.today_line", today_line)

    async def scenario():
        turn = asyncio.create_task(atom_prompt.todays_line_off_loop(object(), WORKSPACE))
        await asyncio.to_thread(begun.wait, 5)
        turn.cancel()
        await asyncio.wait([turn], timeout=0.05)
        still_waiting = not turn.done()
        let_go.set()
        with pytest.raises(asyncio.CancelledError):
            await turn
        return still_waiting, list(read)

    assert asyncio.run(scenario()) == (True, ["ended"])
