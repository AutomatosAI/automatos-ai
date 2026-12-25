"""A message that asks several questions has its documents searched for two of them at a time.

They were searched one after another, each an embedding and a search, before the model was asked. What the model reads
and what the turn records stay in the order of the questions, whichever search answers first; searches that run
together never read on one session. The document search is scripted (``tests/helpers_early_lookups.py``).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from consumers.chatbot import early_lookups as el, knowledge_prefetch as kp
from tests.helpers_early_lookups import ASK, CHAT_ID, HERE, RUNTIME, THREAD, World, a_chat, search_result

QUESTIONS = ["Which word does the guide ban?", "What is the minimum order?", "Which day do we roast?"]
MESSAGE = "\n".join(f"{number}. {question}" for number, question in enumerate(QUESTIONS, start=1))


@pytest.fixture
def world(monkeypatch):
    return World().install(monkeypatch)


class _Documents:
    """The document search: the first question's answer comes last. ``fails`` names a question that breaks."""

    def __init__(self, fails=None):
        self.fails, self.running, self.most, self.cancelled = fails, 0, 0, []

    async def execute_and_format(self, *, tool_args, **_given):
        query = tool_args["query"]
        self.running += 1
        self.most = max(self.most, self.running)
        try:
            if query == self.fails:
                raise RuntimeError("the index is unreachable")
            await asyncio.sleep(0.05 if query == QUESTIONS[0] else 0.005)
            return search_result({"filename": f"{query}.md", "similarity": 0.9, "content": query})
        except asyncio.CancelledError:
            self.cancelled.append(query)
            raise
        finally:
            self.running -= 1


def _searched(world, documents, message=MESSAGE, **given):
    chat = a_chat(world)
    chat.tool_router = NS(execute_and_format=documents.execute_and_format)
    return asyncio.run(el.run_prefetch(chat, chat.db, message, RUNTIME, CHAT_ID, {}, **given))


def _files(searched):
    return [result["raw_result"]["results"][0]["filename"] for result in searched.results]


def test_two_searches_run_at_a_time_and_all_is_in_the_order_asked(world):
    documents = _Documents()
    searched = _searched(world, documents)

    assert documents.most == kp.SEARCHES_AT_ONCE == 2
    assert _files(searched) == [f"{question}.md" for question in QUESTIONS]
    assert [search["query"] for search in searched.found.searches] == QUESTIONS
    content = searched.found.message["content"]
    assert content.index("Question 1:") < content.index(f"{QUESTIONS[0]}.md") < content.index("Question 2:")


def test_searches_that_run_together_each_read_on_a_session_of_their_own(world):
    _searched(world, _Documents())
    sessions = [db for _where, db in world.filtered]
    assert [where for where, _db in world.filtered] == [THREAD] * 3
    assert len({id(db) for db in sessions}) == 3 and all(db.closed for db in sessions)


def test_one_question_is_searched_as_before_on_the_turns_session(world):
    documents = _Documents()
    _searched(world, documents, message=ASK)
    assert documents.most == 1
    assert [where for where, _db in world.filtered] == [HERE] and world.sessions == []


def test_a_search_under_way_when_another_fails_is_still_recorded(world):
    documents = _Documents(fails=QUESTIONS[1])
    searched = _searched(world, documents)
    assert searched.failed and searched.found is None
    assert _files(searched) == [f"{QUESTIONS[0]}.md"] and documents.cancelled == []


def test_a_search_that_does_not_end_soon_after_another_fails_is_stopped(world, monkeypatch):
    monkeypatch.setattr(kp, "SEARCH_FINISH_SECONDS", 0.01)
    documents = _Documents(fails=QUESTIONS[1])
    searched = _searched(world, documents)
    assert searched.failed and documents.cancelled == [QUESTIONS[0]] and documents.running == 0


@pytest.mark.parametrize("given", [{}, {"on_its_own": True, "enabled": True, "counted": 2}], ids=["in place", "early"])
def test_the_searches_run_one_at_a_time_when_the_pool_is_nearly_full(world, given):
    """In place too: that is where a turn searches when the full pool kept its early search from starting."""
    world.room = False
    documents = _Documents()
    searched = _searched(world, documents, **given)
    assert documents.most == 1 and _files(searched) == [f"{question}.md" for question in QUESTIONS]
