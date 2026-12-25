"""A chat turn ranks the platform's actions against its message once.

The tools and the prompt each rank them. ``StreamingChatService`` opens one ranking scope around the
tool load and the prompt's build, and both name the workspace by the same text, so the second reads
the first's answer. No frame is sent while the scope is open: it belongs to the turn's own context.

The turn is the real method over stand-ins; the ranking is the real one over fake vectors.
"""
from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from consumers.chatbot import service as svc
from consumers.chatbot.atom_tools import AtomTools
from consumers.chatbot.auto import Complexity
from consumers.chatbot.prompt_analyzer import get_prompt_analyzer
from consumers.chatbot.streaming import get_streaming_handler
from modules.tools.discovery import action_semantic_index as ranking
from tests.test_prd232_us003_one_rank_pass import QUERY, _make_index, _spy_compute

WS = UUID("5d1c2f9e-0000-4000-8000-000000000001")
RUNTIME = NS(agent_id=7, llm_manager=NS(config=NS(model="vendor/large")),
             metadata=NS(name="Auto", agent_type="assistant", skills=[]))


class _PromptBuilt(Exception):
    """The turn has its tools and its prompt: the rest is not this file's."""


class _World:
    """The turn's steps that rank, and those before them. ``count``: the rankings made; ``given``: what the
    short path was asked; ``scopes``: the ranking scope open as each frame was read."""

    def __init__(self):
        self._index = _make_index()
        self.count, self.given, self.scopes = _spy_compute(self._index), [], []

    async def rank(self, query, workspace_id):
        await self._index.rank_actions(query, top_k=15, exclude_admin=True, workspace_id=workspace_id)

    async def activate_agent(self, *_args, **_given):
        return RUNTIME

    async def agent_context(self, _runtime):
        return {}

    async def tools(self, _agent_id, _skill_tools, *, query, **_given):
        await self.rank(query, str(WS))
        return []

    async def short_tools(self, text, **given):
        self.given.append(given)
        await self.rank(text, given["workspace_id"])
        return AtomTools([])

    async def prompt(self, *_args, **_given):
        with ranking.rank_actions_scope():           # as the prompt's own build opens one
            await self.rank(QUERY, str(WS))          # the prompt's side strips the message
        raise _PromptBuilt


@pytest.fixture
def turn(monkeypatch):
    """Runs one turn up to its prompt and hands back the world it ran in."""
    world = _World()
    chat = svc.StreamingChatService.__new__(svc.StreamingChatService)
    chat.db, chat.workspace_id, chat.widget_mode, chat.agent_factory = object(), WS, False, world
    chat.streaming_handler, chat.prompt_analyzer = get_streaming_handler(), get_prompt_analyzer()
    for name, stand_in in (("_load_agent_context", world.agent_context), ("_get_tools", world.tools),
                           ("_prepare_messages", world.prompt), ("_persist_turn_error", lambda *_args: None)):
        monkeypatch.setattr(chat, name, stand_in)
    monkeypatch.setattr(svc, "tools_of_a_short_turn", world.short_tools)
    monkeypatch.setattr(svc, "_emit_chat_primitive", lambda *_args, **_given: None)
    stream = inspect.unwrap(svc.StreamingChatService._stream_response_with_agent_scoped)

    async def scenario(complexity):
        asked = [{"role": "user", "content": f"  {QUERY} \n"}]
        async for _frame in stream(chat, "c-1", asked, 7, 9, complexity_assessment=NS(complexity=complexity)):
            world.scopes.append(ranking._rank_scope.get())

    def run(complexity):
        asyncio.run(scenario(complexity))
        return world

    return run


def test_a_full_turn_ranks_once_for_its_tools_and_its_prompt(turn):
    assert turn(Complexity.MOLECULE).count["n"] == 1


def test_a_short_turn_is_ranked_for_the_workspace_as_text(turn):
    world = turn(Complexity.ATOM)
    assert [given["workspace_id"] for given in world.given] == [str(WS)]


def test_no_frame_is_sent_while_the_ranking_is_shared(turn):
    scopes = turn(Complexity.MOLECULE).scopes
    assert scopes and scopes == [None] * len(scopes)


def test_the_next_turn_ranks_again(turn):
    turn(Complexity.MOLECULE)
    assert turn(Complexity.MOLECULE).count["n"] == 2
