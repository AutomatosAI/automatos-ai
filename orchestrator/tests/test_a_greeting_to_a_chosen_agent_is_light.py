"""A greeting, a thank-you or a goodbye to an agent the owner chose takes the light path.

With no agent chosen, "hi" was already ATOM: a short prompt and none of the workspace's tools. Sent to a
chosen agent it loaded that agent's whole prompt, tools and connected apps. ``chosen_agent_lane`` now gives
it the same verdict, and nothing else: anything that asks for something, "yes" included, keeps the agent's
own tools, and so does a greeting that carries a file, a picture, a Mission or a plan, or that has a word
after it other than the agent's name ("hey status?").

DB-free: the lane reads one agent's row from a fake session.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

import services.cli_ticket_lane as cli
from api import chat
from api.chat_dispatch import chosen_agent_lane, response_headers
from api.chat_models import ChatRequest
from config import config
from consumers.chatbot.auto import Action, Complexity
from consumers.chatbot.lean_turn import PROFILE_LEAN, RUNTIME_PROFILE_KEY

CHOSEN = 23


class _Db:
    """A session that holds the chosen agent's row."""

    def __init__(self, **configuration):
        self._agent = NS(id=CHOSEN, name="Sam", is_system_agent=False, configuration=configuration)

    def query(self, model):
        return self

    def filter(self, *criteria):
        return self

    def first(self):
        return self._agent


@pytest.fixture(autouse=True)
def _a_plain_agent(monkeypatch):
    monkeypatch.setattr(cli, "is_cli_agent", lambda db, agent_id: False)
    monkeypatch.setattr(config, "LEAN_TURNS_ENABLED", True)


def _lane(said, *, more_parts=(), message=None, **request):
    """The lane the route gives ``said`` to the chosen agent."""
    body = {"parts": [{"type": "text", "text": said}, *more_parts], **(message or {})}
    return chat._turn_lane(_Db(), NS(workspace_id="ws-1"), ChatRequest(message=body, agentId=CHOSEN, **request), said)


@pytest.fixture
def chosen(monkeypatch):
    monkeypatch.setattr(chat, "_explicitly_chosen_agent", lambda db, workspace_id, agent_id: agent_id)


@pytest.mark.parametrize("said", ["hi", "Good morning!", "thank you", "Hey sam!", "good morning Sam", "thanks Sam", "bye"])
def test_a_greeting_a_thank_you_or_a_goodbye_is_the_light_path(chosen, said):
    lane = _lane(said)

    assert (lane.agent_id, lane.awaits_verdict) == (CHOSEN, False)
    assert (lane.assessment.complexity, lane.assessment.action) == (Complexity.ATOM, Action.RESPOND)
    assert lane.skip_composio is True
    assert response_headers(lane.assessment)["x-auto-complexity"] == "atom"


@pytest.mark.parametrize("said", ["yes", "ok", "hi, what is on my board?", "do it", "", "hey status?", "hello deploy",
                                  "hi inbox", "good morning report", "thanks Bob"])
def test_anything_that_may_ask_for_something_keeps_the_agents_tools(chosen, said):
    assert _lane(said).assessment is None


@pytest.mark.parametrize("sent", [
    {"more_parts": ({"type": "text", "text": "and look at this"},)},
    {"message": {"attachment_ids": ["a-1"]}},
    {"missionMode": True},
    {"planMode": True},
])
def test_a_greeting_that_carries_more_keeps_the_agents_tools(chosen, sent):
    assert _lane("hi", **sent).assessment is None


def test_a_lean_agents_greeting_keeps_its_own_light_turn():
    lane = chosen_agent_lane(_Db(**{RUNTIME_PROFILE_KEY: PROFILE_LEAN}), CHOSEN, "hi")

    assert lane.assessment is None


def test_a_session_agents_greeting_is_still_answered_in_its_terminal(monkeypatch):
    monkeypatch.setattr(cli, "is_cli_agent", lambda db, agent_id: True)

    lane = chosen_agent_lane(_Db(), CHOSEN, "hi")

    assert (lane.session_agent, lane.assessment) == (True, None)
