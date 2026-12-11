"""A Mission started outside a chat gives its planner no chat to read.

``platform_create_mission`` hands the planner the recent turns of the chat the Mission
was asked for in (the server-set origin chat). With no origin chat (an agent's, a
key's or a scheduled call) it read the workspace's latest messages, whoever's chats
they were. It now reads no chat at all then; with an origin chat it reads that chat,
as before.

Pure: the coordinator is the PRD-227 tests' stand-in, which keeps the config the run
would carry.
"""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import MagicMock

import modules.tools.discovery.handlers_missions as hm
from tests.test_prd227_narration_target_owner import _capture_tool_config

TURNS = [{"role": "user", "content": "Plan the October roast for the cafes"}]


def _create(monkeypatch, **params):
    """The config the Mission is created with, and the chats the reader was asked for."""
    captured = _capture_tool_config(monkeypatch)
    asked = []

    def reader(db, workspace_id, chat_id=None, **_):
        asked.append(chat_id)
        return list(TURNS)

    monkeypatch.setattr(hm, "_recent_chat_context", reader)
    asyncio.run(hm.create_mission(MagicMock(), uuid.uuid4(), {"goal": "Roast plan", "_created_by": "user_owner",
                                                             **params}))
    return captured["config"], asked


def test_with_no_origin_chat_no_chat_is_read(monkeypatch):
    config, asked = _create(monkeypatch)

    assert asked == []
    assert "context_messages" not in config and config.get("source") != "chat"


def test_with_an_origin_chat_that_chat_is_read(monkeypatch):
    origin = str(uuid.uuid4())

    config, asked = _create(monkeypatch, _origin_chat_id=origin)

    assert asked == [origin]
    assert (config["context_messages"], config["source"]) == (TURNS, "chat")
