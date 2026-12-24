"""The memories a turn says it used are the ones about the person.

The count was every "- " line of the memory block, so the day's log and what the documents hold were counted too. Now
only the lines under the person's heading are. No database.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

from consumers.chatbot.smart_orchestrator import SmartChatOrchestrator

BLOCK = """## What You Know About This User

- Prefers short answers
- Roasts on Tuesdays

## Session Context

- asked about the price list

## Recent Activity

- 09:12 filed a ticket

## What You Can Look Up
- 14 documents"""


def _result(**context):
    orchestrator = SmartChatOrchestrator.__new__(SmartChatOrchestrator)
    orchestrator.state = NS(user_name="Sam")
    return orchestrator._build_compat_memory_result(NS(**{"memory_context": BLOCK, "user_name": None, **context}))


def test_the_log_the_session_and_the_documents_are_not_memories():
    result = _result()
    assert [memory["memory"] for memory in result.memories] == ["Prefers short answers", "Roasts on Tuesdays"]
    assert result.formatted_context == BLOCK and result.user_context.name == "Sam"


def test_a_turn_without_memory_has_none():
    assert _result(memory_context=None).memories == []
