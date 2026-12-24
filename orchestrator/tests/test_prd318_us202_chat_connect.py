"""PRD-318 US-202 — Chat: missing/expired connection ends in a plain sentence + connect card.

* 202.2: A Composio call (read OR write) stopped on ``composio_not_connected`` or
  ``composio_sign_in_expired`` answers with a plain sentence (no raw executor text, no agent
  number, no redundant "I tried to" banner) and attaches a ``connect_app@1`` card both live
  (``turn_parts`` frame) and persisted (``Message.parts``).
* 202.3: ``ToolLoopExecutor`` records the tool outcome on its tracker BEFORE ``on_tool_result``
  can force an early stop, so ``turn_parts`` always sees the call that stopped the turn.
* Non-connect deterministic errors (e.g. ``composio_action_not_allowed``) emit no connect card.
* Edge cases: write actions (``GMAIL_SEND_EMAIL``), catalogue display name (``GOOGLEDRIVE`` ->
  ``Google Drive``), hyphenated/digit-leading slugs (``CAL-COM``, ``1PASSWORD``), quoted text
  before app name, ``action_name`` param, and stale card suppression when connected outright.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from tests.test_prd268w3_turn_parts import (  # noqa: F401 (_chat_budgets: autouse fixture)
    _chat_budgets, _live_parts, _Provider, _Router, _turn, _types,
)


def _composio_call(action: str, params=None, n: int = 1, tool_name: str = "composio_execute"):
    args = {"action": action, "params": params or {}} if tool_name == "composio_execute" else (params or {})
    return {
        "id": f"call_{n}",
        "type": "function",
        "function": {"name": tool_name, "arguments": json.dumps(args)},
    }


class _ComposioRouter(_Router):
    """Matches real ToolRouter.execute_and_format: forwards top-level ``error_type``."""

    async def execute_and_format(self, tool_name, tool_args, **kwargs):
        key = (tool_args or {}).get("action") or tool_name
        raw = self.answers[key]
        return {
            "success": raw.get("success") is True,
            "error_type": raw.get("error_type"),
            "llm_context": json.dumps(raw),
            "raw_result": raw,
        }


def test_tool_loop_records_outcome_before_forced_stop():
    """202.3: an ``on_tool_result`` returning ``force_final=True`` still leaves the outcome recorded."""
    from modules.tools.execution.tool_loop import ToolLoopExecutor, ToolPostResult

    tool_result = {
        "success": False,
        "error_type": "composio_not_connected",
        "raw_result": {
            "success": False,
            "error": "'GMAIL' is assigned to agent 323 but is not connected for this workspace. Connect it first, then retry.",
            "error_type": "composio_not_connected",
        },
    }

    async def _llm(_messages, _tools):
        raise AssertionError("LLM should not be called again after forced stop")

    async def _exec(name, args, call_id, workspace_id):
        return tool_result

    async def _post(name, args, res):
        return ToolPostResult(force_final=True, final_content="Gmail is not connected yet.")

    initial = NS(
        content="",
        tool_calls=[_composio_call("GMAIL_FETCH_EMAILS")],
        usage=None,
        finish_reason="tool_calls",
    )
    loop = ToolLoopExecutor(llm_callback=_llm, tool_callback=_exec)
    result = asyncio.run(
        loop.run(
            initial_response=initial,
            messages=[{"role": "user", "content": "Check my inbox"}],
            tools=[],
            on_tool_result=_post,
        )
    )

    assert result.forced_final is True
    assert result.response.content == "Gmail is not connected yet."
    assert len(loop.tracker.outcomes) == 1
    recorded_name, recorded_args, recorded_res = loop.tracker.outcomes[0]
    assert recorded_name == "GMAIL_FETCH_EMAILS"
    assert recorded_args == {"action": "GMAIL_FETCH_EMAILS", "params": {}}
    assert recorded_res == tool_result


@pytest.mark.parametrize(
    "action, error_type, raw_error, expected_phrase",
    [
        (
            "GMAIL_FETCH_EMAILS",
            "composio_not_connected",
            "'GMAIL' is assigned to agent 323 but is not connected for this workspace. Connect it first, then retry.",
            "Gmail is not connected in this workspace yet. Connect it below, then ask me again.",
        ),
        (
            "GMAIL_SEND_EMAIL",
            "composio_not_connected",
            "'GMAIL' is assigned to agent 323 but is not connected for this workspace. Connect it first, then retry.",
            "Gmail is not connected in this workspace yet. Connect it below, then ask me again.",
        ),
        (
            "GMAIL_SEND_EMAIL",
            "composio_sign_in_expired",
            "'GMAIL' cannot be used by agent 323: its sign-in for this workspace has expired. Reconnect it on Tools & Integrations, then retry.",
            "Your Gmail sign-in has expired. Reconnect it below, then ask me again.",
        ),
    ],
)
def test_chat_turn_read_and_write_actions_emit_plain_sentence_and_card_without_leaking_agent_id(
    action, error_type, raw_error, expected_phrase,
):
    """202.2 + 202.3: both read and write Composio calls emit a plain sentence + card with ZERO agent ID or 'I tried to' banner."""
    failure = {
        "success": False,
        "error_type": error_type,
        "error": raw_error,
        "data": None,
    }
    provider = _Provider(("", [_composio_call(action)]))
    frames, parts = _turn(provider, _ComposioRouter(**{action: failure}))

    card = {"type": "connect_app@1", "app_name": "GMAIL", "display_name": "Gmail"}
    assert _types(parts) == ["receipts", "text", "connect_app@1"]
    assert parts[-1] == card
    assert _live_parts(frames) == [[card]]

    text_part = next(p for p in parts if p.get("type") == "text")
    assert text_part["text"] == expected_phrase
    serialized_parts = json.dumps(parts)
    serialized_frames = "\n".join(frames)
    assert "agent 323" not in serialized_parts
    assert "agent 323" not in serialized_frames
    assert "I tried to" not in text_part["text"]
    assert "is assigned to agent" not in serialized_parts


def test_chat_turn_resolves_catalogue_display_name_for_concatenated_slug(monkeypatch):
    """GOOGLEDRIVE resolves to 'Google Drive' via _composio_display_name (ComposioAppCache)."""
    from consumers.chatbot.service import StreamingChatService

    monkeypatch.setattr(
        StreamingChatService,
        "_composio_display_name",
        lambda self, slug: "Google Drive" if slug == "GOOGLEDRIVE" else None,
    )
    failure = {
        "success": False,
        "error_type": "composio_not_connected",
        "error": "'GOOGLEDRIVE' is assigned to agent 7 but is not connected for this workspace.",
        "data": None,
    }
    provider = _Provider(("", [_composio_call("GOOGLEDRIVE_LIST_FILES", tool_name="GOOGLEDRIVE_LIST_FILES")]))
    frames, parts = _turn(provider, _ComposioRouter(GOOGLEDRIVE_LIST_FILES=failure))

    card = {"type": "connect_app@1", "app_name": "GOOGLEDRIVE", "display_name": "Google Drive"}
    assert parts[-1] == card
    assert _live_parts(frames) == [[card]]
    text_part = next(p for p in parts if p.get("type") == "text")
    assert text_part["text"] == "Google Drive is not connected in this workspace yet. Connect it below, then ask me again."
    assert "agent 7" not in json.dumps(parts)


def test_chat_turn_non_connect_deterministic_error_emits_no_connect_card():
    """Other deterministic errors (e.g. composio_action_not_allowed) do not emit a connect card."""
    failure = {
        "success": False,
        "error_type": "composio_action_not_allowed",
        "error": "Agent 7 does not have access to action: GMAIL_SEND_EMAIL",
    }
    provider = _Provider(("", [_composio_call("GMAIL_SEND_EMAIL")]))
    frames, parts = _turn(provider, _ComposioRouter(GMAIL_SEND_EMAIL=failure))

    assert "connect_app@1" not in _types(parts)
    assert _live_parts(frames) == []


def test_composio_connect_needed_edge_cases_and_stale_card_suppression():
    from consumers.chatbot.turn_parts import composio_connect_needed, connect_app_part, turn_parts

    # 1. Falls back to action / action_name prefix when error has no anchored executor pattern.
    res = {"success": False, "error_type": "composio_not_connected", "error": "Tool 'composio_execute' failed"}
    assert composio_connect_needed(res, {"action": "SLACK_POST_MESSAGE"}, "composio_execute") == ("SLACK", "Slack", False)
    assert composio_connect_needed(res, {"action_name": "SLACK_POST_MESSAGE"}, "composio_execute") == ("SLACK", "Slack", False)

    # 2. Never extracts a Python-repr key like 'success' from llm_context.
    repr_res = {"success": False, "error_type": "composio_not_connected", "llm_context": "{'success': False}"}
    assert composio_connect_needed(repr_res, {}, "composio_execute") is None

    # 3. Supports hyphenated and digit-leading Composio slugs matching frontend validation.
    hyphen = {"success": False, "error_type": "composio_not_connected", "app_name": "cal-com"}
    assert composio_connect_needed(hyphen) == ("CAL-COM", "Cal Com", False)
    digit = {"success": False, "error_type": "composio_not_connected", "app_name": "1password"}
    assert composio_connect_needed(digit) == ("1PASSWORD", "1Password", False)

    # 4. Rejects malformed slugs safely.
    bad = {"success": False, "error_type": "composio_not_connected", "app_name": "../admin"}
    assert composio_connect_needed(bad) is None
    assert connect_app_part("composio_execute", bad) is None

    # 5. Stale connect card is suppressed if platform_connect_app later connected the same app outright.
    tracker = NS(outcomes=[
        ("composio_execute", {"action": "GMAIL_FETCH_EMAILS"}, {
            "success": False,
            "error_type": "composio_not_connected",
            "error": "'GMAIL' is assigned to agent 7 but is not connected for this workspace.",
        }),
        ("platform_connect_app", {"app_name": "GMAIL"}, {
            "success": True,
            "app_name": "GMAIL",
            "display_name": "Gmail",
            "status": "connected",
        }),
    ])
    assert turn_parts(NS(content="Done.", reply_chips=None), tracker) == ()
