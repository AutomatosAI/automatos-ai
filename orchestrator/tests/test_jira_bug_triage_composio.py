"""Unit tests for Composio v3 Jira action contracts in JiraBugTriageRecipe."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from core.models.routing import ChannelSource, RequestEnvelope
from modules.workflows.recipes.jira_bug_triage import (
    JiraBugTriageRecipe,
    _extract_issue_fields,
    _extract_key,
    _extract_name,
    _extract_text,
)


def _make_recipe() -> JiraBugTriageRecipe:
    recipe = JiraBugTriageRecipe()
    recipe.db = MagicMock()
    recipe.workspace_id = uuid4()
    return recipe


def _make_envelope(issue_key: str = "KAN-42", **extra_metadata: Any) -> RequestEnvelope:
    metadata: Dict[str, Any] = {"issue_key": issue_key, **extra_metadata}
    return RequestEnvelope(
        source=ChannelSource.JIRA_TRIGGER,
        content=f"[{issue_key}] Sample bug",
        workspace_id=uuid4(),
        metadata=metadata,
    )


class _RecordingExecutor:
    """Stub ComposioToolExecutor recording all execute() calls."""

    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    async def execute(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(kwargs)
        if self._responses:
            return self._responses.pop(0)
        return {"success": True, "data": {}}


def test_step_read_ticket_composio_v3_flat_payload() -> None:
    recipe = _make_recipe()
    envelope = _make_envelope("KAN-42")
    executor = _RecordingExecutor(
        [
            {
                "success": True,
                "data": {
                    "summary": "Login timeout on slow connections",
                    "description": "Users see a 504 after 30s.",
                    "issue_type": {"id": "10001", "name": "Task"},
                    "priority": {"id": "2", "name": "High"},
                    "project": {"id": "10000", "key": "KAN"},
                    "reporter": {
                        "display_name": "Jane Doe",
                        "email_address": "jane@example.com",
                    },
                    "labels": ["auth", "timeout"],
                    "status": {"name": "To Do"},
                },
            }
        ]
    )

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        ticket = asyncio.run(recipe._step_read_ticket(envelope))

    assert len(executor.calls) == 1
    call = executor.calls[0]
    assert call["action"] == "JIRA_GET_ISSUE"
    assert call["params"] == {"issue_id_or_key": "KAN-42"}
    assert call["app_name"] == "JIRA"
    assert call["workspace_id"] == recipe.workspace_id

    assert ticket == {
        "key": "KAN-42",
        "summary": "Login timeout on slow connections",
        "description": "Users see a 504 after 30s.",
        "issue_type": "Task",
        "priority": "High",
        "project": "KAN",
        "reporter": "Jane Doe",
        "labels": ["auth", "timeout"],
        "status": "To Do",
    }


@pytest.mark.parametrize(
    "outer_data",
    [
        # Double-wrapped SDK v3 envelope -> flat payload
        {
            "data": {
                "summary": "Double-wrapped flat issue",
                "description": "SDK envelope around flat payload",
                "issue_type": {"id": "10001", "name": "Task"},
                "priority": {"name": "High"},
                "project": {"key": "KAN"},
                "reporter": {"display_name": "Jane Doe"},
                "labels": ["sdk-v3"],
                "status": {"name": "To Do"},
            },
            "successful": True,
            "error": None,
            "log_id": "log_abc123",
        },
        # Double-wrapped SDK v3 envelope -> response_data -> flat payload
        {
            "data": {
                "response_data": {
                    "summary": "Double-wrapped flat issue",
                    "description": "SDK envelope around flat payload",
                    "issue_type": {"name": "Task"},
                    "priority": {"name": "High"},
                    "project": {"key": "KAN"},
                    "reporter": {"display_name": "Jane Doe"},
                    "labels": ["sdk-v3"],
                    "status": {"name": "To Do"},
                }
            },
            "successful": True,
            "error": None,
        },
        # Double-wrapped SDK v3 envelope -> nested fields
        {
            "data": {
                "key": "KAN-42",
                "fields": {
                    "summary": "Double-wrapped flat issue",
                    "description": "SDK envelope around flat payload",
                    "issuetype": {"name": "Task"},
                    "priority": {"name": "High"},
                    "project": {"key": "KAN"},
                    "reporter": {"displayName": "Jane Doe"},
                    "labels": ["sdk-v3"],
                    "status": {"name": "To Do"},
                },
            },
            "successful": True,
            "error": None,
        },
        # Double-wrapped SDK v3 envelope -> response_data -> nested fields
        {
            "data": {
                "response_data": {
                    "fields": {
                        "summary": "Double-wrapped flat issue",
                        "description": "SDK envelope around flat payload",
                        "issuetype": {"name": "Task"},
                        "priority": {"name": "High"},
                        "project": {"key": "KAN"},
                        "reporter": {"displayName": "Jane Doe"},
                        "labels": ["sdk-v3"],
                        "status": {"name": "To Do"},
                    }
                }
            },
            "successful": True,
            "error": None,
        },
        # Single-key data envelope
        {
            "data": {
                "summary": "Double-wrapped flat issue",
                "description": "SDK envelope around flat payload",
                "issue_type": {"name": "Task"},
                "priority": {"name": "High"},
                "project": {"key": "KAN"},
                "reporter": {"display_name": "Jane Doe"},
                "labels": ["sdk-v3"],
                "status": {"name": "To Do"},
            }
        },
    ],
)
def test_step_read_ticket_double_wrapped_sdk_v3_envelopes(
    outer_data: Dict[str, Any],
) -> None:
    recipe = _make_recipe()
    envelope = _make_envelope("KAN-42")
    executor = _RecordingExecutor([{"success": True, "data": outer_data}])

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        ticket = asyncio.run(recipe._step_read_ticket(envelope))

    assert ticket == {
        "key": "KAN-42",
        "summary": "Double-wrapped flat issue",
        "description": "SDK envelope around flat payload",
        "issue_type": "Task",
        "priority": "High",
        "project": "KAN",
        "reporter": "Jane Doe",
        "labels": ["sdk-v3"],
        "status": "To Do",
    }


def test_step_read_ticket_double_wrapped_data_none_returns_clean_defaults() -> None:
    recipe = _make_recipe()
    envelope = _make_envelope("KAN-42", summary="Fallback summary", reporter_name="Pat Lee")
    executor = _RecordingExecutor(
        [
            {
                "success": True,
                "data": {"data": None, "successful": True, "error": None, "log_id": "log_1"},
            }
        ]
    )

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        ticket = asyncio.run(recipe._step_read_ticket(envelope))

    assert ticket == {
        "key": "KAN-42",
        "summary": "Fallback summary",
        "description": "",
        "issue_type": "",
        "priority": "",
        "project": "",
        "reporter": "Pat Lee",
        "labels": [],
        "status": "",
    }


def test_step_read_ticket_legacy_v2_nested_fields_payload() -> None:
    recipe = _make_recipe()
    envelope = _make_envelope("PROJ-99")
    executor = _RecordingExecutor(
        [
            {
                "success": True,
                "data": {
                    "key": "PROJ-99",
                    "fields": {
                        "summary": "Crash when saving empty form",
                        "description": "Unhandled KeyError in handler.",
                        "issuetype": {"name": "Bug"},
                        "priority": {"name": "Critical"},
                        "project": {"key": "PROJ"},
                        "reporter": {"displayName": "Alex Smith"},
                        "labels": ["backend"],
                        "status": {"name": "Open"},
                    },
                },
            }
        ]
    )

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        ticket = asyncio.run(recipe._step_read_ticket(envelope))

    assert executor.calls[0]["params"] == {"issue_id_or_key": "PROJ-99"}
    assert ticket == {
        "key": "PROJ-99",
        "summary": "Crash when saving empty form",
        "description": "Unhandled KeyError in handler.",
        "issue_type": "Bug",
        "priority": "Critical",
        "project": "PROJ",
        "reporter": "Alex Smith",
        "labels": ["backend"],
        "status": "Open",
    }


@pytest.mark.parametrize(
    "wrapped_data",
    [
        {
            "response_data": {
                "summary": "Wrapped flat issue",
                "description": None,
                "issue_type": {"name": "Bug"},
                "priority": {"name": "Medium"},
                "project": {"key": "OPS"},
                "reporter": {"display_name": "Sam Taylor"},
                "labels": ["ops"],
                "status": {"name": "Backlog"},
            }
        },
        {
            "response_data": {
                "fields": {
                    "summary": "Wrapped flat issue",
                    "description": None,
                    "issuetype": {"name": "Bug"},
                    "priority": {"name": "Medium"},
                    "project": {"key": "OPS"},
                    "reporter": {"displayName": "Sam Taylor"},
                    "labels": ["ops"],
                    "status": {"name": "Backlog"},
                }
            }
        },
    ],
)
def test_step_read_ticket_response_data_wrapper(wrapped_data: Dict[str, Any]) -> None:
    recipe = _make_recipe()
    envelope = _make_envelope("OPS-7", description="Fallback description")
    executor = _RecordingExecutor([{"success": True, "data": wrapped_data}])

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        ticket = asyncio.run(recipe._step_read_ticket(envelope))

    assert ticket["summary"] == "Wrapped flat issue"
    assert ticket["description"] == "Fallback description"
    assert ticket["issue_type"] == "Bug"
    assert ticket["priority"] == "Medium"
    assert ticket["project"] == "OPS"
    assert ticket["reporter"] == "Sam Taylor"
    assert ticket["labels"] == ["ops"]
    assert ticket["status"] == "Backlog"


def test_step_read_ticket_edge_cases_metadata_none_labels_and_adf_description() -> None:
    recipe = _make_recipe()
    envelope = _make_envelope(
        "KAN-77",
        summary=None,
        description=None,
        issue_type=None,
        priority=None,
        project=None,
        reporter=None,
        reporter_name="Jordan Kim",
    )
    adf_description = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": "First paragraph."}],
            },
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": "Second paragraph."}],
            },
        ],
    }
    executor = _RecordingExecutor(
        [
            {
                "success": True,
                "data": {
                    "summary": "ADF ticket",
                    "description": adf_description,
                    # Truthy dict missing 'name' must not block fallback to 'issuetype'
                    "issue_type": {"id": "10001"},
                    "issuetype": {"name": "Bug"},
                    "priority": None,
                    "project": {"key": 42},
                    "reporter": None,
                    "labels": "not-a-list",
                    "status": {"name": 999},
                },
            }
        ]
    )

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        ticket = asyncio.run(recipe._step_read_ticket(envelope))

    assert ticket == {
        "key": "KAN-77",
        "summary": "ADF ticket",
        "description": "First paragraph.\nSecond paragraph.",
        "issue_type": "Bug",
        "priority": "",
        "project": "",
        "reporter": "Jordan Kim",
        "labels": [],
        "status": "",
    }
    # Ensure _build_plan_prompt succeeds without TypeError on converted description
    prompt = recipe._build_plan_prompt(ticket, [])
    assert "First paragraph.\nSecond paragraph." in prompt


@pytest.mark.parametrize("bad_labels", [None, "bug", 123, {"a": 1}])
def test_step_read_ticket_non_list_labels_normalized(bad_labels: Any) -> None:
    recipe = _make_recipe()
    envelope = _make_envelope("KAN-12")
    executor = _RecordingExecutor(
        [{"success": True, "data": {"summary": "Issue", "labels": bad_labels}}]
    )

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        ticket = asyncio.run(recipe._step_read_ticket(envelope))

    assert ticket["labels"] == []


def test_step_read_ticket_validates_key_and_raises_on_error() -> None:
    recipe = _make_recipe()
    empty_envelope = _make_envelope("")

    with pytest.raises(ValueError, match="issue_key"):
        asyncio.run(recipe._step_read_ticket(empty_envelope))

    envelope = _make_envelope("KAN-404")
    executor = _RecordingExecutor([{"success": False, "error": "Issue does not exist"}])
    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        with pytest.raises(RuntimeError, match="JIRA_GET_ISSUE failed for KAN-404"):
            asyncio.run(recipe._step_read_ticket(envelope))


def test_extract_issue_fields_malformed_and_empty_containers() -> None:
    for non_dict in (None, [], "text", 123):
        assert _extract_issue_fields(non_dict) == {}

    assert _extract_issue_fields({"data": "not-a-dict", "successful": True}) == {}
    assert _extract_issue_fields({"data": None, "error": None}) == {}
    assert _extract_issue_fields({"response_data": None, "summary": "Top"}) == {
        "response_data": None,
        "summary": "Top",
    }
    assert _extract_issue_fields({"response_data": "invalid", "summary": "Top"}) == {
        "response_data": "invalid",
        "summary": "Top",
    }
    assert _extract_issue_fields({"fields": None, "summary": "Top"}) == {
        "fields": None,
        "summary": "Top",
    }
    assert _extract_issue_fields({"fields": "invalid", "summary": "Top"}) == {
        "fields": "invalid",
        "summary": "Top",
    }
    # Empty fields dict must not shadow sibling flat keys or response_data
    assert _extract_issue_fields({"fields": {}, "summary": "Sibling flat"}) == {
        "fields": {},
        "summary": "Sibling flat",
    }
    assert _extract_issue_fields(
        {"fields": {}, "response_data": {"summary": "Sibling response"}}
    ) == {"summary": "Sibling response"}


def test_extract_name_key_and_text_edge_cases() -> None:
    assert _extract_name({"name": "Bug"}) == "Bug"
    assert _extract_name({"display_name": "Jane Doe"}) == "Jane Doe"
    assert _extract_name({"displayName": "Alex Smith"}) == "Alex Smith"
    assert _extract_name({"name": None, "display_name": "Jane Doe"}) == "Jane Doe"
    assert _extract_name({"name": 123, "display_name": "Jane Doe"}) == "Jane Doe"
    assert _extract_name({"name": 123}) == ""
    assert _extract_name({"display_name": 456}) == ""
    assert _extract_name({"displayName": ["bad"]}) == ""
    assert _extract_name("In Progress") == "In Progress"
    assert _extract_name(123) == ""
    assert _extract_name(None) == ""
    assert _extract_name({}) == ""

    assert _extract_key({"key": "KAN"}) == "KAN"
    assert _extract_key({"key": 42}) == ""
    assert _extract_key({"key": None}) == ""
    assert _extract_key({"id": "10000"}) == ""
    assert _extract_key("KAN") == "KAN"
    assert _extract_key(42) == ""
    assert _extract_key(None) == ""

    assert _extract_text("hello") == "hello"
    assert _extract_text(None) == ""
    assert _extract_text(123) == ""
    assert _extract_text({}) == ""
    assert _extract_text({"raw": "fallback"}) == '{"raw": "fallback"}'


def test_extract_text_adf_inline_boundaries_and_hard_breaks() -> None:
    adf_doc = {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Auth", "marks": [{"type": "strong"}]},
                    {"type": "text", "text": "Service"},
                    {"type": "text", "text": " fails on retry"},
                ],
            },
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": "Step 1"},
                    {"type": "hardBreak"},
                    {"type": "text", "text": "Step 2"},
                ],
            },
        ],
    }

    assert _extract_text(adf_doc) == "AuthService fails on retry\nStep 1\nStep 2"


@pytest.mark.parametrize(
    "textless_doc",
    [
        {"type": "doc", "version": 1, "content": []},
        {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "mediaSingle",
                    "content": [
                        {
                            "type": "media",
                            "attrs": {"id": "media-123", "type": "file"},
                        }
                    ],
                }
            ],
        },
    ],
)
def test_step_read_ticket_textless_adf_doc_falls_back_to_metadata(
    textless_doc: Dict[str, Any],
) -> None:
    assert _extract_text(textless_doc) == ""

    recipe = _make_recipe()
    envelope = _make_envelope("KAN-88", description="Fallback metadata description")
    executor = _RecordingExecutor(
        [{"success": True, "data": {"summary": "Media-only ticket", "description": textless_doc}}]
    )

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        ticket = asyncio.run(recipe._step_read_ticket(envelope))

    assert ticket["description"] == "Fallback metadata description"


def test_step_update_jira_transitions_and_comments() -> None:
    recipe = _make_recipe()
    executor = _RecordingExecutor([{"success": True, "data": {}}, {"success": True, "data": {}}])

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        asyncio.run(
            recipe._step_update_jira(
                "KAN-42",
                "https://github.com/example/repo/pull/123",
                123,
            )
        )

    assert len(executor.calls) == 2

    transition_call, comment_call = executor.calls
    assert transition_call["action"] == "JIRA_TRANSITION_ISSUE"
    assert transition_call["params"] == {
        "issue_id_or_key": "KAN-42",
        "transition_id_or_name": "In Progress",
    }
    assert transition_call["app_name"] == "JIRA"

    assert comment_call["action"] == "JIRA_ADD_COMMENT"
    assert comment_call["params"]["issue_id_or_key"] == "KAN-42"
    assert "comment" in comment_call["params"]
    assert "body" not in comment_call["params"]
    assert "https://github.com/example/repo/pull/123" in comment_call["params"]["comment"]
    assert "PR #123" in comment_call["params"]["comment"]


def test_step_update_jira_transition_failure_is_non_fatal() -> None:
    recipe = _make_recipe()
    executor = _RecordingExecutor(
        [
            {"success": False, "error": "Transition 'In Progress' not available"},
            {"success": True, "data": {}},
        ]
    )

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        asyncio.run(
            recipe._step_update_jira(
                "KAN-42",
                "https://github.com/example/repo/pull/124",
                124,
            )
        )

    assert len(executor.calls) == 2
    assert executor.calls[0]["action"] == "JIRA_TRANSITION_ISSUE"
    assert executor.calls[1]["action"] == "JIRA_ADD_COMMENT"
    assert executor.calls[1]["params"]["issue_id_or_key"] == "KAN-42"
    assert "PR #124" in executor.calls[1]["params"]["comment"]


def test_post_comment_uses_composio_v3_params() -> None:
    recipe = _make_recipe()
    executor = _RecordingExecutor([{"success": True, "data": {}}])

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        asyncio.run(recipe._post_comment("KAN-42", "Root cause identified."))

    assert len(executor.calls) == 1
    assert executor.calls[0]["action"] == "JIRA_ADD_COMMENT"
    assert executor.calls[0]["params"] == {
        "issue_id_or_key": "KAN-42",
        "comment": "Root cause identified.",
    }
    assert executor.calls[0]["app_name"] == "JIRA"


def test_post_comment_skips_when_issue_key_empty() -> None:
    recipe = _make_recipe()
    executor = _RecordingExecutor([])

    with patch(
        "core.composio.tool_executor.ComposioToolExecutor",
        return_value=executor,
    ):
        asyncio.run(recipe._post_comment("", "Ignored comment"))

    assert executor.calls == []
