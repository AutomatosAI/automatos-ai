"""EXP-016 (IDEA-023 Wave 2) spike tests: per-tool 3-state MCP policy, org->workspace inheritance, and audit events."""
from __future__ import annotations

import pytest

from services.mcp_server.tool_policy import (
    ALLOW,
    DENY,
    REQUIRE_APPROVAL,
    build_mcp_audit_event,
    evaluate_tool_policy,
    filter_offered_tools,
    normalize_mcp_client,
)


def test_most_restrictive_org_to_workspace_inheritance_cannot_be_loosened():
    org = {"platform_delete_task": DENY, "workspace_write_file": REQUIRE_APPROVAL}
    ws = {"platform_delete_task": ALLOW, "workspace_write_file": ALLOW, "platform_create_task": REQUIRE_APPROVAL}

    # Workspace 'allow' CANNOT override org 'deny' or org 'require_approval'!
    d_del = evaluate_tool_policy("platform_delete_task", org_policy=org, workspace_policy=ws)
    assert (d_del.state, d_del.source) == (DENY, "org")

    d_write = evaluate_tool_policy("workspace_write_file", org_policy=org, workspace_policy=ws)
    assert (d_write.state, d_write.source) == (REQUIRE_APPROVAL, "org")

    # Workspace MAY tighten an org-allowed tool to require_approval.
    d_create = evaluate_tool_policy("platform_create_task", org_policy=org, workspace_policy=ws)
    assert (d_create.state, d_create.source) == (REQUIRE_APPROVAL, "workspace")

    with pytest.raises(ValueError, match="Invalid MCP tool policy state"):
        evaluate_tool_policy("platform_create_task", org_policy={"platform_create_task": "yolo"})


def test_filter_offered_tools_omits_denied_and_marks_server_approval():
    tools = [
        {"name": "platform_list_tasks", "annotations": {"readOnlyHint": True}},
        {"name": "workspace_write_file", "annotations": {"readOnlyHint": False}},
        {"name": "platform_delete_task", "annotations": {"destructiveHint": True}},
    ]
    visible = filter_offered_tools(
        tools,
        org_policy={"platform_delete_task": DENY, "workspace_write_file": REQUIRE_APPROVAL},
    )
    assert [t["name"] for t in visible] == ["platform_list_tasks", "workspace_write_file"]
    assert visible[1]["annotations"]["serverApprovalRequired"] is True


def test_client_normalization_and_audit_event_shape():
    assert normalize_mcp_client("cli/0.1.0") == "automatos-cli"
    assert normalize_mcp_client(None, "Claude-Code/2.1") == "claude-code"
    assert normalize_mcp_client("Cursor/1.4") == "cursor"
    assert normalize_mcp_client("codex-cli/0.5") == "codex"
    assert normalize_mcp_client("hermes-agent/1.0") == "hermes"
    assert normalize_mcp_client("openclaw/2026.6") == "openclaw"
    assert normalize_mcp_client("custom-bot/1.0") == "unknown"

    decision = evaluate_tool_policy("workspace_write_file", org_policy={"workspace_write_file": REQUIRE_APPROVAL})
    evt = build_mcp_audit_event(
        workspace_id="ws-payments",
        principal="sdk:42",
        tool_name="workspace_write_file",
        decision=decision,
        client_header="cli/0.1.0",
        argument_bytes=1204,
        outcome="held_for_approval",
    )
    assert evt == {
        "event_type": "mcp.tool_call",
        "workspace_id": "ws-payments",
        "principal": "sdk:42",
        "client_type": "automatos-cli",
        "tool_name": "workspace_write_file",
        "policy_state": "require_approval",
        "policy_source": "org",
        "argument_bytes": 1204,
        "outcome": "held_for_approval",
    }
