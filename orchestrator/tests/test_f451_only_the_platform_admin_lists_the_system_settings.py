"""Only the platform super admin lists the install's system settings.

``platform_list_system_settings`` reads ``system_settings`` rows: the install's own
configuration, not a workspace's. It sits in the same tier as its sibling
``platform_update_system_setting`` (the PRD-143 super-admin gate, ``super_admin_only=True``).
The local edition's operator is the super admin (core/auth/hybrid.py), and the chat writes
that role into the caller context (consumers/chatbot/service.py build_tool_caller_context),
so the operator still lists them there.

These run the REAL registry and the real executor gates with the handler stubbed, in the
idiom of tests/test_prd143_su_executor_gate.py and tests/test_f450_*.py.
"""
from __future__ import annotations

import os
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from consumers.chatbot.service import build_tool_caller_context  # noqa: E402
from modules.tools.discovery import get_action_registry  # noqa: E402
from modules.tools.discovery.platform_executor import PlatformActionExecutor  # noqa: E402

pytestmark = pytest.mark.asyncio

ACTION = "platform_list_system_settings"
LISTED = {"success": True, "settings": [], "count": 0}
# A hosted workspace owner or member: a workspace role, never the system role.
WORKSPACE_OWNER = {"user_id": "user_clerk_owner", "workspace_role": "owner"}
MEMBER = {"user_id": "user_clerk_member", "workspace_role": "member"}
PLATFORM_ADMIN = {"user_id": "user_clerk_platform", "system_role": "super_admin"}


def _local_operator_context() -> dict:
    """What the chat threads for the local edition's operator (no Clerk id, super admin)."""
    return build_tool_caller_context(
        user_query="list the settings", conversation_id=None, turn_id=None, driving_clerk=None,
        prior_action=None, system_role="super_admin",
    )


async def _run(caller_context):
    executor = PlatformActionExecutor(MagicMock(), uuid.uuid4())
    handler = AsyncMock(return_value=dict(LISTED))
    executor._handlers[ACTION] = handler
    with patch.object(PlatformActionExecutor, "_full_autonomy", return_value=False), \
            patch("core.security.rate_limiter.check_rate_limit", new=AsyncMock(return_value=None)):
        reply = await executor.execute(ACTION, {}, dict(caller_context))
    return reply, handler


def test_the_listing_is_in_the_super_admin_tier():
    action = get_action_registry().get(ACTION)
    assert action.super_admin_only is True
    assert action.admin_only is False


@pytest.mark.parametrize("caller", [WORKSPACE_OWNER, MEMBER])
async def test_a_caller_who_is_not_the_platform_admin_lists_nothing(caller):
    reply, handler = await _run(caller)
    assert reply["success"] is False and reply.get("permission_denied") is True
    assert "super admin" in reply["error"]
    handler.assert_not_awaited()


async def test_the_platform_admin_lists_the_settings():
    reply, handler = await _run(PLATFORM_ADMIN)
    assert reply["success"] is True, reply
    handler.assert_awaited_once()


async def test_the_local_editions_owner_still_lists_the_settings():
    context = _local_operator_context()
    assert context["system_role"] == "super_admin"
    reply, handler = await _run(context)
    assert reply["success"] is True, reply
    handler.assert_awaited_once()
