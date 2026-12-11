"""platform_get_workspace_info's description names what its answer holds.

The description promised a member count; the answer has none (the local edition keeps no member row for its
operator, so a count there would read 0). It now names what the answer gives: the name, the plan, whether the
workspace is personal, its agent and document counts and when it was made.
"""
from __future__ import annotations

import asyncio
from uuid import UUID

from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.handlers_workspace import get_workspace_info


def _description() -> str:
    return get_action_registry().get("platform_get_workspace_info").description


def test_the_description_promises_no_member_count():
    assert "member" not in _description().lower()


def test_every_count_the_description_names_is_in_the_answer(db_session, seed_workspace):
    ws = UUID(seed_workspace())

    answer = asyncio.run(get_workspace_info(db_session, ws, {}))["workspace"]

    assert "agent and document counts" in _description()
    assert (answer["agent_count"], answer["document_count"]) == (0, 0)
    assert {"name", "plan", "is_personal", "created_at"} <= set(answer)
