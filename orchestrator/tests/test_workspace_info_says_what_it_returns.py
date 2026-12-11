"""platform_get_workspace_info's description names what its answer holds.

The description promised a member count; the answer has none (the local edition keeps no member row for its
operator, so a count there would read 0). It now names what the answer gives: the name, the plan, whether the
workspace is personal, its agent and document counts and when it was made. Auto's seeded skill says the same.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import UUID

from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery.handlers_workspace import get_workspace_info

SEED = Path(__file__).resolve().parents[1] / "core" / "seeds" / "platform-management-skill.md"
SECTION_HEAD = "### 13a. Workspace Overview"
NEXT_SECTION = "### 13b."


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


def _skill_section() -> str:
    text = SEED.read_text(encoding="utf-8")
    return text.split(SECTION_HEAD, 1)[1].split(NEXT_SECTION, 1)[0]


def test_autos_skill_says_what_the_answer_holds():
    section = _skill_section()

    assert "member" not in section.lower() and "config summary" not in section
    assert "agent and document counts" in section and "plan" in section and "personal" in section
