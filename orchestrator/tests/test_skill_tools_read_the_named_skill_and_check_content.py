"""platform_get_skill_content reads the skill it is named, and a skill is saved only once its content is checked.

* A name matches a skill's exact name (any case) before a longer name that holds it; the
  workspace's own skill comes before a shared one it has enabled, then any other, then the
  oldest row. ``%`` and ``_`` in a name are its own characters, not wildcards. Only when no
  name is exact does a part of a name find the skill, as before.
* The content checker ships with every edition: one that cannot be loaded refuses the save
  with a plain sentence, and nothing is written.
"""
from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest


@pytest.fixture
def cafe(db_session, seed_workspace):
    return NS(db=db_session, ws=UUID(seed_workspace()), tag=uuid4().hex[:8])


def _skill(cafe, name, *, own, enabled=False):
    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    skill = Skill(name=name, description="d", skill_type="cognitive", category="general", prompt_template=f"Body of {name}",
                  skill_source="workspace-user", skill_version="1.0.0", workspace_id=cafe.ws if own else None,
                  is_active=True, skill_metadata={})
    cafe.db.add(skill)
    cafe.db.flush()
    if enabled:
        cafe.db.add(WorkspaceEnabledSkill(workspace_id=cafe.ws, skill_id=skill.id))
        cafe.db.flush()
    return skill


def _read(cafe, name):
    from modules.tools.discovery.handlers_skills import get_skill_content

    return asyncio.run(get_skill_content(cafe.db, cafe.ws, {"skill_name": name}))


def test_a_name_reads_the_workspaces_own_skill_before_a_shared_skill_whose_name_holds_it(cafe):
    _skill(cafe, f"Voice {cafe.tag} Pro", own=False, enabled=True)   # the older row
    own = _skill(cafe, f"Voice {cafe.tag}", own=True)

    read = _read(cafe, f"VOICE {cafe.tag}")

    assert read["success"] is True and read["skill_id"] == own.id


def test_wildcard_characters_in_a_name_match_only_themselves(cafe):
    _skill(cafe, f"abc {cafe.tag}", own=False, enabled=True)          # the older row
    named = _skill(cafe, f"a_c {cafe.tag}", own=False, enabled=True)

    read = _read(cafe, f"A_C {cafe.tag}")

    assert read["success"] is True and read["skill_id"] == named.id


def test_a_part_of_a_name_still_finds_the_skill_when_no_name_is_exact(cafe):
    shared = _skill(cafe, f"Harbour {cafe.tag} voice guide", own=False, enabled=True)

    read = _read(cafe, f"harbour {cafe.tag}")

    assert read["success"] is True and read["skill_id"] == shared.id


def test_a_part_of_a_name_reads_a_shared_skill_the_workspace_enabled_before_one_it_did_not(cafe):
    _skill(cafe, f"Tide {cafe.tag} notes", own=False)                  # the older row, not enabled
    enabled = _skill(cafe, f"Tide {cafe.tag} guide", own=False, enabled=True)

    read = _read(cafe, f"tide {cafe.tag}")

    assert read["success"] is True and read["skill_id"] == enabled.id


def test_an_exact_name_still_wins_over_an_enabled_skill_whose_name_holds_it(cafe):
    exact = _skill(cafe, f"Pier {cafe.tag}", own=False)                # not enabled
    _skill(cafe, f"Pier {cafe.tag} guide", own=False, enabled=True)

    read = _read(cafe, f"pier {cafe.tag}")

    assert read["success"] is False and exact.name in read["error"]


def test_a_skill_whose_content_cannot_be_checked_is_not_saved(monkeypatch):
    from modules.tools.discovery.handlers_skills import SCANNER_UNAVAILABLE, create_workspace_skill

    monkeypatch.setitem(sys.modules, "core.services.plugin_security_scanner", None)  # cannot be loaded
    db = MagicMock(name="db")

    made = asyncio.run(create_workspace_skill(db, uuid4(), {"name": "Opening hours", "content": "Plain words."}))

    assert made["success"] is False and made["error"] == SCANNER_UNAVAILABLE
    db.add.assert_not_called()
    db.commit.assert_not_called()
