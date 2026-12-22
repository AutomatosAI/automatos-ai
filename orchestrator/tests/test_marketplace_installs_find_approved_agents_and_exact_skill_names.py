"""What Auto's Marketplace installs find.

- An agent install by reference (``package_installer._find_marketplace_agent``) finds
  approved Marketplace agents only, as the Marketplace's install route does; an agent
  waiting for review is not found.
- platform_install_skill finds a skill by its exact name first, and only then by a
  partial match, the first by name then id, so the same call picks the same skill.
- platform_install_plugin refuses a plugin_id that is not a UUID with a plain sentence.
"""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import MagicMock
from uuid import UUID

import pytest


def _marketplace_agent(db, name: str, approved: bool):
    from core.models.core import Agent

    row = Agent(name=name, agent_type="custom", description="", status="active", created_by="marketplace",
                owner_type="marketplace", owner_id="marketplace", is_approved=approved, is_featured=False)
    db.add(row)
    db.flush()
    return row


def test_an_install_by_reference_finds_an_approved_agent_only(db_session):
    from services.package_installer import _find_marketplace_agent

    word = f"tidy{uuid.uuid4().hex[:8]}"
    waiting = _marketplace_agent(db_session, f"{word} waiting", approved=False)
    approved = _marketplace_agent(db_session, f"{word} approved", approved=True)

    assert _find_marketplace_agent(db_session, waiting.name) is None
    assert _find_marketplace_agent(db_session, str(waiting.id)) is None
    assert _find_marketplace_agent(db_session, approved.name) is approved


def test_installing_an_agent_waiting_for_review_is_refused_as_not_found(db_session, seed_workspace):
    from services.package_installer import PackageInstallError, install_marketplace_agent

    waiting = _marketplace_agent(db_session, f"tidy{uuid.uuid4().hex[:8]} waiting", approved=False)

    with pytest.raises(PackageInstallError, match="Marketplace agent not found"):
        asyncio.run(install_marketplace_agent(db_session, UUID(seed_workspace()), waiting.name))


def _skills(db, *names: str) -> dict:
    """Global (Marketplace) skills, written in the order given."""
    from core.models.core import Skill

    rows = {}
    for name in names:
        rows[name] = Skill(name=name, skill_type="technical", is_active=True, workspace_id=None)
        db.add(rows[name])
        db.flush()
    return rows


def _install_skill(db, workspace_id: UUID, name: str) -> dict:
    from modules.tools.discovery.handlers_marketplace import install_skill

    return asyncio.run(install_skill(db, workspace_id, {"skill_name": name}))


def test_a_skill_is_found_by_its_exact_name_before_a_partial_match(db_session, seed_workspace):
    word = f"tidy{uuid.uuid4().hex[:8]}"
    _skills(db_session, f"a-{word}-writer", word)

    reply = _install_skill(db_session, UUID(seed_workspace()), word)
    assert reply["success"] is True and reply["skill"]["name"] == word


def test_a_partial_skill_match_picks_the_first_by_name(db_session, seed_workspace):
    word = f"tidy{uuid.uuid4().hex[:8]}"
    _skills(db_session, f"{word} zeta", f"{word} alpha")

    reply = _install_skill(db_session, UUID(seed_workspace()), word)
    assert reply["success"] is True and reply["skill"]["name"] == f"{word} alpha"


def test_a_plugin_id_that_is_not_a_uuid_is_refused_with_a_plain_sentence():
    from modules.tools.discovery.handlers_marketplace import install_plugin

    db = MagicMock()
    reply = asyncio.run(install_plugin(db, uuid.uuid4(), {"plugin_id": "not-a-plugin-id"}))
    assert reply == {"success": False, "error": "plugin_id must be a UUID"}
    db.query.return_value.filter.assert_not_called()
