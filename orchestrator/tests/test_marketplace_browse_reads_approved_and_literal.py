"""Auto's Marketplace browse tools: what they list and how they search.

- platform_browse_marketplace_agents lists approved Marketplace agents only, as the
  Marketplace page lists them for a member; an agent waiting for review is not listed.
- A search word is matched as written: its ``%`` and ``_`` are not wildcards.
- A failed read of what the workspace already has (enabled plugins and skills, installed
  agents) is answered as a failure, never as "nothing is enabled here".
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from sqlalchemy.exc import OperationalError


@pytest.fixture
def catalogue(db_session, seed_workspace):
    """Three active Marketplace agents sharing one made-up word: approved, waiting, and one for the search."""
    from core.models.core import Agent

    word = f"tidy{uuid.uuid4().hex[:8]}"

    def agent(name: str, approved: bool) -> Agent:
        return Agent(name=name, agent_type="custom", description="", status="active", created_by="marketplace",
                     owner_type="marketplace", owner_id="marketplace", is_approved=approved, is_featured=False)

    approved, waiting, plain = agent(f"{word} approved", True), agent(f"{word} waiting", False), agent(f"{word}-axb", True)
    db_session.add_all([approved, waiting, plain])
    db_session.flush()
    return NS(db=db_session, ws=UUID(seed_workspace()), word=word)


def _browse(catalogue, search: str):
    from modules.tools.discovery.handlers_marketplace import browse_marketplace_agents

    return asyncio.run(browse_marketplace_agents(catalogue.db, catalogue.ws, {"search": search}))


def test_browse_lists_approved_marketplace_agents_only(catalogue):
    reply = _browse(catalogue, catalogue.word)

    assert reply["success"] is True
    assert sorted(a["name"] for a in reply["agents"]) == sorted([f"{catalogue.word} approved", f"{catalogue.word}-axb"])


def test_an_underscore_in_a_search_word_is_matched_as_written(catalogue):
    reply = _browse(catalogue, f"{catalogue.word}-a_b")

    assert reply["success"] is True and reply["agents"] == []


class _FailingReadSession:
    """A session whose catalogue reads come back empty and whose column reads fail."""

    def query(self, what):
        if not isinstance(what, type):
            raise OperationalError("SELECT", {}, Exception("the database went away"))
        rows = MagicMock()
        rows.filter.return_value = rows
        rows.order_by.return_value = rows
        rows.limit.return_value = rows
        rows.all.return_value = []
        return rows


@pytest.mark.parametrize("browse_name", [
    "browse_marketplace_plugins", "browse_marketplace_agents", "browse_marketplace_skills",
])
def test_a_failed_read_of_what_the_workspace_has_is_a_failure(browse_name):
    from modules.tools.discovery import handlers_marketplace

    browse = getattr(handlers_marketplace, browse_name)
    reply = asyncio.run(browse(_FailingReadSession(), uuid.uuid4(), {}))

    assert reply["success"] is False
    assert reply["error"] == handlers_marketplace.ENABLED_READ_FAILED
