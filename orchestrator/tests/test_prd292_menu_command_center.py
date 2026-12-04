"""PRD-292 Wave 1 (US-104, §4.3): Command Centre's seven sections in the menu core serves.

* Command Centre (``cmd``) carries Summary, Board, Calendar, Activity, Watchlist, Questions and
  Governance, in that order, each ``{id, label, href, match}`` with the id ``cmd/<slug>`` and
  ``match`` its own address: Summary at ``/command-center``, the others at ``/command-center/<slug>``.
* The entry keeps its own ``href`` and ``match`` (``/command-center``, ``/activity``).
* A sub-entry has no gate of its own: every edition and every role that sees the entry is served
  the same seven.
* ``match`` is read by the rule ``services/core_menu/entries.py`` states (equal to a prefix, or past
  it at a ``/``; the longest prefix wins), which ``frontend/lib/menu/active.ts`` implements: the entry
  is Command Centre for every section's address, ``/command-center`` and an unknown section mark
  Summary, and ``/command-center/board`` marks Board. ``/activity`` belongs to the entry and to no
  section.

DB-free, as ``tests/test_prd291_w2_menu_children.py``: the workspace row comes from a stand-in, the
plan tiers are this file's, and no module is visible.
"""
from __future__ import annotations

import os
import uuid
from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

import config as config_module  # noqa: E402
from config import config  # noqa: E402
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.models.workspaces import Workspace  # noqa: E402
from services.core_menu import document  # noqa: E402
from services.core_menu.entries import CMD_CHILDREN  # noqa: E402

WS = uuid.uuid4()
TIERS = {"business": {"display_name": "Business", "families": {"nl2sql": True, "team": True}}}

SECTIONS = [
    ("cmd/summary", "Summary", "/command-center"),
    ("cmd/board", "Board", "/command-center/board"),
    ("cmd/calendar", "Calendar", "/command-center/calendar"),
    ("cmd/activity", "Activity", "/command-center/activity"),
    ("cmd/watchlist", "Watchlist", "/command-center/watchlist"),
    ("cmd/questions", "Questions", "/command-center/questions"),
    ("cmd/governance", "Governance", "/command-center/governance"),
]
SERVED_CHILDREN = [{"id": id_, "label": label, "href": href, "match": [href]} for id_, label, href in SECTIONS]


class _Db:
    """Answers ``db.get(Workspace, id)`` with a workspace on the business plan."""

    def get(self, model, workspace_id):
        assert model is Workspace
        return SimpleNamespace(id=workspace_id, plan="business")


def _ctx(system_role: str) -> RequestContext:
    user = UserContext(id="u-1", email="person@example.test", system_role=system_role, clerk_user_id="clerk_1")
    return RequestContext(workspace_id=WS, user=user, auth_type="clerk")


@pytest.fixture(autouse=True)
def hosted_without_modules(monkeypatch):
    monkeypatch.setattr(config_module, "PLAN_TIERS", TIERS)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(document, "visible_modules", lambda db, ctx: ())


def _menu(system_role: str = "super_admin") -> dict:
    return document.build_menu(_Db(), _ctx(system_role))


def _entries(menu: dict) -> List[Dict[str, object]]:
    return [entry for section in menu["sections"] for entry in section["entries"]] + menu["footer"]


def _cmd(menu: dict) -> Dict[str, object]:
    (entry,) = [entry for entry in _entries(menu) if entry["id"] == "cmd"]
    return entry


# --------------------------------------------------------------------------- the seven sections


def test_command_centre_carries_its_seven_sections_in_order():
    assert _cmd(_menu())["children"] == SERVED_CHILDREN


def test_the_served_sections_are_the_entries_module_constant():
    assert [child.as_dict() for child in CMD_CHILDREN] == SERVED_CHILDREN


def test_the_entry_keeps_its_own_href_and_match():
    entry = _cmd(_menu())
    assert entry["href"] == "/command-center"
    assert entry["match"] == ["/command-center", "/activity"]
    assert list(entry)[-1] == "children"


@pytest.mark.parametrize("edition", ["saas", "local", "enterprise"])
@pytest.mark.parametrize("system_role", ["super_admin", "user"])
def test_every_edition_and_role_that_sees_the_entry_gets_the_same_seven(monkeypatch, edition, system_role):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    assert _cmd(_menu(system_role))["children"] == SERVED_CHILDREN


# --------------------------------------------------------------------------- match


def _under(path: str, prefix: str) -> Optional[int]:
    """The file's rule: equal to the prefix or past it at a ``/`` (a prefix ending ``/`` covers below)."""
    if prefix.endswith("/"):
        return len(prefix) if path.startswith(prefix) else None
    return len(prefix) if path == prefix or path.startswith(prefix + "/") else None


def _longest(items: List[Dict[str, object]], path: str) -> Optional[str]:
    """The id of the item whose ``match`` holds the longest prefix of ``path``, or None."""
    best: Optional[str] = None
    best_length = -1
    for item in items:
        for prefix in item["match"]:
            length = _under(path, prefix)
            if length is not None and length > best_length:
                best, best_length = item["id"], length
    return best


@pytest.mark.parametrize("child_id, label, href", SECTIONS)
def test_each_section_is_under_the_entrys_match_and_active_on_its_own_address(child_id, label, href):
    menu = _menu()
    assert _longest(_entries(menu), href) == "cmd"
    assert _longest(_cmd(menu)["children"], href) == child_id


@pytest.mark.parametrize("path, expected", [
    ("/command-center", "cmd/summary"),
    ("/command-center/board", "cmd/board"),
    ("/command-center/questions", "cmd/questions"),
    ("/command-center/nowhere", "cmd/summary"),
    ("/command-center/boards", "cmd/summary"),
    ("/activity", None),
    ("/activity/execution/42", None),
])
def test_the_longest_prefix_makes_command_center_summary_and_its_board_board(path, expected):
    menu = _menu()
    assert _longest(_entries(menu), path) == "cmd"
    assert _longest(_cmd(menu)["children"], path) == expected
