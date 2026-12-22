"""PRD-289 Wave 1 (US-108): Rooms in the menu core serves (PRD-288 §9.4).

* While the install has rooms switched on (``config.ROOMS_ENABLED``), the served menu holds Rooms
  directly after Chat, in every edition and for every caller, with the §9.4 fields written out here.
* While rooms are off, the menu does not hold it at all, in every edition: the document is core's
  menu as it was, so no shell, theme or phone is offered a page whose routes answer 404.
* ``match`` makes Rooms the active entry on ``/rooms`` and below it, and on no other path.

DB-free, as ``tests/test_prd288_w1_menu.py``: the workspace row comes from a stand-in, the plan tiers
are this file's, and no module is visible.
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

WS = uuid.uuid4()
TIERS = {"business": {"display_name": "Business", "families": {"nl2sql": True, "team": True}}}
EDITIONS = ["saas", "local", "enterprise"]
ROOMS_ENTRY = {
    "id": "rooms", "label": "Rooms", "short_label": "Rooms", "description": "People and agents, together",
    "href": "/rooms", "icon": "hash", "icon_key": "nav_rooms", "external": False, "match": ["/rooms"],
}
CORE_IDS = ["chat", "cmd", "assign", "deliv", "agents", "tools", "kb", "market", "team", "analytics", "admin"]


class _Db:
    """Answers ``db.get(Workspace, id)`` with a workspace on the business plan."""

    def get(self, model, workspace_id):
        assert model is Workspace
        return SimpleNamespace(id=workspace_id, plan="business")


def _ctx(system_role: str) -> RequestContext:
    user = UserContext(id="u-1", email="person@example.test", system_role=system_role, clerk_user_id="clerk_1")
    return RequestContext(workspace_id=WS, user=user, auth_type="clerk")


@pytest.fixture(autouse=True)
def tiers_and_no_modules(monkeypatch):
    monkeypatch.setattr(config_module, "PLAN_TIERS", TIERS)
    monkeypatch.setattr(document, "visible_modules", lambda db, ctx: ())


def _menu(monkeypatch, edition: str, rooms: bool, system_role: str = "super_admin") -> dict:
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "ROOMS_ENABLED", rooms)
    return document.build_menu(_Db(), _ctx(system_role))


def _entries(menu: dict) -> List[Dict[str, object]]:
    return [entry for section in menu["sections"] for entry in section["entries"]]


def _ids(menu: dict) -> List[str]:
    return [entry["id"] for entry in _entries(menu)]


@pytest.mark.parametrize("edition", EDITIONS)
@pytest.mark.parametrize("system_role", ["super_admin", "user"])
def test_with_rooms_on_the_menu_holds_rooms_directly_after_chat(monkeypatch, edition, system_role):
    menu = _menu(monkeypatch, edition, rooms=True, system_role=system_role)
    operations = menu["sections"][0]
    assert operations["id"] == "operations"
    assert [entry["id"] for entry in operations["entries"]][:3] == ["chat", "rooms", "cmd"]
    assert operations["entries"][1] == ROOMS_ENTRY
    assert _ids(menu).count("rooms") == 1


@pytest.mark.parametrize("edition", EDITIONS)
def test_with_rooms_off_the_menu_does_not_hold_rooms(monkeypatch, edition):
    menu = _menu(monkeypatch, edition, rooms=False)
    assert "rooms" not in _ids(menu)
    assert all(entry["href"] != "/rooms" for entry in _entries(menu) + menu["footer"])


def test_with_rooms_off_the_menu_is_cores_menu_as_it_was(monkeypatch):
    assert _ids(_menu(monkeypatch, "saas", rooms=False)) == CORE_IDS


def test_with_rooms_on_only_rooms_is_added(monkeypatch):
    on = _ids(_menu(monkeypatch, "saas", rooms=True))
    assert [entry_id for entry_id in on if entry_id != "rooms"] == CORE_IDS


def _active_id(menu: dict, path: str) -> Optional[str]:
    """The entry ``path`` is under, by the rule ``match`` is read by (``tests/test_prd288_w1_menu.py``)."""
    def under(prefix: str) -> bool:
        return path == prefix or path.startswith(prefix if prefix.endswith("/") else prefix + "/")

    hits = [entry["id"] for entry in _entries(menu) + menu["footer"] if any(under(p) for p in entry["match"])]
    assert len(hits) <= 1, hits
    return hits[0] if hits else None


@pytest.mark.parametrize("path, expected", [
    ("/rooms", "rooms"), ("/rooms/42", "rooms"), ("/roomsx", None), ("/chat", "chat"), ("/chat/7", "chat"),
])
def test_rooms_is_active_on_rooms_and_below_it_only(monkeypatch, path, expected):
    assert _active_id(_menu(monkeypatch, "saas", rooms=True), path) == expected
