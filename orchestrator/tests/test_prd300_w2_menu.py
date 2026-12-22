"""PRD-300 Wave 2 (US-207): Dashboards in core's menu, a host-owned route and a page key.

* While the install has dashboards switched on (``config.DASHBOARDS_ENABLED``), the served menu holds Dashboards
  directly after Command Center, in every edition and for every caller, with the §9.4 fields written out here.
* While they are off, the menu does not hold it, in every edition: the document is core's menu as it was, so no
  shell, theme or phone is offered a page whose routes answer 404.
* ``match`` makes Dashboards the active entry on ``/dashboards`` and below it, and on no other path.
* ``/dashboards`` is a host-owned route: a theme that sets its own page there is refused (``HOST_OWNED_PAGE``),
  and the shared corpus holds the same case.
* The page manifest has the key ``dashboards`` at ``/dashboards``, listing the eleven dashboard tools that are not one tile.

DB-free, as ``tests/test_prd289_w1_menu.py``: the workspace row comes from a stand-in, the plan tiers are this
file's, and no module is visible.
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest

import config as config_module
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.models.workspaces import Workspace
from core.page_manifest import get_page, resolve_route
from services.core_menu import document
from services.themes import contract

WS = uuid.uuid4()
TIERS = {"business": {"display_name": "Business", "families": {"nl2sql": True, "team": True}}}
EDITIONS = ["saas", "local", "enterprise"]
DASHBOARDS_ENTRY = {
    "id": "dashboards", "label": "Dashboards", "short_label": "Dashboards",
    "description": "Live figures from your apps and agents", "href": "/dashboards", "icon": "gauge",
    "icon_key": "nav_dashboards", "external": False, "match": ["/dashboards"],
}
CORE_IDS = ["chat", "cmd", "assign", "deliv", "agents", "tools", "kb", "market", "team", "analytics", "admin"]
CASES = Path(__file__).resolve().parent / "fixtures" / "themes" / "cases.json"
TOOLS = ("platform_read_dashboard", "platform_list_dashboard_sources", "platform_try_dashboard_feed",
         "platform_draft_dashboard", "platform_compose_dashboard", "platform_change_dashboard",
         "platform_save_dashboard",
         "platform_update_dashboard", "platform_read_dashboard_history", "platform_restore_dashboard_version",
         "platform_refresh_dashboard", "platform_delete_dashboard")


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
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)


def _menu(monkeypatch, edition: str, on: bool, system_role: str = "super_admin") -> dict:
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", on)
    return document.build_menu(_Db(), _ctx(system_role))


def _entries(menu: dict) -> List[Dict[str, object]]:
    return [entry for section in menu["sections"] for entry in section["entries"]]


def _ids(menu: dict) -> List[str]:
    return [entry["id"] for entry in _entries(menu)]


# ── the menu ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("edition", EDITIONS)
@pytest.mark.parametrize("system_role", ["super_admin", "user"])
def test_switched_on_the_menu_holds_dashboards_directly_after_command_centre(monkeypatch, edition, system_role):
    menu = _menu(monkeypatch, edition, on=True, system_role=system_role)
    operations = menu["sections"][0]
    assert operations["id"] == "operations"
    assert [entry["id"] for entry in operations["entries"]][:3] == ["chat", "cmd", "dashboards"]
    assert operations["entries"][2] == DASHBOARDS_ENTRY
    assert _ids(menu).count("dashboards") == 1


def test_with_rooms_on_too_dashboards_still_follows_command_centre(monkeypatch):
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    ids = _ids(_menu(monkeypatch, "saas", on=True))
    assert ids[:4] == ["chat", "rooms", "cmd", "dashboards"]


@pytest.mark.parametrize("edition", EDITIONS)
def test_switched_off_the_menu_does_not_hold_dashboards(monkeypatch, edition):
    menu = _menu(monkeypatch, edition, on=False)
    assert "dashboards" not in _ids(menu)
    assert all(entry["href"] != "/dashboards" for entry in _entries(menu) + menu["footer"])


def test_switched_off_the_menu_is_cores_menu_as_it_was(monkeypatch):
    assert _ids(_menu(monkeypatch, "saas", on=False)) == CORE_IDS


def test_switched_on_only_dashboards_is_added(monkeypatch):
    on = _ids(_menu(monkeypatch, "saas", on=True))
    assert [entry_id for entry_id in on if entry_id != "dashboards"] == CORE_IDS


def _active_id(menu: dict, path: str) -> Optional[str]:
    """The entry ``path`` is under, by the rule ``match`` is read by (``tests/test_prd288_w1_menu.py``)."""
    def under(prefix: str) -> bool:
        return path == prefix or path.startswith(prefix if prefix.endswith("/") else prefix + "/")

    hits = [entry["id"] for entry in _entries(menu) + menu["footer"] if any(under(p) for p in entry["match"])]
    assert len(hits) <= 1, hits
    return hits[0] if hits else None


@pytest.mark.parametrize("path, expected", [
    ("/dashboards", "dashboards"), ("/dashboards/6f1c0d2a", "dashboards"), ("/dashboardsx", None),
    ("/command-center", "cmd"),
])
def test_dashboards_is_active_on_dashboards_and_below_it_only(monkeypatch, path, expected):
    assert _active_id(_menu(monkeypatch, "saas", on=True), path) == expected


# ── the host-owned route ──────────────────────────────────────────────────────

def test_dashboards_is_a_host_owned_route():
    assert "/dashboards" in contract.HOST_OWNED_ROUTES
    assert len(contract.HOST_OWNED_ROUTES) == len(set(contract.HOST_OWNED_ROUTES))


def test_the_shared_corpus_refuses_a_themes_own_dashboards_page():
    text = CASES.read_text(encoding="utf-8")
    assert '{ "pages": { "/dashboards": { "mode": "own" } } }, "code": "HOST_OWNED_PAGE" }' in text
    json.loads(text)


# ── the page key ──────────────────────────────────────────────────────────────

def test_the_page_manifest_has_the_dashboards_page():
    page = get_page("dashboards")
    assert page is not None
    assert (page.route, page.title) == ("/dashboards", "Dashboards")
    assert page.actions == TOOLS
    assert resolve_route("/dashboards") == "dashboards"
    assert resolve_route("/dashboards/6f1c0d2a") == "dashboards"


def test_only_the_drafting_prompt_is_for_a_manager():
    page = get_page("dashboards")
    assert [prompt.admin_only for prompt in page.quick_prompts] == [False, True]
