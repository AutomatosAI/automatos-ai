"""PRD-288 US-105 (§9.4, D19, D23): the menu document core serves.

* For a hosted system admin on a plan that shows everything, the document equals a literal:
  every field of every entry is written out here, so a change to the menu is a visible diff.
* Core decides who sees an entry: a member who is not a system admin sees no Workspace Admin, and
  sees Settings (PRD-293 §4.4); the local edition has no Team and no
  Workspace Admin; enterprise has Team and no Workspace Admin; a plan hides Team or Analytics
  only by saying false, and a plan that says nothing hides nothing. A group left empty is not sent.
* ``match`` gives the answers ``resolveActiveMenuId`` gives (``frontend/lib/studio-menu.ts``) for
  the paths its tests use, and for each of its special cases.
* A visible module's section follows core's, in the order given, with the §9.4 fields; an icon
  that is not a plain lower-case name becomes ``box``. No module visible, no module section.
* The caller's own workspace decides: one workspace's caller never gets another's plan or modules.

DB-free: the workspace row comes from a stand-in, the plan tiers are this file's, and the visible
modules (another lane's ``services.module_host.visible``) are replaced where this package imported them.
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
from services.core_menu import document, gates  # noqa: E402
from services.core_menu.gates import WorkspaceNotFound, hidden_nav_keys  # noqa: E402
from services.module_host.visible import VisibleModule  # noqa: E402

WS = uuid.uuid4()
OTHER_WS = uuid.uuid4()
TIERS = {
    "basic": {"display_name": "Basic", "families": {"nl2sql": False, "team": False}},
    "business": {"display_name": "Business", "families": {"nl2sql": True, "team": True}},
    "no_team": {"display_name": "No team", "families": {"nl2sql": True, "team": False}},
    "no_analytics": {"display_name": "No analytics", "families": {"nl2sql": False, "team": True}},
}
CORE_SECTION_IDS = ["operations", "workforce", "workspace"]


def _entry(id_: str, label: str, short: str, desc: Optional[str], href: str, icon: str,
           icon_key: Optional[str], match: List[str], external: bool = False) -> Dict[str, object]:
    return {"id": id_, "label": label, "short_label": short, "description": desc, "href": href,
            "icon": icon, "icon_key": icon_key, "external": external, "match": match}


def _with_children(entry: Dict[str, object], *children: Dict[str, object]) -> Dict[str, object]:
    """PRD-291 §4.10: an entry with sub-entries carries ``children`` after its other fields."""
    return {**entry, "children": list(children)}


def _child(id_: str, label: str, href: str) -> Dict[str, object]:
    return {"id": id_, "label": label, "href": href, "match": [href]}


EVERYTHING = {
    "schema": "automatos-menu/v1",
    "sections": [
        {"id": "operations", "label": "OPERATIONS", "module": None, "entries": [
            _entry("chat", "Chat", "Chat", "Your AI workspace", "/chat",
                   "messages-square", "nav_chat", ["/chat"]),
            _with_children(
                _entry("cmd", "Command Centre", "Command Centre", "Your AI workforce at a glance", "/command-center",
                       "layout-dashboard", "nav_activity", ["/command-center", "/activity"]),
                _child("cmd/summary", "Summary", "/command-center"),
                _child("cmd/board", "Board", "/command-center/board"),
                _child("cmd/calendar", "Calendar", "/command-center/calendar"),
                _child("cmd/activity", "Activity", "/command-center/activity"),
                _child("cmd/watchlist", "Watchlist", "/command-center/watchlist"),
                _child("cmd/questions", "Questions", "/command-center/questions"),
                _child("cmd/governance", "Governance", "/command-center/governance"),
            ),
            _entry("assign", "Assignments", "Assignments", "Plan, schedule & orchestrate", "/assignments",
                   "clipboard-list", "nav_assignments", ["/assignments", "/missions/", "/playbooks"]),
            _entry("deliv", "Deliverables", "Deliverables", "Files, code & agent output", "/deliverables",
                   "package", "nav_workspace", ["/deliverables"]),
        ]},
        {"id": "workforce", "label": "WORKFORCE", "module": None, "entries": [
            _with_children(
                _entry("agents", "Agent Management", "Agents", "Manage AI agents and skills", "/agents",
                       "bot", "nav_agents", ["/agents"]),
                _child("agents/roster", "Roster", "/agents"),
                _child("agents/org-chart", "Org Chart", "/agents/org-chart"),
                _child("agents/skills", "Skills", "/agents/skills"),
            ),
            _entry("tools", "Tools & Integrations", "Tools", "Development and utility tools", "/tools",
                   "plug-zap", "nav_tools", ["/tools"]),
            _with_children(
                _entry("kb", "Knowledge Base", "Knowledge", "Documents, databases & code", "/documents",
                       "library", "nav_knowledge", ["/documents"]),
                _child("kb/documents", "Documents", "/documents"),
                _child("kb/database", "Database", "/documents/database"),
                _child("kb/codegraph", "CodeGraph", "/documents/codegraph"),
                _child("kb/knowledge-graph", "Knowledge Graph", "/documents/knowledge-graph"),
                _child("kb/memory", "Memory", "/documents/memory"),
            ),
            _entry("market", "Marketplace", "Marketplace", "Discover agents, playbooks", "/marketplace",
                   "store", "nav_marketplace", ["/marketplace"]),
        ]},
        {"id": "workspace", "label": "WORKSPACE", "module": None, "entries": [
            _entry("team", "Team Management", "Team", "Manage workspace members", "/team",
                   "users", "nav_team", ["/team"]),
            _entry("analytics", "Analytics", "Analytics", "Performance, costs & insights", "/analytics",
                   "trending-up", "nav_analytics", ["/analytics"]),
            _entry("admin", "Workspace Admin", "Workspace Admin", "Manage all workspaces", "/admin/workspaces",
                   "building-2", "nav_admin_workspaces", ["/admin"]),
        ]},
    ],
    "footer": [
        _entry("docs", "Docs", "Docs", None, "https://docs.automatos.app", "book-open", None, [], external=True),
        _entry("settings", "Settings", "Settings", "Your profile, the workspace and the install", "/settings",
               "settings", "nav_settings", ["/settings"]),
    ],
}


class _Db:
    """Answers ``db.get(Workspace, id)`` from a plan per workspace id, and records what was asked."""

    def __init__(self, plans: Dict[uuid.UUID, Optional[str]]) -> None:
        self._plans = dict(plans)
        self.asked: List[uuid.UUID] = []

    def get(self, model, workspace_id):
        assert model is Workspace
        self.asked.append(workspace_id)
        if workspace_id not in self._plans:
            return None
        return SimpleNamespace(id=workspace_id, plan=self._plans[workspace_id])


def _ctx(system_role: str = "admin", workspace_id: uuid.UUID = WS) -> RequestContext:
    user = UserContext(id="u-1", email="person@example.test", system_role=system_role, clerk_user_id="clerk_1")
    return RequestContext(workspace_id=workspace_id, user=user, auth_type="clerk")


@pytest.fixture(autouse=True)
def tiers(monkeypatch):
    monkeypatch.setattr(config_module, "PLAN_TIERS", TIERS)


@pytest.fixture(autouse=True)
def no_modules(monkeypatch):
    monkeypatch.setattr(document, "visible_modules", lambda db, ctx: ())


def _menu(monkeypatch, edition: str, plan: Optional[str] = "business", system_role: str = "admin") -> dict:
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    return document.build_menu(_Db({WS: plan}), _ctx(system_role))


def _ids(menu: dict) -> List[str]:
    return [entry["id"] for section in menu["sections"] for entry in section["entries"]]


def _footer_ids(menu: dict) -> List[str]:
    return [entry["id"] for entry in menu["footer"]]


def _module(id_: str, name: str, icon: str = "box", read_only: bool = False) -> VisibleModule:
    namespace, slug = id_.split(".")
    return VisibleModule(id=id_, name=name, description=f"{name}, for a test.", icon=icon, version="0.1.0",
                         href=f"/m/{namespace}/{slug}", read_only=read_only)


# --------------------------------------------------------------------------- the whole document


def test_a_hosted_system_admin_on_a_plan_that_shows_everything_gets_studios_menu(monkeypatch):
    assert _menu(monkeypatch, "saas", plan="business", system_role="admin") == EVERYTHING


def test_core_serves_studios_eleven_entries_in_studios_order(monkeypatch):
    menu = _menu(monkeypatch, "saas", system_role="super_admin")
    assert _ids(menu) == ["chat", "cmd", "assign", "deliv", "agents", "tools", "kb", "market",
                          "team", "analytics", "admin"]
    assert _footer_ids(menu) == ["docs", "settings"]


# --------------------------------------------------------------------------- the gates


@pytest.mark.parametrize("edition", ["saas", "local", "enterprise"])
def test_a_member_who_is_not_a_system_admin_sees_settings_and_not_workspace_admin(monkeypatch, edition):
    """PRD-293 §4.4: every member has at least Settings' You group, so the entry is served to all."""
    menu = _menu(monkeypatch, edition, system_role="user")
    assert "admin" not in _ids(menu)
    assert _footer_ids(menu) == ["docs", "settings"]
    assert menu["footer"] == EVERYTHING["footer"]


def test_settings_carries_no_sub_entries_and_is_active_under_every_section_address(monkeypatch):
    """PRD-293 §4.4: the section list is drawn in the page, where each section has its own gate."""
    menu = _menu(monkeypatch, "saas", system_role="user")
    (settings,) = [entry for entry in menu["footer"] if entry["id"] == "settings"]
    assert "children" not in settings
    for path in ("/settings", "/settings/profile", "/settings/prompts", "/settings/cloud-sync"):
        assert _active_id(menu, path) == "settings"


def test_the_local_edition_has_no_team_and_no_workspace_admin(monkeypatch):
    """The operator is super admin; the local workspace has no plan, and still sees Analytics."""
    menu = _menu(monkeypatch, "local", plan=None, system_role="super_admin")
    workspace = [section for section in menu["sections"] if section["id"] == "workspace"]
    assert [entry["id"] for entry in workspace[0]["entries"]] == ["analytics"]
    assert _footer_ids(menu) == ["docs", "settings"]


def test_enterprise_has_team_and_no_workspace_admin(monkeypatch):
    menu = _menu(monkeypatch, "enterprise", plan=None, system_role="super_admin")
    assert _ids(menu)[-2:] == ["team", "analytics"]
    assert "admin" not in _ids(menu)
    assert _footer_ids(menu) == ["docs", "settings"]


@pytest.mark.parametrize("plan, hidden", [("no_team", "team"), ("no_analytics", "analytics")])
def test_a_hosted_plan_hides_team_or_analytics_by_saying_false(monkeypatch, plan, hidden):
    ids = _ids(_menu(monkeypatch, "saas", plan=plan))
    assert hidden not in ids
    assert {"team", "analytics", "admin"} - {hidden} <= set(ids)


@pytest.mark.parametrize("edition", ["local", "enterprise"])
def test_no_plan_hides_anything_outside_the_hosted_edition(monkeypatch, edition):
    """``basic`` hides both here, and is never read: those profiles are unrestricted."""
    ids = _ids(_menu(monkeypatch, edition, plan="basic", system_role="user"))
    assert "analytics" in ids
    assert ("team" in ids) is (edition == "enterprise")


@pytest.mark.parametrize("exposure", [{"nav": {}}, {}, {"nav": None}, {"nav": {"team": None}}])
def test_a_plan_that_says_nothing_hides_nothing(monkeypatch, exposure):
    monkeypatch.setattr(gates, "exposure_for_workspace", lambda workspace: exposure)
    ids = _ids(_menu(monkeypatch, "saas", system_role="user"))
    assert {"team", "analytics"} <= set(ids)


def test_only_an_explicit_false_hides_a_key():
    assert hidden_nav_keys({"nav": {"team": False, "analytics": True, "x": None, "y": 0}}) == frozenset({"team"})


def test_a_group_with_no_entry_left_is_not_sent(monkeypatch):
    menu = _menu(monkeypatch, "saas", plan="basic", system_role="user")
    assert [section["id"] for section in menu["sections"]] == ["operations", "workforce"]


def test_a_workspace_with_no_row_has_no_menu(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    with pytest.raises(WorkspaceNotFound):
        document.build_menu(_Db({}), _ctx())


# --------------------------------------------------------------------------- match


def _under(path: str, prefix: str) -> bool:
    """The rule ``match`` is read by: equal to the prefix, or past it at a ``/``."""
    return path == prefix or path.startswith(prefix if prefix.endswith("/") else prefix + "/")


def _active_id(menu: dict, path: str) -> Optional[str]:
    entries = [entry for section in menu["sections"] for entry in section["entries"]] + menu["footer"]
    hits = [entry["id"] for entry in entries if any(_under(path, prefix) for prefix in entry["match"])]
    assert len(hits) <= 1, hits
    return hits[0] if hits else None


@pytest.mark.parametrize("path, expected", [
    # frontend/lib/__tests__/studio-menu-consistency.test.ts and theme-sdk/__tests__/navigation.test.tsx
    ("/activity/execution/42", "cmd"), ("/command-center", "cmd"), ("/chat/123", "chat"),
    ("/missions/7", "assign"), ("/nowhere", None),
    # resolveActiveMenuId's own special cases and its prefix rule
    ("/chat", "chat"), ("/missions", None), ("/playbooks", "assign"), ("/playbooks/9", "assign"),
    ("/marketplace/agents/1", "market"), ("/admin/workspaces", "admin"), ("/admin/plugins", "admin"),
    ("/settings", "settings"), ("/settings/api-keys", "settings"), ("/deliverables/5", "deliv"),
    ("/assignments", "assign"), ("/agents/3", "agents"), ("/tools", "tools"), ("/documents/x", "kb"),
    ("/team", "team"), ("/teams", None), ("/analytics/costs", "analytics"), ("/", None),
])
def test_match_gives_the_answers_resolve_active_menu_id_gives(monkeypatch, path, expected):
    assert _active_id(_menu(monkeypatch, "saas", system_role="super_admin"), path) == expected


# --------------------------------------------------------------------------- modules


def test_a_visible_modules_section_follows_cores_with_the_9_4_fields(monkeypatch):
    modules = (_module("automatos.example", "Example"), _module("acme.ledger", "Ledger", icon="Bad Icon!",
                                                                 read_only=True))
    monkeypatch.setattr(document, "visible_modules", lambda db, ctx: modules)
    menu = _menu(monkeypatch, "saas")

    assert [section["id"] for section in menu["sections"]] == CORE_SECTION_IDS + ["automatos.example",
                                                                                  "acme.ledger"]
    assert menu["sections"][3] == {
        "id": "automatos.example", "label": "EXAMPLE",
        "module": {"id": "automatos.example", "name": "Example", "version": "0.1.0", "read_only": False},
        "entries": [_entry("automatos.example", "Example", "Example", "Example, for a test.",
                           "/m/automatos/example", "box", None, ["/m/automatos/example"])],
    }
    assert menu["sections"][4]["label"] == "LEDGER"
    assert menu["sections"][4]["module"]["read_only"] is True
    assert menu["sections"][4]["entries"][0]["icon"] == "box"
    assert menu["footer"] == EVERYTHING["footer"]


@pytest.mark.parametrize("icon, served", [
    ("chart-line", "chart-line"), ("building-2", "building-2"), ("x", "x"),
    ("Users", "box"), ("9lives", "box"), ("-dash", "box"), ("a b", "box"), ("", "box"),
    ("<svg onload=x>", "box"), ("chart_line", "box"), ("chart-line\n", "box"),
])
def test_an_unusual_module_icon_becomes_box(icon, served):
    assert document.module_icon(icon) == served


def test_no_module_section_when_none_is_visible(monkeypatch):
    menu = _menu(monkeypatch, "saas")
    assert [section["id"] for section in menu["sections"]] == CORE_SECTION_IDS
    assert all(section["module"] is None for section in menu["sections"])


# --------------------------------------------------------------------------- the caller's own workspace


def test_one_workspaces_caller_never_gets_anothers_plan_or_modules(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    by_workspace = {WS: (_module("acme.ours", "Ours"),), OTHER_WS: (_module("acme.theirs", "Theirs"),)}
    seen = []

    def visible(db, ctx):
        seen.append(ctx.workspace_id)
        return by_workspace[ctx.workspace_id]

    monkeypatch.setattr(document, "visible_modules", visible)
    db = _Db({WS: "no_team", OTHER_WS: "business"})

    ours = document.build_menu(db, _ctx(workspace_id=WS))
    theirs = document.build_menu(db, _ctx(workspace_id=OTHER_WS))

    assert "team" not in _ids(ours) and "team" in _ids(theirs)
    assert [s["id"] for s in ours["sections"]][-1] == "acme.ours"
    assert "acme.theirs" not in [s["id"] for s in ours["sections"]]
    assert [s["id"] for s in theirs["sections"]][-1] == "acme.theirs"
    assert db.asked == [WS, OTHER_WS] and seen == [WS, OTHER_WS]
