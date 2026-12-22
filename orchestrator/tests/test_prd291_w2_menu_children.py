"""PRD-291 Wave 2 (US-201, §4.10): sub-entries (``children``) in the menu core serves.

* Agent Management carries Roster, Org Chart and Skills, and Knowledge Base carries Documents,
  Database, CodeGraph, Knowledge Graph and Memory, in that order, each ``{id, label, href, match}``
  with the id ``<entry id>/<slug>`` and ``match`` its own address.
* No other entry carries the key: not core's others, not the footer, not a module's, with rooms on
  and with modules visible. So every entry served before this wave is served as it was. PRD-292
  Wave 1 (US-104) adds Command Centre's seven sections, so ``cmd`` carries it too
  (``tests/test_prd292_menu_command_center.py`` pins them).
* The document's schema name is unchanged: the field is additive.
* ``match`` is read by the rule the file states (``services/core_menu/entries.py``): a path is under
  a prefix when it equals it or continues past it at a ``/``, and the longest prefix wins. Each
  sub-entry sits under its entry's own ``match``, and the longest-prefix rule picks the sub-entries
  §4.10 names for its addresses.

DB-free, as ``tests/test_prd288_w1_menu.py``: the workspace row comes from a stand-in, the plan tiers
are this file's, and the visible modules are replaced where ``services.core_menu.document`` imported them.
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
from services.core_menu.entries import MenuChild, MenuEntry  # noqa: E402
from services.module_host.manifest import Page  # noqa: E402
from services.module_host.visible import VisibleModule  # noqa: E402

WS = uuid.uuid4()
TIERS = {"business": {"display_name": "Business", "families": {"nl2sql": True, "team": True}}}
WITH_CHILDREN = ("cmd", "agents", "kb")  # PRD-292 US-104: Command Centre's sections, in the served order

AGENTS_CHILDREN = [
    {"id": "agents/roster", "label": "Roster", "href": "/agents", "match": ["/agents"]},
    {"id": "agents/org-chart", "label": "Org Chart", "href": "/agents/org-chart", "match": ["/agents/org-chart"]},
    {"id": "agents/skills", "label": "Skills", "href": "/agents/skills", "match": ["/agents/skills"]},
]
KB_CHILDREN = [
    {"id": "kb/documents", "label": "Documents", "href": "/documents", "match": ["/documents"]},
    {"id": "kb/database", "label": "Database", "href": "/documents/database", "match": ["/documents/database"]},
    {"id": "kb/codegraph", "label": "CodeGraph", "href": "/documents/codegraph", "match": ["/documents/codegraph"]},
    {"id": "kb/knowledge-graph", "label": "Knowledge Graph", "href": "/documents/knowledge-graph",
     "match": ["/documents/knowledge-graph"]},
    {"id": "kb/memory", "label": "Memory", "href": "/documents/memory", "match": ["/documents/memory"]},
]


class _Db:
    """Answers ``db.get(Workspace, id)`` with a workspace on the business plan."""

    def get(self, model, workspace_id):
        assert model is Workspace
        return SimpleNamespace(id=workspace_id, plan="business")


def _ctx() -> RequestContext:
    user = UserContext(id="u-1", email="person@example.test", system_role="super_admin", clerk_user_id="clerk_1")
    return RequestContext(workspace_id=WS, user=user, auth_type="clerk")


def _module(id_: str, name: str, pages=()) -> VisibleModule:
    namespace, slug = id_.split(".")
    return VisibleModule(id=id_, name=name, description=f"{name}, for a test.", icon="box", version="0.1.0",
                         href=f"/m/{namespace}/{slug}", read_only=False, pages=tuple(pages))


MODULES = (
    _module("automatos.example", "Example"),
    _module("acme.desk", "Desk", pages=(Page("overview", "", "Overview", True),
                                        Page("incidents", "incidents", "Incidents", True))),
)


@pytest.fixture(autouse=True)
def hosted_with_rooms_and_modules(monkeypatch):
    monkeypatch.setattr(config_module, "PLAN_TIERS", TIERS)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    monkeypatch.setattr(document, "visible_modules", lambda db, ctx: MODULES)


def _menu() -> dict:
    return document.build_menu(_Db(), _ctx())


def _entries(menu: dict) -> List[Dict[str, object]]:
    return [entry for section in menu["sections"] for entry in section["entries"]] + menu["footer"]


def _entry(menu: dict, entry_id: str) -> Dict[str, object]:
    (entry,) = [entry for entry in _entries(menu) if entry["id"] == entry_id]
    return entry


# --------------------------------------------------------------------------- the two entries


def test_agent_management_carries_roster_org_chart_and_skills_in_that_order():
    assert _entry(_menu(), "agents")["children"] == AGENTS_CHILDREN


def test_knowledge_base_carries_its_five_sections_in_that_order():
    assert _entry(_menu(), "kb")["children"] == KB_CHILDREN


@pytest.mark.parametrize("entry_id, href", [("agents", "/agents"), ("kb", "/documents")])
def test_the_two_entries_keep_their_own_href_and_match(entry_id, href):
    entry = _entry(_menu(), entry_id)
    assert entry["href"] == href
    assert entry["match"] == [href]


def test_children_is_the_last_key_and_the_other_keys_are_the_9_4_fields():
    keys = list(_entry(_menu(), "agents"))
    assert keys == ["id", "label", "short_label", "description", "href", "icon", "icon_key", "external",
                    "match", "children"]


# --------------------------------------------------------------------------- nobody else


def test_no_other_entry_core_module_or_footer_carries_the_key():
    menu = _menu()
    carriers = [entry["id"] for entry in _entries(menu) if "children" in entry]
    assert carriers == list(WITH_CHILDREN)
    assert {"rooms", "acme.desk/overview", "automatos.example", "docs", "settings"} <= {
        entry["id"] for entry in _entries(menu)}


def test_an_entry_with_no_sub_entries_serves_no_children_key():
    entry = MenuEntry("x", "X", "X", None, "/x", "box", None, ("/x",))
    assert "children" not in entry.as_dict()


def test_a_sub_entry_carries_exactly_its_four_fields():
    assert MenuChild("x/y", "Y", "/x/y", ("/x/y",)).as_dict() == {
        "id": "x/y", "label": "Y", "href": "/x/y", "match": ["/x/y"]}


def test_the_schema_name_is_unchanged():
    assert _menu()["schema"] == "automatos-menu/v1"


# --------------------------------------------------------------------------- match


def _under(path: str, prefix: str) -> Optional[int]:
    """The file's rule: equal to the prefix or past it at a ``/`` (a prefix ending ``/`` covers below)."""
    if prefix.endswith("/"):
        return len(prefix) if path.startswith(prefix) else None
    return len(prefix) if path == prefix or path.startswith(prefix + "/") else None


def _active_child(entry: Dict[str, object], path: str) -> Optional[str]:
    best: Optional[str] = None
    best_length = -1
    for child in entry["children"]:
        for prefix in child["match"]:
            length = _under(path, prefix)
            if length is not None and length > best_length:
                best, best_length = child["id"], length
    return best


@pytest.mark.parametrize("entry_id", WITH_CHILDREN)
def test_each_sub_entry_is_under_its_entrys_own_match_and_active_on_its_own_address(entry_id):
    entry = _entry(_menu(), entry_id)
    for child in entry["children"]:
        assert child["id"].startswith(f"{entry_id}/")
        assert child["match"] == [child["href"]]
        assert any(_under(child["href"], prefix) is not None for prefix in entry["match"])
        assert _active_child(entry, child["href"]) == child["id"]


@pytest.mark.parametrize("path, expected", [
    ("/agents", "agents/roster"), ("/agents/new", "agents/roster"), ("/agents/12", "agents/roster"),
    ("/agents/12/model", "agents/roster"), ("/agents/org-chart", "agents/org-chart"),
    ("/agents/skills", "agents/skills"), ("/agents/skillsx", "agents/roster"),
    ("/documents", "kb/documents"), ("/documents/database", "kb/database"),
    ("/documents/codegraph", "kb/codegraph"), ("/documents/knowledge-graph", "kb/knowledge-graph"),
    ("/documents/memory", "kb/memory"),
])
def test_the_longest_prefix_picks_the_sub_entry_section_4_10_names(path, expected):
    entry = _entry(_menu(), expected.split("/")[0])
    assert _active_child(entry, path) == expected
