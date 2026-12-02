"""PRD-288 W2 (§10.4, D23) — a module's built-in pages in the menu.

* A module's section has one entry for each page whose ``menu`` is true, in the manifest's order: id
  ``<module id>/<page id>``, the page's label (and short label), no description, the page's href, the module's icon,
  no ``icon_key``, not external, and ``match`` the href alone.
* A module whose pages are none of them in the menu keeps the one entry it had in Wave 1, and so does a data-only
  module: that section equals the literal ``test_prd288_w1_menu`` holds. A module whose own page (the empty path)
  is not in the menu and another page is gets exactly one entry, for the other page.
* The served ``match`` lists, read as ``frontend/lib/menu/active.ts`` reads them (a prefix covers itself and the paths
  under it at a ``/``; the longest match wins), make the module's own page active on its own path and on any path
  under it that no other page claims, and a page under it active on its own path and below.
* ``VisibleModule`` carries the module's pages, less those of a part left out (``visible.shown_pages``).

DB-free, as ``test_prd288_w1_menu.py`` is: the workspace row comes from a stand-in and the visible modules are
replaced where ``services.core_menu.document`` imported them.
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
from services.module_host import visible  # noqa: E402
from services.module_host.manifest import Page, parse_manifest  # noqa: E402
from services.module_host.visible import VisibleModule  # noqa: E402
from tests import helpers_prd288_w1_modules as h  # noqa: E402

WS = uuid.uuid4()
TIERS = {"business": {"display_name": "Business", "families": {"nl2sql": True, "team": True}}}
CORE_SECTION_IDS = ["operations", "workforce", "workspace"]

OVERVIEW = Page("overview", "", "Overview", True)
INCIDENTS = Page("incidents", "incidents", "Incidents", True)
TEAM = Page("team", "settings/team", "Team", False)


def _entry(id_: str, label: str, short: str, desc: Optional[str], href: str, icon: str,
           icon_key: Optional[str], match: List[str], external: bool = False) -> Dict[str, object]:
    return {"id": id_, "label": label, "short_label": short, "description": desc, "href": href,
            "icon": icon, "icon_key": icon_key, "external": external, "match": match}


class _Db:
    """Answers ``db.get(Workspace, id)`` with a workspace on the business plan."""

    def get(self, model, workspace_id):
        assert model is Workspace
        return SimpleNamespace(id=workspace_id, plan="business")


def _ctx() -> RequestContext:
    user = UserContext(id="u-1", email="person@example.test", system_role="admin", clerk_user_id="clerk_1")
    return RequestContext(workspace_id=WS, user=user, auth_type="clerk")


def _module(id_: str, name: str, pages=(), icon: str = "box") -> VisibleModule:
    namespace, slug = id_.split(".")
    return VisibleModule(id=id_, name=name, description=f"{name}, for a test.", icon=icon, version="0.1.0",
                         href=f"/m/{namespace}/{slug}", read_only=False, pages=tuple(pages))


@pytest.fixture(autouse=True)
def hosted(monkeypatch):
    monkeypatch.setattr(config_module, "PLAN_TIERS", TIERS)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")


def _menu(monkeypatch, *modules: VisibleModule) -> dict:
    monkeypatch.setattr(document, "visible_modules", lambda db, ctx: modules)
    return document.build_menu(_Db(), _ctx())


def _section(menu: dict, section_id: str) -> dict:
    (section,) = [section for section in menu["sections"] if section["id"] == section_id]
    return section


# --------------------------------------------------------------------------- the entries


def test_a_module_with_two_menu_pages_and_one_not_gets_an_entry_for_each_menu_page(monkeypatch):
    module = _module("acme.desk", "Desk", pages=(OVERVIEW, INCIDENTS, TEAM), icon="life-buoy")

    section = _section(_menu(monkeypatch, module), "acme.desk")

    assert section == {
        "id": "acme.desk", "label": "DESK",
        "module": {"id": "acme.desk", "name": "Desk", "version": "0.1.0", "read_only": False},
        "entries": [
            _entry("acme.desk/overview", "Overview", "Overview", None, "/m/acme/desk", "life-buoy", None,
                   ["/m/acme/desk"]),
            _entry("acme.desk/incidents", "Incidents", "Incidents", None, "/m/acme/desk/incidents", "life-buoy",
                   None, ["/m/acme/desk/incidents"]),
        ],
    }


def test_the_manifests_order_is_the_menus_order_and_an_unusual_icon_is_box():
    module = _module("acme.desk", "Desk", pages=(Page("team", "settings/team", "Team", True), INCIDENTS, OVERVIEW),
                     icon="Bad Icon!")
    entries = document.module_entries(module)
    assert [entry["id"] for entry in entries] == ["acme.desk/team", "acme.desk/incidents", "acme.desk/overview"]
    assert [entry["href"] for entry in entries] == ["/m/acme/desk/settings/team", "/m/acme/desk/incidents",
                                                    "/m/acme/desk"]
    assert all(entry["icon"] == "box" for entry in entries)


WAVE_1_SECTION = {
    "id": "automatos.example", "label": "EXAMPLE",
    "module": {"id": "automatos.example", "name": "Example", "version": "0.1.0", "read_only": False},
    "entries": [_entry("automatos.example", "Example", "Example", "Example, for a test.",
                       "/m/automatos/example", "box", None, ["/m/automatos/example"])],
}


def test_a_module_whose_pages_are_none_in_the_menu_keeps_its_one_entry(monkeypatch):
    hidden = tuple(Page(page.id, page.path, page.label, False) for page in (OVERVIEW, INCIDENTS, TEAM))
    module = _module("automatos.example", "Example", pages=hidden)
    assert _section(_menu(monkeypatch, module), "automatos.example") == WAVE_1_SECTION


def test_a_module_whose_own_page_is_not_in_the_menu_gets_an_entry_for_its_other_page_only(monkeypatch):
    own_hidden = Page(OVERVIEW.id, OVERVIEW.path, OVERVIEW.label, False)
    module = _module("acme.desk", "Desk", pages=(own_hidden, INCIDENTS))
    entries = _section(_menu(monkeypatch, module), "acme.desk")["entries"]
    assert [entry["id"] for entry in entries] == ["acme.desk/incidents"]
    assert entries[0]["href"] == "/m/acme/desk/incidents"


def test_a_data_only_modules_section_is_unchanged_from_wave_1(monkeypatch):
    """The literal ``test_prd288_w1_menu.test_a_visible_modules_section_follows_cores_with_the_9_4_fields`` holds."""
    menu = _menu(monkeypatch, _module("automatos.example", "Example"), _module("acme.desk", "Desk", pages=(OVERVIEW,)))
    assert [section["id"] for section in menu["sections"]] == CORE_SECTION_IDS + ["automatos.example", "acme.desk"]
    assert menu["sections"][3] == WAVE_1_SECTION


# --------------------------------------------------------------------------- match, read as active.ts reads it

NO_MATCH = -1


def _match_length(path: str, prefix: str) -> int:
    """``matchLength`` of ``frontend/lib/menu/active.ts``."""
    if prefix.endswith("/"):
        return len(prefix) if path.startswith(prefix) else NO_MATCH
    return len(prefix) if path == prefix or path.startswith(f"{prefix}/") else NO_MATCH


def _active_id(menu: dict, path: str) -> Optional[str]:
    """``resolveActiveEntryId``: every entry, sections then footer; the longest match wins, the first on a tie."""
    entries = [entry for section in menu["sections"] for entry in section["entries"]] + menu["footer"]
    best_id, best_length = None, NO_MATCH
    for entry in entries:
        length = max((_match_length(path, prefix) for prefix in entry["match"]), default=NO_MATCH)
        if length > best_length:
            best_id, best_length = entry["id"], length
    return best_id


@pytest.mark.parametrize("path, expected", [
    ("/m/acme/desk", "acme.desk/overview"),
    ("/m/acme/desk/incidents", "acme.desk/incidents"),
    ("/m/acme/desk/incidents/42", "acme.desk/incidents"),
    ("/m/acme/desk/settings/team", "acme.desk/overview"),  # a page not in the menu: its module's own page
    ("/m/acme/desk/elsewhere", "acme.desk/overview"),
    ("/m/acme/desks", None), ("/m/acme/desk-two", None), ("/m/acme", None),
    ("/m/acme/plain", "acme.plain"), ("/m/acme/plain/x", "acme.plain"),
    ("/chat", "chat"), ("/settings", "settings"),
])
def test_match_makes_the_own_page_and_the_page_under_it_each_active_on_its_own_path(monkeypatch, path, expected):
    menu = _menu(monkeypatch, _module("acme.desk", "Desk", pages=(OVERVIEW, INCIDENTS, TEAM)),
                 _module("acme.plain", "Plain"))
    assert _active_id(menu, path) == expected


def test_each_page_entry_matches_its_href_alone(monkeypatch):
    menu = _menu(monkeypatch, _module("acme.desk", "Desk", pages=(OVERVIEW, INCIDENTS)))
    assert [entry["match"] for entry in _section(menu, "acme.desk")["entries"]] == [["/m/acme/desk"],
                                                                                    ["/m/acme/desk/incidents"]]


# --------------------------------------------------------------------------- what VisibleModule carries


def _state(manifest, left_out=()):
    return SimpleNamespace(manifest=manifest, package=SimpleNamespace(version="0.1.0"), read_only=False,
                           left_out=tuple(left_out))


def test_a_visible_module_carries_its_pages_less_a_left_out_parts():
    optional = h.module_id()
    waiting = h.built_in_part([h.page("later", "later", "Later")])
    waiting["needs"] = [optional]
    raw = h.manifest(h.module_id(), optional=[optional],
                     parts=[h.data_part("records", h.RECORDS), h.built_in_part([h.page("overview"), h.page("b", "b")]),
                            waiting])
    manifest = parse_manifest(raw)

    whole = visible.visible_module(_state(manifest))
    assert whole.pages == manifest.pages == (Page("overview", "", "Overview", True), Page("b", "b", "Overview", True),
                                             Page("later", "later", "Later", True))
    assert whole.href == f"/m/acme/{manifest.slug}" and whole.version == "0.1.0"

    less = visible.visible_module(_state(manifest, left_out=[(manifest.parts[2], optional)]))
    assert less.pages == manifest.pages[:2]
    assert [entry["id"] for entry in document.module_entries(less)] == [f"{manifest.id}/overview", f"{manifest.id}/b"]
