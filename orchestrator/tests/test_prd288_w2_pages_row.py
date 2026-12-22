"""PRD-288 W2 (§9.3, §10.4) — a built-in part's pages reach the module's row, each with its href.

* ``ids.page_href``: the module's own page for the empty path, else the path under it.
* Each part of a module's row carries ``pages``: ``{id, path, label, menu, href}`` for each page a built-in screens
  part lists, in the manifest's order, and an empty list on every other part. The row's other keys are unchanged
  (``test_prd288_w1_states.test_the_row_is_the_shape_section_9_3_shows`` pins the whole row of a data module).

Real Postgres, in a transaction rolled back at the end (the fixtures are ``test_prd288_w1_states.py``'s).
"""
from __future__ import annotations

import pytest

from config import config
from services.module_host import entitlement, ids
from services.module_host.entitlement import ProviderRegistry
from services.module_host.errors import ManifestRefused
from services.module_host.packages import Actor, PackageRequest, add_package
from services.module_host.rows import module_row
from services.module_host.states import state_of
from tests import helpers_prd288_w1_modules as h

PART_KEYS = ["socket", "form", "files", "pages", "left_out_for"]
PAGE_KEYS = ["id", "path", "label", "menu", "href"]


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _row(db, ws, raw):
    request = PackageRequest(module_id=raw["module"]["id"], manifest=raw, files=h.files_of(raw, h.ALL_TEXTS))
    package = add_package(db, request, Actor(workspace_id=ws, user_id=None))
    db.expire_all()
    return module_row(db, h.operator(db, ws), state_of(db, ws, package))


def test_page_href_is_the_modules_own_page_or_a_path_under_it():
    assert ids.page_href("acme.desk", "") == "/m/acme/desk" == ids.page_path("acme.desk")
    assert ids.page_href("acme.desk", "incidents") == "/m/acme/desk/incidents"
    assert ids.page_href("acme.help-desk", "settings/team/a-1/x") == "/m/acme/help-desk/settings/team/a-1/x"
    for bad in ("acme", "Acme.desk", "acme.desk.x"):
        with pytest.raises(ManifestRefused) as refused:
            ids.page_href(bad, "incidents")
        assert refused.value.code == "id" and f'"{bad}"' in refused.value.message


def test_each_part_of_the_row_lists_its_pages_with_their_hrefs(db, ws):
    mid = h.module_id()
    own = f"/m/acme/{mid.split('.', 1)[1]}"
    raw = h.manifest(mid, parts=[
        h.data_part("records", h.RECORDS),
        h.built_in_part([h.page("overview", "", "Overview", True), h.page("incidents", "incidents", "Incidents", True),
                         h.page("team", "settings/team", "Team", False)]),
    ])

    row = _row(db, ws, raw)

    assert row["parts"] == [
        {"socket": "records", "form": "data", "files": ["records.json"], "pages": [], "left_out_for": None},
        {"socket": "screens", "form": "built-in", "files": [], "left_out_for": None, "pages": [
            {"id": "overview", "path": "", "label": "Overview", "menu": True, "href": own},
            {"id": "incidents", "path": "incidents", "label": "Incidents", "menu": True, "href": f"{own}/incidents"},
            {"id": "team", "path": "settings/team", "label": "Team", "menu": False, "href": f"{own}/settings/team"},
        ]},
    ]
    assert [list(part) for part in row["parts"]] == [PART_KEYS, PART_KEYS]
    assert all(list(page) == PAGE_KEYS for page in row["parts"][1]["pages"])
    assert row["href"] == own


def test_pages_of_two_built_in_parts_keep_the_manifests_order(db, ws):
    mid = h.module_id()
    own = f"/m/acme/{mid.split('.', 1)[1]}"
    raw = h.manifest(mid, parts=[h.built_in_part([h.page("b", "b", "B"), h.page("a", "a", "A")]),
                                 h.built_in_part([h.page("c", "", "C", False)])])

    row = _row(db, ws, raw)

    assert [[page["id"] for page in part["pages"]] for part in row["parts"]] == [["b", "a"], ["c"]]
    assert [page["href"] for part in row["parts"] for page in part["pages"]] == [f"{own}/b", f"{own}/a", own]
