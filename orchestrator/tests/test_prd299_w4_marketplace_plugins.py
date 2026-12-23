"""PRD-299 wave 4 (marketplace-a): a server key reads a Marketplace plugin whole, its files, and the categories.

Through POST /api/v1/mcp with real keys, the real handlers and the real database; the object store the plugin's
manifest and files are kept in is a dict here (``MarketplaceS3Service``'s three reads, patched):

- platform_get_marketplace_plugin (marketplace:read) reads an approved, active plugin by its slug or id: its
  detail, its manifest's skills, whether this workspace switched it on; never its source address or its author;
- a pending or inactive plugin answers as one that is not there; a call naming both, neither, or a malformed id
  is refused before any query;
- with include_content a key reads the files only of a plugin its workspace switched on, each inside the mark for
  outside text; for any other plugin nothing is read from the store; the files keep their bounds (``left_out``),
  and a store that cannot be read answers one sentence;
- off a key's turn the handler gives the plugin as REST gives it (source address and files of any approved,
  active plugin, unmarked);
- platform_list_marketplace_categories reads the plugin categories, or the published widgets' categories with
  counts (a draft is not counted), from the same functions their routes call; a key without the scope is refused.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import marketplace_catalogue_key_view as view
from modules.tools.untrusted_output import BEGIN_MARKER
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w4_marketplace import new_tag, sweep, widget_tables

READ = ("mcp:connect", "marketplace:read")
OTHER = ("mcp:connect", "analytics:read")
GET, CATEGORIES = "platform_get_marketplace_plugin", "platform_list_marketplace_categories"
SOURCE = "https://example.invalid/plugins/front-desk.git"
SKILL_TEXT = "Greet each guest by the name on the booking."


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    widget_tables(eng)  # the sweep reads the widgets' table, which create_all does not build
    yield eng
    eng.dispose()


def _plugin(s, tag, suffix, approval="approved", active=True):
    plugin_id = str(uuid.uuid4())
    s.execute(text(
        "INSERT INTO marketplace_plugins (id, slug, name, version, description, approval_status, is_active, "
        "source_url, original_author, license) VALUES (CAST(:id AS uuid), :slug, :name, '1.0.0', "
        "'Front desk helpers.', :approval, :active, :src, 'Olive Author', 'MIT')"),
        {"id": plugin_id, "slug": f"prd299w4-{tag}-{suffix}", "name": f"Front desk {suffix} {tag}",
         "approval": approval, "active": active, "src": SOURCE})
    return plugin_id


def _seed(new_session, ws, tag):
    s = new_session()
    plugins = {"on": _plugin(s, tag, "on"), "off": _plugin(s, tag, "notswitched"),
               "pending": _plugin(s, tag, "pending", approval="pending"),
               "inactive": _plugin(s, tag, "inactive", active=False)}
    s.execute(text("INSERT INTO workspace_enabled_plugins (workspace_id, plugin_id) VALUES (CAST(:w AS uuid), "
                   "CAST(:p AS uuid))"), {"w": ws, "p": plugins["on"]})
    s.execute(text("INSERT INTO plugin_categories (id, slug, name, sort_order) VALUES (CAST(:id AS uuid), :slug, "
                   ":name, 0)"), {"id": str(uuid.uuid4()), "slug": f"prd299w4-{tag}", "name": f"Desks {tag}"})
    for status, name in (("published", "pub"), ("draft", "draft")):
        s.execute(text("INSERT INTO marketplace_widgets (id, name, display_name, categories, status) VALUES "
                       "(CAST(:id AS uuid), :n, :n, ARRAY[:cat], :st)"),
                  {"id": str(uuid.uuid4()), "n": f"prd299w4-{tag}-{name}", "cat": f"desks-{tag}", "st": status})
    s.commit()
    s.close()
    return plugins


class _Store:
    """The object store's three reads over a dict; ``reads`` names each file read."""

    def __init__(self, files):
        self.files, self.reads, self.broken = files, [], False

    def install(self, monkeypatch):
        from core.services.marketplace_s3 import MarketplaceS3Service

        store = self

        async def get_file(_self, key):
            store.reads.append(key)
            return store.files[key]

        async def get_manifest(_self, slug, version):
            return {"contents": {"skills": ["greet-guests.md"], "commands": [{"name": "check-in"}]}}

        async def list_plugin_files(_self, slug, version):
            if store.broken:
                raise RuntimeError("bucket prd-secret-bucket is not reachable")
            prefix = f"plugins/{slug}/{version}/"
            return sorted(key for key in store.files if key.startswith(prefix))

        for name, fn in (("get_file", get_file), ("get_manifest", get_manifest),
                         ("list_plugin_files", list_plugin_files)):
            monkeypatch.setattr(MarketplaceS3Service, name, fn)


@pytest.fixture
def shop(new_session, monkeypatch):
    tag = new_tag()
    ws = make_workspace(new_session, "prd299-w4-plugins")
    plugins = _seed(new_session, ws, tag)
    files = {}
    for suffix in ("on", "notswitched"):
        prefix = f"plugins/prd299w4-{tag}-{suffix}/1.0.0/"
        files.update({prefix + "skills/greet-guests.md": SKILL_TEXT, prefix + "commands/check-in.md": "Check in.",
                      prefix + "manifest.json": json.dumps({"name": suffix})})
    store = _Store(files)
    store.install(monkeypatch)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (READ, OTHER)}
    yield NS(ws=ws, tag=tag, plugins=plugins, store=store, keys=keys, new_session=new_session,
             client=route_client(monkeypatch))
    sweep(new_session, (ws,), tag)


def _run(shop, action, params, scopes=READ):
    return call_tool(shop.client, shop.keys[scopes], "run_action", {"action": action, "params": params})


def _done(shop, action, params):
    reply = _run(shop, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(shop, action, params, scopes=READ):
    reply = _run(shop, action, params, scopes)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _slug(shop, suffix):
    return f"prd299w4-{shop.tag}-{suffix}"


def test_a_key_reads_a_plugin_whole_without_its_source_or_author(shop):
    plugin = _done(shop, GET, {"plugin_slug": _slug(shop, "on")})["plugin"]
    assert (plugin["id"], plugin["license"], plugin["switched_on_here"]) == (shop.plugins["on"], "MIT", True)
    assert plugin["skills"] == [{"name": "Greet Guests", "description": None}]
    assert plugin["commands"] == [{"name": "Check In", "description": None}]
    assert "source_url" not in plugin and "original_author" not in plugin
    by_id = _done(shop, GET, {"plugin_id": shop.plugins["off"]})["plugin"]
    assert (by_id["slug"], by_id["switched_on_here"]) == (_slug(shop, "notswitched"), False)
    assert SOURCE not in str(by_id) and "Olive Author" not in str(by_id)


def test_a_pending_or_inactive_plugin_is_not_found(shop):
    for suffix in ("pending", "inactive", "missing"):
        assert _refused(shop, GET, {"plugin_slug": _slug(shop, suffix)}) == view.PLUGIN_NOT_FOUND


@pytest.mark.parametrize("which, said", [("both", view.NAME_ONE_PLUGIN), ("neither", view.NAME_ONE_PLUGIN),
                                         ("malformed", view.BAD_PLUGIN_ID), ("content", view.NOT_TRUE_OR_FALSE)])
def test_a_call_out_of_form_is_refused_before_any_query(shop, which, said):
    params = {"both": {"plugin_id": shop.plugins["on"], "plugin_slug": _slug(shop, "on")}, "neither": {},
              "malformed": {"plugin_id": "not-an-id"},
              "content": {"plugin_slug": _slug(shop, "on"), "include_content": "yes"}}[which]
    assert _refused(shop, GET, params) == said


def test_a_key_reads_the_files_of_a_plugin_its_workspace_switched_on_marked_as_outside_text(shop):
    answer = _done(shop, GET, {"plugin_slug": _slug(shop, "on"), "include_content": True})
    content = answer["content"]
    assert set(content["files"]) == {"commands/check-in.md", "manifest.json", "skills/greet-guests.md"}
    skill = content["files"]["skills/greet-guests.md"]
    assert skill.startswith(BEGIN_MARKER) and SKILL_TEXT in skill
    assert (content["truncated"], content["left_out"]) == (False, [])


def test_a_key_is_given_no_file_of_a_plugin_its_workspace_has_not_switched_on(shop):
    said = _refused(shop, GET, {"plugin_slug": _slug(shop, "notswitched"), "include_content": True})
    assert said == view.FILES_NOT_SWITCHED_ON and SKILL_TEXT not in said
    assert shop.store.reads == []  # nothing was read from the store


def test_the_files_keep_their_bounds(shop, monkeypatch):
    monkeypatch.setattr("services.marketplace_plugin_reads.MAX_PLUGIN_FILES", 2)
    content = _done(shop, GET, {"plugin_slug": _slug(shop, "on"), "include_content": True})["content"]
    assert list(content["files"]) == ["commands/check-in.md", "manifest.json"]
    assert (content["truncated"], content["left_out"]) == (True, ["skills/greet-guests.md"])
    assert len(shop.store.reads) == 2  # a file past the bound is not read


def test_a_store_that_cannot_be_read_answers_one_sentence(shop):
    shop.store.broken = True
    said = _refused(shop, GET, {"plugin_slug": _slug(shop, "on"), "include_content": True})
    assert said == view.FILES_UNREAD and "bucket" not in said


def test_off_a_keys_turn_the_plugin_reads_as_rest_gives_it(shop):
    from modules.tools.discovery.handlers_marketplace_catalogue import get_marketplace_plugin

    s = shop.new_session()
    try:
        answer = asyncio.run(get_marketplace_plugin(s, UUID(shop.ws), {"plugin_slug": _slug(shop, "notswitched"),
                                                                      "include_content": True}))
    finally:
        s.close()
    assert (answer["plugin"]["source_url"], answer["plugin"]["original_author"]) == (SOURCE, "Olive Author")
    assert answer["content"]["files"]["skills/greet-guests.md"] == SKILL_TEXT


def test_a_key_lists_the_plugin_and_the_widget_categories(shop):
    plugins = _done(shop, CATEGORIES, {"kind": "plugins"})
    mine = [row for row in plugins["categories"] if row["slug"] == f"prd299w4-{shop.tag}"]
    assert [(row["name"], row["sort_order"], row["parent_id"]) for row in mine] == [(f"Desks {shop.tag}", 0, None)]
    widgets = _done(shop, CATEGORIES, {"kind": "widgets"})
    assert {"name": f"desks-{shop.tag}", "count": 1} in widgets["categories"]  # the draft is not counted
    assert _refused(shop, CATEGORIES, {"kind": None}) == view.UNKNOWN_KIND


def test_the_widget_categories_are_the_routes_own(shop):
    from api.widget_marketplace import list_categories as route

    s = shop.new_session()
    try:
        listed = [category.model_dump() for category in route(ctx=None, db=s)]
    finally:
        s.close()
    assert listed == _done(shop, CATEGORIES, {"kind": "widgets"})["categories"]


def test_a_key_without_marketplace_read_is_refused_each(shop):
    for action, params in ((GET, {"plugin_slug": _slug(shop, "on")}), (CATEGORIES, {"kind": "plugins"})):
        assert _refused(shop, action, params, scopes=OTHER) == SERVER_KEY_REFUSAL
