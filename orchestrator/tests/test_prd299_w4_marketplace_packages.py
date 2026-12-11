"""PRD-299 wave 4 (marketplace-a): a server key reads the Marketplace's packages as the Packages tab lists them.

Through POST /api/v1/mcp with real keys, the real handler and the real database:

- platform_list_marketplace_packages (marketplace:read) lists every package whole (members, setup manifest,
  matching), showcased first, then by name, in the order GET /api/marketplace/packages gives; ``showcase`` lists
  the showcased ones only; ``slug`` reads one package whole;
- the Socials package is left out, and not found by its slug, while Socials is off for the workspace, as on REST;
- a slug that names no package, or is not in a slug's form, is refused in its own sentence;
- it stamps nothing on the workspace's onboarding record; a key without marketplace:read is refused.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import packages_key_view as view
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w4_marketplace import new_tag, sweep, widget_tables

READ = ("mcp:connect", "marketplace:read")
OTHER = ("mcp:connect", "analytics:read")
LIST = "platform_list_marketplace_packages"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    widget_tables(eng)  # the sweep reads the widgets' table, which create_all does not build
    yield eng
    eng.dispose()


def _package(s, tag, suffix, name, showcase):
    slug = f"prd299w4-{tag}-{suffix}"
    manifest = {"questions": ["How many rooms?"], "guide_steps": ["Connect the booking system"],
                "required_connects": []}
    s.execute(text(
        "INSERT INTO marketplace_packages (id, slug, name, description, vertical_tags, matching, members, "
        "setup_manifest, showcase) VALUES (CAST(:id AS uuid), :slug, :name, 'A front desk team.', "
        "CAST('[\"hotels\"]' AS jsonb), CAST(:m AS jsonb), CAST(:members AS jsonb), CAST(:sm AS jsonb), :sc)"),
        {"id": str(uuid.uuid4()), "slug": slug, "name": name, "m": json.dumps({"platforms": ["frontdesk"]}),
         "members": json.dumps([{"type": "agent", "ref": "concierge"}]), "sm": json.dumps(manifest), "sc": showcase})
    return slug


@pytest.fixture
def shop(new_session, monkeypatch):
    tag = new_tag()
    ws = make_workspace(new_session, "prd299-w4-packages")
    s = new_session()
    slugs = {"zeta": _package(s, tag, "zeta", f"Zeta desk {tag}", True),
             "alpha": _package(s, tag, "alpha", f"Alpha desk {tag}", False),
             "socials": _package(s, tag, "socials", f"Beta socials {tag}", False)}
    s.commit()
    s.close()
    # The Socials rule, read through the seeded package: hidden while Socials is off for the workspace.
    monkeypatch.setattr("modules.socials.settings.SOCIALS_PACKAGE_SLUG", slugs["socials"])
    monkeypatch.setattr("modules.socials.settings.socials_actions_hidden", lambda workspace: True)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (READ, OTHER)}
    yield NS(ws=ws, tag=tag, slugs=slugs, keys=keys, new_session=new_session, client=route_client(monkeypatch))
    sweep(new_session, (ws,), tag)


def _run(shop, params, scopes=READ):
    return call_tool(shop.client, shop.keys[scopes], "run_action", {"action": LIST, "params": params})


def _done(shop, params):
    reply = _run(shop, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _mine(shop, packages):
    return [package["slug"] for package in packages if shop.tag in package["slug"]]


def test_a_key_lists_the_packages_showcased_first_then_by_name_without_the_hidden_one(shop):
    answer = _done(shop, {})
    assert _mine(shop, answer["packages"]) == [shop.slugs["zeta"], shop.slugs["alpha"]]
    alpha = next(package for package in answer["packages"] if package["slug"] == shop.slugs["alpha"])
    assert alpha["members"] == [{"type": "agent", "ref": "concierge"}]
    assert alpha["setup_manifest"]["guide_steps"] == ["Connect the booking system"]
    assert answer["count"] == len(answer["packages"])


def test_the_action_lists_what_the_rest_route_lists_in_the_same_order(shop):
    from api.marketplace import list_marketplace_packages as route

    s = shop.new_session()
    try:
        listed = route(showcase=None, ctx=NS(workspace_id=uuid.UUID(shop.ws)), db=s)
    finally:
        s.close()
    assert [package["slug"] for package in listed] == [package["slug"] for package in _done(shop, {})["packages"]]


def test_showcase_lists_only_the_showcased_packages(shop):
    assert _mine(shop, _done(shop, {"showcase": True})["packages"]) == [shop.slugs["zeta"]]


def test_a_slug_reads_one_package_whole_and_the_hidden_one_is_not_found(shop):
    package = _done(shop, {"slug": shop.slugs["alpha"]})["package"]
    assert (package["name"], package["matching"]) == (f"Alpha desk {shop.tag}", {"platforms": ["frontdesk"]})
    for slug in (shop.slugs["socials"], f"prd299w4-{shop.tag}-missing"):
        reply = _run(shop, {"slug": slug})
        assert (reply["isError"], tool_text(reply)) == (True, view.PACKAGE_NOT_FOUND)


@pytest.mark.parametrize("params, said", [({"slug": "Not A Slug"}, view.BAD_SLUG), ({"slug": "x" * 101}, view.BAD_SLUG),
                                          ({"showcase": "yes"}, view.NOT_TRUE_OR_FALSE)])
def test_a_call_out_of_form_is_refused(shop, params, said):
    reply = _run(shop, params)
    assert (reply["isError"], tool_text(reply)) == (True, said)


def test_the_list_stamps_nothing_on_the_onboarding_record(shop):
    _done(shop, {})
    s = shop.new_session()
    try:
        onboarding = s.execute(text("SELECT onboarding FROM workspaces WHERE id = CAST(:w AS uuid)"),
                               {"w": shop.ws}).scalar()
    finally:
        s.close()
    assert "funnel" not in (onboarding or {})


def test_a_key_without_marketplace_read_is_refused(shop):
    reply = _run(shop, {}, scopes=OTHER)
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
