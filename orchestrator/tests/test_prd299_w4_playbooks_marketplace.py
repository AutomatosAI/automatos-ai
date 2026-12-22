"""PRD-299 wave 4 (playbooks): the Marketplace's Playbooks browsed, installed and submitted as platform actions.

Through POST /api/v1/mcp with real keys, the real handlers and the real database:

- marketplace:read: platform_browse_marketplace_playbooks lists approved listings only (never one waiting for
  review), with their step count and whether each is from Automatos Cloud, and never the creator, the steps
  or the settings; by default it leaves out what the workspace installed; its bounds are refused in a sentence;
- marketplace:write: platform_install_marketplace_playbook waits for a person, its card naming the listing,
  its step count, the agents that come with it and that its timer is not copied, and installs nothing. A
  listing waiting for review, a workspace's own Playbook, a malformed id and an Automatos Cloud listing are
  refused and nobody is asked. Entered on a key's turn as the granted run enters it, the handler installs the
  copy with no timer or trigger, records it and the agent cloned with it as the key's, and still refuses a
  Cloud listing;
- platform_submit_marketplace_playbook waits for a person, its card naming the Playbook, its step count and
  that once approved any workspace can install it. A key without playbooks:read, an icon, a system Playbook,
  another workspace's and a name the Marketplace holds are refused and nobody is asked. Granted, the listing
  waits for review, is the key's, names no person and carries no timer or trigger;
- a key without the scope is refused each.

The routes and the actions call one install and one submit, so neither copies a timer or a trigger, and the
Assignments feed answers as before. A Cloud listing off a key's turn shows its disclosure card first.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import playbook_marketplace_key_writes as said
from modules.tools.discovery.handlers_playbook_marketplace import (
    LIMIT_OUT_OF_RANGE,
    SEARCH_TOO_LONG,
    browse_marketplace_playbooks,
    install_marketplace_playbook,
    submit_marketplace_playbook,
)
from modules.tools.discovery.marketplace_key_writes import FROM_THE_CLOUD
from tests.helpers_prd299 import mint_server_key, route_client
from tests.helpers_prd299_w3_catalogue_writes import quiet
from tests.helpers_prd299_w4_playbooks import (
    GRANTS,
    WEBHOOK,
    done,
    drop_desk,
    menu_steps,
    off_a_keys_turn,
    on_a_keys_turn,
    playbook,
    reasons,
    refused,
    row,
    scalar,
    seed_desk,
    seed_market,
)

BROWSE, INSTALL, SUBMIT = ("platform_browse_marketplace_playbooks", "platform_install_marketplace_playbook",
                           "platform_submit_marketplace_playbook")
READ = ("mcp:connect", "marketplace:read")
WRITE = ("mcp:connect", "marketplace:write")
SHARE = ("mcp:connect", "marketplace:write", "playbooks:read")
COPY = ("SELECT id, name, created_by, created_by_user_id, schedule_config, owner_type FROM workflow_recipes "
        "WHERE workspace_id = CAST(:w AS uuid) AND cloned_from_id = :l ORDER BY id")
LISTED = ("SELECT id, is_approved, created_by, original_creator_id, created_by_user_id, schedule_config, "
          "marketplace_icon FROM workflow_recipes WHERE workspace_id IS NULL AND cloned_from_id = :p")
HELPER = "SELECT created_by FROM agents WHERE workspace_id = CAST(:w AS uuid) AND cloned_from_id = :a"
NEVER_SHOWN = {"steps", "original_creator_id", "created_by", "created_by_user_id", "schedule_config",
               "execution_config", "template_definition"}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def shop(new_session, monkeypatch):
    from config import config

    quiet(monkeypatch)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")  # no plan's agent limit
    tag = uuid.uuid4().hex[:10]
    desk = seed_desk(new_session)
    market = seed_market(new_session, tag)
    s = new_session()
    shared = playbook(s, desk["ws"], f"Shared menu {tag}", menu_steps(desk["cook"]),
                      schedule_config={"webhook_id": WEBHOOK})
    taken = playbook(s, desk["ws"], f"Market menu {tag}", menu_steps(desk["cook"]))
    s.commit()
    s.close()
    keys = {scopes: mint_server_key(new_session, desk["ws"], scopes) for scopes in (READ, WRITE, SHARE)}
    yield NS(**desk, **market, tag=tag, shared=shared, taken=taken, new_session=new_session,
             keys={scopes: made["key"] for scopes, made in keys.items()},
             principal=f"sdk:{keys[WRITE]['id']}", client=route_client(monkeypatch))
    drop_desk(new_session, [desk["ws"], desk["other"]], tag)


def _grants(shop) -> int:
    return scalar(shop.new_session, GRANTS, w=shop.ws)


def _waits(shop, scopes, action, params) -> str:
    answer = done(shop.client, shop.keys[scopes], action, params)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    (reason,) = reasons(shop.new_session, shop.ws)
    return reason


def _refused(shop, scopes, action, params) -> str:
    sentence = refused(shop.client, shop.keys[scopes], action, params)
    assert _grants(shop) == 0
    return sentence


def _installed(shop) -> list:
    s = shop.new_session()
    try:
        from sqlalchemy import text

        return [dict(r) for r in s.execute(text(COPY), {"w": shop.ws, "l": shop.listed}).mappings().all()]
    finally:
        s.close()


# --------------------------------------------------------------------------- browse


def test_a_key_browses_approved_listings_with_what_each_is_and_never_who_made_it(shop):
    answer = done(shop.client, shop.keys[READ], BROWSE, {"search": shop.tag})
    lines = {line["id"]: line for line in answer["playbooks"]}
    assert set(lines) == {shop.listed, shop.cloud} and shop.pending not in lines
    listed = lines[shop.listed]
    assert (listed["step_count"], listed["installed"], listed["from_the_cloud"]) == (3, False, False)
    assert (listed["category"], listed["install_count"], listed["is_featured"]) == ("Kitchen", 4, True)
    assert lines[shop.cloud]["from_the_cloud"] is True
    assert not any(NEVER_SHOWN & set(line) for line in answer["playbooks"])


def test_what_the_workspace_installed_is_left_out_unless_asked_for(shop):
    off_a_keys_turn(shop.new_session, shop.ws, install_marketplace_playbook, {"playbook_id": shop.listed})
    plain = done(shop.client, shop.keys[READ], BROWSE, {"search": shop.tag})
    assert [line["id"] for line in plain["playbooks"]] == [shop.cloud]
    every = done(shop.client, shop.keys[READ], BROWSE, {"search": shop.tag, "include_installed": True})
    assert {line["id"]: line["installed"] for line in every["playbooks"]} == {shop.listed: True, shop.cloud: False}


@pytest.mark.parametrize(("params", "sentence"), [
    ({"limit": 0}, LIMIT_OUT_OF_RANGE), ({"limit": 51}, LIMIT_OUT_OF_RANGE), ({"search": "x" * 201}, SEARCH_TOO_LONG),
    ({"category": "x" * 101}, said.CATEGORY_TOO_LONG),
])
def test_browse_bounds_are_refused_in_a_sentence(shop, params, sentence):
    assert refused(shop.client, shop.keys[READ], BROWSE, params) == sentence


def test_the_assignments_feed_answers_as_before(shop):
    from api.assignments import get_recommended

    s = shop.new_session()
    try:
        answer = get_recommended(limit=24, ctx=NS(workspace_id=UUID(shop.ws)), db=s)
    finally:
        s.close()
    assert set(answer) == {"items", "workspace_count", "marketplace_count"}
    assert all(set(item) == {"id", "type", "name", "description", "icon", "category", "install_count",
                             "is_featured", "created_at", "source"} for item in answer["items"])
    assert shop.pending not in {item["id"] for item in answer["items"]}


def test_off_a_keys_turn_the_browse_answers_the_same(shop):
    off = off_a_keys_turn(shop.new_session, shop.ws, browse_marketplace_playbooks, {"search": shop.tag})
    on = done(shop.client, shop.keys[READ], BROWSE, {"search": shop.tag})
    assert [line["id"] for line in off["playbooks"]] == [line["id"] for line in on["playbooks"]]


# --------------------------------------------------------------------------- install


def test_a_keys_install_waits_and_its_card_names_the_listing_and_what_comes_with_it(shop):
    reason = _waits(shop, WRITE, INSTALL, {"playbook_id": shop.listed})
    assert f"'Market menu {shop.tag}' (Marketplace Playbook #{shop.listed})" in reason
    assert "3 steps" in reason and said.AGENTS_COME_WITH_IT in reason and said.HAS_A_TRIGGER in reason
    assert _installed(shop) == []


@pytest.mark.parametrize("which", ["pending", "weekly", "malformed", "cloud"])
def test_an_install_the_keys_rule_refuses_asks_nobody(shop, which):
    named = {"pending": shop.pending, "weekly": shop.weekly, "malformed": "12abc", "cloud": shop.cloud}[which]
    expected = FROM_THE_CLOUD if which == "cloud" else said.LISTING_NOT_FOUND
    assert _refused(shop, WRITE, INSTALL, {"playbook_id": named}) == expected


def test_the_granted_install_is_the_keys_and_copies_no_timer_or_trigger(shop):
    answer = on_a_keys_turn(shop.new_session, shop.ws, install_marketplace_playbook, {"playbook_id": shop.listed},
                            WRITE, shop.principal)
    assert answer["success"] is True
    (copy,) = _installed(shop)
    assert (copy["created_by"], copy["created_by_user_id"], copy["schedule_config"]) == (shop.principal, None, None)
    assert scalar(shop.new_session, HELPER, w=shop.ws, a=shop.helper) == shop.principal
    assert scalar(shop.new_session, "SELECT install_count FROM workflow_recipes WHERE id = :id", id=shop.listed) == 5
    assert WEBHOOK not in str(answer)


def test_the_granted_run_still_refuses_a_cloud_listing(shop):
    answer = on_a_keys_turn(shop.new_session, shop.ws, install_marketplace_playbook, {"playbook_id": shop.cloud},
                            WRITE, shop.principal)
    assert answer == {"success": False, "error": FROM_THE_CLOUD}


def test_off_a_keys_turn_an_install_is_the_tools_and_a_second_is_a_copy(shop):
    from sqlalchemy import text

    s = shop.new_session()  # the fixture's own Playbook by the listing's name would make the first a copy too
    s.execute(text("UPDATE workflow_recipes SET name = :n WHERE id = :id"), {"n": f"Our menu {shop.tag}", "id": shop.taken})
    s.commit()
    s.close()
    for _ in range(2):
        off_a_keys_turn(shop.new_session, shop.ws, install_marketplace_playbook,
                        {"playbook_id": shop.listed, "_agent_id": shop.cook})
    first, second = _installed(shop)
    assert (first["name"], second["name"]) == (f"Market menu {shop.tag}", f"Market menu {shop.tag} (Copy)")
    assert first["created_by"] == f"agent:{shop.cook}" and first["schedule_config"] is None


def test_an_install_of_a_name_the_workspace_holds_is_a_copy_from_the_first(shop):
    off_a_keys_turn(shop.new_session, shop.ws, install_marketplace_playbook, {"playbook_id": shop.listed})
    (copy,) = _installed(shop)
    assert copy["name"] == f"Market menu {shop.tag} (Copy)"


def test_the_install_route_copies_no_timer_or_trigger(shop):
    from api.workflow_recipes import install_recipe_from_marketplace
    from core.auth.dependencies import RequestContext, UserContext

    s = shop.new_session()
    try:
        ctx = RequestContext(workspace_id=UUID(shop.ws), auth_type="clerk",
                             user=UserContext(id="t299w4-owner", clerk_user_id="clerk-t299w4-owner"))
        from starlette.requests import Request

        answer = asyncio.run(install_recipe_from_marketplace(
            recipe_id=shop.listed, request=Request({"type": "http", "headers": []}), ctx=ctx, db=s,
        ))
    finally:
        s.close()
    assert answer["success"] is True and answer["message"] == f"Market menu {shop.tag} installed successfully"
    (copy,) = _installed(shop)
    assert (copy["owner_type"], copy["schedule_config"], copy["created_by"]) == ("workspace", None, "system")


def test_a_cloud_listing_off_a_keys_turn_shows_its_disclosure_card(shop):
    from services.marketplace_bundles.chat_disclosure import cloud_target, disclosure_markdown

    s = shop.new_session()
    try:
        target = cloud_target(s, INSTALL, {"playbook_id": shop.cloud, "_agent_id": 7})
        assert cloud_target(s, INSTALL, {"playbook_id": shop.listed}) is None
        question = disclosure_markdown(s, target.kind, target.key)
    finally:
        s.close()
    assert dict(target.bound) == {"playbook_id": shop.cloud, "_agent_id": 7}
    assert f"Add the Playbook Cloud menu {shop.tag} from Automatos Cloud" in question
    assert "Draft the menu" in question and "Agents it installs" in question


# --------------------------------------------------------------------------- submit


def test_a_keys_submission_waits_and_its_card_says_who_can_install_it(shop):
    reason = _waits(shop, SHARE, SUBMIT, {"playbook_id": shop.shared})
    assert f"'Shared menu {shop.tag}' (Playbook #{shop.shared})" in reason
    assert "3 steps" in reason and said.SHARED in reason
    assert row(shop.new_session, LISTED, p=shop.shared) is None


@pytest.mark.parametrize("which", ["no_read", "icon", "system", "theirs", "taken", "category"])
def test_a_submission_the_keys_rule_refuses_asks_nobody(shop, which):
    params, scopes = {"playbook_id": shop.shared}, SHARE
    expected = {"no_read": said.READS_IT_TOO, "icon": said.NO_ICON, "system": said.PLAYBOOK_NOT_FOUND,
                "theirs": said.PLAYBOOK_NOT_FOUND, "category": said.CATEGORY_TOO_LONG,
                "taken": f"A Marketplace Playbook named 'Market menu {shop.tag}' already exists"}[which]
    if which == "no_read":
        scopes = WRITE
    elif which == "icon":
        params["icon"] = "https://example.com/icon.png"
    elif which == "category":
        params["category"] = "x" * 101
    else:
        params["playbook_id"] = {"system": shop.house, "theirs": shop.elsewhere, "taken": shop.taken}[which]
    assert _refused(shop, scopes, SUBMIT, params) == expected


def test_the_granted_submission_waits_for_review_and_is_the_keys(shop):
    answer = on_a_keys_turn(shop.new_session, shop.ws, submit_marketplace_playbook, {"playbook_id": shop.shared},
                            SHARE, shop.principal)
    assert (answer["status"], answer["message"]) == ("waiting_for_review", "Playbook submitted for Marketplace approval")
    listed = row(shop.new_session, LISTED, p=shop.shared)
    assert (listed["id"], listed["is_approved"], listed["created_by"]) == (answer["listing_id"], False, shop.principal)
    assert (listed["original_creator_id"], listed["created_by_user_id"], listed["schedule_config"]) == (None, None, None)


def test_the_submit_route_copies_no_timer_or_trigger(shop):
    from api.workflow_recipes import submit_recipe_to_marketplace
    from core.auth.dependencies import RequestContext, UserContext

    template_id = scalar(shop.new_session, "SELECT template_id FROM workflow_recipes WHERE id = :id", id=shop.shared)
    s = shop.new_session()
    try:
        ctx = RequestContext(workspace_id=UUID(shop.ws), auth_type="clerk",
                             user=UserContext(id="t299w4-owner", clerk_user_id="clerk-t299w4-owner"))
        answer = submit_recipe_to_marketplace(ctx=ctx, recipe_data={"recipe_id": template_id}, db=s)
    finally:
        s.close()
    assert (answer["success"], answer["auto_approved"]) == (True, False)
    assert row(shop.new_session, LISTED, p=shop.shared)["schedule_config"] is None


def test_the_sentences_a_caller_reads_say_playbook_never_recipe():
    from services import playbook_marketplace as words

    for sentence in (words.NAME_TAKEN, words.NOT_TRACKED, words.PUBLISHED, words.FOR_REVIEW):
        assert "recipe" not in sentence.lower() and "Playbook" in sentence, sentence


# --------------------------------------------------------------------------- scopes


@pytest.mark.parametrize(("action", "params"), [(BROWSE, {}), (INSTALL, {"playbook_id": 1}), (SUBMIT, {"playbook_id": 1})])
def test_a_key_without_the_scope_is_refused(shop, action, params):
    key = mint_server_key(shop.new_session, shop.ws, ("mcp:connect", "tasks:read"))["key"]
    assert refused(shop.client, key, action, params) == SERVER_KEY_REFUSAL
    assert _grants(shop) == 0
