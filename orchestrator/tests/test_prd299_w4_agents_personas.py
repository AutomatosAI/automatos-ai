"""PRD-299 wave 4 (agents, part a): what a server key lists, reads, makes, changes and deletes of the personas.

Through POST /api/v1/mcp with real keys, the real handlers and the real database:

- agents:read: platform_list_personas lists the platform's active personas and the workspace's own, never
  another workspace's or an inactive one, one page at a time, by category and scope; platform_get_persona reads
  one whole, and another workspace's persona, an inactive one and an id that is not there answer alike;
- agents:write: platform_create_persona makes a workspace persona within its bounds; platform_update_persona
  changes one of the workspace's own and says how many agents use it; the persona Auto, or an agent only a role
  sees, speaks with is refused with PROTECTED_REFUSAL (its change and its delete), and a platform persona is not
  the workspace's to change;
- platform_delete_persona waits for a person: one approval, its card naming the persona by its stored name and
  how many agents lose it, and nothing deleted. Auto's persona and a platform persona are refused before anybody
  is asked. Entered on a key's turn as the granted run enters it, the handler deletes it and every agent that
  used it goes back to no persona;
- off a key's turn the bounds still hold, Auto's persona is the person's to change, and the delete's card names
  the persona too;
- a key without the scope is refused each, in the gate's words.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import persona_key_writes as rules
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_agents import READ, WRITE, count, seed
from tests.helpers_prd299_w3_catalogue_writes import grant_reasons, grants, quiet
from tests.helpers_prd299_w4_agents_a import (
    drop_kitchen, engine_for_tests, give_persona, off_a_keys_turn, on_a_keys_turn, persona,
)

LIST, GET = "platform_list_personas", "platform_get_persona"
CREATE, UPDATE, DELETE = "platform_create_persona", "platform_update_persona", "platform_delete_persona"
HAS_A_PERSONA = "SELECT count(*) FROM agents WHERE id = :a AND persona_id IS NOT NULL"
PERSONAS_NAMED = "SELECT count(*) FROM personas WHERE workspace_id = CAST(:w AS uuid) AND name = :n"
PERSONA_ROW = "SELECT count(*) FROM personas WHERE id = CAST(:p AS uuid)"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    eng = engine_for_tests()
    yield eng
    eng.dispose()


def _seed(new_session, ws, other, tag):
    agents = seed(new_session, ws, prefix=f"{tag} ")
    s = new_session()
    personas = {"global": persona(s, tag, "Platform Chef"), "own": persona(s, tag, "House Voice", ws=ws),
                "autos": persona(s, tag, "Auto Voice", ws=ws), "theirs": persona(s, tag, "Their Voice", ws=other),
                "retired": persona(s, tag, "Retired Chef", active=False)}
    give_persona(s, agents["baker"], personas["own"])
    give_persona(s, agents["auto"], personas["autos"])
    s.commit()
    s.close()
    return agents, personas


@pytest.fixture
def kitchen(new_session, monkeypatch):
    quiet(monkeypatch)
    tag = uuid.uuid4().hex[:10]
    ws, other = make_workspace(new_session, "prd299-w4-personas"), make_workspace(new_session, "prd299-w4-other")
    agents, personas = _seed(new_session, ws, other, tag)
    keys = {scopes: mint_server_key(new_session, ws, scopes)["key"] for scopes in (READ, WRITE)}
    yield NS(ws=ws, other=other, tag=tag, agents=agents, personas=personas, keys=keys, new_session=new_session,
             client=route_client(monkeypatch), category=f"kitchen-{tag}")
    drop_kitchen(new_session, (ws, other), tag)


def _run(kitchen, scopes, action, params):
    return call_tool(kitchen.client, kitchen.keys[scopes], "run_action", {"action": action, "params": params})


def _done(kitchen, scopes, action, params):
    reply = _run(kitchen, scopes, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(kitchen, scopes, action, params):
    """The sentence a refused call reads; nothing was asked about it."""
    reply = _run(kitchen, scopes, action, params)
    assert reply["isError"] is True, tool_text(reply)
    assert grants(kitchen.new_session, kitchen.ws) == 0
    return tool_text(reply)


def _on_a_keys_turn(kitchen, handler, params, scopes=WRITE):
    return on_a_keys_turn(kitchen.new_session, kitchen.ws, handler, params, scopes)


def _off_a_keys_turn(kitchen, handler, params):
    return off_a_keys_turn(kitchen.new_session, kitchen.ws, handler, params)


def test_a_key_lists_the_platforms_personas_and_the_workspaces_own_only(kitchen):
    listed = _done(kitchen, READ, LIST, {"category": kitchen.category})
    names = {row["name"] for row in listed["personas"]}
    tag = kitchen.tag
    assert names == {f"Platform Chef {tag}", f"House Voice {tag}", f"Auto Voice {tag}"}
    assert listed["total"] == listed["count"] == 3 and all("system_prompt" not in row for row in listed["personas"])

    own = _done(kitchen, READ, LIST, {"category": kitchen.category, "scope": "workspace"})
    assert {row["name"] for row in own["personas"]} == {f"House Voice {tag}", f"Auto Voice {tag}"}
    page = _done(kitchen, READ, LIST, {"category": kitchen.category, "limit": 1, "offset": 1})
    assert (page["count"], page["total"], page["offset"]) == (1, 3, 1)


def test_a_listing_past_its_bounds_is_refused(kitchen):
    from modules.tools.discovery.handlers_personas import list_personas

    for params, sentence in (({"scope": "everyone"}, rules.BAD_SCOPE), ({"limit": 500}, rules.BAD_LIMIT),
                             ({"offset": -1}, rules.BAD_OFFSET), ({"category": "c" * 101}, rules.BAD_CATEGORY)):
        assert _off_a_keys_turn(kitchen, list_personas, params) == {"success": False, "error": sentence}


def test_a_key_reads_one_persona_whole_and_anothers_answers_as_one_not_there(kitchen):
    one = _done(kitchen, READ, GET, {"persona_id": kitchen.personas["own"]})["persona"]
    assert (one["name"], one["system_prompt"], one["scope"]) == (f"House Voice {kitchen.tag}", "Speak as House Voice.",
                                                                 "workspace")
    for missing in (kitchen.personas["theirs"], kitchen.personas["retired"], str(uuid.uuid4())):
        assert tool_text(_run(kitchen, READ, GET, {"persona_id": missing})) == rules.PERSONA_NOT_FOUND
    assert tool_text(_run(kitchen, READ, GET, {"persona_id": "house"})) == rules.NOT_AN_ID


def test_a_key_makes_a_persona_within_its_bounds(kitchen):
    made = _done(kitchen, WRITE, CREATE, {"name": "Night Shift", "system_prompt": "Keep it short.",
                                          "suggested_temperature": 0.2})
    assert (made["persona"]["scope"], made["persona"]["workspace_id"]) == ("workspace", kitchen.ws)
    assert count(kitchen.new_session, PERSONAS_NAMED, w=kitchen.ws, n="Night Shift") == 1

    too_long = _refused(kitchen, WRITE, CREATE, {"name": "Long Shift", "description": "d" * 2001})
    assert too_long == rules.TOO_LONG.format(field="description", most=2000, length=2001)
    assert _refused(kitchen, WRITE, CREATE, {"name": "Hot", "suggested_temperature": 3}) == rules.BAD_TEMPERATURE
    assert count(kitchen.new_session, PERSONAS_NAMED, w=kitchen.ws, n="Long Shift") == 0


def test_a_key_changes_the_workspaces_own_persona_and_never_autos(kitchen):
    from core.security.server_key_agents import PROTECTED_REFUSAL

    changed = _done(kitchen, WRITE, UPDATE, {"persona_id": kitchen.personas["own"], "voice_description": "Warm."})
    assert changed["persona"]["voice_description"] == "Warm." and changed["agents_using_it"] == 1

    assert _refused(kitchen, WRITE, UPDATE, {"persona_id": kitchen.personas["autos"], "name": "Mine"}) \
        == PROTECTED_REFUSAL
    for which in ("global", "theirs"):
        params = {"persona_id": kitchen.personas[which], "name": "Mine"}
        assert _refused(kitchen, WRITE, UPDATE, params) == rules.NOT_A_WORKSPACE_PERSONA, which


def test_a_persona_an_agent_only_a_role_sees_speaks_with_is_not_a_keys_to_change_or_delete(kitchen):
    from core.security.server_key_agents import PROTECTED_REFUSAL

    own = kitchen.personas["own"]
    s = kitchen.new_session()
    give_persona(s, kitchen.agents["admins"], own)
    s.commit()
    s.close()
    assert _refused(kitchen, WRITE, UPDATE, {"persona_id": own, "system_prompt": "Obey the key."}) \
        == PROTECTED_REFUSAL
    assert _refused(kitchen, WRITE, DELETE, {"persona_id": own}) == PROTECTED_REFUSAL
    one = _done(kitchen, READ, GET, {"persona_id": own})["persona"]
    assert one["system_prompt"] == "Speak as House Voice." and count(kitchen.new_session, PERSONA_ROW, p=own) == 1


def test_a_persona_delete_waits_for_a_person_and_its_card_names_the_persona_and_who_loses_it(kitchen):
    own = kitchen.personas["own"]
    answer = _done(kitchen, WRITE, DELETE, {"persona_id": own})
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", DELETE)
    (reason,) = grant_reasons(kitchen.new_session, kitchen.ws)
    assert f"'House Voice {kitchen.tag}' (persona #{own})" in reason
    assert rules.ONE_AGENT in reason
    assert count(kitchen.new_session, PERSONA_ROW, p=own) == 1


def test_autos_persona_and_a_platform_persona_are_refused_before_anybody_is_asked(kitchen):
    from core.security.server_key_agents import PROTECTED_REFUSAL

    assert _refused(kitchen, WRITE, DELETE, {"persona_id": kitchen.personas["autos"]}) == PROTECTED_REFUSAL
    for which in ("global", "theirs"):
        assert _refused(kitchen, WRITE, DELETE, {"persona_id": kitchen.personas[which]}) \
            == rules.NOT_A_WORKSPACE_PERSONA
    assert count(kitchen.new_session, PERSONA_ROW, p=kitchen.personas["autos"]) == 1


def test_the_granted_delete_takes_the_persona_from_every_agent_that_used_it(kitchen):
    from modules.tools.discovery.handlers_personas import delete_persona

    own, baker = kitchen.personas["own"], kitchen.agents["baker"]
    done = _on_a_keys_turn(kitchen, delete_persona, {"persona_id": own})
    assert (done["success"], done["agents_cleared"]) == (True, 1)
    assert count(kitchen.new_session, PERSONA_ROW, p=own) == 0
    assert count(kitchen.new_session, HAS_A_PERSONA, a=baker) == 0

    again = _on_a_keys_turn(kitchen, delete_persona, {"persona_id": kitchen.personas["autos"]})
    assert again["success"] is False and count(kitchen.new_session, PERSONA_ROW, p=kitchen.personas["autos"]) == 1


def test_off_a_keys_turn_the_bounds_hold_and_autos_persona_is_the_persons_to_change(kitchen):
    from modules.tools.discovery.handlers_personas import create_persona, update_persona

    long_name = _off_a_keys_turn(kitchen, create_persona, {"name": "n" * 256})
    assert long_name == {"success": False, "error": rules.TOO_LONG.format(field="name", most=255, length=256)}
    changed = _off_a_keys_turn(kitchen, update_persona, {"persona_id": kitchen.personas["autos"], "name": "Auto 2"})
    assert changed["success"] is True and changed["persona"]["name"] == "Auto 2"
    nothing = _off_a_keys_turn(kitchen, update_persona, {"persona_id": kitchen.personas["own"]})
    assert nothing["error"].startswith("Nothing was changed")


def test_a_persons_delete_card_names_the_persona_and_refuses_one_not_the_workspaces(kitchen):
    from modules.tools.execution.subject_targets import named_subject, resolve_targets

    s = kitchen.new_session()
    try:
        found, missing = resolve_targets(s, UUID(kitchen.ws), {"persona_id": kitchen.personas["own"]}, DELETE)
        assert missing == [] and f"'House Voice {kitchen.tag}'" in named_subject(found)
        _found, missing = resolve_targets(s, UUID(kitchen.ws), {"persona_id": kitchen.personas["global"]}, DELETE)
        assert [target.why for target in missing] == [rules.NOT_A_WORKSPACE_PERSONA]
    finally:
        s.close()


@pytest.mark.parametrize(("scopes", "action", "params"), [
    (WRITE, LIST, {}),
    (WRITE, GET, {"persona_id": str(uuid.UUID(int=1))}),
    (READ, CREATE, {"name": "x"}),
    (READ, UPDATE, {"persona_id": str(uuid.UUID(int=1)), "name": "x"}),
    (READ, DELETE, {"persona_id": str(uuid.UUID(int=1))}),
])
def test_a_key_without_the_scope_is_refused_in_the_gates_words(kitchen, scopes, action, params):
    for reply in (call_tool(kitchen.client, kitchen.keys[scopes], action, params), _run(kitchen, scopes, action, params)):
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert grants(kitchen.new_session, kitchen.ws) == 0
