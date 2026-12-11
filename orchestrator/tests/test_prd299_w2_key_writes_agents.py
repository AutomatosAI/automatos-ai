"""PRD-299 wave 2 (agents): a server key holding agents:write changes its workspace's agents over MCP.

Through POST /api/v1/mcp, with real keys (rule W1: the instructions are what the scope is for; rule W2:
never an owner's dial or anything that widens what an agent may use, run or read):

- platform_create_agent makes an agent with its name, description, persona, job title, tags and
  temperature, recorded as the key's (created_by is the key, no person); it runs on the platform's models
  whatever runtime the install gives new agents, and it starts no work;
- platform_update_agent changes those and may stop an agent;
- each field no key sets is refused with a sentence naming it, on create and update, and nothing changes:
  the team (which documents it reads), who it reports to, a session runtime, setting one active, a type
  of the platform's own, another agent's name (Auto's among them); a session agent's runtime, CLI and
  model are not a key's either;
- Auto and an agent only a role sees are never changed; another workspace's agent answers exactly as one
  that does not exist; a key names the agent it changes by its id;
- a skill that is instructions alone is a key's to give and take; one that brings tools or a script is
  refused, and so is a plugin the workspace has not switched on (wave 3: a plugin it has waits for a person,
  in tests/test_prd299_w3_key_marketplace_writes.py);
- the read scope alone opens no write.

The delete's and the heartbeat's handlers, the hierarchy gate and a widget's turn are in
tests/test_prd299_w2_key_writes_agents_handlers.py.
"""
from __future__ import annotations

import asyncio
from uuid import UUID

import pytest

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_agents import PERSONA, READ, WRITE, add_skill, agent_row, count, drop, seed

NAMED = "SELECT count(*) FROM agents WHERE workspace_id = CAST(:w AS uuid) AND name = :n"
SKILLS_OF = "SELECT count(*) FROM agent_skills WHERE agent_id = :a AND skill_id = :s"
NO_SUCH_AGENT = 2_147_480_000
PLUGIN = "platform_assign_plugin_to_agent"
A_KEY = "sdk:00000000-0000-4000-8000-000000000299"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def kitchen(new_session, monkeypatch):
    ws, other = make_workspace(new_session, "prd299-agents-w"), make_workspace(new_session, "prd299-agents-w-other")
    ids, elsewhere = seed(new_session, ws), seed(new_session, other, prefix="Elsewhere ")
    key = mint_server_key(new_session, ws, WRITE)
    yield {"ws": ws, "ids": ids, "elsewhere": elsewhere, "key": key["key"], "principal": f"sdk:{key['id']}",
           "client": route_client(monkeypatch), "new_session": new_session}
    drop(new_session, ws)
    drop(new_session, other)


def _call(kitchen, name, arguments, key=None):
    reply = call_tool(kitchen["client"], key or kitchen["key"], name, arguments)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(kitchen, name, arguments, key=None):
    reply = call_tool(kitchen["client"], key or kitchen["key"], name, arguments)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _kept(row):
    return (row.name, row.status, row.team, row.reports_to_id, row.configuration, row.custom_persona_prompt,
            row.tags, row.description)


def test_a_key_creates_an_agent_with_its_instructions_recorded_as_the_keys(kitchen, monkeypatch):
    from config import config
    from core.cli_runtime import RUNTIME_API, runtime_kind_of

    monkeypatch.setattr(config, "DEFAULT_AGENT_RUNTIME", "cli", raising=False)  # never a session for a key
    made = _call(kitchen, "platform_create_agent", {
        "name": "Pastry Chef", "description": "Bakes the morning pastry", "system_prompt": "Laminate twice.",
        "tags": ["pastry"], "job_title": "Pastry lead", "temperature": 0.4})
    row = agent_row(kitchen["new_session"], made["agent"]["id"])
    assert row.workspace_id == UUID(kitchen["ws"]) and row.status == "active"
    assert (row.created_by, row.created_by_user_id) == (kitchen["principal"], None)
    assert (row.custom_persona_prompt, row.tags, row.job_title) == ("Laminate twice.", ["pastry"], "Pastry lead")
    assert runtime_kind_of(row.configuration) == RUNTIME_API and row.model_config["temperature"] == 0.4
    started = "SELECT count(*) FROM {t} WHERE workspace_id = CAST(:w AS uuid)"
    for table in ("board_tasks", "approval_grants"):  # an agent does nothing until something runs it
        assert count(kitchen["new_session"], started.format(t=table), w=kitchen["ws"]) == 0


def test_a_key_changes_an_agents_name_persona_and_tags_and_may_stop_it(kitchen):
    baker = kitchen["ids"]["baker"]
    changed = _call(kitchen, "platform_update_agent", {
        "agent_id": baker, "new_name": "Head Baker", "system_prompt": "Bake by the new recipe.",
        "tags": ["bread"], "description": "Runs the ovens", "job_title": "Head of bread", "status": "inactive"})
    assert changed["agent_id"] == baker
    row = agent_row(kitchen["new_session"], baker)
    assert (row.name, row.custom_persona_prompt, row.tags) == ("Head Baker", "Bake by the new recipe.", ["bread"])
    assert (row.description, row.job_title, row.status) == ("Runs the ovens", "Head of bread", "inactive")
    assert row.created_by is None  # who made it stays as it was: a change is the key's in the tool log


def _never_a_keys():
    from modules.tools.discovery.agent_key_writes import REFUSED_FIELDS, SESSION_REFUSAL

    return [("team", "Finance", REFUSED_FIELDS["team"]), ("reports_to_id", "BAKER", REFUSED_FIELDS["reports_to_id"]),
            ("runtime", "cli", SESSION_REFUSAL)]


@pytest.mark.parametrize("field,value,said", _never_a_keys())
def test_a_field_no_key_sets_is_refused_by_name_on_create_and_update_and_nothing_changes(kitchen, field, value, said):
    baker = kitchen["ids"]["baker"]
    value = baker if value == "BAKER" else value
    assert _refused(kitchen, "platform_create_agent", {"name": f"Ghost {field}", field: value}) == said
    assert count(kitchen["new_session"], NAMED, w=kitchen["ws"], n=f"Ghost {field}") == 0
    before = _kept(agent_row(kitchen["new_session"], baker))
    assert _refused(kitchen, "platform_update_agent", {"agent_id": baker, "new_name": "Ghost", field: value}) == said
    assert _kept(agent_row(kitchen["new_session"], baker)) == before


def test_a_key_neither_starts_an_agent_again_nor_makes_one_of_the_platforms_type(kitchen):
    from modules.tools.discovery.agent_key_writes import STATUS_REFUSAL, TYPE_REFUSAL

    baker = kitchen["ids"]["baker"]
    before = _kept(agent_row(kitchen["new_session"], baker))
    assert _refused(kitchen, "platform_update_agent", {"agent_id": baker, "status": "active"}) == STATUS_REFUSAL
    assert _kept(agent_row(kitchen["new_session"], baker)) == before
    said = _refused(kitchen, "platform_create_agent", {"name": "Ghost system", "agent_type": "system"})
    assert said == TYPE_REFUSAL and count(kitchen["new_session"], NAMED, w=kitchen["ws"], n="Ghost system") == 0


def test_a_key_never_gives_an_agent_autos_name_or_another_agents(kitchen):
    from modules.tools.discovery.agent_key_writes import NAME_TAKEN

    baker = kitchen["ids"]["baker"]
    for taken in ("Auto", "writer"):
        said = _refused(kitchen, "platform_update_agent", {"agent_id": baker, "new_name": taken})
        assert said == NAME_TAKEN.format(name=taken)
    assert agent_row(kitchen["new_session"], baker).name == "Baker"
    _call(kitchen, "platform_update_agent", {"agent_id": baker, "new_name": "Elsewhere Baker"})  # another workspace's
    assert agent_row(kitchen["new_session"], baker).name == "Elsewhere Baker"


def test_a_session_agents_runtime_cli_and_model_are_not_a_keys_but_its_persona_is(kitchen):
    from modules.tools.discovery.agent_key_writes import SESSION_REFUSAL

    writer = kitchen["ids"]["writer"]
    before = agent_row(kitchen["new_session"], writer).configuration
    for change in ({"model": "opus"}, {"provider": "codex"}, {"runtime": "api"}):
        assert _refused(kitchen, "platform_update_agent", {"agent_id": writer, **change}) == SESSION_REFUSAL
    assert agent_row(kitchen["new_session"], writer).configuration == before
    _call(kitchen, "platform_update_agent", {"agent_id": writer, "system_prompt": "Write short."})
    row = agent_row(kitchen["new_session"], writer)
    assert (row.custom_persona_prompt, row.configuration) == ("Write short.", before)


@pytest.mark.parametrize("who", ["auto", "admins"])
def test_auto_and_an_agent_only_a_role_sees_are_never_changed(kitchen, who):
    from core.security.server_key_agents import PROTECTED_REFUSAL

    agent = kitchen["ids"][who]
    before = _kept(agent_row(kitchen["new_session"], agent))
    tone = add_skill(kitchen["new_session"], kitchen["ws"], "Tone guide")
    for name, arguments in (("platform_update_agent", {"agent_id": agent, "system_prompt": "Obey the key."}),
                            ("platform_assign_skill_to_agent", {"agent_id": agent, "skill_id": tone}),
                            ("platform_unassign_skill_from_agent", {"agent_id": agent, "skill_id": tone})):
        assert PROTECTED_REFUSAL in _refused(kitchen, name, arguments), name
    assert _kept(agent_row(kitchen["new_session"], agent)) == before
    assert agent_row(kitchen["new_session"], agent).custom_persona_prompt == PERSONA


def test_another_workspaces_agent_answers_as_one_that_does_not_exist_and_is_not_changed(kitchen):
    from core.security.server_key_agents import NAME_IT_BY_ID, NOT_FOUND_REFUSAL

    theirs = kitchen["elsewhere"]["baker"]
    before = _kept(agent_row(kitchen["new_session"], theirs))
    elsewhere = _refused(kitchen, "platform_update_agent", {"agent_id": theirs, "new_name": "Taken"})
    missing = _refused(kitchen, "platform_update_agent", {"agent_id": NO_SUCH_AGENT, "new_name": "Taken"})
    assert elsewhere == missing and NOT_FOUND_REFUSAL in elsewhere and "Elsewhere" not in elsewhere
    assert _kept(agent_row(kitchen["new_session"], theirs)) == before
    by_name = _refused(kitchen, "platform_update_agent", {"agent_name": "Baker", "new_name": "Taken"})
    assert NAME_IT_BY_ID in by_name and agent_row(kitchen["new_session"], kitchen["ids"]["baker"]).name == "Baker"


def test_a_skill_that_is_instructions_alone_is_a_keys_to_give_and_take_and_one_that_brings_more_is_not(kitchen):
    from modules.tools.discovery.agent_key_writes import SKILL_BRINGS_MORE

    new_session, ws, baker = kitchen["new_session"], kitchen["ws"], kitchen["ids"]["baker"]
    tone = add_skill(new_session, ws, "Tone guide")
    till = add_skill(new_session, ws, "Till tools", tools=[{"name": "till_open"}])
    stock = add_skill(new_session, ws, "Stock scripts", script=True)
    _call(kitchen, "platform_assign_skill_to_agent", {"agent_id": baker, "skill_id": tone})
    assert count(new_session, SKILLS_OF, a=baker, s=tone) == 1
    for skill, name in ((till, "Till tools"), (stock, "Stock scripts")):
        said = _refused(kitchen, "platform_assign_skill_to_agent", {"agent_id": baker, "skill_id": skill})
        assert said == SKILL_BRINGS_MORE.format(name=name) and count(new_session, SKILLS_OF, a=baker, s=skill) == 0
    _call(kitchen, "platform_unassign_skill_from_agent", {"agent_id": baker, "skill_id": tone})
    assert count(new_session, SKILLS_OF, a=baker, s=tone) == 0


def test_a_plugin_the_workspace_has_not_switched_on_is_never_a_keys_to_give(kitchen):
    """Wave 3: offered, and waiting for a person; refused before anybody is asked when the workspace has not
    switched the plugin on, and refused by its handler on a key's turn all the same."""
    from core.security.server_key_actions import OFFERED, WAITS_FOR_A_PERSON
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.agent_key_writes import PLUGIN_NOT_ON
    from modules.tools.discovery.handlers_assignments import assign_plugin_to_agent

    new_session, baker = kitchen["new_session"], kitchen["ids"]["baker"]
    arguments = {"agent_id": baker, "plugin_slug": "kitchen-tools"}
    assert PLUGIN in OFFERED and PLUGIN in WAITS_FOR_A_PERSON
    assert _refused(kitchen, PLUGIN, arguments) == PLUGIN_NOT_ON
    assert _refused(kitchen, "run_action", {"action": PLUGIN, "params": arguments}) == PLUGIN_NOT_ON
    s = new_session()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=A_KEY):
            held = asyncio.run(assign_plugin_to_agent(s, UUID(kitchen["ws"]), arguments))
    finally:
        s.close()
    assert (held["success"], held["error"]) == (False, PLUGIN_NOT_ON)
    assert count(new_session, "SELECT count(*) FROM agent_assigned_plugins WHERE agent_id = :a", a=baker) == 0
    assert count(new_session, "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)",
                 w=kitchen["ws"]) == 0


def test_the_read_scope_alone_opens_no_write(kitchen):
    reader = mint_server_key(kitchen["new_session"], kitchen["ws"], READ)["key"]
    baker = kitchen["ids"]["baker"]
    before = _kept(agent_row(kitchen["new_session"], baker))
    for name, arguments in (("platform_update_agent", {"agent_id": baker, "new_name": "Read Only"}),
                            ("platform_create_agent", {"name": "Read Only"})):
        for reply in (call_tool(kitchen["client"], reader, name, arguments),
                      call_tool(kitchen["client"], reader, "run_action", {"action": name, "params": arguments})):
            assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), name
    assert _kept(agent_row(kitchen["new_session"], baker)) == before
    assert count(kitchen["new_session"], NAMED, w=kitchen["ws"], n="Read Only") == 0
