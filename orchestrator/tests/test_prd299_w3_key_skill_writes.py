"""PRD-299 wave 3 (skills): a server key holding skills:write writes its workspace's own skills.

Through POST /api/v1/mcp with real keys, the real handlers and the real database:

- platform_create_workspace_skill makes a skill of instructions, recorded as the key's, on the call; the content
  scan blocks what it blocks for anyone, a scan that cannot run refuses the write, and acknowledge_warnings is
  refused by name; a name an active skill the workspace can use already has, in any case, is refused (a
  person's create is not);
- platform_update_skill changes a skill the workspace owns, in place, and the skill and the answer record that
  the key changed it (a person's later edit keeps that record); a Marketplace skill is refused (no copy is made
  and no agent is moved), so is one that brings tools, and another workspace's answers as one that is not there
  and is not changed;
- platform_delete_workspace_skill waits for a person, its card naming the skill and how many of the workspace's
  agents hold it, and deletes nothing; another workspace's skill and a Marketplace skill are not found and
  nobody is asked; granted, it deletes the skill;
- platform_run_skill_script waits for a person, its card naming the skill, the script and its arguments, and
  runs nothing; an interpreter is refused by name, arguments that are not plain words are refused, so are a
  script or arguments longer than the card shows in full, and so is a skill whose scripts the owner has not
  switched on or one the workspace has not switched on; granted, the script runs in the workspace worker (stood
  in: CI has none) with the arguments as sent;
- the hierarchy check lets a call with no actor act on a skill only on a server key's turn, and refuses every
  other call with no actor as before;
- a key without the scope is refused each, in the gate's words.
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
from modules.tools.discovery import skill_key_writes as said
from tests.helpers_prd299 import call_tool, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_agents import add_agent, count
from tests.helpers_prd299_w3_catalogue_writes import (
    catalogue_skill, drop_catalogue, grant_reasons, grants, own_skill, quiet, switch_on,
)

WRITE = ("mcp:connect", "skills:write")
READ = ("mcp:connect", "skills:read")
CREATE, UPDATE = "platform_create_workspace_skill", "platform_update_skill"
DELETE, RUN = "platform_delete_workspace_skill", "platform_run_skill_script"
SKILL_ROW = ("SELECT name, prompt_template, created_by, workspace_id, is_active, skill_metadata FROM skills "
             "WHERE id = :s")
NAMED = "SELECT count(*) FROM skills WHERE workspace_id = CAST(:w AS uuid) AND name = :n"
OWN_SKILLS = "SELECT count(*) FROM skills WHERE workspace_id = CAST(:w AS uuid)"
HOLDS = "SELECT count(*) FROM agent_skills WHERE agent_id = :a AND skill_id = :s"
CRITICAL = "Each morning, run os.system('date') before the first order."  # a critical pattern of the scan
A_KEY = "sdk:00000000-0000-4000-8000-000000000299"
NO_SUCH_SKILL = 2_147_480_000


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _seed(new_session, ws, other, tag):
    """Each kind of skill a key's call may name, an agent holding the Marketplace one, and script running
    switched on for the workspace's own skill and for the Marketplace one."""
    s = new_session()
    skills = {"own": own_skill(s, ws, f"menu-{tag}"), "tools": own_skill(s, ws, f"till-{tag}", tools=[{"name": "t"}]),
              "theirs": own_skill(s, other, f"theirs-{tag}"), "market": catalogue_skill(s, f"plating-{tag}"),
              "closed": catalogue_skill(s, f"closed-{tag}"), "quiet": own_skill(s, ws, f"quiet-{tag}")}
    switch_on(s, ws, skill_id=skills["market"])
    baker = add_agent(s, ws, f"Baker {tag}")
    s.execute(text("INSERT INTO agent_skills (agent_id, skill_id) VALUES (:a, :s)"), {"a": baker, "s": skills["market"]})
    enabled = [skills["own"], skills["market"], skills["closed"]]
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"w": ws, "s": json.dumps({"skills_l3_enabled": enabled})})
    s.commit()
    s.close()
    return skills, baker


@pytest.fixture
def kitchen(new_session, monkeypatch):
    quiet(monkeypatch)
    tag = uuid.uuid4().hex[:10]
    ws, other = make_workspace(new_session, "prd299-w3b-skills"), make_workspace(new_session, "prd299-w3b-skills-o")
    skills, baker = _seed(new_session, ws, other, tag)
    keys = {scopes: mint_server_key(new_session, ws, scopes) for scopes in (WRITE, READ)}
    yield NS(ws=ws, other=other, tag=tag, skills=skills, baker=baker, new_session=new_session,
             keys={scopes: made["key"] for scopes, made in keys.items()}, principal=f"sdk:{keys[WRITE]['id']}",
             client=route_client(monkeypatch))
    drop_catalogue(new_session, (ws, other), tag)


def _run(kitchen, action, params, scopes=WRITE):
    return call_tool(kitchen.client, kitchen.keys[scopes], "run_action", {"action": action, "params": params})


def _done(kitchen, action, params):
    reply = _run(kitchen, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _refused(kitchen, action, params):
    """The sentence a refused call reads; nothing was asked about it."""
    reply = _run(kitchen, action, params)
    assert reply["isError"] is True, tool_text(reply)
    assert grants(kitchen.new_session, kitchen.ws) == 0
    return tool_text(reply)


def _waits(kitchen, action, params):
    answer = _done(kitchen, action, params)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    (reason,) = grant_reasons(kitchen.new_session, kitchen.ws)
    return reason


def _skill(kitchen, skill_id):
    s = kitchen.new_session()
    try:
        return s.execute(text(SKILL_ROW), {"s": skill_id}).first()
    finally:
        s.close()


def _on_a_keys_turn(kitchen, handler, params):
    """The handler, entered on a server key's turn as the granted run enters it, on a session of its own."""
    from core.security.surface import SERVER_KEY, turn_surface

    s = kitchen.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITE, key=A_KEY):
            answer = asyncio.run(handler(s, UUID(kitchen.ws), params))
        s.commit()
        return answer
    finally:
        s.close()


def test_a_key_makes_a_skill_of_instructions_recorded_as_the_keys(kitchen):
    made = _done(kitchen, CREATE, {"name": f"specials-{kitchen.tag}", "content": "Read the specials board first."})
    row = _skill(kitchen, made["skill_id"])
    assert (row.prompt_template, row.created_by, row.workspace_id) == (
        "Read the specials board first.", kitchen.principal, UUID(kitchen.ws))


def test_a_skill_the_scan_blocks_or_cannot_scan_is_not_saved_and_warnings_are_a_persons(kitchen, monkeypatch):
    name = f"blocked-{kitchen.tag}"
    blocked = _refused(kitchen, CREATE, {"name": name, "content": CRITICAL})
    assert "critical security issues" in blocked
    acknowledged = _refused(kitchen, CREATE, {"name": name, "content": "Fine.", "acknowledge_warnings": True})
    assert acknowledged == said.ACKNOWLEDGE

    def broken(content, filename="SKILL.md"):
        raise RuntimeError("scanner at 10.0.0.7 is down")

    monkeypatch.setattr("core.services.plugin_security_scanner.quick_scan", broken)
    assert _refused(kitchen, CREATE, {"name": name, "content": "Fine."}) == said.SCAN_DID_NOT_RUN
    assert count(kitchen.new_session, NAMED, w=kitchen.ws, n=name) == 0


def test_a_key_changes_its_workspaces_own_skill_in_place_and_the_skill_records_the_key(kitchen):
    own = kitchen.skills["own"]
    changed = _done(kitchen, UPDATE, {"skill_id": own, "content": "Greet each table by name."})
    assert (changed["skill_id"], changed["forked"], changed[said.CHANGED_BY_KEY]) == (own, False, kitchen.principal)
    assert said.CHANGED_SAYS in changed["message"]
    row = _skill(kitchen, own)
    assert (row.prompt_template, row.created_by) == ("Greet each table by name.", None)  # who made it stays
    assert row.skill_metadata[said.CHANGED_BY_KEY] == kitchen.principal


def test_a_persons_later_edit_keeps_the_record_that_a_key_changed_the_skill(kitchen):
    from modules.tools.discovery.handlers_skills import update_skill

    own = kitchen.skills["own"]
    _done(kitchen, UPDATE, {"skill_id": own, "content": "Greet each table by name."})
    s = kitchen.new_session()
    try:
        edited = asyncio.run(update_skill(s, UUID(kitchen.ws), {"skill_id": own, "content": "Greet each table."}))
    finally:
        s.close()
    assert edited["success"] is True and said.CHANGED_BY_KEY not in edited
    row = _skill(kitchen, own)
    assert (row.prompt_template, row.skill_metadata[said.CHANGED_BY_KEY]) == ("Greet each table.", kitchen.principal)


def test_a_keys_new_skill_may_not_take_the_name_of_a_skill_the_workspace_can_use(kitchen):
    for taken in (f"PLATING-{kitchen.tag}", f" Menu-{kitchen.tag} "):
        refused = _refused(kitchen, CREATE, {"name": taken, "content": "Plate from the right."})
        assert refused == said.NAME_TAKEN, taken
    assert count(kitchen.new_session, NAMED, w=kitchen.ws, n=f"PLATING-{kitchen.tag}") == 0
    assert count(kitchen.new_session, NAMED, w=kitchen.ws, n=f"Menu-{kitchen.tag}") == 0


def test_a_persons_new_skill_may_take_a_marketplace_skills_name_as_before(kitchen):
    from modules.tools.discovery.handlers_skills import create_workspace_skill

    name = f"PLATING-{kitchen.tag}"
    s = kitchen.new_session()
    try:
        made = asyncio.run(create_workspace_skill(s, UUID(kitchen.ws), {"name": name, "content": "Plate."}))
    finally:
        s.close()
    assert made["success"] is True and count(kitchen.new_session, NAMED, w=kitchen.ws, n=name) == 1


def test_a_marketplace_skill_is_never_forked_and_no_agent_is_moved(kitchen):
    market = kitchen.skills["market"]
    before = count(kitchen.new_session, OWN_SKILLS, w=kitchen.ws)
    said_back = _refused(kitchen, UPDATE, {"skill_id": market, "content": "Plate from the right."})
    assert said_back == said.MARKETPLACE_SKILL.format(name=f"plating-{kitchen.tag}")
    assert count(kitchen.new_session, OWN_SKILLS, w=kitchen.ws) == before
    assert count(kitchen.new_session, HOLDS, a=kitchen.baker, s=market) == 1  # still holds the original
    assert _skill(kitchen, market).prompt_template == "Plate from the left."


def test_a_skill_that_brings_tools_or_is_another_workspaces_is_not_changed(kitchen):
    tools, theirs = kitchen.skills["tools"], kitchen.skills["theirs"]
    assert _refused(kitchen, UPDATE, {"skill_id": tools, "content": "x"}) == said.BRINGS_MORE.format(
        name=f"till-{kitchen.tag}")
    assert _refused(kitchen, UPDATE, {"skill_id": theirs, "content": "x"}) == said.NOT_FOUND.format(skill_id=theirs)
    missing = _refused(kitchen, UPDATE, {"skill_id": NO_SUCH_SKILL, "content": "x"})
    assert missing == said.NOT_FOUND.format(skill_id=NO_SUCH_SKILL)
    assert _skill(kitchen, theirs).prompt_template == "Greet each table."
    acknowledged = _refused(kitchen, UPDATE, {"skill_id": kitchen.skills["own"], "content": "x",
                                              "acknowledge_warnings": False})
    assert acknowledged == said.ACKNOWLEDGE


def test_a_delete_waits_for_a_person_and_its_card_names_the_skill(kitchen):
    own = kitchen.skills["own"]
    reason = _waits(kitchen, DELETE, {"skill_id": own})
    assert f"'menu-{kitchen.tag}' (skill #{own}), no agent holds it" in reason
    assert _skill(kitchen, own) is not None


def test_a_deletes_card_says_how_many_of_the_workspaces_agents_lose_the_skill(kitchen):
    own = kitchen.skills["own"]
    s = kitchen.new_session()
    cook = add_agent(s, kitchen.ws, f"Cook {kitchen.tag}")
    for agent in (kitchen.baker, cook):
        s.execute(text("INSERT INTO agent_skills (agent_id, skill_id) VALUES (:a, :s)"), {"a": agent, "s": own})
    s.commit()
    s.close()
    reason = _waits(kitchen, DELETE, {"skill_id": own})
    assert f"'menu-{kitchen.tag}' (skill #{own}), 2 agents hold it and lose it" in reason
    assert count(kitchen.new_session, HOLDS, a=cook, s=own) == 1  # nothing deleted before a person's yes


@pytest.mark.parametrize("which", ["theirs", "market"])
def test_a_skill_the_workspace_does_not_own_is_not_found_and_nobody_is_asked(kitchen, which):
    skill_id = kitchen.skills[which]
    assert _refused(kitchen, DELETE, {"skill_id": skill_id}) == said.NOT_FOUND.format(skill_id=skill_id)
    assert _skill(kitchen, skill_id) is not None


def test_the_granted_delete_deletes_only_the_workspaces_own_skill(kitchen):
    from modules.tools.discovery.handlers_skills import delete_workspace_skill

    theirs = kitchen.skills["theirs"]
    refused = _on_a_keys_turn(kitchen, delete_workspace_skill, {"skill_id": theirs})
    assert (refused["success"], refused["error"]) == (False, said.NOT_FOUND.format(skill_id=theirs))
    assert _skill(kitchen, theirs) is not None
    done = _on_a_keys_turn(kitchen, delete_workspace_skill, {"skill_id": kitchen.skills["quiet"]})
    assert done["success"] is True and _skill(kitchen, kitchen.skills["quiet"]) is None


class _NoWorker:
    """The workspace worker, never reached while a run waits for a person."""

    def __init__(self, workspace_id):
        raise AssertionError("nothing runs before a person says yes")


def test_a_script_run_waits_for_a_person_and_its_card_names_skill_script_and_arguments(kitchen, monkeypatch):
    monkeypatch.setattr("core.workspace_client.WorkspaceClient", _NoWorker)
    reason = _waits(kitchen, RUN, {"skill": f"menu-{kitchen.tag}", "script": "count.py", "args": "--day mon"})
    own = kitchen.skills["own"]
    assert f"'menu-{kitchen.tag}' (skill #{own}), script count.py, arguments '--day mon'" in reason


def _run_refusals(kitchen):
    from modules.tools.discovery.catalogue_key_cards import SHOWN
    from modules.tools.discovery.handlers_skill_runtime import NOT_AVAILABLE, SCRIPTS_OFF

    menu = f"menu-{kitchen.tag}"
    return [
        ({"skill": menu, "script": "count.py", "interpreter": "bash"}, said.INTERPRETER),
        ({"skill": menu, "script": "count.py", "args": "mon; rm -rf /"}, said.NOT_PLAIN),
        ({"skill": menu, "script": "count.py", "args": "mon\nreboot"}, said.NOT_PLAIN),
        ({"skill": menu, "script": "$(reboot).py"}, said.NOT_PLAIN),
        ({"skill": menu, "script": "c" * (SHOWN - 2) + ".py"}, said.TOO_LONG),
        ({"skill": menu, "script": "count.py", "args": "--day " + "m" * (SHOWN - 5)}, said.TOO_LONG),
        ({"skill": f"quiet-{kitchen.tag}", "script": "count.py"}, SCRIPTS_OFF.format(name=f"quiet-{kitchen.tag}")),
        ({"skill": f"closed-{kitchen.tag}", "script": "count.py"}, NOT_AVAILABLE.format(name=f"closed-{kitchen.tag}")),
        ({"skill": f"theirs-{kitchen.tag}", "script": "count.py"}, NOT_AVAILABLE.format(name=f"theirs-{kitchen.tag}")),
        ({"skill": "%", "script": "count.py"}, NOT_AVAILABLE.format(name="%")),
    ]


def test_a_script_run_the_keys_rule_refuses_is_never_asked_about(kitchen):
    for params, sentence in _run_refusals(kitchen):
        assert _refused(kitchen, RUN, params) == sentence, params


class _Worker:
    """The workspace worker, stood in: CI has none. It keeps what it was asked to write and run."""

    commands: list = []

    def __init__(self, workspace_id):
        self.workspace_id = workspace_id

    async def write_file(self, path, content):
        return {"success": True}

    async def exec_command(self, command, cwd, timeout):
        _Worker.commands.append(command)
        return {"success": True, "exit_code": 0, "stdout": "42 covers", "stderr": ""}


def test_the_granted_script_run_runs_with_the_arguments_as_sent(kitchen, monkeypatch):
    from modules.tools.discovery.handlers_skill_runtime import run_skill_script

    _Worker.commands = []
    monkeypatch.setattr("core.workspace_client.WorkspaceClient", _Worker)
    monkeypatch.setattr("modules.agents.services.skill_portability.collect_skill_bundle",
                        lambda path: {"scripts/count.py": "print(42)"})
    done = _on_a_keys_turn(kitchen, run_skill_script, {"skill": f"menu-{kitchen.tag}", "script": "count.py",
                                                       "args": "--day mon"})
    assert (done["success"], done["stdout"]) == (True, "42 covers")
    assert _Worker.commands == ["python scripts/count.py --day mon"]
    refused = _on_a_keys_turn(kitchen, run_skill_script, {"skill": f"menu-{kitchen.tag}", "script": "count.py",
                                                          "args": "mon && reboot"})
    assert (refused["success"], refused["error"]) == (False, said.NOT_PLAIN) and len(_Worker.commands) == 1


def test_a_call_with_no_actor_acts_on_a_skill_only_on_a_server_keys_turn(new_session):
    from core.security.hierarchy_permissions import TARGET_SKILL, TARGET_TASK, can_actor_modify
    from core.security.surface import SERVER_KEY, WIDGET, turn_surface

    s = new_session()
    try:
        def decide(target_type, target_id=None):
            return can_actor_modify(s, actor_agent_id=None, target_type=target_type, workspace_id=uuid.uuid4(),
                                    target_id=target_id)

        with turn_surface(SERVER_KEY, WRITE, key=A_KEY):
            allowed, task = decide(TARGET_SKILL, 7), decide(TARGET_TASK)
        with turn_surface(WIDGET, ("chat",)):
            widget = decide(TARGET_SKILL, 7)
        off = decide(TARGET_SKILL, 7)
    finally:
        s.close()
    assert (allowed.allowed, allowed.reason) == (True, "server_key_skill")
    for refused in (task, widget, off):
        assert (refused.allowed, refused.reason) == (False, "anonymous_actor")


@pytest.mark.parametrize("action", [CREATE, UPDATE, DELETE, RUN])
def test_a_key_without_the_scope_is_refused_in_the_gates_words(kitchen, action):
    own = kitchen.skills["own"]
    params = {CREATE: {"name": "x", "content": "x"}, UPDATE: {"skill_id": own, "content": "x"},
              DELETE: {"skill_id": own}, RUN: {"skill": f"menu-{kitchen.tag}", "script": "count.py"}}[action]
    for reply in (call_tool(kitchen.client, kitchen.keys[READ], action, params), _run(kitchen, action, params, READ)):
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert grants(kitchen.new_session, kitchen.ws) == 0
