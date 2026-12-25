"""PRD-320 US-303: a read or a change that an API pack of the workspace offers is a check, and the pack says all about it."""
from __future__ import annotations

import asyncio
import copy
import json
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List

import httpx
import pytest
from sqlalchemy import text

from config import config
from core.models.tool_assignments import WorkspaceToolConfig
from modules.tools.partner import client, runner
from modules.tools.partner.limits import reset_limits
from modules.tools.partner.pack import PackError, parse_pack
from modules.tools.partner.store import AGENTS_KEY, PACK_KEY, WORKFLOWS_KEY
from services.workflow_engine import store
from services.workflow_engine.checks import checks_here
from services.workflow_engine.checks.base import Call, CheckFailed, NoAnswer
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.guide import guide
from tests.helpers_prd320 import flow

pytest_plugins = ("tests.helpers_prd320",)

PACKS = Path(__file__).resolve().parents[1] / "modules" / "tools" / "partner" / "packs"
KEEP = {"root": "", "keep": ["id", "state", "size", "ready", "at", "about", "lines"], "max_chars": 2000}
ID = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
READ = {"name": "get_door", "description": "Read a door", "method": "GET", "path": "/doors/{id}", "parameters": ID, "response": KEEP,
        "check": {"title": "Read a door", "says": "Read door {id}", "gives": {
            "state": {"path": "state"}, "size": {"kind": "number", "path": "size"}, "ready": {"kind": "yes/no", "path": "ready"},
            "at": {"kind": "time", "path": "at", "utc": True}}}}
OPEN = {"name": "open_door", "description": "Open a door", "method": "POST", "path": "/doors/{id}/open", "risk": "external_write", "parameters": ID,
        "body": {"type": "object", "additionalProperties": False, "required": ["how"], "properties": {"how": {"type": "string", "enum": ["wide", "narrow"]}}},
        "response": KEEP, "check": {"title": "Open a door", "says": "Open door {id} {how}", "gives": {"state": {"path": "state"}},
                                    "permission": "workspace:manage",
                                    "already": {"operation": "get_door", "inputs": {"id": "id"}, "when": {"state": "open"}, "gives": {"state": "state"}}}}
DOOR = {"id": "d1", "state": "shut", "size": 3, "ready": True, "at": "2026-12-25 10:00:00"}


def pack(*operations: Any, name: str = "doors") -> Dict[str, Any]:
    return {"schema": "automatos-partner-pack/v2", "name": name, "title": "Doors", "version": "1.0.0", "auth_driver": "generic_api",
            "tools": [{"name": "doors", "description": "Doors", "operations": copy.deepcopy(list(operations or (READ, OPEN)))}]}


@pytest.fixture
def answers(monkeypatch):
    """What the other system answers, by method and path. Everything that was sent is kept."""
    said: Dict[str, Callable[[httpx.Request], httpx.Response]] = {}
    sent: List[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return said[f"{request.method} {request.url.path}"](request)

    monkeypatch.setattr(config, "PARTNER_TOOLS_ENABLED", True)
    monkeypatch.setattr(runner, "credential_fields", lambda *_: {"base_url": "https://doors.example", "api_key": "k"})
    monkeypatch.setattr(runner, "record_call", lambda *_, **__: None)

    async def send(method: str, url: str, headers: Any, json_body: Any = None) -> client.Answer:
        answer = handle(httpx.Request(method, url, json=json_body) if json_body is not None else httpx.Request(method, url))
        return client.Answer(answer.status_code, answer.content)

    async def get(url: str, headers: Any) -> client.Answer:
        return await send("GET", url, headers)
    monkeypatch.setattr(client, "request", send)
    monkeypatch.setattr(client, "get", get)
    reset_limits()
    return said, sent


def install(world, data: Dict[str, Any], **more: Any) -> None:
    with world.sessions() as db:
        db.add(WorkspaceToolConfig(workspace_id=world.id, tool_id=f"partner:{data['name']}", display_name="x", enabled=True, configuration={
            PACK_KEY: parse_pack(data).as_stored(), AGENTS_KEY: [], WORKFLOWS_KEY: True, **more}))
        db.commit()


@pytest.fixture
def here(world, answers):
    install(world, pack())
    with world.sessions() as db:
        yield checks_here(db, world.id)


def call(world, **inputs: Any) -> Call:
    return Call(world.id, uuid.uuid4(), "step", inputs)


def json_of(value: Any, status: int = 200) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _request: httpx.Response(status, json=value)


def test_a_read_and_a_change_are_checks(world, here):
    read, change = here["doors.get-door"], here["doors.open-door"]
    assert (dict(read.takes), read.changes, read.looks) == ({"id": "text"}, False, True)
    assert dict(read.gives) == {"state": "text", "size": "number", "ready": "yes/no", "at": "time"}
    assert (dict(change.takes), change.changes, change.permission) == ({"id": "text", "how": {"one_of": ["wide", "narrow"]}}, True, "workspace:manage")
    assert change.in_words({"id": "d1", "how": "wide"}) == "Open door d1 wide"


def test_a_file_can_use_one(world, here):
    step = "  - {id: door, title: Look, check: doors.get-door, with: {id: d1}}\n"
    assert parse(flow(step), here)
    with pytest.raises(BadWorkflow, match="changes something, and a run can reach it with no approval"):
        parse(flow("  - {id: door, title: Open, check: doors.open-door, with: {id: d1, how: wide}}\n"), here)


def test_a_file_can_be_mended_when_its_pack_is_gone(world, here):
    """The way out is a new version that does without it, so the old one must not stand in the way."""
    before = flow("  - {id: door, title: Look, check: doors.get-door, with: {id: d1}}\n", name="looks")
    found = world.save(before)
    with world.sessions() as db:
        db.query(WorkspaceToolConfig).filter(WorkspaceToolConfig.workspace_id == world.id).delete()
        db.commit()
        after = store.save(db, world.id, found, flow("  - {id: say, title: Say it, tell: [role:editor], says: Look yourself}\n", name="looks"),
                           saved_by=world.people["editor"], based_on=1)
        assert after.version == 2 and store.may_run(db, store.definition(db, world.id, found)).version == 2


def test_auto_is_told_of_it(world, here, answers):
    with world.sessions() as db:
        assert "`doors.get-door`: Read a door. Takes id (text)" in guide(db, world.id)


def test_a_read_gives_each_part_in_its_kind(world, here, answers):
    answers[0]["GET /doors/d1"] = json_of(DOOR)
    assert asyncio.run(here["doors.get-door"].do(call(world, id="d1"))) == {
        "state": "shut", "size": 3, "ready": True, "at": "2026-12-25T10:00:00+00:00"}


@pytest.mark.parametrize("answer, why", [
    ({**DOOR, "size": "3"}, "size is not number"), ({**DOOR, "at": ""}, "has no at"), ({**DOOR, "at": "soon"}, "at is not time")])
def test_a_part_that_is_not_there_or_is_something_else_is_a_no(world, here, answers, answer, why):
    answers[0]["GET /doors/d1"] = json_of(answer)
    with pytest.raises(CheckFailed, match=why):
        asyncio.run(here["doors.get-door"].do(call(world, id="d1")))


def test_a_change_is_sent_with_its_body(world, here, answers):
    said, sent = answers
    said["POST /doors/d1/open"] = json_of({"state": "open"})
    assert asyncio.run(here["doors.open-door"].do(call(world, id="d1", how="wide"))) == {"state": "open"}
    assert json.loads(sent[0].content) == {"how": "wide"}


def test_it_is_asked_whether_the_change_is_there(world, here, answers):
    said, _ = answers
    said["GET /doors/d1"] = json_of(DOOR)
    already = here["doors.open-door"].already
    assert asyncio.run(already(call(world, id="d1", how="wide"))) is None
    said["GET /doors/d1"] = json_of({**DOOR, "state": "open"})
    assert asyncio.run(already(call(world, id="d1", how="wide"))) == {"state": "open"}


@pytest.mark.parametrize("status, read, change", [
    (400, CheckFailed, CheckFailed), (404, CheckFailed, CheckFailed), (429, NoAnswer, NoAnswer), (500, NoAnswer, NoAnswer), (503, NoAnswer, NoAnswer)])
def test_a_refusal_is_a_no_and_a_fault_is_no_answer(world, here, answers, status, read, change):
    said, _ = answers
    said["GET /doors/d1"] = said["POST /doors/d1/open"] = json_of({}, status)
    with pytest.raises(read):
        asyncio.run(here["doors.get-door"].do(call(world, id="d1")))
    with pytest.raises(change):
        asyncio.run(here["doors.open-door"].do(call(world, id="d1", how="wide")))


def test_an_answer_to_a_change_that_cannot_be_read_does_not_say_that_it_was_not_made(world, here, answers):
    said, _ = answers
    said["GET /doors/d1"] = lambda _: httpx.Response(200, text="<html>")
    with pytest.raises(CheckFailed):
        asyncio.run(here["doors.get-door"].do(call(world, id="d1")))
    for nothing in (httpx.Response(200, text="<html>"), httpx.Response(204), httpx.Response(200, json=None)):
        said["POST /doors/d1/open"] = lambda _, nothing=nothing: nothing
        with pytest.raises(NoAnswer):
            asyncio.run(here["doors.open-door"].do(call(world, id="d1", how="wide")))


# --- who may use it --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("more", [{WORKFLOWS_KEY: False}, {WORKFLOWS_KEY: None}, {"module_id": "not-here"}])
def test_only_when_whoever_installed_it_said_so(world, answers, more):
    install(world, pack(), **more)
    with world.sessions() as db:
        assert "doors.get-door" not in checks_here(db, world.id)


def test_not_when_api_packs_are_off_here(world, here, monkeypatch):
    monkeypatch.setattr(config, "PARTNER_TOOLS_ENABLED", False)
    with world.sessions() as db:
        assert "doors.get-door" not in checks_here(db, world.id)


def test_a_change_that_needs_a_permission_nobody_has_is_not_offered(world, answers):
    install(world, pack(READ, {**OPEN, "check": {**OPEN["check"], "permission": "doors:open"}}))
    with world.sessions() as db:
        found = checks_here(db, world.id)
        assert "doors.get-door" in found and "doors.open-door" not in found


# --- what a pack may say ----------------------------------------------------------------------------------------------------------------

def _without(operation, name):
    return {**operation, "check": {key: value for key, value in operation["check"].items() if key != name}}


def _with(operation, **more):
    return {**operation, "check": {**operation["check"], **more}}


@pytest.mark.parametrize("operations, why", [
    ((READ, _without(OPEN, "permission")), "names the permission it needs"),
    ((READ, _without(OPEN, "already")), "names the permission it needs"),
    ((_with(READ, permission="workspace:manage"),), "one that reads names neither"),
    ((OPEN,), "'get_door' is not a read of the same tool"),
    ((_with(READ, says="Read {door}"),), "names \\['door'\\]"),
    ((_with(READ, gives={"who": {"path": "owner.name"}}),), "does not keep \\['owner.name'\\]"),
    ((_with(READ, gives={"Who": {"path": "state"}}),), "small letters"),
    ((READ, _with(OPEN, already={**OPEN["check"]["already"], "inputs": {}})), "needs \\['id'\\]"),
])
def test_a_pack_that_leaves_something_out_is_refused(operations, why):
    with pytest.raises(PackError, match=why):
        parse_pack(pack(*operations))


def test_an_old_pack_has_no_checks():
    old = pack({key: value for key, value in READ.items() if key != "method"})
    old.update(schema="automatos-partner-pack/v1")
    del old["auth_driver"]
    with pytest.raises(PackError, match="does not accept \\['check'\\]"):
        parse_pack(old)


@pytest.mark.parametrize("path", sorted(PACKS.glob("*.json")), ids=lambda path: path.stem)
def test_every_pack_that_comes_with_automatos_can_be_installed(path):
    parsed = parse_pack(json.loads(path.read_text(encoding="utf-8")))
    assert parse_pack(parsed.as_stored()) == parsed


@pytest.mark.parametrize("name", ["servicenow_v1", "jira_v1"])
def test_the_ticket_packs_only_read(name):
    parsed = parse_pack(json.loads((PACKS / f"{name}.json").read_text(encoding="utf-8")))
    assert {one.method for tool in parsed.tools for one in tool.operations} == {"GET"}


# --- the switch -------------------------------------------------------------------------------------------------------------------------

def test_the_switch_is_kept_when_the_credential_is_changed(world, monkeypatch):
    from modules.tools.partner import store
    monkeypatch.setattr(store, "_check_credential", lambda *_, **__: None)
    with world.sessions() as db:
        db.execute(text("INSERT INTO credential_types (name, display_name, schema_definition) VALUES ('door_key', 'x', '{}') ON CONFLICT DO NOTHING"))
        key = lambda name: db.execute(text(  # noqa: E731
            "INSERT INTO credentials (name, credential_type_id, encrypted_data, environment, workspace_id, is_active) "
            "SELECT :name, id, 'x', 'production', :ws, true FROM credential_types WHERE name = 'door_key' RETURNING id"), {"name": name, "ws": world.id}).scalar()
        one, other = key("one"), key("other")
        assert store.install_pack(db, world.id, parse_pack(pack()), one, workflows=True).workflows
        assert store.set_pack_credential(db, world.id, "doors", other).workflows
        assert [found.workflows for found in store.installed_packs(db, world.id)] == [True]
        store.install_pack(db, world.id, parse_pack(pack()), one)
        assert [found.workflows for found in store.installed_packs(db, world.id)] == [False]


# --- the two packs for tickets ------------------------------------------------------------------------------------------------------------

CHANGE = {"sys_id": "a" * 32, "number": "CHG0030001", "short_description": "Deploy web 4.2", "description": "acme/web #12", "type": "normal",
          "state": "-1", "approval": "approved", "start_date": "2026-12-28 22:00:00", "end_date": "2026-12-28 23:30:00"}


@pytest.fixture
def servicenow(world, answers):
    said, _ = answers
    install(world, json.loads((PACKS / "servicenow_v1.json").read_text(encoding="utf-8")))
    said["GET /api/now/table/change_request"] = json_of({"result": [CHANGE]})
    said["GET /api/now/table/sysapproval_approver"] = json_of({"result": [{"state": "approved", "sys_updated_by": "ann"}, {"state": "approved", "sys_updated_by": "bob"}]})
    said["GET /api/now/table/sys_user"] = json_of({"result": [{"user_name": "automatos"}]})
    with world.sessions() as db:
        yield said, checks_here(db, world.id)


def test_a_servicenow_change_says_who_approved_it(world, servicenow):
    _, checks = servicenow
    found = asyncio.run(checks["servicenow.change"].ticket(call(world, number="CHG0030001")))
    assert found.gave == {"title": "Deploy web 4.2", "type": "normal", "state": "-1", "approval": "approved"}
    assert (list(found.set_by), found.ours) == (["ann", "bob"], "automatos")
    assert "acme/web #12" in found.says and "CHG0030001" in found.says


def test_its_window_is_read_in_utc(world, servicenow):
    _, checks = servicenow
    assert asyncio.run(checks["servicenow.change-window"].do(call(world, number="CHG0030001"))) == {
        "opens": "2026-12-28T22:00:00+00:00", "closes": "2026-12-28T23:30:00+00:00", "type": "normal"}


def test_another_change_than_was_asked_for_is_refused(world, servicenow):
    said, checks = servicenow
    said["GET /api/now/table/change_request"] = json_of({"result": [{**CHANGE, "number": "CHG0039999"}]})
    with pytest.raises(CheckFailed, match="answered with another record"):
        asyncio.run(checks["servicenow.change"].do(call(world, number="CHG0030001")))


@pytest.mark.parametrize("rows, why", [([], "no such record"), ([CHANGE, CHANGE], "More than one record")])
def test_no_change_and_two_changes_are_both_a_no(world, servicenow, rows, why):
    said, checks = servicenow
    said["GET /api/now/table/change_request"] = json_of({"result": rows})
    with pytest.raises(CheckFailed, match=why):
        asyncio.run(checks["servicenow.change"].do(call(world, number="CHG0030001")))


def test_an_account_that_servicenow_does_not_name_is_a_no(world, servicenow):
    said, checks = servicenow
    said["GET /api/now/table/sys_user"] = json_of({"result": []})
    with pytest.raises(CheckFailed, match="which account this workspace signs in with"):
        asyncio.run(checks["servicenow.change"].ticket(call(world, number="CHG0030001")))


def test_a_list_of_approvers_that_does_not_fit_names_nobody(world, servicenow):
    said, checks = servicenow
    said["GET /api/now/table/sysapproval_approver"] = json_of({"result": [{"state": "approved", "sys_updated_by": f"person{n}"} for n in range(101)]})
    assert list(asyncio.run(checks["servicenow.change"].ticket(call(world, number="CHG0030001"))).set_by) == []


def test_a_jira_issue_says_who_set_its_status_last(world, answers):
    said, _ = answers
    install(world, json.loads((PACKS / "jira_v1.json").read_text(encoding="utf-8")))
    history = [{"author": {"accountId": "carl"}, "created": "3", "items": [{"field": "labels"}]},
               {"author": {"accountId": "ann"}, "created": "2", "items": [{"field": "assignee"}, {"field": "status"}]},
               {"author": {"accountId": "robot"}, "created": "1", "items": [{"field": "status"}]}]
    issue = {"key": "OPS-12", "fields": {"summary": "Deploy web 4.2", "description": None, "issuetype": {"name": "Change"}, "status": {"name": "Approved"}}}
    said["GET /rest/api/2/issue/OPS-12"] = lambda request: httpx.Response(
        200, json={"changelog": {"histories": history}} if "changelog" in str(request.url) else issue)
    said["GET /rest/api/2/myself"] = json_of({"accountId": "robot"})
    with world.sessions() as db:
        found = asyncio.run(checks_here(db, world.id)["jira.issue"].ticket(call(world, key="OPS-12")))
    assert (list(found.set_by), found.ours) == (["ann"], "robot")
    with world.sessions() as db:
        history[0]["items"] = [{"field": "description"}]  # after the yes, somebody wrote another change into it
        with pytest.raises(CheckFailed, match="What it says was changed after its status was set"):
            asyncio.run(checks_here(db, world.id)["jira.issue"].ticket(call(world, key="OPS-12")))
        source = checks_here(db, world.id)["jira.issue"].source()
    assert found.gave == {"title": "Deploy web 4.2", "type": "Change", "status": "Approved"}
    assert (source["pack"], len(source["digest"])) == ("jira", 64) and set(source) == {"pack", "version", "digest", "credential"}
