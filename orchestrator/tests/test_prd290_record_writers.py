"""PRD-290 US-104 (D6): which agents write a module's records through the record tools.

A module whose one part holds §11.1's two types (``tests/helpers_prd288_w3_records_http.py``), stored and switched on
through the real services, and the workspace's owner asking. Each tool is called as the executor calls it, with the
server's ``_driving_user_id``, ``_agent_id`` and ``_turn_id``:

* one of the module's own agents (a workspace copy of a source row the module owns) and the workspace's Auto create
  and change its records (fields and a declared action), as the person who asked;
* any other agent is refused a create and a change with one sentence naming the module, and nothing is written: a
  workspace agent of its own, another module's agent, another workspace's Auto, a system agent with another
  workspace's Auto slug, an agent with this workspace's Auto slug that is no system agent, a copy with no source, and
  a copy of a source row under the module's id that the module does not own;
* a refused create or change is not counted against the turn;
* other agents still list and read the records, as the person who asked;
* a write that names no agent is refused, and an agent the model names through the real executor is never the
  writer: the executor puts back only the server's.

Real Postgres, rolled back at the end. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from config import config
from consumers.chatbot.service import build_tool_caller_context
from core.models.core import Agent
from modules.tools.discovery import handlers_module_record_wait as waits
from modules.tools.discovery import handlers_module_records as tools
from modules.tools.discovery import record_tool_agent
from modules.tools.discovery.module_record_writers import NOT_A_WRITER
from modules.tools.discovery.platform_executor import PlatformActionExecutor
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as r
from tests import helpers_prd290_w1_brings as b

CREATE, CHANGE = "platform_create_module_record", "platform_change_module_record"
INCIDENT = "incident"
LOW = {"severity": "low"}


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


@pytest.fixture
def mod(db, ws):
    return r.module_on(db, ws)


@pytest.fixture
def owner(db, ws):
    ctx, pk = h.member(db, ws, "owner")
    return r.client(db, ctx), pk


def _workspace_agent(db, ws, name: str, **columns) -> Agent:
    """An agent row of ``ws`` called ``name``, with ``columns`` over a plain workspace agent's."""
    row = Agent(**{"agent_type": "custom", "owner_type": "workspace", "owner_id": str(ws), "status": "active",
                   **columns, "name": name, "workspace_id": ws})
    db.add(row)
    db.commit()  # committed (a savepoint released): a refused write's rollback keeps it
    return row


def _copy_of(db, ws, owner_type: str, owner_id: str) -> int:
    """A workspace agent cloned from a source row owned by ``owner_type`` ``owner_id`` (no workspace)."""
    source = Agent(name="Source", agent_type="custom", owner_type=owner_type, owner_id=owner_id, workspace_id=None,
                   status="active")
    db.add(source)
    db.commit()
    return _workspace_agent(db, ws, "Copy", cloned_from_id=source.id).id


def _said(pk, agent_id, turn_id=None) -> dict:
    """The parameters the executor hands the tool for the owner's call by ``agent_id`` (None: no agent)."""
    said = {"_driving_user_id": pk, "_turn_id": turn_id or f"turn-{uuid.uuid4().hex}"}
    return {**said, "_agent_id": agent_id} if agent_id is not None else said


def _call(handler, db, ws, said, **params):
    return asyncio.run(handler(db, ws, {**params, **said}))


def _made(client, mid) -> dict:
    made = client.post(r.url(mid, f"/{INCIDENT}"), json={"data": r.INCIDENT})
    assert made.status_code == 201, made.text
    return made.json()


def _count(client, mid) -> int:
    return client.get(r.url(mid, f"/{INCIDENT}/count")).json()["count"]


def _writes_and_changes(db, ws, mod, said) -> None:
    made = _call(tools.create_module_record, db, ws, said, module_id=mod.id, type=INCIDENT, data=r.INCIDENT)
    assert made["success"] is True, made
    record_id = made[tools.RECORD_DATA_KEY]["id"]
    changed = _call(tools.change_module_record, db, ws, said, module_id=mod.id, type=INCIDENT, record_id=record_id,
                    data=LOW)
    assert changed["success"] is True and changed[tools.RECORD_DATA_KEY]["data"]["severity"] == "low", changed
    closed = _call(tools.change_module_record, db, ws, said, module_id=mod.id, type=INCIDENT, record_id=record_id,
                   action="close")
    assert closed["success"] is True and closed[tools.RECORD_DATA_KEY]["data"]["status"] == "closed", closed


# ── the module's own agents and Auto write ────────────────────────────────────

def test_the_modules_own_agent_creates_and_changes_its_records(db, ws, mod, owner):
    agent = b.module_agent(db, ws, mod.id, "Watchkeeper")
    _writes_and_changes(db, ws, mod, _said(owner[1], agent.id))


def test_auto_creates_and_changes_a_modules_records(db, ws, mod, owner):
    _writes_and_changes(db, ws, mod, _said(owner[1], b.auto(db, ws).id))


# ── any other agent reads, and is refused a write ─────────────────────────────

OTHERS = {
    "a workspace agent": lambda db, ws, mid: _workspace_agent(db, ws, "Scout").id,
    "another module's agent": lambda db, ws, mid: b.module_agent(db, ws, h.module_id(), "Deckhand").id,
    "another workspace's Auto": lambda db, ws, mid: b.auto(db, h.workspace(db)).id,
    "a system agent with another workspace's Auto slug": lambda db, ws, mid: _workspace_agent(
        db, ws, "Auto", agent_type="orchestrator", is_system_agent=True, slug=f"auto-{uuid.uuid4()}").id,
    "an agent with this workspace's Auto slug that is no system agent": lambda db, ws, mid: _workspace_agent(
        db, ws, "Auto", slug=f"auto-{ws}", is_system_agent=False).id,
    "a copy with no source": lambda db, ws, mid: _workspace_agent(db, ws, "Copy", cloned_from_id=None).id,
    "a copy of a Marketplace row under the module's id": lambda db, ws, mid: _copy_of(db, ws, "marketplace", mid),
    "a copy of a workspace row under the module's id": lambda db, ws, mid: _copy_of(db, ws, "workspace", mid),
}


def _not_a_writer(mid: str) -> dict:
    return {"success": False, "error": NOT_A_WRITER.format(module=mid)}


@pytest.mark.parametrize("who", sorted(OTHERS))
def test_another_agent_is_refused_a_create_and_a_change_and_nothing_is_written(db, ws, mod, owner, who):
    client, pk = owner
    made = _made(client, mod.id)
    said = _said(pk, OTHERS[who](db, ws, mod.id))
    assert _call(tools.create_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 data=r.INCIDENT) == _not_a_writer(mod.id)
    assert _call(tools.change_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 record_id=made["id"], data=LOW) == _not_a_writer(mod.id)
    assert _call(tools.change_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 record_id=made["id"], action="close") == _not_a_writer(mod.id)
    assert _count(client, mod.id) == 1
    assert client.get(r.url(mod.id, f"/{INCIDENT}/{made['id']}")).json()["data"] == made["data"]


@pytest.mark.parametrize("who", ["a workspace agent", "another module's agent"])
def test_another_agent_still_lists_and_reads_the_records(db, ws, mod, owner, who):
    client, pk = owner
    made = _made(client, mod.id)
    said = _said(pk, OTHERS[who](db, ws, mod.id))
    listed = _call(tools.list_module_records, db, ws, said, module_id=mod.id, type=INCIDENT)
    assert listed["success"] is True and [seen["id"] for seen in listed[tools.RECORD_DATA_KEY]] == [made["id"]]
    got = _call(waits.get_module_record, db, ws, said, module_id=mod.id, type=INCIDENT, record_id=made["id"])
    assert got["success"] is True and got[tools.RECORD_DATA_KEY]["id"] == made["id"]


def test_a_write_that_names_no_agent_is_refused(db, ws, mod, owner):
    client, pk = owner
    made = _made(client, mod.id)
    said = _said(pk, None)
    assert _call(tools.create_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 data=r.INCIDENT) == _not_a_writer(mod.id)
    assert _call(tools.change_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 record_id=made["id"], data=LOW) == _not_a_writer(mod.id)
    assert _count(client, mod.id) == 1


# ── the agent is the server's, never the model's ──────────────────────────────

def _handed(db, ws, tool, params, pk, runtime_agent):
    """What the real executor hands the record handler when the model wrote a module agent's ``_agent_id`` and
    ``_agent_name`` and the runtime's agent is ``runtime_agent`` (None: the context names none)."""
    context = build_tool_caller_context(user_query="Close the incident", conversation_id=None,
                                        turn_id=uuid.uuid4().hex, driving_clerk=None, prior_action=None,
                                        driving_user_id=pk)
    context = record_tool_agent.with_calling_agent(context, tool, runtime_agent)
    return PlatformActionExecutor(db, ws)._server_params(tool, params, context, False)


@pytest.mark.parametrize("tool", [CREATE, CHANGE])
@pytest.mark.parametrize("runtime", ["a workspace agent", "none"])
def test_a_module_agent_the_model_names_is_not_the_writer(db, ws, mod, owner, tool, runtime):
    client, pk = owner
    made = _made(client, mod.id)
    own = b.module_agent(db, ws, mod.id, "Watchkeeper")
    runtime_agent = _workspace_agent(db, ws, "Scout").id if runtime != "none" else None
    forged = {"_agent_id": own.id, "_agent_name": own.name}
    params = ({"module_id": mod.id, "type": INCIDENT, "data": r.INCIDENT} if tool == CREATE else
              {"module_id": mod.id, "type": INCIDENT, "record_id": made["id"], "data": LOW})
    handed = _handed(db, ws, tool, {**params, **forged}, pk, runtime_agent)
    assert handed.get("_agent_id") == runtime_agent and "_agent_name" not in handed
    handler = tools.create_module_record if tool == CREATE else tools.change_module_record
    assert asyncio.run(handler(db, ws, handed)) == _not_a_writer(mod.id)
    assert _count(client, mod.id) == 1


# ── a refused write takes nothing from the turn ───────────────────────────────

def _write(db, ws, said, kind, mid, record_id):
    if kind == "create":
        return _call(tools.create_module_record, db, ws, said, module_id=mid, type=INCIDENT, data=r.INCIDENT)
    return _call(tools.change_module_record, db, ws, said, module_id=mid, type=INCIDENT, record_id=record_id,
                 data=LOW)


@pytest.mark.parametrize("kind", ["create", "change"])
def test_a_refused_write_is_not_counted_against_the_turn(db, ws, mod, owner, monkeypatch, kind):
    monkeypatch.setattr(config, "MODULE_RECORD_TOOL_WRITES_PER_TURN", 1)
    client, pk = owner
    made = _made(client, mod.id)
    turn = f"turn-{uuid.uuid4().hex}"
    other = _said(pk, _workspace_agent(db, ws, "Scout").id, turn)
    own = _said(pk, b.module_agent(db, ws, mod.id, "Watchkeeper").id, turn)
    assert _write(db, ws, other, kind, mod.id, made["id"]) == _not_a_writer(mod.id)
    written = _write(db, ws, own, kind, mod.id, made["id"])
    assert written["success"] is True, written
    assert _write(db, ws, own, kind, mod.id, made["id"]) == {
        "success": False, "error": tools.TOO_MANY_WRITES.format(limit=1)}
