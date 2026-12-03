"""PRD-290 US-104 (D6): which agents write a module's records through the record tools.

A module whose one part holds §11.1's two types (``tests/helpers_prd288_w3_records_http.py``), stored and switched on
through the real services, and the workspace's owner asking. Each tool is called as the executor calls it, with the
server's ``_driving_user_id``, ``_agent_id`` and ``_turn_id``:

* one of the module's own agents (a workspace copy of a source row the module owns) and the workspace's Auto create
  and change its records (fields and a declared action), as the person who asked;
* a workspace agent of its own, another module's agent, and another workspace's Auto are refused a create and a
  change with one sentence naming the module, and nothing is written; a refused write is not counted against the turn;
* every one of them still lists and reads the records, as the person who asked;
* a write that names no agent is refused.

Real Postgres, rolled back at the end. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from config import config
from core.models.core import Agent
from modules.tools.discovery import handlers_module_record_wait as waits
from modules.tools.discovery import handlers_module_records as tools
from modules.tools.discovery.module_record_writers import NOT_A_WRITER
from services.module_host import entitlement
from services.module_host.entitlement import ProviderRegistry
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as r
from tests import helpers_prd290_w1_brings as b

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


def _workspace_agent(db, ws, name: str) -> Agent:
    row = Agent(name=name, agent_type="custom", owner_type="workspace", owner_id=str(ws), workspace_id=ws,
                status="active")
    db.add(row)
    db.flush()
    return row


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

def _others(db, ws) -> dict:
    """Agents that are not the module's: a workspace agent, another module's agent, another workspace's Auto."""
    return {
        "a workspace agent": _workspace_agent(db, ws, "Scout").id,
        "another module's agent": b.module_agent(db, ws, h.module_id(), "Deckhand").id,
        "another workspace's Auto": b.auto(db, h.workspace(db)).id,
    }


@pytest.mark.parametrize("who", ["a workspace agent", "another module's agent", "another workspace's Auto"])
def test_another_agent_is_refused_a_create_and_a_change_and_nothing_is_written(db, ws, mod, owner, who):
    client, pk = owner
    made = _made(client, mod.id)
    said = _said(pk, _others(db, ws)[who])
    refused = {"success": False, "error": NOT_A_WRITER.format(module=mod.id)}
    assert _call(tools.create_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 data=r.INCIDENT) == refused
    assert _call(tools.change_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 record_id=made["id"], data=LOW) == refused
    assert _call(tools.change_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 record_id=made["id"], action="close") == refused
    assert _count(client, mod.id) == 1
    assert client.get(r.url(mod.id, f"/{INCIDENT}/{made['id']}")).json()["data"] == made["data"]


@pytest.mark.parametrize("who", ["a workspace agent", "another module's agent"])
def test_another_agent_still_lists_and_reads_the_records(db, ws, mod, owner, who):
    client, pk = owner
    made = _made(client, mod.id)
    said = _said(pk, _others(db, ws)[who])
    listed = _call(tools.list_module_records, db, ws, said, module_id=mod.id, type=INCIDENT)
    assert listed["success"] is True and [seen["id"] for seen in listed[tools.RECORD_DATA_KEY]] == [made["id"]]
    got = _call(waits.get_module_record, db, ws, said, module_id=mod.id, type=INCIDENT, record_id=made["id"])
    assert got["success"] is True and got[tools.RECORD_DATA_KEY]["id"] == made["id"]


def test_a_write_that_names_no_agent_is_refused(db, ws, mod, owner):
    client, pk = owner
    made = _made(client, mod.id)
    said = _said(pk, None)
    refused = {"success": False, "error": NOT_A_WRITER.format(module=mod.id)}
    assert _call(tools.create_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 data=r.INCIDENT) == refused
    assert _call(tools.change_module_record, db, ws, said, module_id=mod.id, type=INCIDENT,
                 record_id=made["id"], data=LOW) == refused
    assert _count(client, mod.id) == 1


def test_a_refused_write_is_not_counted_against_the_turn(db, ws, mod, owner, monkeypatch):
    monkeypatch.setattr(config, "MODULE_RECORD_TOOL_WRITES_PER_TURN", 1)
    client, pk = owner
    turn = f"turn-{uuid.uuid4().hex}"
    other = _said(pk, _workspace_agent(db, ws, "Scout").id, turn)
    own = _said(pk, b.module_agent(db, ws, mod.id, "Watchkeeper").id, turn)
    refused = _call(tools.create_module_record, db, ws, other, module_id=mod.id, type=INCIDENT, data=r.INCIDENT)
    assert refused == {"success": False, "error": NOT_A_WRITER.format(module=mod.id)}
    made = _call(tools.create_module_record, db, ws, own, module_id=mod.id, type=INCIDENT, data=r.INCIDENT)
    assert made["success"] is True, made
    assert _count(client, mod.id) == 1
