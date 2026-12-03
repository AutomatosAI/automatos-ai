"""Shared helpers for the PRD-290 US-204 tests: a records document whose type has a field only the module writes,
defaults and a ``maker`` field, and the people and agent who write it.

``ASKS_DOC`` declares one type, ``ask``: ``question`` (required text, its title), ``state`` (a required choice the
module alone writes, ``new`` by default), ``answer`` (long text the module alone writes), ``priority`` (a choice,
``normal`` by default) and ``made_by`` (a ``maker`` field); and one action, ``answered``, which sets ``state``.
"""
from __future__ import annotations

import asyncio
import copy
import uuid
from types import SimpleNamespace
from typing import Any, Dict, Optional

from sqlalchemy import text

from core.models.core import Agent
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd288_w3_records_http as r
from tests import helpers_prd290_w1_brings as b

AGENT_NAME = "Kube"
PERSON_NAME = "Ana Silva"
QUESTION = {"question": "Is the cluster healthy?"}

ASK_FIELDS = [
    {"name": "question", "label": "Question", "type": "text", "required": True},
    {"name": "state", "label": "State", "type": "choice", "choices": ["new", "answered"], "required": True,
     "written_by": "module", "default": "new"},
    {"name": "answer", "label": "Answer", "type": "long_text", "written_by": "module"},
    {"name": "priority", "label": "Priority", "type": "choice", "choices": ["normal", "high"], "default": "normal"},
    {"name": "made_by", "label": "Made by", "type": "maker"},
]
ASKS_DOC: Dict[str, Any] = {
    "format": "automatos-records/v1",
    "types": [{"name": "ask", "label": "Ask", "title": "question", "fields": ASK_FIELDS}],
    "actions": [{"name": "answered", "label": "Mark answered", "type": "ask", "set": {"state": "answered"}}],
}


def asks_doc() -> Dict[str, Any]:
    """A fresh copy of ``ASKS_DOC``, to change in a test."""
    return copy.deepcopy(ASKS_DOC)


def by_person(pk: int) -> Dict[str, Any]:
    return {"by": "person", "person": pk, "agent": None, "module": None}


def by_agent(pk: int, agent_id: int) -> Dict[str, Any]:
    return {"by": "agent", "person": pk, "agent": agent_id, "module": None}


def by_module(module_id: str) -> Dict[str, Any]:
    return {"by": "module", "person": None, "agent": None, "module": module_id}


def named(value: Dict[str, Any], person: Any = None, agent: Any = None) -> Dict[str, Any]:
    """A maker value as a read serves it: as stored, with the names it points at."""
    return {**value, "names": {"person": person, "agent": agent}}


def agent_in(db, ws, module_id: Optional[str] = None) -> int:
    """The workspace's agent Kube, made the first time: one of the module ``module_id``'s own agents when given (the
    agents that write its records through the tools), else a workspace agent of its own."""
    found = db.query(Agent.id).filter(Agent.workspace_id == ws, Agent.name == AGENT_NAME).first()
    if found is not None:
        return found.id
    if module_id is not None:
        return b.module_agent(db, ws, module_id, AGENT_NAME).id
    row = Agent(name=AGENT_NAME, agent_type="custom", owner_type="workspace", owner_id=str(ws), workspace_id=ws,
                status="active")
    db.add(row)
    db.flush()
    return row.id


def person_in(db, ws, role: str, name: Any = None, module_id: Optional[str] = None) -> SimpleNamespace:
    """A member with ``role`` (and ``name`` as their display name): the route's client as them, and the params
    the executor gives their agent's tool call (Kube, one of ``module_id``'s own agents when given)."""
    ctx, pk = h.member(db, ws, role)
    if name is not None:
        db.execute(text("UPDATE users SET name = :name WHERE id = :pk"), {"name": name, "pk": pk})
        db.commit()
    agent_id = agent_in(db, ws, module_id)
    said = {"_driving_user_id": pk, "_agent_id": agent_id, "_turn_id": f"turn-{uuid.uuid4().hex}"}
    return SimpleNamespace(client=r.client(db, ctx), pk=pk, said=said, agent_id=agent_id)


def call(handler, db, ws, person, **params) -> Dict[str, Any]:
    """A record tool's answer, called as the executor calls it for ``person``'s agent."""
    return asyncio.run(handler(db, ws, {**params, **person.said}))
