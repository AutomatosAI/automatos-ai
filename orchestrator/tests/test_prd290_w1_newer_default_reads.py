"""PRD-290 Wave 1 (US-103, second box) review fixes F14 and F19: listing newer defaults.

* The module's source agents and source Playbooks are read once for a whole listing, and the workspace's copies in
  one read per kind: never once per document (F14). What is listed is unchanged.
* A Playbook step is compared without the agent a copy remaps it to: its ``agent_id`` and its ``agent_name`` (F19).

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

import pytest
from sqlalchemy import event

from config import config
from services.marketplace_bundles import module_items
from services.module_host import entitlement, module_defaults, switching
from services.module_host.brings_store import stored_brought
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor, manifest_of
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b

NEWER_DESCRIPTION = "Keeps the watch and hands it over."


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def world(db):
    """The crew switched on, then a newer package of it added: the Watchkeeper has a newer default."""
    ws = h.workspace(db)
    b.auto(db, ws)
    db.commit()
    crew = b.crew()
    crew.ws = ws
    crew.package = b.add(db, ws, crew)
    switching.switch_on(db, Actor(workspace_id=ws, user_id=None), crew.package, [])
    files = b.crew_files(crew.ids.watch, crew.ids.mate, crew.ids.playbook, agent_version="1.1.0",
                         watch_description=NEWER_DESCRIPTION)
    crew.package = b.add(db, ws, crew, files=files, manifest=b.item_manifest(crew.id, files, version="0.2.0"))
    crew.brought = stored_brought(db, crew.package, manifest_of(crew.package))
    return crew


def _listed(db, world):
    return module_defaults.newer_defaults(db, world.ws, world.id, world.brought)


def test_a_listing_reads_the_source_rows_once_not_once_per_document(db, world, monkeypatch):
    calls = {"agents": 0, "playbooks": 0}
    real_agents, real_playbooks = module_items.source_agents, module_items.source_playbooks

    def agents(session, module_id):
        calls["agents"] += 1
        return real_agents(session, module_id)

    def playbooks(session, module_id):
        calls["playbooks"] += 1
        return real_playbooks(session, module_id)

    monkeypatch.setattr(module_items, "source_agents", agents)
    monkeypatch.setattr(module_items, "source_playbooks", playbooks)
    (newer,) = _listed(db, world)
    assert (newer.kind, newer.key, [change.field for change in newer.fields]) == (
        "agent", world.ids.watch, ["description"])
    assert calls == {"agents": 1, "playbooks": 1}  # two agent documents and a Playbook: still one read each


def test_a_listing_takes_as_many_statements_for_three_documents_as_for_one(db, world):
    statements = []

    def counted(_conn, _cursor, statement, *_args):
        statements.append(statement)

    engine = db.get_bind().engine
    event.listen(engine, "before_cursor_execute", counted)
    try:
        one = [item for item in world.brought if item.key == world.ids.mate]
        module_defaults.newer_defaults(db, world.ws, world.id, one)  # the Mate: unchanged, nothing to compare
        for_one = len(statements)
        statements.clear()
        module_defaults.newer_defaults(db, world.ws, world.id, [item for item in world.brought
                                                                if item.key in (world.ids.mate, world.ids.playbook)])
        for_two = len(statements)
    finally:
        event.remove(engine, "before_cursor_execute", counted)
    assert for_two == for_one


def test_a_step_is_compared_without_the_agent_id_or_name_a_copy_remaps():
    step = {"order": 1, "prompt_template": "Gather the notes.", "agent_id": 41, "agent_name": "Watchkeeper-copy"}
    values = module_defaults._playbook_values({"steps": [step], "tags": [], "required_tools": []})
    assert values["steps"] == [{"order": 1, "prompt_template": "Gather the notes."}]
    copy = module_defaults._playbook_values({"steps": [{**step, "agent_id": 7, "agent_name": "Watchkeeper"}]})
    assert copy["steps"] == values["steps"]
