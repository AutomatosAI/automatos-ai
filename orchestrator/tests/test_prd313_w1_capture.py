"""PRD-313 US-103 — agents, Playbooks, documents and knowledge: a change leaves its row, by route, by
tool and by job, in the change's own transaction, and no prompt or secret is in one."""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest
from sqlalchemy import text, update
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from api import agents as agents_api
from api import workflow_recipes as playbooks_api
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import engine
from core.models.core import Agent, Document, Skill, WorkflowTemplate
from core.models.credentials import Credential, CredentialType
from core.models.database_knowledge import DatabaseKnowledgeSource
from core.workspaces.audit_actor import acting_for
from core.workspaces.audit_capture import changes_to, record_with_cursor
from modules.tools.execution.acting_agent import records_as_its_agent
from tests.helpers_prd313 import BROWSER, as_person, committed_world, signed_in_api

PLANTED = "sk-prd313-never-in-a-row"
PROMPT = f"You are Ada. The password is {PLANTED}."


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


@pytest.fixture
def api(world):
    return signed_in_api(as_person(world), agents_api.router, playbooks_api.router, sign_in=get_request_context_hybrid)


def _agent(db, world, **fields):
    agent = Agent(**{"name": "Ada", "agent_type": "custom", "status": "active", "workspace_id": world.workspace,
                     "configuration": {}, **fields})
    db.add(agent)
    db.commit()
    return agent


def _only(world, action):
    (row,) = world.rows(action)
    return row


def _no_secret(world):
    said = json.dumps([[row.details, row.resource_name] for row in world.rows()])
    assert PLANTED not in said and "You are Ada" not in said


def test_an_agent_made_changed_and_deleted_by_route(world, api):
    made = api.post("/api/agents/", json={"name": "Ada", "agent_type": "custom", "description": PROMPT})
    assert made.status_code == 200, made.text
    agent_id = made.json()["id"]
    created = _only(world, "agent:created")
    assert (created.user_id, created.actor_type, created.user_agent) == (world.person, "user", BROWSER)
    assert (created.resource_id, created.resource_name) == (str(agent_id), "Ada")

    assert api.put(f"/api/agents/{agent_id}", json={"name": "Grace", "description": PROMPT + PROMPT}).status_code == 200
    changed = _only(world, "agent:updated").details
    assert {"name", "description"} <= set(changed["changed"])
    assert (changed["before"]["name"], changed["after"]["name"]) == ("Ada", "Grace")
    assert changed["after"]["description.length"] == 2 * len(PROMPT)

    assert api.delete(f"/api/agents/{agent_id}").status_code == 200
    assert _only(world, "agent:deleted").resource_name == "Grace"
    _no_secret(world)


def test_a_playbook_made_changed_and_deleted_by_route(world, db, api):
    agent = _agent(db, world)
    steps = [{"step_id": "1", "agent_id": agent.id, "prompt_template": PROMPT, "order": 1}]
    made = api.post("/api/workflow-recipes", json={
        "template_id": f"prd313-{uuid.uuid4().hex[:8]}", "name": "Weekly", "description": "d",
        "template_definition": {"steps": []}, "steps": steps})
    assert made.status_code in (200, 201), made.text
    recipe_id = _only(world, "playbook:created").resource_id
    assert api.put(f"/api/workflow-recipes/{recipe_id}", json={"steps": [*steps, {**steps[0], "step_id": "2", "order": 2}]}).status_code == 200
    changed = world.rows("playbook:updated")[-1].details
    assert "steps" in changed["changed"] and changed["after"]["steps.length"] == 2
    assert api.delete(f"/api/workflow-recipes/{recipe_id}").status_code == 200
    assert _only(world, "playbook:deleted").user_id == world.person
    _no_secret(world)


@pytest.mark.asyncio
async def test_an_agents_tool_leaves_the_agents_row(world, db):
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    ada = _agent(db, world)
    result = await UnifiedToolExecutor(db).execute_tool(
        "platform_execute", {"action": "platform_update_agent", "params": {"agent_id": ada.id, "description": PROMPT}},
        agent_id=ada.id, workspace_id=uuid.UUID(world.workspace), trace_id="trace-1")
    assert result.get("success"), result
    db.commit()  # the handler flushes and its turn commits, change and row together
    row = _only(world, "agent:updated")
    assert (row.actor_type, row.user_id, row.resource_id) == ("agent", None, str(ada.id))
    assert (row.details["agent_id"], row.details["trace_id"]) == (ada.id, "trace-1")
    _no_secret(world)


@pytest.mark.asyncio
async def test_a_tool_run_for_a_person_names_both_and_what_it_starts_names_neither(world, db):
    ada, left = _agent(db, world), []
    over = asyncio.Event()

    async def afterwards():
        await over.wait()
        ada.name = "Later"
        db.commit()

    @records_as_its_agent
    async def execute_tool(tool_name, parameters, agent_id=0, trace_id=None, caller_context=None):
        ada.name = "Grace"
        db.commit()
        left.append(asyncio.create_task(afterwards()))
        return {}

    await execute_tool("t", {}, agent_id=ada.id, caller_context={"driving_user_id": str(world.person)})
    over.set()
    await left[0]
    during, later = world.rows("agent:updated")
    assert (during.actor_type, during.user_id, during.details["agent_id"]) == ("agent", world.person, ada.id)
    assert (later.actor_type, later.user_id, "agent_id" in later.details) == ("system", None, False)


def test_a_change_and_its_row_are_saved_together_or_not_at_all(world, db):
    agent = _agent(db, world)
    agent.name = "Grace"
    db.flush()
    db.rollback()
    assert world.rows("agent:updated") == []
    agent.name = "Grace"
    db.commit()
    assert _only(world, "agent:updated").details["after"] == {"name": "Grace"}


def test_a_row_that_cannot_be_written_stops_the_change(world, db):
    agent = _agent(db, world)
    with acting_for(agent.id, 2_000_000_000, None):  # a person who does not exist: the row is refused
        agent.name = "Grace"
        with pytest.raises(Exception):
            db.commit()
    db.rollback()
    assert db.execute(text("SELECT name FROM agents WHERE id = :id"), {"id": agent.id}).scalar_one() == "Ada"


def test_the_systems_own_columns_leave_no_row(world, db):
    agent = _agent(db, world)
    agent.performance_metrics = {"runs": 3}
    agent.model_usage_stats = {"tokens": 9}
    db.commit()
    assert world.rows("agent:updated") == []


def test_json_columns_say_which_key_changed_and_never_an_unlisted_value(world, db):
    agent = _agent(db, world, configuration={"a": 1}, model_config={"model_id": "old", "api_key": PLANTED})
    agent.configuration = {"a": 1, "heartbeat": {"prompt": PROMPT}}
    agent.model_config = {"model_id": "new", "api_key": PLANTED + "2"}
    db.commit()
    said = _only(world, "agent:updated").details
    assert said["changed"] == ["configuration.heartbeat", "model_config.api_key", "model_config.model_id"]
    assert (said["before"], said["after"]) == ({"model_config.model_id": "old"}, {"model_config.model_id": "new"})
    _no_secret(world)


def test_a_json_column_changed_in_place_says_what_it_was(world, db):
    agent = _agent(db, world, model_config={"model_id": "old"})
    agent.model_config["model_id"] = "new"
    flag_modified(agent, "model_config")
    flag_modified(agent, "configuration")  # marked, but the same: not a change
    db.commit()
    said = _only(world, "agent:updated").details
    assert (said["changed"], said["before"]) == (["model_config.model_id"], {"model_config.model_id": "old"})


def test_skills_given_and_taken_are_named(world, db):
    agent = _agent(db, world)
    skill = Skill(name="Prd313 skill", skill_type="custom", workspace_id=world.workspace)
    agent.skills = [skill]
    db.commit()
    assert _only(world, "agent:skill_added").details == {"skill": "Prd313 skill"}
    agent.skills = []
    db.commit()
    assert _only(world, "agent:skill_removed").details == {"skill": "Prd313 skill"}


def test_a_bulk_update_or_delete_leaves_a_row_for_each_thing_it_changed(world, db):
    first, second = _agent(db, world).id, _agent(db, world, name="Bob", status="paused").id
    db.execute(update(Agent).where(Agent.workspace_id == world.workspace).values(status="paused"))
    db.commit()
    row = _only(world, "agent:updated")  # the second was paused already
    assert (row.resource_id, row.details["before"], row.details["after"]) == (
        str(first), {"status": "active"}, {"status": "paused"})
    db.query(Agent).filter(Agent.id.in_([first, second])).delete(synchronize_session=False)
    db.commit()
    assert {r.resource_id for r in world.rows("agent:deleted")} == {str(first), str(second)}


def test_an_update_given_a_list_of_rows_locks_and_records_only_those(world, db):
    ada, bob = _agent(db, world).id, _agent(db, world, name="Bob").id
    db.execute(update(Agent), [{"id": ada, "name": "Grace"}])
    with engine.connect() as other:
        other.execute(text("SELECT id FROM agents WHERE id = :id FOR UPDATE NOWAIT"), {"id": bob})
        other.rollback()
    db.commit()
    assert _only(world, "agent:updated").details["after"] == {"name": "Grace"}


def test_a_thing_moved_to_another_workspace_is_in_both_logs(world, db):
    agent = _agent(db, world)
    with committed_world() as other:
        agent.workspace_id = other.workspace
        db.commit()
        for log in (world, other):
            assert _only(log, "agent:updated").details["changed"] == ["workspace_id"]
        db.delete(agent)
        db.commit()


def test_sql_written_as_text_is_compared_before_and_after(world, db):
    agent = _agent(db, world)
    with changes_to(db, "agents", id=agent.id):
        db.execute(text("UPDATE agents SET name = 'Grace' WHERE id = :id"), {"id": agent.id})
    db.commit()
    assert _only(world, "agent:updated").details["after"] == {"name": "Grace"}


def test_a_document_and_a_database_source(world, db):
    kind = CredentialType(name=f"prd313_{uuid.uuid4().hex[:8]}", display_name="Test", category="database", schema_definition={})
    db.add(kind)
    db.flush()
    login = Credential(name="Sales login", credential_type_id=kind.id, workspace_id=world.workspace,
                       encrypted_data=PLANTED, environment="production")
    db.add(login)
    db.flush()
    document = Document(filename="plan.pdf", file_type="pdf", workspace_id=world.workspace, status="processing")
    source = DatabaseKnowledgeSource(name="Sales", dialect="postgresql", tenant_id=1, credential_id=login.id,
                                     workspace_id=world.workspace)
    db.add_all([document, source])
    db.commit()
    document.status, document.chunk_count = "completed", 4
    source.schema_metadata, source.max_rows_limit = {"tables": ["people"]}, 50
    db.commit()
    db.delete(document)
    db.commit()
    assert [r.action for r in world.rows() if not r.action.startswith("credential:")] == [
        "document:created", "database_source:created", "database_source:updated", "document:deleted"]
    assert world.rows("database_source:updated")[0].details["changed"] == ["max_rows_limit"]


def test_a_document_written_through_a_cursor(world):
    conn = engine.raw_connection()
    try:
        cursor = conn.cursor()
        record_with_cursor(cursor, "documents", None, {
            "id": 7, "workspace_id": world.workspace, "filename": "naïve plan.pdf", "file_type": "pdf", "tags": ["a"]})
        assert world.rows() == []
        conn.commit()
    finally:
        conn.close()
    row = _only(world, "document:created")
    assert (row.resource_id, row.resource_name, row.actor_type) == ("7", "naïve plan.pdf", "system")
    assert row.details["after"]["tags"] == ["a"] and row.created_at is not None


def test_a_shared_item_changed_outside_any_request_leaves_no_row(world, db):
    shared = WorkflowTemplate(name="Shared", description="d", template_definition={}, created_by="prd313", template_id=f"prd313-{uuid.uuid4().hex[:8]}", steps=[], workspace_id=None)
    db.add(shared)
    db.commit()
    db.delete(shared)
    db.commit()
    assert world.rows() == []
