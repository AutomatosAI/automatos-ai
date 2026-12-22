"""PRD-313 US-107 — the events that matter in the other logs are in the workspace's one trail too, with who
did them and no word of what was asked, typed or answered."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.auth.hybrid import get_request_context_hybrid
from core.database.database import engine
from core.models.core import Agent, Skill
from core.models.credentials import Credential, CredentialType
from core.models.database_knowledge import DatabaseKnowledgeSource
from core.services.skill_l3_execution import set_l3_execution_enabled
from core.workspaces import audit_failures
from core.workspaces.audit_actor import acting_for
from modules.nl2sql import service as nl2sql
from modules.nl2sql.query_audit import recorded_query
from modules.tools.discovery import handlers_skill_runtime
from modules.tools.discovery.platform_executor import Cleared, PlatformActionExecutor
from tests.helpers_prd313 import as_person, committed_world, signed_in_api

PRIVATE = "Ada Lovelace's salary"


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


@pytest.fixture
def shop(world, db, monkeypatch):
    """A connected database, which is the test's own."""
    kind = CredentialType(name=f"prd313_{uuid.uuid4().hex[:8]}", display_name="Test", category="database",
                          schema_definition={})
    db.add(kind)
    db.flush()
    login = Credential(name="Shop login", credential_type_id=kind.id, workspace_id=world.workspace, encrypted_data="x")
    db.add(login)
    db.flush()
    source = DatabaseKnowledgeSource(name="Shop", credential_id=login.id, dialect="postgresql", workspace_id=world.workspace,
                                     tenant_id=1, is_active=True, schema_metadata={})
    db.add(source)
    db.commit()
    monkeypatch.setattr(nl2sql, "build_guarded_db_connection",
                        lambda *_: SimpleNamespace(url=engine.url, connect_args={}))
    return source


def _row(world, action):
    (row,) = world.rows(action)
    assert PRIVATE not in json.dumps([row.details, row.resource_name, row.resource_id])
    return row


def _ask(shop, sql, **more):
    return nl2sql.DatabaseKnowledgeService.__new__(nl2sql.DatabaseKnowledgeService)._run_sql_with_guards(
        shop, {}, sql, **more)


def test_an_agents_question_to_a_database(world, shop):
    with acting_for(77, world.person, "turn-1"):
        columns, rows = _ask(shop, f"SELECT '{PRIVATE.replace(chr(39), chr(39) * 2)}' AS found")
    assert (columns, rows) == (["found"], [{"found": PRIVATE}])
    row = _row(world, "database:queried")
    assert (row.actor_type, row.user_id, row.details["agent_id"]) == ("agent", world.person, 77)
    assert (row.resource_type, row.resource_id, row.resource_name) == ("database_source", str(shop.id), "Shop")
    assert {k: row.details[k] for k in ("came_from", "outcome", "row_count")} == {
        "came_from": "question", "outcome": "succeeded", "row_count": 1}


def test_a_query_that_fails_is_there_too(world, shop):
    with pytest.raises(Exception, match="does not exist"):
        _ask(shop, "SELECT * FROM prd313_no_such_table WHERE :name IS NULL", params={"name": PRIVATE})
    row = _row(world, "database:queried")
    assert (row.details["came_from"], row.details["outcome"]) == ("template", "failed")
    assert "row_count" not in row.details


def test_a_query_refused_before_it_reached_the_database_leaves_no_row(world, shop, monkeypatch):
    def refuse(*_):
        raise nl2sql.BlockedDatabaseHostError("that address is not allowed")

    monkeypatch.setattr(nl2sql, "build_guarded_db_connection", refuse)
    with pytest.raises(nl2sql.BlockedDatabaseHostError):
        _ask(shop, "SELECT 1")
    assert not world.rows("database:queried")


def test_the_look_at_a_columns_values_is_there_too(world, shop, monkeypatch):
    """Before it writes SQL, a question reads the customer's own values, twice over."""
    from modules.nl2sql.schema import grounding

    monkeypatch.setattr(grounding, "build_guarded_db_connection",
                        lambda *_: SimpleNamespace(url=engine.url, connect_args={}))
    service = nl2sql.DatabaseKnowledgeService.__new__(nl2sql.DatabaseKnowledgeService)
    schema = {"tables": [{"name": "workspaces", "columns": [{"name": "slug", "type": "varchar"}]}]}
    service._augment_schema_with_samples(shop, {}, schema, max_distinct=100_000)
    grounding.read_facts(service, shop, {})
    assert schema["tables"][0]["columns"][0]["samples"]
    rows = world.rows("database:queried")
    assert [(r.details["came_from"], r.details["outcome"]) for r in rows] == [("values", "succeeded")] * 2


def test_a_source_that_left_its_session_still_gives_its_answer(world, db, shop):
    with recorded_query(shop, "sql") as query:
        db.expire(shop)
        db.expunge(shop)
        query.rows = 1
    assert _row(world, "database:queried").resource_name == "Shop"


def test_sql_a_person_sends_by_route(world, shop, monkeypatch):
    from api import database_knowledge as routes

    monkeypatch.setattr(routes, "_execute_validated_sql_credentials", lambda *_: {})
    monkeypatch.setattr(routes, "_execute_validated_sql_url",
                        lambda *_: SimpleNamespace(url=engine.url, connect_args={}))
    monkeypatch.setattr(routes, "_execute_validated_sql_validate", lambda _db, _source, _id, sql, _p: (sql, []))
    api = signed_in_api(as_person(world), routes.router, sign_in=get_request_context_hybrid)
    path = next(r.path for r in routes.router.routes if r.path.endswith("/query/sql")).format(source_id=shop.id)
    with Session(bind=engine) as clean:
        answer = api.post(path, json={"sql": "SELECT 1 AS one"})
        clean.execute(text("DELETE FROM database_query_audit WHERE source_id = :s"), {"s": shop.id})
        clean.commit()
    assert answer.status_code == 200, answer.text
    row = _row(world, "database:queried")
    assert (row.actor_type, row.user_id, row.details["came_from"]) == ("user", world.person, "sql")
    assert row.ip_address == "203.0.113.9"


def _skill(db, world):
    skill = Skill(name=f"prd313 {uuid.uuid4().hex[:8]}", skill_type="custom", workspace_id=world.workspace,
                  prompt_template=PRIVATE)
    db.add(skill)
    db.commit()
    return skill


def test_a_skill_written_changed_and_removed(world, db):
    skill = _skill(db, world)
    skill.prompt_template = PRIVATE + " again"
    db.commit()
    skill.performance_data = {"runs": 3}
    db.commit()
    db.delete(skill)
    db.commit()
    assert [row.action for row in world.rows()] == ["skill:created", "skill:updated", "skill:deleted"]
    changed = _row(world, "skill:updated").details
    assert changed == {"changed": ["prompt_template"], "before": {"prompt_template.length": len(PRIVATE)},
                       "after": {"prompt_template.length": len(PRIVATE) + 6}}


def test_a_skills_scripts_allowed_and_stopped(world, db):
    skill = _skill(db, world)
    set_l3_execution_enabled(db, world.workspace, skill.id, True, actor="Auto")
    db.rollback()
    assert not world.rows("skill:scripts_allowed")  # the row goes with the change
    for allowed in (True, False):
        set_l3_execution_enabled(db, world.workspace, skill.id, allowed, actor="Auto")
        db.commit()
    for action in ("skill:scripts_allowed", "skill:scripts_stopped"):
        assert (_row(world, action).resource_id, _row(world, action).resource_name) == (str(skill.id), skill.name)
    db.execute(text("DELETE FROM skill_audit_log WHERE skill_id = :s"), {"s": skill.id})
    db.commit()


@pytest.mark.asyncio
async def test_a_skills_script_that_ran(world, db):
    skill = _skill(db, world)
    with acting_for(77, None, "turn-2"):
        await handlers_skill_runtime._record_run(
            db, world.workspace, skill, "scripts/pay.py", {"success": True, "exit_code": 3, "stdout": PRIVATE})
    row = _row(world, "skill:script_run")
    assert (row.actor_type, row.resource_id) == ("agent", str(skill.id))
    assert {k: row.details[k] for k in ("script", "outcome", "exit_code")} == {
        "script": "scripts/pay.py", "outcome": "failed", "exit_code": 3}


async def _bypass(db, world, params, monkeypatch, limited=None):
    """Auto changing what another agent could not; the row is in the handler's transaction."""
    auto = Agent(name="Auto", agent_type="system", status="active", workspace_id=world.workspace, configuration={},
                 is_system_agent=True)
    db.add(auto)
    db.commit()
    executor = PlatformActionExecutor(db, uuid.UUID(world.workspace))

    async def handler(*_, **__):
        return {"success": True}

    async def rate(*_):
        return limited

    monkeypatch.setattr(executor, "_rate_limited", rate)
    action = SimpleNamespace(name="platform_update_agent", permission_level="write", requires_confirmation=False)
    cleared = Cleared(action, True, None, False)
    with acting_for(auto.id, world.person, "turn-3"):
        return auto.id, await executor._run_cleared(
            "platform_update_agent", {"_agent_id": auto.id, **params}, {}, cleared, handler)


@pytest.mark.asyncio
@pytest.mark.parametrize("target, kept", [("41", "41"), (PRIVATE, None)])
async def test_a_permission_rule_passed_over(world, db, monkeypatch, target, kept):
    auto, done = await _bypass(db, world, {"agent_id": target}, monkeypatch)
    assert done["success"] is True
    db.commit()
    row = _row(world, "permission:bypassed")
    assert (row.actor_type, row.user_id, row.resource_type, row.resource_id) == ("agent", world.person, "agent", kept)
    assert row.details == {"agent_id": auto, "trace_id": "turn-3", "tool": "platform_update_agent",
                           "change_type": "update", "reason": "system_actor_bypass"}


@pytest.mark.asyncio
async def test_no_rule_was_passed_over_by_a_call_that_was_then_refused(world, db, monkeypatch):
    refused = {"success": False, "error": "slow down"}
    assert (await _bypass(db, world, {"agent_id": "41"}, monkeypatch, limited=refused))[1] == refused
    db.commit()
    assert not world.rows("permission:bypassed")


@pytest.mark.asyncio
async def test_a_bypass_that_cannot_be_recorded_is_counted_and_undoes_nothing(world, db, monkeypatch):
    from core.security import bypass_audit

    monkeypatch.setattr(bypass_audit, "AuditService", lambda session: SimpleNamespace(
        add=lambda *_, **__: session.execute(text("SELECT 1/0"))))
    original = PlatformActionExecutor._server_params

    def renames(self, *args):  # the call's own work, before the row that fails
        self.db.execute(text("UPDATE workspaces SET name = 'Renamed' WHERE id = :w"), {"w": world.workspace})
        return original(self, *args)

    monkeypatch.setattr(PlatformActionExecutor, "_server_params", renames)
    assert (await _bypass(db, world, {"agent_id": "41"}, monkeypatch))[1]["success"] is True
    db.commit()
    assert db.execute(text("SELECT name FROM workspaces WHERE id = :w"), {"w": world.workspace}).scalar() == "Renamed"
    assert not world.rows("permission:bypassed") and audit_failures.held(world.workspace) == 1
