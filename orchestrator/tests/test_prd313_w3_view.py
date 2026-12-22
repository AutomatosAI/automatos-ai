"""PRD-313 US-301 — one view, on PostgreSQL: who changed this agent, what one person or agent did, and never a row or
a name of another workspace."""
from __future__ import annotations

import importlib.util
from contextlib import nullcontext
from pathlib import Path

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from api.governance import router
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import engine
from core.models.core import Agent
from core.workspaces.audit import AuditLog, AuditService
from services import audit_view
from services.audit_erasure import erase_person
from tests.helpers_prd313 import as_person, committed_world, signed_in_api

LOG = "/api/v1/governance/audit-log"


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


@pytest.fixture
def agent(db, world):
    """An agent of the workspace, which its owner made and which then changed itself."""
    made = Agent(name="Scout", agent_type="custom", workspace_id=world.workspace, status="active")
    db.add(made)
    db.commit()
    yield made.id
    db.rollback()
    db.execute(text("DELETE FROM agents WHERE id = :id"), {"id": made.id})
    db.commit()


@pytest.fixture
def rows(db, world, agent):
    """What the tests look for, beside the row that making the agent left."""
    audit = AuditService(db)
    audit.add(world.workspace, world.person, "agent:updated", resource_type="agent", resource_id=agent, resource_name="Scout")
    audit.add(world.workspace, world.person, "tool:finished", actor_type="agent", resource_type="tool", resource_id="send",
              details={"agent_id": agent})
    audit.add(world.workspace, None, "agent_x:updated", actor_type="system", resource_type="document", resource_id=agent)
    db.commit()


def _seen(world, **filters):
    answer = signed_in_api(as_person(world), router, sign_in=require_workspace_admin).get(LOG, params=filters)
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_an_agents_page_can_say_who_changed_it(world, agent, rows):
    history = _seen(world, resource_type="agent", resource_id=agent)["rows"]
    assert {row["action"] for row in history} == {"agent:created", "agent:updated"}
    assert history[0]["person"] and history[0]["user_id"] == world.person


def test_what_a_person_or_an_agent_did(world, agent, rows):
    assert {row["action"] for row in _seen(world, person=world.person)["rows"]} == {"agent:updated", "tool:finished"}
    (did,) = _seen(world, agent=agent)["rows"]
    assert (did["action"], did["agent"], did["person"]) == ("tool:finished", "Scout", _seen(world, person=world.person)["rows"][0]["person"])


def test_a_prefix_is_not_a_pattern(world, agent, rows):
    assert _seen(world, action_prefix="agent_x")["total"] == 1
    assert _seen(world, action_prefix="agent_")["total"] == 1 and _seen(world, action_prefix="%")["total"] == 0


def test_no_filter_reaches_another_workspace(world, agent, rows):
    with committed_world() as other, Session(bind=engine) as db:
        AuditService(db).save(other.workspace, other.person, "tool:finished", details={"agent_id": agent})
        for filters in ({}, {"person": world.person}, {"agent": agent}, {"resource_type": "agent", "resource_id": agent},
                        {"workspace_id": world.workspace}):
            found = _seen(other, **filters)["rows"]
            assert all(row["user_id"] == other.person for row in found), filters
            assert all(row["agent"] is None for row in found)  # nor does a row's details give another's agent a name


def test_the_filters_offer_this_workspaces_people_and_agents(world, agent):
    with committed_world() as other:
        for each, agents in ((world, ["Scout"]), (other, [])):
            api = signed_in_api(as_person(each), router, sign_in=require_workspace_admin)
            offered = api.get(f"{LOG}/who").json()
            assert [person["id"] for person in offered["people"]] == [each.person]
            assert [made["name"] for made in offered["agents"]] == agents


@pytest.mark.parametrize("bad", [{"person": "x"}, {"person": 0}, {"agent": 2 ** 31}, {"since": "yesterday"}])
def test_a_filter_that_means_nothing_is_refused(world, bad):
    assert signed_in_api(as_person(world), router, sign_in=require_workspace_admin).get(LOG, params=bad).status_code == 422


def test_an_erased_person_is_shown_as_erased(db, world, agent, rows):
    erase_person(db, world.person)
    db.commit()
    history = _seen(world, resource_type="agent", resource_id=agent)["rows"]
    changed = next(row for row in history if row["action"] == "agent:updated")
    assert (changed["person"], changed["user_id"], changed["actor_erased"]) == (None, None, True)


def test_a_long_log_is_not_counted_to_its_end(world, agent, rows, monkeypatch):
    monkeypatch.setattr(audit_view, "MAX_COUNTED", 2)
    found = _seen(world, limit=1)
    assert found["total"] == 3 and len(found["rows"]) == 1


def test_the_index_comes_and_goes(db):
    path = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "prd313_w3_audit_resource_20261222.py"
    spec = importlib.util.spec_from_file_location("resource", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    class InATransaction(Operations):
        def execute(self, statement, *args, **kwargs):
            return super().execute(statement.replace(" CONCURRENTLY", ""), *args, **kwargs)

    with engine.connect() as conn:
        context = MigrationContext.configure(conn)
        context.autocommit_block = nullcontext
        migration.op = InATransaction(context)
        there = lambda: {i["name"]: (i["column_names"], i.get("dialect_options")) for i in inspect(conn).get_indexes(AuditLog.__tablename__)}  # noqa: E731
        declared = there()
        migration.upgrade()
        assert there() == declared
        migration.downgrade()
        assert "ix_audit_logs_resource" not in there()
        migration.upgrade()
        assert there() == declared
        conn.rollback()
