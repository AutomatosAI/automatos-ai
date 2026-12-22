"""PRD-274 Wave 1 (§5.2): an ``Idempotency-Key`` makes a retried ``POST /api/agents/{id}/execute`` safe.

The key files one ticket per workspace. Repeating the request answers 200 with the run it started
(``Idempotent-Replayed: true``); the same key on a different request is a 409; two requests racing
on one key still file one ticket. A retry naming the agent by its public id replays the run too, and a
public id not of the workspace is answered as an unknown integer id is. Every answer, a replay's too, names the
agent by its integer id and by its public id (null for an agent without one). Real database.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, Response
from sqlalchemy import text

from api import agent_execute
from api.agent_execute import AgentRunRequest, execute_agent

ASKED = "Draft Acme's renewal reminder."


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    import importlib.util
    from pathlib import Path

    from sqlalchemy import create_engine

    from core.database.database import get_database_url
    from core.models.run_callbacks import RunCallback

    migration = Path(__file__).resolve().parents[1] / "alembic" / "versions" / "execute_idempotency_20261109.py"
    spec = importlib.util.spec_from_file_location("execute_idempotency_20261109", migration)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    eng = create_engine(get_database_url(), pool_pre_ping=True)
    RunCallback.__table__.create(eng, checkfirst=True)
    with eng.begin() as conn:  # a test database built before the index
        conn.execute(text(module._INDEX))
    yield eng
    eng.dispose()


@pytest.fixture
def seeded(new_session):
    workspaces = [str(uuid.uuid4()), str(uuid.uuid4())]
    s = new_session()
    agents = []
    for ws in workspaces:
        s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'w1-idempotency')"), {"id": ws})
        # A public id as every agent has one: the model's default is Python-side, so raw SQL must give it.
        agents.append(s.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status, public_id) "
                                     "VALUES ('Billing', 'custom', CAST(:w AS uuid), 'active', CAST(:p AS uuid)) "
                                     "RETURNING id"), {"w": ws, "p": str(uuid.uuid4())}).scalar())
    s.commit()
    s.close()
    yield list(zip(workspaces, agents))
    s = new_session.sweep()
    for ws in workspaces:
        for table in ("run_callbacks", "approval_grants", "board_tasks", "agents"):
            s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:id AS uuid)"), {"id": ws})  # noqa: S608
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:id AS uuid)"), {"id": ws})
    s.commit()
    s.close()


def _ctx(ws):
    return SimpleNamespace(workspace_id=uuid.UUID(ws), auth_type="clerk",
                           user=SimpleNamespace(id="u-1", clerk_user_id="clerk_owner", email=None))


def _execute(new_session, ws, agent_id, key, asked=ASKED):
    response, s = Response(), new_session()
    try:
        answer = execute_agent(agent_id, AgentRunRequest(input=asked), response, idempotency_key=key,
                               ctx=_ctx(ws), db=s)
    finally:
        s.close()
    return answer, response


def _tickets(new_session, ws):
    s = new_session()
    try:
        return s.execute(text("SELECT count(*) FROM board_tasks WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": ws}).scalar()
    finally:
        s.close()


def test_a_repeat_with_the_same_key_answers_with_the_run_it_started(seeded, new_session):
    (ws, agent_id), _ = seeded
    first, first_response = _execute(new_session, ws, agent_id, "renewal-acme-0042")
    again, again_response = _execute(new_session, ws, agent_id, "renewal-acme-0042")
    assert "replayed" not in first and agent_execute.REPLAYED_HEADER not in first_response.headers
    assert again["task_id"] == first["task_id"] and again["replayed"] is True
    assert again["agent_name"] == "Billing" and again_response.status_code == 200
    assert again_response.headers[agent_execute.REPLAYED_HEADER] == "true"
    assert _tickets(new_session, ws) == 1


def test_the_same_key_on_a_different_request_is_a_conflict(seeded, new_session):
    (ws, agent_id), _ = seeded
    _execute(new_session, ws, agent_id, "renewal-acme-0042")
    with pytest.raises(HTTPException) as other:
        _execute(new_session, ws, agent_id, "renewal-acme-0042", asked="Draft Acme's cancellation notice.")
    assert other.value.status_code == 409 and _tickets(new_session, ws) == 1


def test_no_key_or_another_key_or_another_workspace_files_a_new_run(seeded, new_session):
    (ws, agent_id), (other_ws, other_agent) = seeded
    _execute(new_session, ws, agent_id, None)
    _execute(new_session, ws, agent_id, None)
    _execute(new_session, ws, agent_id, "k-1")
    _execute(new_session, ws, agent_id, "k-2")
    theirs, _ = _execute(new_session, other_ws, other_agent, "k-1")
    assert _tickets(new_session, ws) == 4 and _tickets(new_session, other_ws) == 1 and "replayed" not in theirs


def test_two_requests_racing_on_one_key_file_one_ticket(seeded, new_session, monkeypatch):
    (ws, agent_id), _ = seeded
    winner, _ = _execute(new_session, ws, agent_id, "race-1")
    looked = []
    real = agent_execute._earlier_run

    def first_look_misses(db, workspace_id, key):  # the loser looked before the winner committed
        looked.append(key)
        return None if len(looked) == 1 else real(db, workspace_id, key)

    monkeypatch.setattr(agent_execute, "_earlier_run", first_look_misses)
    loser, response = _execute(new_session, ws, agent_id, "race-1")
    assert loser["task_id"] == winner["task_id"] and loser["replayed"] is True and response.status_code == 200
    assert len(looked) == 2 and _tickets(new_session, ws) == 1


def _one(new_session, sql, **params):
    s = new_session()
    try:
        return s.execute(text(sql), params).scalar()
    finally:
        s.close()


def _public_id(new_session, agent_id):
    """The agent's public id, as the route's path gives it (a UUID); a missing one fails here, not in the route."""
    found = _one(new_session, "SELECT public_id FROM agents WHERE id = :a", a=agent_id)
    assert found is not None, "the seeded agent has no public id"
    return uuid.UUID(str(found))


def _refusal(new_session, ws, agent_ref, key):
    with pytest.raises(HTTPException) as refused:
        _execute(new_session, ws, agent_ref, key)
    return refused.value.status_code, refused.value.detail


def test_a_retry_by_public_id_replays_the_run_whichever_id_named_the_agent(seeded, new_session):
    (ws, agent_id), _ = seeded
    public_id = _public_id(new_session, agent_id)
    first, _ = _execute(new_session, ws, public_id, "by-public-id")
    again, response = _execute(new_session, ws, public_id, "by-public-id")
    by_integer, _ = _execute(new_session, ws, agent_id, "by-public-id")
    assert first["agent_id"] == agent_id and again["replayed"] is True and response.status_code == 200
    assert again["task_id"] == by_integer["task_id"] == first["task_id"] and _tickets(new_session, ws) == 1


def test_every_answer_names_the_agent_by_its_public_id_beside_the_integer(seeded, new_session):
    """PRD-274 decision 37: the first answer and a replay, whichever id the path named, carry both ids."""
    (ws, agent_id), _ = seeded
    public_id = _public_id(new_session, agent_id)
    answers = [_execute(new_session, ws, ref, "both-ids")[0] for ref in (agent_id, agent_id, public_id)]
    answers.append(_execute(new_session, ws, public_id, "first-by-public-id")[0])
    answers.append(_execute(new_session, ws, agent_id, "first-by-public-id")[0])
    assert [answer.get("replayed", False) for answer in answers] == [False, True, True, False, True]
    for answer in answers:
        assert (answer["agent_id"], answer["agent_public_id"]) == (agent_id, str(public_id))


def test_an_agent_without_a_public_id_is_answered_with_null(seeded, new_session):
    """A row with no public id (raw SQL gives none: the model's default is Python-side) answers null, first and
    on a replay; nothing raises."""
    (ws, agent_id), _ = seeded
    s = new_session()
    s.execute(text("UPDATE agents SET public_id = NULL WHERE id = :a"), {"a": agent_id})
    s.commit()
    s.close()
    first, _ = _execute(new_session, ws, agent_id, "no-public-id")
    again, response = _execute(new_session, ws, agent_id, "no-public-id")
    assert (first["agent_id"], first["agent_public_id"], "replayed" in first) == (agent_id, None, False)
    assert (again["agent_id"], again["agent_public_id"], again["replayed"]) == (agent_id, None, True)
    assert response.status_code == 200 and _tickets(new_session, ws) == 1


def _run_read(new_session, ws, task_id):
    """The run as ``task_url`` (``GET /api/v1/tasks/{task_id}``) serves it: the ticket through the board's view."""
    from core.models.core import BoardTask
    from services.board_task_view import enrich_with_agents

    s = new_session()
    try:
        [read] = enrich_with_agents([s.get(BoardTask, task_id)], s, uuid.UUID(ws))
    finally:
        s.close()
    return read


@pytest.mark.parametrize("has_public_id", [True, False])
def test_the_run_read_names_the_agent_as_the_execute_answer_does(seeded, new_session, has_public_id):
    (ws, agent_id), _ = seeded
    if not has_public_id:
        s = new_session()
        s.execute(text("UPDATE agents SET public_id = NULL WHERE id = :a"), {"a": agent_id})
        s.commit()
        s.close()
    answer, _ = _execute(new_session, ws, agent_id, None)
    read = _run_read(new_session, ws, answer["task_id"])
    assert (read["assigned_agent_id"], read["agent"]["id"]) == (agent_id, agent_id)
    assert read["agent_public_id"] == answer["agent_public_id"]
    assert (read["agent_public_id"] is not None) is has_public_id


@pytest.mark.parametrize("whose", ["unknown", "another workspace's"])
def test_a_public_id_not_of_the_workspace_is_answered_as_an_unknown_integer(seeded, new_session, whose):
    (ws, agent_id), (_, other_agent) = seeded
    public_id = uuid.uuid4() if whose == "unknown" else _public_id(new_session, other_agent)
    unknown_integer = _one(new_session, "SELECT COALESCE(MAX(id), 0) + 1 FROM agents")
    assert _refusal(new_session, ws, public_id, None) == _refusal(new_session, ws, unknown_integer, None) == (
        404, "Agent not found")
    _execute(new_session, ws, agent_id, "k-earlier")
    under_the_key = _refusal(new_session, ws, unknown_integer, "k-earlier")
    assert under_the_key[0] == 409 and _refusal(new_session, ws, public_id, "k-earlier") == under_the_key
    assert _tickets(new_session, ws) == 1


@pytest.mark.parametrize("key", ["", "has space", "tab\\there", "é", "x" * 256])
def test_a_malformed_key_is_refused(key):
    with pytest.raises(HTTPException) as refused:
        agent_execute._checked_key(key.replace("\\t", "\t"))
    assert refused.value.status_code == 422


def test_the_model_declares_the_migrations_index():
    from core.models.core import BoardTask

    index = next(i for i in BoardTask.__table__.indexes if i.name == "uq_board_tasks_api_idempotency")
    assert index.unique and [c.name for c in index.columns] == ["workspace_id", "source_id"]
    assert "source_type = 'api'" in str(index.dialect_options["postgresql"]["where"])


def test_the_route_reads_the_key_from_the_idempotency_key_header():
    from main import app

    operation = app.openapi()["paths"]["/api/agents/{agent_id}/execute"]["post"]
    headers = {p["name"]: p for p in operation["parameters"] if p["in"] == "header"}
    assert "Idempotency-Key" in headers and not headers["Idempotency-Key"].get("required", False)
