"""PRD-307 Wave 3 (§4.3): a workspace, its people, its agents and Playbooks on Postgres, for the tests of its own prompts.

Everything is in one transaction, rolled back after each test (``helpers_prd294_prompts.db_session``); the session
joins it by SAVEPOINT, so a route's commit or rollback never reaches what the test set up. ``world.client`` is the
app's own request middleware around the real routers, signed in as ``world.who``: a change is recorded, and gated,
as that person's.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from typing import Any, List, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import agents, personas, workflow_recipes, workspace_prompt_tests, workspace_prompts, workspaces
from config import config
from core.auth import hybrid
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Agent, WorkflowTemplate
from core.models.personas import Persona
from core.models.workspace_prompts import (
    AGENT_PERSONA, PLAYBOOK_STEP, WorkspacePromptTestCase, WorkspacePromptTestRun, WorkspacePromptVersion,
)
from core.monitoring.request_context import RequestContextMiddleware
from core.workspaces.audit import AuditLog
from services.orchestrator_auto_agent import AUTO_SLUG
from tests.helpers_prd294_prompts import clerk_ctx, db_session, person  # noqa: F401 - db_session is a fixture

BASE = "/api/workspace-prompts"
REASON = "Shorter answers for the shop"
ROUTERS = (agents.router, personas.router, workflow_recipes.router, workspaces.router, workspace_prompts.router,
           workspace_prompt_tests.router)


class World:
    """One workspace and what a test puts in it."""

    def __init__(self, db: Any, ws: uuid.UUID) -> None:
        self.db, self.ws = db, ws
        db.autoflush = False  # as the app's own sessions are
        self.owner = self.member("owner")
        self.who = self.owner
        self.client = self._client()

    def _client(self) -> TestClient:
        async def signed_in() -> Any:
            ctx = clerk_ctx(self.ws, self.who)
            hybrid._enrich_log_context(ctx)
            return ctx

        def session() -> Any:
            try:
                yield self.db
            finally:
                self.db.rollback()  # what a closed session does with what nobody committed

        app = FastAPI()
        for router in ROUTERS:
            app.include_router(router)
        app.dependency_overrides[get_request_context_hybrid] = signed_in
        app.dependency_overrides[get_db] = session
        app.add_middleware(RequestContextMiddleware)
        return TestClient(app)

    def member(self, role: str) -> NS:
        """A person with ``role`` in the workspace, and no install-wide one."""
        someone = person(self.db, "user")
        self.db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                             "VALUES (CAST(:ws AS uuid), :person, :role, true)"),
                        {"ws": str(self.ws), "person": someone.pk, "role": role})
        self.db.commit()
        return someone

    def _saved(self, row: Any) -> Any:
        self.db.add(row)
        self.db.commit()
        return row

    def agent(self, words: Optional[str] = None, **fields: Any) -> Agent:
        """An agent that speaks with ``words``."""
        return self._saved(Agent(**{
            "name": "Ada", "agent_type": "custom", "status": "active", "workspace_id": self.ws, "configuration": {},
            "custom_persona_prompt": words, "use_custom_persona": words is not None, **fields}))

    def auto(self, words: Optional[str] = None, **fields: Any) -> Agent:
        """The workspace's own Auto."""
        return self.agent(words, name="Auto", slug=AUTO_SLUG.format(workspace_id=self.ws), is_system_agent=True, **fields)

    def persona(self, words: str, shared: bool = False) -> Persona:
        """A persona of the workspace, or one every workspace shares."""
        return self._saved(Persona(
            slug=f"prd307-{uuid.uuid4().hex[:12]}", name="Warm", system_prompt=words, is_active=True,
            scope="global" if shared else "workspace", workspace_id=None if shared else self.ws))

    def playbook(self, *prompts: str, agent: Optional[Agent] = None, **fields: Any) -> WorkflowTemplate:
        """A Playbook with one step a prompt: step ids ``s1``, ``s2``…"""
        steps = [step(place, words, agent) for place, words in enumerate(prompts, start=1)]
        return self._saved(WorkflowTemplate(**{
            "template_id": f"prd307-{uuid.uuid4().hex[:12]}", "name": "Weekly", "description": "d",
            "template_definition": {}, "steps": steps, "workspace_id": self.ws, "owner_type": "workspace",
            "created_by": self.owner.clerk_id, **fields}))

    def history(self, kind: str, target_id: Any) -> List[WorkspacePromptVersion]:
        """The versions of one prompt as stored, oldest first."""
        self.db.expire_all()
        return (self.db.query(WorkspacePromptVersion)
                .filter_by(workspace_id=self.ws, target_kind=kind, target_id=str(target_id))
                .order_by(WorkspacePromptVersion.version_number).all())

    def persona_history(self, agent: Agent) -> List[WorkspacePromptVersion]:
        return self.history(AGENT_PERSONA, agent.id)

    def step_history(self, playbook: WorkflowTemplate, key: str) -> List[WorkspacePromptVersion]:
        return self.history(PLAYBOOK_STEP, f"{playbook.id}:{key}")

    def audit(self, resource: str) -> List[AuditLog]:
        """The workspace's audit rows about ``resource``, oldest first."""
        self.db.expire_all()
        return (self.db.query(AuditLog).filter(AuditLog.workspace_id == self.ws, AuditLog.resource_type == resource)
                .order_by(AuditLog.id).all())

    def draft(self, url: str, words: str, note: Optional[str] = None) -> str:
        """A new draft by route; its id."""
        made = self.client.post(f"{url}/versions", json={"content": words, "change_note": note})
        assert made.status_code == 201, made.text
        return made.json()["id"]

    def finished_run(self, version_id: str, *, passed: int, failed: int, **values: Any) -> WorkspacePromptTestRun:
        """A finished test of the version ``version_id``."""
        version = self.db.get(WorkspacePromptVersion, uuid.UUID(version_id))
        return self._saved(WorkspacePromptTestRun(**{
            "workspace_id": version.workspace_id, "target_kind": version.target_kind, "target_id": version.target_id,
            "agent_id": version.agent_id, "playbook_id": version.playbook_id, "draft_version_id": version.id,
            "live_version_id": None, "route_service": "orchestrator", "route_provider": "openai",
            "route_model": "model-a", "state": "done", "cases_run": passed + failed, "draft_passed": passed,
            "draft_failed": failed, **values}))

    def case(self, target: Any, name: str = "Greets", **values: Any) -> WorkspacePromptTestCase:
        """A test case of a ``services.workspace_prompts.targets.Target``."""
        return self._saved(WorkspacePromptTestCase(**{
            **target.key, "name": name, "input": {"message": "Hello"}, "must_contain": ["Hello"],
            "must_not_contain": [], **values}))


class Kept:
    """The test's session for code that opens its own: everything but ``close``."""

    def __init__(self, db: Any) -> None:
        self._db = db

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)

    def close(self) -> None:
        return None


def queued(world: World, kind: str) -> List[NS]:
    """The workspace's jobs of ``kind``, in the order they are due."""
    rows = world.db.execute(text("SELECT id, payload, run_at, workspace_id FROM jobs.jobs WHERE kind = :kind AND "
                                 "workspace_id = CAST(:ws AS uuid) ORDER BY run_at"), {"kind": kind, "ws": str(world.ws)})
    return [NS(id=row.id, payload=row.payload, run_at=row.run_at, workspace_id=row.workspace_id) for row in rows]


def step(place: int, words: str, agent: Optional[Agent] = None, **fields: Any) -> dict:
    """One Playbook step as the editor saves it."""
    return {"step_id": f"s{place}", "order": place, "agent_id": agent.id if agent is not None else None,
            "prompt_template": words, "output_key": f"answer_{place}", **fields}


def persona_url(agent: Any) -> str:
    """The routes of an agent's persona; ``"auto"`` for the workspace's own Auto."""
    return f"{BASE}/{AGENT_PERSONA}/{getattr(agent, 'id', agent)}"


def step_url(playbook: Any, key: str) -> str:
    """The routes of one step's prompt."""
    return f"{BASE}/{PLAYBOOK_STEP}/{playbook.id}:{key}"


def said(versions: List[Any]) -> List[tuple]:
    """Versions as (number, status, words)."""
    return [(version.version_number, version.status, version.content) for version in versions]


@pytest.fixture(scope="module")
def job_table(test_engine):
    """``jobs.jobs`` in the test database (made when it predates it)."""
    from core.models.jobs import Job

    Job.__table__.create(test_engine, checkfirst=True)


@pytest.fixture
def world(db_session, seed_workspace):  # noqa: F811
    """A workspace with its owner signed in."""
    ws = uuid.UUID(seed_workspace())
    db_session.commit()
    return World(db_session, ws)


@pytest.fixture
def needs_a_pass(monkeypatch):
    """The install makes a changed prompt live only once its tests pass."""
    monkeypatch.setattr(config, "PROMPT_REQUIRE_PASSING_EVAL", True)


__all__ = [
    "BASE", "Kept", "REASON", "World", "db_session", "job_table", "needs_a_pass", "persona_url", "queued", "said", "step",
    "step_url", "world",
]
