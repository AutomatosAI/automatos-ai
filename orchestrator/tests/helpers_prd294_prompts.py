"""PRD-294 Wave 1 (US-112 to US-114): the prompts routes on Postgres, for the route tests.

The real router (``api/admin_prompts.py``) runs on a mini FastAPI app over the suite's database, in a
transaction rolled back after each test. The session joins it by SAVEPOINT, so a route's own commit or
rollback never reaches what the test set up (``settle`` releases the setup's savepoint first). The real
``caller_is_admin``, ``resolve_user_pk`` and ``admin_audit.record`` run; only the request context is
given (``api.ctx``).
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from typing import Iterable, Tuple

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import admin_prompts
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.system_prompts import SystemPrompt, SystemPromptChange, SystemPromptVersion
from core.services.prompt_contracts import get_contract
from core.workspaces.audit import AuditLog

BASE = "/api/admin/prompts"
SLUG = "agent-identity"  # declares agent_name, agent_type, workspace_name, description_block, persona_block
REASON = "The planner asks for shorter Tasks"


@pytest.fixture
def db_session(test_engine):
    """The suite's transactional session, joined by SAVEPOINT (overrides conftest's where imported)."""
    from sqlalchemy.orm import Session

    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    transaction.rollback()
    connection.close()


def settle(db) -> None:
    """Release the setup's savepoint: a route's rollback never reaches it."""
    db.commit()


def person(db, role: str = "admin") -> NS:
    """A ``users`` row with a Clerk id and the install role ``role``."""
    tag = uuid.uuid4().hex[:12]
    clerk_id = f"user_prd294_{tag}"
    pk = db.execute(text(
        "INSERT INTO users (username, email, is_active, clerk_user_id) VALUES (:u, :e, true, :c) RETURNING id"),
        {"u": f"prd294-{tag}", "e": f"prd294-{tag}@example.invalid", "c": clerk_id}).scalar_one()
    return NS(pk=pk, clerk_id=clerk_id, role=role)


def clerk_ctx(workspace_id, someone: NS) -> RequestContext:
    """The context the Clerk lane binds for ``someone``."""
    user = UserContext(id=someone.clerk_id, system_role=someone.role, clerk_user_id=someone.clerk_id)
    return RequestContext(workspace_id=workspace_id, user=user, auth_type="clerk")


def stored_prompt(db, slug: str = SLUG, versions: Iterable[Tuple[str, str]] = ()) -> SystemPrompt:
    """The prompt ``slug`` with ``versions`` (text, status), numbered from 1; any row of it before goes."""
    db.query(SystemPrompt).filter(SystemPrompt.slug == slug).delete(synchronize_session=False)
    contract = get_contract(slug)
    prompt = SystemPrompt(slug=slug, display_name=contract.display_name, category=contract.category,
                          description=contract.used_by, is_active=True)
    db.add(prompt)
    db.flush()
    for number, (content, status) in enumerate(versions or [(contract.default, "active")], start=1):
        db.add(SystemPromptVersion(prompt_id=prompt.id, version_number=number, content=content, status=status,
                                   created_by="system"))
        db.flush()
    return prompt


def filled(slug: str = SLUG, extra: str = "") -> str:
    """A text that names exactly the contract's placeholders, with ``extra`` after it."""
    names = " ".join("{" + name + "}" for name in sorted(get_contract(slug).placeholders))
    return f"You work as {names}.{extra}"


def versions(db, prompt_id) -> list:
    """The prompt's versions as stored, oldest first: (number, status)."""
    db.expire_all()
    rows = (db.query(SystemPromptVersion).filter(SystemPromptVersion.prompt_id == prompt_id)
            .order_by(SystemPromptVersion.version_number).all())
    return [(row.version_number, row.status) for row in rows]


def changes(db, prompt_id) -> list:
    db.expire_all()
    return db.query(SystemPromptChange).filter(SystemPromptChange.prompt_id == prompt_id).all()


def audit_rows(db, prompt_id) -> list:
    db.expire_all()
    return (db.query(AuditLog).filter(AuditLog.resource_type == "system_prompt",
                                      AuditLog.resource_id == str(prompt_id)).all())


def version_id(db, prompt_id, number: int) -> str:
    db.expire_all()
    row = (db.query(SystemPromptVersion)
           .filter(SystemPromptVersion.prompt_id == prompt_id, SystemPromptVersion.version_number == number).one())
    return str(row.id)


@pytest.fixture
def api(db_session, seed_workspace):
    """The router, called by a system admin signed in with Clerk; ``api.ctx`` can be swapped."""
    workspace_id = uuid.UUID(seed_workspace())
    admin = person(db_session)
    settle(db_session)
    state = NS(db=db_session, ws=workspace_id, admin=admin, ctx=clerk_ctx(workspace_id, admin))
    app = FastAPI()
    app.include_router(admin_prompts.router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: state.ctx
    app.dependency_overrides[get_db] = lambda: db_session
    state.client = TestClient(app)
    yield state


__all__ = [
    "BASE", "REASON", "SLUG", "api", "audit_rows", "changes", "clerk_ctx", "db_session", "filled", "person",
    "settle", "stored_prompt", "version_id", "versions",
]
