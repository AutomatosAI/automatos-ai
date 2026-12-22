"""PRD-313's shared test ground: a committed workspace and person, and an API that signs them in."""
from __future__ import annotations

import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator, List, Optional

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session

from core.auth import hybrid
from core.auth.dependencies import RequestContext, UserContext
from core.auth.principal import AUTH_SESSION_CLAIM_SOURCE
from core.database.database import engine
from core.monitoring.request_context import RequestContextMiddleware
from core.workspaces import audit_failures
from core.workspaces.audit import AuditLog
from tests.helpers_audit_rows import remove_workspace_audit

BROWSER = "prd313-browser/1.0"
KEY_ID = "4242"
# What a test may leave in its workspace, children first.
OWNED = (
    "workflow_recipes", "database_knowledge_sources", "workspace_tool_config", "credentials", "channel_connections",
    "sdk_api_keys", "documents", "agents", "workspace_enabled_skills", "skills", "workspace_members",
)


@contextmanager
def committed_world() -> Iterator[Any]:
    """A workspace and the person who owns it, removed with what they own afterwards."""
    workspace, email = str(uuid.uuid4()), f"prd313-{uuid.uuid4().hex[:10]}@example.com"
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO workspaces (id, name, slug) VALUES (:id, 'PRD-313', :slug)"),
                     {"id": workspace, "slug": f"prd313-{workspace[:8]}"})
        person = conn.execute(text("INSERT INTO users (email, username) VALUES (:e, :e) RETURNING id"),
                              {"e": email}).scalar_one()
        conn.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                          "VALUES (:w, :u, 'owner', true)"), {"w": workspace, "u": person})
    yield SimpleNamespace(workspace=workspace, person=person, email=email, rows=lambda action=None: rows(workspace, action))
    audit_failures.take(workspace)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM agent_skills WHERE agent_id IN (SELECT id FROM agents WHERE workspace_id = :id)"),
                     {"id": workspace})
        for table in OWNED:
            conn.execute(text(f"DELETE FROM {table} WHERE workspace_id = :id"), {"id": workspace})
        remove_workspace_audit(conn, workspace)
        conn.execute(text("DELETE FROM workspaces WHERE id = :id"), {"id": workspace})
        conn.execute(text("DELETE FROM users WHERE id = :id"), {"id": person})


def rows(workspace: str, action: Optional[str] = None) -> List[AuditLog]:
    """The workspace's audit rows as another session reads them, oldest first."""
    with Session(bind=engine) as session:
        found = session.query(AuditLog).filter(AuditLog.workspace_id == workspace)
        if action is not None:
            found = found.filter(AuditLog.action == action)
        return found.order_by(AuditLog.id).all()


def as_person(world: Any) -> RequestContext:
    """The context the session lane makes for a signed-in person."""
    user = UserContext(id=world.email, email=world.email, system_role="user",
                       raw_claims={"source": AUTH_SESSION_CLAIM_SOURCE, "user_id": world.person})
    return RequestContext(workspace_id=uuid.UUID(world.workspace), user=user, auth_type="session")


def as_key(world: Any) -> RequestContext:
    """The context a workspace's server key gets."""
    return RequestContext(workspace_id=uuid.UUID(world.workspace), auth_type="sdk_key", api_key_id=KEY_ID,
                          user=UserContext(id=f"sdk:{KEY_ID}", system_role="service"))


def signed_in_api(ctx: RequestContext, *routers: Any, sign_in: Any) -> TestClient:
    """The app's own request middleware around ``routers``, with ``sign_in`` (the routes' auth dependency)
    answering ``ctx`` the way the real lanes do."""
    async def _signed_in() -> RequestContext:
        hybrid._enrich_log_context(ctx)
        return ctx

    app = FastAPI()
    for router in routers:
        app.include_router(router)
    app.dependency_overrides[sign_in] = _signed_in
    app.add_middleware(RequestContextMiddleware)
    return TestClient(app, headers={"User-Agent": BROWSER}, client=("203.0.113.9", 4000))
