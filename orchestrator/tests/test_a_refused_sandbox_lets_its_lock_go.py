"""A sandbox refused for the workspace's limit leaves no lock behind.

The count of a workspace's sandboxes runs under a Postgres lock of the caller's transaction. An agent's run keeps
that transaction open through its next model call, so a refusal that kept the lock would make the workspace's next
create wait for it, on the event loop. Proven on real Postgres, with a second connection asking for the same lock:

* after a refusal the lock is free, while the caller's transaction is still open;
* what the caller had written, and not yet committed, is still there.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from config import config
from core.models.sandbox_sessions import STATUS_ACTIVE, SandboxSession
from services.sandbox.manager import SandboxManager
from services.sandbox.protocol import SandboxPolicyError

IMAGE = "automatos/sandbox-py:1.0"
TRY_LOCK = text("SELECT pg_try_advisory_xact_lock(hashtext(:k))")


class _NeverReached:
    driver_name = "docker_local"

    async def create_session(self, spec):
        raise AssertionError("a refused create provisions nothing")


@pytest.fixture
def full_workspace(db_session, test_engine, seed_workspace, monkeypatch) -> UUID:
    """A workspace at its limit of one, its active session written and not committed."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "SANDBOX_ALLOWED_IMAGES", "")
    monkeypatch.setattr(config, "SANDBOX_MAX_CONCURRENT_PER_WORKSPACE", 1)
    SandboxSession.__table__.create(test_engine, checkfirst=True)
    workspace = UUID(seed_workspace())
    db_session.add(SandboxSession(
        id=uuid4(), workspace_id=workspace, task_id="T-1", driver="docker_local", status=STATUS_ACTIVE,
        image_ref=IMAGE, expires_at=datetime.now(timezone.utc) + timedelta(hours=1)))
    db_session.flush()
    return workspace


def _lock_is_free(test_engine, workspace: UUID) -> bool:
    with test_engine.connect() as other:  # its own transaction, rolled back when it closes
        return bool(other.execute(TRY_LOCK, {"k": f"sandbox:{workspace}"}).scalar())


def test_a_refused_create_lets_the_lock_go_and_keeps_the_callers_writes(db_session, test_engine, full_workspace):
    manager = SandboxManager(driver=_NeverReached())

    with pytest.raises(SandboxPolicyError, match="maximum of 1 concurrent"):
        asyncio.run(manager.create_session(db_session, workspace_id=full_workspace, task_id="T-2", image_ref=IMAGE))

    assert db_session.in_transaction(), "the caller's transaction is still open"
    assert _lock_is_free(test_engine, full_workspace)
    held = db_session.query(SandboxSession).filter(SandboxSession.workspace_id == full_workspace).all()
    assert [row.task_id for row in held] == ["T-1"], "the caller's own write stands, and nothing was added"
