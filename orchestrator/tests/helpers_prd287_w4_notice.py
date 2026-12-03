"""Seeds and fakes shared by the PRD-287 Wave 4 tests (US-406: the owner is told once).

* ``Borrowed``: a writer's session over the test's ``db_session``. Its commit flushes and its rollback is
  counted, so every write stays inside the test's transaction, which is rolled back at teardown.
* ``person``, ``owner``, ``member``: the people of a workspace, as ``services.push.recipients`` reads them.
* ``key_row``, ``switch``: a workspace's saved key and its "use my key" switch for the key's provider.
* ``dispatched``: ``NotificationDispatcher`` replaced by a recorder (or one that fails), at the module the
  notice imports it from when it sends.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import Any, Optional

from sqlalchemy import text

# A made-up key, stored as it is (the tests decrypt by returning the stored text). Never a real secret.
RAW_KEY = "sk-w4-k1"
# What the provider said when it refused the key: kept in ``check_message``, never in a notice.
PROVIDER_SAID = "Incorrect API key provided: sk-w4-k1"


class Borrowed:
    """The writer's own session, borrowing the test's: commit flushes, rollback is counted."""

    def __init__(self, session: Any):
        self._session, self.commits, self.rollbacks = session, 0, 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    def commit(self) -> None:
        self.commits += 1
        self._session.flush()

    def rollback(self) -> None:
        self.rollbacks += 1

    def close(self) -> None:
        pass


def person(db: Any, *, active: bool = True) -> int:
    """A ``users`` row; its id."""
    tag = uuid.uuid4().hex[:12]
    return db.execute(text("INSERT INTO users (username, email, is_active) VALUES (:u, :e, :a) RETURNING id"),
                      {"u": f"prd287-w4-{tag}", "e": f"prd287-w4-{tag}@t.test", "a": active}).scalar_one()


def owner(db: Any, workspace_id: str) -> int:
    """A person who owns ``workspace_id`` (``workspaces.owner_id``)."""
    user_id = person(db)
    db.execute(text("UPDATE workspaces SET owner_id = :uid WHERE id = CAST(:ws AS uuid)"),
               {"uid": user_id, "ws": workspace_id})
    return user_id


def member(db: Any, workspace_id: str, role: str, *, active: bool = True, user_id: Optional[int] = None) -> int:
    """A ``workspace_members`` row for a new person (or ``user_id``) with ``role``."""
    user_id = user_id or person(db)
    db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                    "VALUES (CAST(:ws AS uuid), :uid, :role, :active)"),
               {"ws": workspace_id, "uid": user_id, "role": role, "active": active})
    return user_id


def switch(db: Any, workspace_id: str, provider: str, on: bool) -> None:
    """The workspace's "use my key" switch for ``provider``, as the settings routes write it."""
    db.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:id AS uuid)"),
               {"s": json.dumps({"byok_overrides": {provider: on}}), "id": workspace_id})


def key_row(db: Any, workspace_id: str, *, provider: str = "openai", status: str = "works",
            active: bool = True, name: Optional[str] = "Team key") -> SimpleNamespace:
    """A saved key of ``workspace_id``; the row as ``key_refusals.check_and_record`` reads it."""
    key_id = db.execute(text(
        "INSERT INTO user_api_keys (workspace_id, provider, encrypted_key, display_name, is_active, check_status) "
        "VALUES (CAST(:ws AS uuid), :p, :k, :n, :a, :s) RETURNING id"),
        {"ws": workspace_id, "p": provider, "k": RAW_KEY, "n": name, "a": active, "s": status}).scalar_one()
    return SimpleNamespace(id=key_id, workspace_id=workspace_id, provider=provider, encrypted_key=RAW_KEY,
                           base_url=None, provider_workspace_id=None)


def key_status(db: Any, key_id: int) -> tuple:
    """The key's ``check_status`` and ``check_message``."""
    return tuple(db.execute(text("SELECT check_status, check_message FROM user_api_keys WHERE id = :id"),
                            {"id": key_id}).one())


def dispatched(monkeypatch: Any) -> SimpleNamespace:
    """Replace ``NotificationDispatcher``: ``calls`` holds (workspace, what it was asked to send); set
    ``fails`` to an exception to make every dispatch raise it."""
    from core.services import notification_dispatcher as module

    record = SimpleNamespace(calls=[], fails=None)

    class _Dispatcher:
        def __init__(self, db: Any, workspace_id: Any):
            self.workspace_id = str(workspace_id)

        async def dispatch(self, **said: Any) -> dict:
            if record.fails is not None:
                raise record.fails
            record.calls.append((self.workspace_id, said))
            return {"dispatched_to": ["in_app"]}

    monkeypatch.setattr(module, "NotificationDispatcher", _Dispatcher)
    return record


def no_local_operator(monkeypatch: Any) -> None:
    """No local operator counts as every workspace's owner: only the rows a test seeds are its people."""
    from config import config

    monkeypatch.setattr(config, "LOCAL_OPERATOR_EMAIL", "")
