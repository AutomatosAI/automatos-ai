"""PRD-299 wave 4 (memory): what the end-user action tests share.

- ``ensure_end_user_tables``: the ``end_users`` table and its erase mark, on a test database built before them
  (as tests/test_afp_w3_end_user_subject.py makes them);
- ``FakeStore``: the durable memory store the end-user service reads and writes, in memory, recording each call
  (patched in as ``api.widget_memory._get_memory_service``); its ``get_all`` and ``get_newest`` raise when the
  store fails, and its ``get_all_memories_scoped`` answers none then, as the service's wrapper does;
- ``seed`` / ``drop``: two workspaces, end users with consent, people with workspace roles, and conversations;
  everything the tests leave, children first;
- ``as_a_key``: a block run on a server key's turn, as the run after a person's yes enters a handler;
- ``fact_id``: a point id (a UUID) named for a test.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional

from sqlalchemy import text

from tests.helpers_prd299 import drop_workspace, make_workspace

TABLES = ("approval_grants", "tool_execution_logs", "chats", "end_users", "workspace_members", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
A_KEY = "sdk:00000000-0000-4000-8000-000000000401"


def ensure_end_user_tables(engine: Any) -> None:
    """The ``end_users`` table and its ``erasing_at`` column, when the test database predates them."""
    from core.models.end_users import EndUser

    EndUser.__table__.create(engine, checkfirst=True)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE end_users ADD COLUMN IF NOT EXISTS erasing_at TIMESTAMPTZ"))


def fact_id(name: str) -> str:
    """A point id, as the store gives one (a UUID), named for the test."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"prd299-w4-fact:{name}"))


def fact(name: str, words: str, **metadata: Any) -> Dict[str, Any]:
    """One stored fact, as the store answers it."""
    return {"id": fact_id(name), "memory": words, "created_at": "2026-12-01T10:00:00+00:00",
            "metadata": dict(metadata)}


class FakeStore:
    """The durable store and the memory service at once, holding facts by namespace and recording each call."""

    def __init__(self, facts: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> None:
        self.facts = facts or {}
        self.calls: List[tuple] = []
        self._durable = self
        self.fails = False
        self.stored_id = fact_id("stored")

    def _held(self, namespace: str) -> List[Dict[str, Any]]:
        return [dict(row, metadata=dict(row.get("metadata") or {})) for row in self.facts.get(namespace, [])]

    async def store_long_term_messages(self, user_id, messages, metadata=None, workspace_id=None):
        self.calls.append(("store", user_id, dict(metadata or {}), messages[0]["content"]))
        return {"success": True, "id": self.stored_id}

    async def get_all(self, user_id, limit=100, workspace_id=None):
        self.calls.append(("list", user_id, limit))
        if self.fails:
            raise ConnectionError("store at 10.0.0.9 refused the read")
        return self._held(user_id)[:limit]

    async def get_newest(self, user_id, limit, also_namespaces=(), any_of=None, none_of=None):
        """The newest facts that hold one of ``any_of``'s values (``{"metadata.type": ["decision"]}``)."""
        self.calls.append(("newest", user_id, limit))
        if self.fails:
            raise ConnectionError("store at 10.0.0.9 refused the read")
        rows = [row for ns in (user_id, *also_namespaces) for row in self._held(ns)]
        if any_of:
            rows = [row for row in rows if any(
                row["metadata"].get(key.removeprefix("metadata.")) in values for key, values in any_of.items())]
        return sorted(rows, key=lambda row: str(row.get("created_at") or ""), reverse=True)[:limit]

    async def get_all_memories_scoped(self, user_id, limit=100, workspace_id=None):
        """As the service's wrapper does: a read that fails is logged and answered with none."""
        try:
            return await self.get_all(user_id, limit, workspace_id)
        except ConnectionError:
            return []

    async def search(self, query, user_id, limit=5, workspace_id=None, also_namespaces=()):
        self.calls.append(("search", user_id, tuple(also_namespaces), query, limit))
        rows = [*self._held(user_id), *(r for ns in also_namespaces for r in self._held(ns))]
        return [dict(row, score=0.8) for row in rows][:limit]

    async def get_one(self, memory_id, user_id):
        self.calls.append(("get", user_id, memory_id))
        if self.fails:
            raise ConnectionError("store at 10.0.0.9 refused the read")
        return next((row for row in self._held(user_id) if row["id"] == memory_id), None)

    async def delete(self, memory_ids, user_id, workspace_id=None):
        self.calls.append(("delete", user_id, tuple(memory_ids)))
        return True

    async def erase_namespace(self, user_id):
        self.calls.append(("erase", user_id))
        if self.fails:
            raise ConnectionError("store at 10.0.0.9 refused the erase")
        return len(self.facts.get(user_id, []))

    def _get_redis(self):
        return None

    @staticmethod
    def namespace(workspace_id):
        from modules.memory.unified_memory_service import MemoryNamespace

        return MemoryNamespace(workspace_id)

    def of(self, kind: str) -> List[tuple]:
        """The calls of one kind (``store``, ``list``, ``newest``, ``search``, ``get``, ``delete``, ``erase``)."""
        return [call for call in self.calls if call[0] == kind]


def _person(s: Any, name: str) -> int:
    tag = uuid.uuid4().hex[:12]
    return s.execute(text(
        "INSERT INTO users (username, email, name, is_active, clerk_user_id) VALUES (:u, :e, :n, true, :c) "
        "RETURNING id"), {"u": f"prd299-eu-{tag}", "e": f"prd299-eu-{tag}@example.invalid", "n": name,
                          "c": f"user_prd299_eu_{tag}"}).scalar()


def _end_user(s: Any, ws: str, end_user_id: str) -> None:
    s.execute(text("INSERT INTO end_users (id, workspace_id, end_user_id) VALUES (gen_random_uuid(), "
                   "CAST(:w AS uuid), :e)"), {"w": ws, "e": end_user_id})


def _chat(s: Any, ws: str, user_id: int, end_user_id: Optional[str], title: str,
          summary: Optional[str] = None) -> str:
    return s.execute(text(
        "INSERT INTO chats (id, user_id, workspace_id, title, visibility, end_user_id, summary) VALUES "
        "(gen_random_uuid(), :u, CAST(:w AS uuid), :t, 'private', :e, CAST(:s AS jsonb)) RETURNING id::text"),
        {"u": user_id, "w": ws, "t": title, "e": end_user_id, "s": summary}).scalar()


def seed(new_session: Any) -> NS:
    """Two workspaces; end users shopper-7 and shopper-8 in the first, shopper-7 in the other; a viewer, an editor
    and an admin of the first; two conversations of shopper-7's, one of shopper-8's."""
    ws, other = make_workspace(new_session, "prd299-w4-memory"), make_workspace(new_session, "prd299-w4-other")
    s = new_session()
    people = {role: _person(s, f"{role.title()} Person") for role in ("viewer", "editor", "admin", "outsider")}
    for role in ("viewer", "editor", "admin"):
        s.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, joined_at, is_active) VALUES "
                       "(CAST(:w AS uuid), :u, :r, now(), true)"), {"w": ws, "u": people[role], "r": role})
    for workspace, end_user in ((ws, "shopper-7"), (ws, "shopper-8"), (other, "shopper-7")):
        _end_user(s, workspace, end_user)
    summary = '{"topic": "billing", "next_step": "Re-send the invoice", "raw": "kept out"}'
    chats = {"billing": _chat(s, ws, people["admin"], "shopper-7", "billing", summary),
             "delivery": _chat(s, ws, people["admin"], "shopper-7", "delivery"),
             "theirs": _chat(s, ws, people["admin"], "shopper-8", "not shopper-7's")}
    s.commit()
    s.close()
    return NS(ws=ws, other=other, people=people, chats=chats, new_session=new_session)


def drop(new_session: Any, world: NS) -> None:
    """Everything the tests leave, children first."""
    for workspace in (world.ws, world.other):
        drop_workspace(new_session, workspace, TABLES)
    s = new_session.sweep()
    s.execute(text("DELETE FROM users WHERE id = ANY(:ids)"), {"ids": list(world.people.values())})
    s.commit()
    s.close()


def count(new_session: Any, sql: str, **values: Any) -> int:
    s = new_session()
    try:
        return int(s.execute(text(sql), values).scalar() or 0)
    finally:
        s.close()


def run_handler(new_session: Any, handler: Any, ws: str, params: Dict[str, Any], *, key: Optional[str] = None,
                scopes: tuple = ("mcp:connect", "memory:read", "memory:write")) -> Dict[str, Any]:
    """``handler`` entered directly: on a server key's turn when ``key`` names one (as the run after a person's yes
    enters it), else on no key's turn."""
    from core.security.surface import SERVER_KEY, turn_surface

    s = new_session()
    try:
        if key is None:
            return asyncio.run(handler(s, uuid.UUID(ws), params))
        with turn_surface(SERVER_KEY, scopes, key=key):
            return asyncio.run(handler(s, uuid.UUID(ws), params))
    finally:
        s.close()


__all__ = ["A_KEY", "FakeStore", "GRANTS", "TABLES", "count", "drop", "ensure_end_user_tables", "fact", "fact_id",
           "run_handler", "seed"]
