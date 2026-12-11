"""PRD-206 Q7 on the Memory page's reads: a private memory is listed only for its person.

``GET /api/memory`` gives a member the workspace's memories and only their own private ones
(``tests/test_memory_list_keeps_private_to_owner.py``). The Memory page's reads,
``GET /api/v1/memory/browse`` and ``GET /api/v1/memory/stats/recent``, read by the same rule
(``services.memory_reader``): a ``scope: private`` memory is listed only for the person its
``owner`` names, and a caller who is no known person is listed none.

The reader is named by what the request itself is bound to: an integer id, the id the session
lane carries in its claims, the row a Clerk user ID names. The session lane's ``ctx.user.id`` is
the person's email, so a resolver that read only the id and the Clerk user ID named no one for it,
and that person's own private memories were not listed. An email alone names no reader.

The memory store is a fake; no test here reads the database (the sessions below answer as each
test says).
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

WS = uuid.UUID(int=1)
PERSON_A, PERSON_B = 7, 8
SHARED = "Acme renews in March."
LEGACY = "Acme's account manager is Priya."
A_PRIVATE = "Priya prefers email."
B_PRIVATE = "Sam is on leave in May."
OWNERLESS = "No one's."
NOT_PRIVATE = [SHARED, LEGACY]


def _rows():
    return [
        {"id": "shared", "memory": SHARED, "metadata": {"scope": "workspace"}, "created_at": "2026-10-05"},
        {"id": "legacy", "memory": LEGACY, "metadata": {}, "created_at": "2026-10-04"},
        {"id": "a", "memory": A_PRIVATE, "metadata": {"scope": "private", "owner": f"user:{PERSON_A}"},
         "created_at": "2026-10-03"},
        {"id": "b", "memory": B_PRIVATE, "metadata": {"scope": "private", "owner": f"user:{PERSON_B}"},
         "created_at": "2026-10-02"},
        {"id": "ownerless", "memory": OWNERLESS, "metadata": {"scope": "private"}, "created_at": "2026-10-01"},
    ]


class _NoRows:
    """A session whose every read finds no row: the principal names no ``users`` row."""

    def execute(self, *_args, **_kwargs):
        return NS(fetchone=lambda: None)


def _by_id(person):
    """The local edition's lane: ``ctx.user.id`` is the integer ``users.id``."""
    return NS(workspace_id=WS, auth_type="local", user=NS(id=person))


def _by_session(person):
    """The session lane: the id is the person's email, the ``users.id`` rides in the claims."""
    email = f"person{person}@example.com"
    return NS(workspace_id=WS, auth_type="session",
              user=NS(id=email, email=email, clerk_user_id=None,
                      raw_claims={"source": "auth_session", "session_id": "s1", "user_id": person}))


def _nobody():
    """A principal that names no ``users`` row."""
    return NS(workspace_id=WS, auth_type="clerk", user=NS(id="user_ghost", clerk_user_id="user_ghost", email=None))


READERS = [
    (_by_id(PERSON_A), [SHARED, LEGACY, A_PRIVATE]),
    (_by_id(PERSON_B), [SHARED, LEGACY, B_PRIVATE]),
    (_by_session(PERSON_A), [SHARED, LEGACY, A_PRIVATE]),
    (_by_session(PERSON_B), [SHARED, LEGACY, B_PRIVATE]),
    (_nobody(), NOT_PRIVATE),
]
READER_IDS = ["person A by id", "person B by id", "person A's session", "person B's session", "no known person"]


@pytest.fixture
def page(monkeypatch):
    """The Memory page's routes over a store that holds the five rows in the workspace's tier."""
    from api import memory_standing_rules, memory_stats

    service = NS(list_short_term_by_type=AsyncMock(return_value=[]))
    monkeypatch.setattr(memory_stats, "_get_memory_service", lambda: service)
    monkeypatch.setattr(memory_stats, "_get_agent_ids", lambda workspace_id, db: [])
    monkeypatch.setattr(memory_stats, "_fetch_all_scoped_memories",
                        AsyncMock(side_effect=lambda *a, **k: [("global", m) for m in _rows()]))
    monkeypatch.setattr(memory_standing_rules, "_viewers_rules", AsyncMock(return_value=[]))
    return memory_stats


def _browsed(page, ctx, **filters):
    args = {"query": None, "limit": 20, "content_type": None, "tier": None, **filters}
    return asyncio.run(page.browse_memories(**args, ctx=ctx, db=_NoRows()))


@pytest.mark.parametrize("ctx, reads", READERS, ids=READER_IDS)
def test_the_page_lists_a_private_memory_only_for_its_person(page, ctx, reads):
    listed = _browsed(page, ctx)
    assert listed["success"] is True
    assert [m["content"] for m in listed["memories"]] == reads
    assert listed["total"] == len(reads)


@pytest.mark.parametrize("ctx, reads", READERS, ids=READER_IDS)
def test_a_search_on_the_page_finds_a_private_memory_only_for_its_person(page, ctx, reads):
    found = _browsed(page, ctx, query="Acme", tier="l3")
    assert [m["content"] for m in found["memories"]] == reads


@pytest.mark.parametrize("ctx, reads", READERS, ids=READER_IDS)
def test_the_recent_list_shows_a_private_memory_only_to_its_person(page, ctx, reads):
    recent = asyncio.run(page.get_recent_memories(limit=10, ctx=ctx, db=_NoRows()))
    assert [m["content"] for m in recent] == reads


@pytest.fixture
def store(monkeypatch):
    from api import widget_memory

    class _Store:
        async def get_all_memories(self, workspace_id, limit):
            return _rows()

        async def search_long_term(self, workspace_id, query, limit):
            return _rows()

    monkeypatch.setattr(widget_memory, "_get_memory_service", lambda: _Store())
    return widget_memory


@pytest.mark.parametrize("person, reads", [(PERSON_A, [SHARED, LEGACY, A_PRIVATE]),
                                           (PERSON_B, [SHARED, LEGACY, B_PRIVATE])],
                         ids=["person A's session", "person B's session"])
def test_a_signed_in_session_lists_and_finds_its_own_private_memories(store, person, reads):
    """``GET /api/memory`` and ``/search`` on the session lane: the person's own private memories."""
    ctx = _by_session(person)
    listed = asyncio.run(store.list_memories(ctx=ctx, limit=50, db=_NoRows()))
    found = asyncio.run(store.search_memories(q="Acme", ctx=ctx, limit=20, db=_NoRows()))
    assert [m.content for m in listed.memories] == reads
    assert [m.content for m in found.results] == reads


def test_an_email_alone_names_no_reader(page, store):
    """A Clerk user ID that names no row is no person, whoever's email the principal carries."""
    class _EmailNamesPersonA:
        def execute(self, statement, *_args, **_kwargs):
            return NS(fetchone=lambda: (PERSON_A,) if "email" in str(statement) else None)

    ctx = NS(workspace_id=WS, auth_type="clerk",
             user=NS(id="user_ghost", clerk_user_id="user_ghost", email=f"person{PERSON_A}@example.com"))
    listed = asyncio.run(page.browse_memories(query="Acme", limit=20, content_type=None, tier="l3",
                                              ctx=ctx, db=_EmailNamesPersonA()))
    assert [m["content"] for m in listed["memories"]] == NOT_PRIVATE
    by_rest = asyncio.run(store.list_memories(ctx=ctx, limit=50, db=_EmailNamesPersonA()))
    assert [m.content for m in by_rest.memories] == NOT_PRIVATE


def test_a_caller_whose_person_cannot_be_read_is_listed_no_private_memory(page, caplog):
    """A failed read of the caller's row is logged and reads as no person: nothing private."""
    class _Down:
        def execute(self, *_args, **_kwargs):
            raise RuntimeError("database down")

    listed = asyncio.run(page.browse_memories(query="Acme", limit=20, content_type=None, tier="l3",
                                              ctx=_nobody(), db=_Down()))
    assert [m["content"] for m in listed["memories"]] == NOT_PRIVATE
    assert "the caller's users.id could not be read" in caplog.text
