"""PRD-206 Q7 on the platform actions: a private memory is read only on its person's turn.

``GET /api/memory`` and ``GET /api/memory/search`` give a member the workspace's memories and only
their own private ones (``tests/test_memory_list_keeps_private_to_owner.py``). The actions Auto and
agents call read by the same rule (``services.memory_reader``): ``platform_search_memory``,
``platform_browse_memories`` and ``platform_get_memory_stats`` give a ``scope: private`` memory
only on a turn its owner drives (the executor's ``_driving_user_id``, a ``users.id``), and none on a
turn nobody drives (a heartbeat, a Mission step, a scheduled Playbook). A memory private to no one
is read on every turn; a room's turn reads no private memory, as before (PRD-289 §5.6).

The memory store is a fake (as in ``test_f325_a_auto_never_cites_an_agents_report_from_memory``);
the workspace and its agent are real rows.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

PERSON_A, PERSON_B = 7, 8
SHARED = "Acme renews in March."
LEGACY = "Acme's account manager is Priya."
A_PRIVATE = "Priya prefers email."
B_PRIVATE = "Sam is on leave in May."
OWNERLESS = "No one's."
A_AGENT_PRIVATE = "Priya's Acme calls go in the shared calendar."
AGENT_SHARED = "Acme's invoices go out on the first."
NOT_PRIVATE = [SHARED, LEGACY]

# What each turn reads: the workspace's memories, then the agent's.
READ_ON = {
    PERSON_A: ([SHARED, LEGACY, A_PRIVATE], [A_AGENT_PRIVATE, AGENT_SHARED]),
    PERSON_B: ([SHARED, LEGACY, B_PRIVATE], [AGENT_SHARED]),
    None: ([SHARED, LEGACY], [AGENT_SHARED]),
}
TURNS = [PERSON_A, PERSON_B, None]
TURN_IDS = ["person A's turn", "person B's turn", "a turn nobody drives"]


def _private(owner, words):
    return {"memory": words, "metadata": {"scope": "private", "owner": f"user:{owner}"}}


WORKSPACE_ROWS = [
    {"memory": SHARED, "metadata": {"scope": "workspace"}},
    {"memory": LEGACY, "metadata": {}},
    _private(PERSON_A, A_PRIVATE),
    _private(PERSON_B, B_PRIVATE),
    {"memory": OWNERLESS, "metadata": {"scope": "private"}},
]
AGENT_ROWS = [_private(PERSON_A, A_AGENT_PRIVATE), {"memory": AGENT_SHARED, "metadata": {"scope": "workspace"}}]


class _Memories:
    """The memory service: the workspace's memories, and each agent's."""

    is_durable_configured = True

    def __init__(self, by_agent):
        self.by_agent = by_agent

    async def search_long_term(self, workspace_id, query, agent_id=None, limit=10):
        return [{**row, "score": 0.9, "created_at": "2026-10-04"} for row in self.by_agent.get(agent_id, [])]

    async def get_all_memories(self, workspace_id, agent_id=None, limit=20):
        return await self.search_long_term(workspace_id, "", agent_id, limit)


@pytest.fixture
def shop(monkeypatch, db_session, seed_workspace):
    """A workspace with one agent; the workspace's memories and the agent's."""
    from core.models import Agent
    from modules.memory import unified_memory_service

    ws = UUID(seed_workspace())
    analyst = Agent(name="Analyst", agent_type="custom", description="", status="active", configuration={},
                    workspace_id=ws, created_by="test", owner_type="workspace", owner_id=str(ws))
    db_session.add(analyst)
    db_session.flush()
    memories = _Memories({None: WORKSPACE_ROWS, analyst.id: AGENT_ROWS})
    monkeypatch.setattr(unified_memory_service, "get_unified_memory_service", lambda: memories)
    return NS(db=db_session, ws=ws)


def _turn(driver, **params):
    """The params the executor hands a driver-aware action: ``_driving_user_id`` only when a person drives."""
    return {**params, **({"_driving_user_id": driver} if driver is not None else {})}


# ── platform_search_memory ────────────────────────────────────────────────────

@pytest.mark.parametrize("driver", TURNS, ids=TURN_IDS)
def test_a_memory_search_gives_a_private_memory_only_on_its_persons_turn(shop, driver):
    from modules.tools.discovery.handlers_search import search_memory

    found = asyncio.run(search_memory(shop.db, shop.ws, _turn(driver, query="Acme")))

    in_workspace, in_agent = READ_ON[driver]
    assert found["success"] is True
    assert [r["memory"] for r in found["results"]] == [*in_workspace, *in_agent]
    assert found["global_count"] == len(in_workspace) and found["agent_count"] == len(in_agent)
    assert OWNERLESS not in found["formatted"]


# ── platform_browse_memories ──────────────────────────────────────────────────

@pytest.mark.parametrize("driver", TURNS, ids=TURN_IDS)
def test_browsing_by_query_lists_a_private_memory_only_on_its_persons_turn(shop, driver):
    from modules.tools.discovery.handlers_search import browse_memories

    found = asyncio.run(browse_memories(shop.db, shop.ws, _turn(driver, query="Acme")))

    assert found["success"] is True
    assert [m["content"] for m in found["memories"]] == READ_ON[driver][0]


@pytest.mark.parametrize("driver", TURNS, ids=TURN_IDS)
def test_browsing_everything_lists_a_private_memory_only_on_its_persons_turn(shop, monkeypatch, driver):
    from modules.tools.discovery import handlers_search

    async def _no_rules(*_args, **_kwargs):
        return [], {}

    monkeypatch.setattr(handlers_search, "_asking_persons_rules", _no_rules)
    found = asyncio.run(handlers_search.browse_memories(shop.db, shop.ws, _turn(driver)))

    assert [m["content"] for m in found["memories"]] == READ_ON[driver][0]
    assert found["total"] == len(READ_ON[driver][0])


# ── platform_get_memory_stats ─────────────────────────────────────────────────

@pytest.mark.parametrize("driver", TURNS, ids=TURN_IDS)
def test_memory_stats_count_and_sample_a_private_memory_only_on_its_persons_turn(shop, driver):
    from modules.tools.discovery.handlers_workspace import get_memory_stats

    stats = asyncio.run(get_memory_stats(shop.db, shop.ws, _turn(driver)))

    in_workspace, in_agent = READ_ON[driver]
    assert stats["success"] is True
    assert stats["global_memories"] == len(in_workspace) and stats["agent_memories"] == len(in_agent)
    assert stats["total_memories"] == len(in_workspace) + len(in_agent)
    assert [a["sample"] for a in stats["agent_stats"]] == [in_agent]
    unread = {A_PRIVATE, B_PRIVATE, A_AGENT_PRIVATE, OWNERLESS} - set(in_workspace) - set(in_agent)
    assert not any(words in stats["formatted"] for words in unread)
    assert all(words in stats["formatted"] for words in NOT_PRIVATE)


# ── who drives the turn: the server's, never the model's ─────────────────────

@pytest.mark.parametrize("action", ["platform_search_memory", "platform_browse_memories", "platform_get_memory_stats"])
def test_the_memory_reads_are_told_who_drives_the_turn_and_the_model_cannot_say(action):
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    sent = {"query": "Acme", "_driving_user_id": PERSON_A}
    on_bs_turn = PlatformActionExecutor._attributed(NS(), action, sent, {"driving_user_id": str(PERSON_B)})
    on_nobodys_turn = PlatformActionExecutor._attributed(NS(), action, sent, None)

    assert on_bs_turn["_driving_user_id"] == PERSON_B
    assert "_driving_user_id" not in on_nobodys_turn


# ── a room's turn: narrowed as before ─────────────────────────────────────────

def test_a_memory_search_in_a_room_still_gives_no_private_memory_the_askers_own_included(shop):
    """Control: a room's turn has no viewer (PRD-289 §5.6), whoever asked."""
    from core.security.room_turn import RoomTurn, room_turn
    from modules.tools.discovery.handlers_search import search_memory

    room = RoomTurn(room_id="5d1c2f9e-0000-4000-8000-000000000001", workspace_id=str(shop.ws),
                    asker_id=PERSON_A, agent_id=42)
    with room_turn(room):
        found = asyncio.run(search_memory(shop.db, shop.ws, _turn(PERSON_A, query="Acme")))

    assert [r["memory"] for r in found["results"]] == [*NOT_PRIVATE, AGENT_SHARED]


# ── one rule for the REST routes and the actions ──────────────────────────────

def test_the_rest_routes_and_the_actions_read_by_one_rule():
    from api import widget_memory
    from services import memory_reader

    assert widget_memory.readable_by_caller is memory_reader.readable_by_caller
    assert widget_memory.caller_user_pk is memory_reader.caller_user_pk


def test_the_routes_users_id_and_the_drivers_users_id_name_the_same_person():
    """The route resolves its caller to an integer ``users.id``; the executor injects one. Both read as
    ``user:<id>``, the subject a memory's owner is stored as."""
    from services.memory_reader import readable_by_person

    as_route = readable_by_person(WORKSPACE_ROWS, PERSON_A)
    as_digits = readable_by_person(WORKSPACE_ROWS, str(PERSON_A))
    assert [m["memory"] for m in as_route] == [m["memory"] for m in as_digits] == READ_ON[PERSON_A][0]
    assert [m["memory"] for m in readable_by_person(WORKSPACE_ROWS, None)] == NOT_PRIVATE
