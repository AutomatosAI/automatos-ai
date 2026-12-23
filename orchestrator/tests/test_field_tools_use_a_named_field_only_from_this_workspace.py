"""The field tools use a field_id the call names only when it is a Mission's field in the caller's workspace.

``platform_field_query``, ``platform_field_inject`` and ``platform_field_stability`` take a ``field_id``. One that
is the field of a Mission run of this workspace (its ``config['field_id']``, as the Missions routes tie a field to
its run) is used as before. Any other id answers that this workspace has no such field, and the field store is
neither read nor written. The id the server binds from the calling task's run (the executor's
``field_context``, which the coordinator and the session tools read from that run's ``config['field_id']``) is a
Mission's field of this workspace, and is used as before.

The workspaces and the Mission run are real rows (rolled back with ``db_session``); the field store is a fake that
records each call.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from modules.tools.discovery.handlers_field import FIELD_NOT_HERE, field_inject, field_query, field_stability

MISSION_FIELD = "7c2b9e41-0000-4000-8000-0000000000f1"


class _Store:
    """The shared field store: records every call, holds nothing."""

    def __init__(self) -> None:
        self.calls = []
        self._inner = self

    async def query(self, context_id, query, agent_id, top_k, workspace_id=None):
        self.calls.append(("query", context_id, workspace_id))
        return []

    async def inject(self, context_id, key, value, agent_id, strength, provenance=None):
        self.calls.append(("inject", context_id, provenance))

    async def measure_stability(self, field_id, workspace_id=None):
        self.calls.append(("stability", field_id, workspace_id))
        return {"pattern_count": 0}


@pytest.fixture
def mission(monkeypatch, db_session, seed_workspace):
    """A workspace with a Mission whose field is ``MISSION_FIELD``, another workspace, and the fake store."""
    from core.models.orchestration import OrchestrationRun
    from modules.context import factory

    own, other = UUID(seed_workspace()), UUID(seed_workspace())
    run = OrchestrationRun(workspace_id=own, goal="Plan the spring menu", state="running",
                           created_by="user_owner", config={"field_id": MISSION_FIELD})
    db_session.add(run)
    db_session.flush()
    store = _Store()
    monkeypatch.setattr(factory, "get_shared_context", lambda: store)
    return NS(db=db_session, own=own, other=other, store=store, run=run)


def _run(handler, mission, workspace, **params):
    return asyncio.run(handler(mission.db, workspace, {"field_id": MISSION_FIELD, **params}))


def test_a_query_for_another_workspaces_field_reads_nothing(mission):
    answer = _run(field_query, mission, mission.other, query="spring menu")

    assert answer == {"success": True, "results": [], "scope": "mission", "truncated": False,
                      "message": FIELD_NOT_HERE}
    assert mission.store.calls == []


def test_an_inject_into_another_workspaces_field_writes_nothing(mission):
    answer = _run(field_inject, mission, mission.other, key="supplier", value="Order on Tuesdays.")

    assert answer == {"success": False, "error": FIELD_NOT_HERE}
    assert mission.store.calls == []


def test_stability_of_another_workspaces_field_reads_nothing(mission):
    assert _run(field_stability, mission, mission.other) == {"success": False, "error": FIELD_NOT_HERE}
    # Passing another workspace's field_id via kwargs must also be rejected.
    assert asyncio.run(field_stability(mission.db, mission.other, {}, field_id=MISSION_FIELD)) == {
        "success": False,
        "error": FIELD_NOT_HERE,
    }
    assert mission.store.calls == []


def test_a_missions_field_in_its_own_workspace_is_used_as_before(mission):
    _run(field_query, mission, mission.own, query="spring menu")
    _run(field_inject, mission, mission.own, key="supplier", value="Order on Tuesdays.")
    _run(field_stability, mission, mission.own)

    assert mission.store.calls == [
        ("query", MISSION_FIELD, str(mission.own)),
        ("inject", MISSION_FIELD, {"workspace_id": str(mission.own)}),
        ("stability", MISSION_FIELD, str(mission.own)),
    ]


def test_an_id_that_is_no_missions_field_reads_nothing(mission):
    answer = asyncio.run(field_inject(mission.db, mission.own, {"field_id": "not-a-field", "key": "k",
                                                                "value": "v"}))

    assert answer == {"success": False, "error": FIELD_NOT_HERE}
    assert mission.store.calls == []


def test_the_field_the_server_binds_from_the_calling_tasks_run_is_used(mission):
    from api.session_tools import mission_field_id
    from modules.tools.discovery.platform_executor import PlatformActionExecutor

    bound = mission_field_id(mission.db, NS(orchestration_run_id=mission.run.id))
    executor = PlatformActionExecutor(mission.db, mission.own)
    context = {"field_context": {"field_id": bound}}
    for action, params in (("platform_field_query", {"query": "spring menu"}),
                           ("platform_field_inject", {"key": "supplier", "value": "Order on Tuesdays."}),
                           ("platform_field_stability", {})):
        given = executor._bound_to_the_run(action, params, context)
        asyncio.run(executor._handlers[action](mission.db, mission.own, given))

    assert bound == MISSION_FIELD
    assert mission.store.calls == [
        ("query", MISSION_FIELD, str(mission.own)),
        ("inject", MISSION_FIELD, {"workspace_id": str(mission.own)}),
        ("stability", MISSION_FIELD, str(mission.own)),
    ]
