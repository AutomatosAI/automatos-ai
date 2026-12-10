"""Shared helpers for the PRD-300 Wave 1 runtime tests (§5.7, §5.8, §5.10; US-110, US-111, US-112).

* ``FakeExecutor`` stands in for the Composio executor: an async ``execute`` that records each call and answers
  what the test gave (a result, an exception to raise, or a wait longer than the timeout). No test calls a third
  party.
* ``inline_work(db)`` is the ``db_work`` the runtime takes, on the test's own session, in the event loop: the
  timer's steps commit themselves, and a trial's steps are committed after them as the route commits them (in
  the savepoint session a commit releases a savepoint; the test's transaction is rolled back at the end).
* ``shop(db, ws)`` connects a test app with one read action in the action cache, and commits, so a route that
  rolls back on a refusal never takes it away: ``(app, action)``.
* ``orders_feed`` is a tool feed definition of that action; ``make(db, caller, feeds)`` makes a dashboard through
  the service, committed; ``rows(db, dashboard_id)`` reads its feed rows by key; ``due_now`` makes them due.
* ``result_of(answer)`` is an executor result carrying ``answer`` as Composio's envelope carries it.
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional, Tuple

from core.models.dashboards import DashboardFeedValue
from services.dashboards.records import NewDashboard, make_dashboard
from services.module_host.module_pages import PageCaller
from tests import helpers_prd300_dashboards as d
from tests import helpers_prd300_feeds as f

PROVIDER_SECRET_TEXT = "upstream said: token tok_fake_0000 for shop-internal-17 was rejected"
ORDERS = {"orders": [{"id": 1, "total": "12.50"}, {"id": 2, "total": "7.50"}, {"id": 3, "total": 5}]}


def result_of(answer: Any) -> Dict[str, Any]:
    """An executor result that succeeded with ``answer`` inside Composio's envelope."""
    return {"success": True, "data": {"data": answer, "successful": True, "error": None}}


def failed_result(error: str = PROVIDER_SECRET_TEXT) -> Dict[str, Any]:
    """An executor result that failed, with the provider's own error text."""
    return {"success": False, "error": error, "data": None}


@dataclass
class FakeExecutor:
    """An executor with an async ``execute`` that records each call and answers what the test says."""

    answer: Any = None
    raises: Optional[BaseException] = None
    sleep_seconds: float = 0.0
    calls: List[Dict[str, Any]] = field(default_factory=list)

    async def execute(self, action: str, params: Dict[str, Any], agent_id: int, workspace_id: Any,
                      app_name: Optional[str] = None, skip_validation: bool = False) -> Any:
        self.calls.append({"action": action, "params": dict(params), "agent_id": agent_id,
                           "workspace_id": workspace_id, "app_name": app_name, "skip_validation": skip_validation})
        if self.sleep_seconds:
            await asyncio.sleep(self.sleep_seconds)
        if self.raises is not None:
            raise self.raises
        return self.answer


def inline_work(db):
    """``await work(fn, *args)``: ``fn(db, *args)`` on the test's session, then a commit."""

    async def work(fn, *args):
        answer = fn(db, *args)
        db.commit()
        return answer

    return work


def shop(db, ws, label: str = "Test Shop") -> Tuple[str, str]:
    """A test app connected in ``ws`` with its read action ``<APP>_LIST_ORDERS`` cached, committed."""
    app = f.app_name()
    f.cache_app(db, app, label)
    f.connect(db, ws, app)
    action = f"{app}_LIST_ORDERS"
    f.cache_action(db, app, action, parameters=f.ORDERS_SCHEMA, response_schema=f.ORDERS_OUTPUT)
    db.commit()
    return app, action


def orders_feed(app: str, action: str, *, params: Optional[Mapping[str, Any]] = None, every: Optional[int] = None,
                shape: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """A tool feed definition of the shop's orders: counted, unless another ``shape`` is given."""
    source: Dict[str, Any] = {"kind": "tool", "app": app, "action": action}
    if params is not None:
        source["params"] = dict(params)
    definition: Dict[str, Any] = {"source": source, "shape": dict(shape or f.COUNT_ORDERS)}
    if every is not None:
        definition["every"] = every
    return definition


def caller_of(ws, pk: Optional[int], role: str = "owner") -> PageCaller:
    """The dashboard services' caller: a person of ``role`` in ``ws``."""
    return PageCaller(workspace_id=ws, user_id=pk, role=role)


def make(db, caller: PageCaller, feeds: Mapping[str, Any], audience: str = "workspace") -> Dict[str, Any]:
    """A dashboard made through the service with a Stat for each of ``feeds``, committed: its answer."""
    made = make_dashboard(db, caller, NewDashboard(title=d.TITLE, document=d.document(feeds), audience=audience))
    db.commit()
    return made


def rows(db, dashboard_id: Any) -> Dict[str, DashboardFeedValue]:
    """The dashboard's feed rows, read afresh, by feed key. Reading afresh drops any edit of a row that is not
    flushed yet (``expire_all``): commit the edits of one dashboard's rows before asking for another's."""
    db.expire_all()
    wanted = uuid.UUID(str(dashboard_id))
    found = db.query(DashboardFeedValue).filter(DashboardFeedValue.dashboard_id == wanted).all()
    return {row.feed_key: row for row in found}


def due_now(db, dashboard_id: Any, moment: datetime) -> None:
    """Make every feed row of the dashboard due at ``moment`` (a second earlier), committed."""
    for row in rows(db, dashboard_id).values():
        row.next_run_at = moment - timedelta(seconds=1)
    db.commit()


def dashboard_id_of(made: Mapping[str, Any]) -> str:
    """The id of a dashboard from its answer."""
    return made["dashboard"]["id"]
