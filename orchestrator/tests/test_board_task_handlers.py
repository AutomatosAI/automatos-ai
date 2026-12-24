"""PRD-141: list_board_tasks projection must surface `tags` and `description`.

The HARNESS command path (deleted by PRD-263 US-047) keyed on these fields: rx_id
in a task's tags (`rx:{id}`), Current/Proposed in its description. Before this fix
the projection dropped both, so its rx lookup found "no pending change" and its
parser an empty body; unit suites with an in-memory fake executor hid it.

The handler is loaded directly from its file: importing the `modules.tools`
package pulls in the whole RAG/multimodal chain, which this handler doesn't
need. The function's `from core.models.core import BoardTask` runs at call
time and resolves the real ORM class, so the SQLAlchemy class-attribute
expressions are genuine — the fake query just ignores them. The JSONB `tags`
*filter* (`tags @> [...]`) needs a real Postgres and is exercised at the
US-026 live gate, not here.
"""
import asyncio
import importlib.util
import os
import sys
import types
from uuid import UUID

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "5432")
os.environ.setdefault("POSTGRES_DB", "test")


def _install_fake_apscheduler():
    """Idempotently provide the apscheduler surface heartbeat_service imports at
    module load. Uses setdefault so a real apscheduler install (CI) always wins;
    only the missing pieces are stubbed. Covers schedulers.asyncio,
    jobstores.memory AND triggers.cron (the last is what a direct file-load of
    services/heartbeat_service.py needs)."""
    aps = sys.modules.setdefault("apscheduler", types.ModuleType("apscheduler"))
    schedulers = sys.modules.setdefault(
        "apscheduler.schedulers", types.ModuleType("apscheduler.schedulers")
    )
    asyncio_mod = sys.modules.setdefault(
        "apscheduler.schedulers.asyncio",
        types.ModuleType("apscheduler.schedulers.asyncio"),
    )
    if not hasattr(asyncio_mod, "AsyncIOScheduler"):
        asyncio_mod.AsyncIOScheduler = type("AsyncIOScheduler", (), {})
    jobstores = sys.modules.setdefault(
        "apscheduler.jobstores", types.ModuleType("apscheduler.jobstores")
    )
    memory_mod = sys.modules.setdefault(
        "apscheduler.jobstores.memory", types.ModuleType("apscheduler.jobstores.memory")
    )
    if not hasattr(memory_mod, "MemoryJobStore"):
        memory_mod.MemoryJobStore = type("MemoryJobStore", (), {})
    triggers = sys.modules.setdefault(
        "apscheduler.triggers", types.ModuleType("apscheduler.triggers")
    )
    cron_mod = sys.modules.setdefault(
        "apscheduler.triggers.cron", types.ModuleType("apscheduler.triggers.cron")
    )
    if not hasattr(cron_mod, "CronTrigger"):
        cron_mod.CronTrigger = type("CronTrigger", (), {})
    aps.schedulers = schedulers
    aps.jobstores = jobstores
    aps.triggers = triggers
    schedulers.asyncio = asyncio_mod
    jobstores.memory = memory_mod
    triggers.cron = cron_mod


_install_fake_apscheduler()


def _load_handler(stem="handlers_board_tasks", alias="hbt_under_test"):
    """Load a discovery handler file directly, skipping the package __init__."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(here, "modules", "tools", "discovery", f"{stem}.py")
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_HANDLER = _load_handler()
_LIST = _load_handler("board_task_list", "btl_under_test")  # F424: platform_list_tasks
_WS_ID = UUID("00000000-0000-0000-0000-000000000001")


class _FakeRow:
    """A BoardTask-shaped row carrying exactly the attrs the projection reads."""

    def __init__(self, **kw):
        self.id = kw.get("id")
        self.title = kw.get("title")
        self.description = kw.get("description")
        self.status = kw.get("status", "review")
        self.priority = kw.get("priority", "medium")
        self.tags = kw.get("tags")
        self.assigned_agent_id = kw.get("assigned_agent_id")  # None -> skip Agent query
        self.created_at = kw.get("created_at")
        self.started_at = kw.get("started_at")
        self.completed_at = kw.get("completed_at")
        self.error_message = kw.get("error_message")


class _FakeQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *a, **k):
        return self

    def order_by(self, *a, **k):
        return self

    def limit(self, *a, **k):
        return self

    def offset(self, *a, **k):
        return self

    def count(self):
        return len(self._rows)

    def all(self):
        return self._rows


class _FakeDB:
    def __init__(self, rows):
        self._rows = rows

    def query(self, *entities):  # a model, or the columns the tickets' numbers are read from
        return _FakeQuery(self._rows)


def test_list_board_tasks_projects_tags_and_description():
    """A queued HARNESS task survives the projection with its tags + description
    intact, so the command path can find it by rx tag and parse its body."""
    rows = [
        _FakeRow(
            id=7,
            title="[HARNESS] heartbeat_tune for ScribeAgent",
            description="**Current:** {...}\n**Proposed:** {...}",
            status="review",
            tags=["harness", "org-review", "risk-4", "rx:rx-esc-1"],
            assigned_agent_id=None,
        )
    ]
    db = _FakeDB(rows)

    result = asyncio.run(
        _LIST.list_board_tasks(db, _WS_ID, {"tags": ["harness"]})
    )

    assert result["success"] is True
    assert result["total"] == 1
    task = result["tasks"][0]
    # The two fields the HARNESS command path depended on must be present.
    assert task["tags"] == ["harness", "org-review", "risk-4", "rx:rx-esc-1"]
    assert task["description"] == "**Current:** {...}\n**Proposed:** {...}"


def test_list_board_tasks_tags_default_empty_list():
    """A row with NULL tags projects to [] (never None), so a tag membership test
    such as `"harness" in tags` is always safe."""
    rows = [_FakeRow(id=8, title="plain task", description="d", tags=None, assigned_agent_id=None)]
    db = _FakeDB(rows)

    result = asyncio.run(_LIST.list_board_tasks(db, _WS_ID, {}))

    assert result["tasks"][0]["tags"] == []


# ===========================================================================
# PRD-154 · P154-S4 — assignment dispatches execution + priority CASE fix
# ===========================================================================
#
# Two breakages from the deep review §2:
#  (1) Assigning a board task started nothing — _launch_task_execution existed
#      but was never called on assignment, so work sat until an opt-in heartbeat
#      most agents lack picked it up. create-with-assignee and the assign
#      endpoint now dispatch the moment a task lands in the 'assigned' state.
#  (2) heartbeat_service ordered assigned tasks by ``BoardTask.priority.desc()``
#      — an alphabetical string sort (urgent, medium, low, high) that buries
#      'high'. Replaced with a data-driven CASE rank (urgent > high > medium > low).
#
# api.board_tasks eagerly builds the SQLAlchemy engine; the POSTGRES_* inert
# creds set at the top of this file satisfy that. Every test mocks the DB, so no
# query ever runs and the executor is mocked — pure dispatch-decision coverage.

def _ns(**kw):
    return types.SimpleNamespace(**kw)


def _live_lease():
    """A claim a run is renewing (F176: what "already running" means)."""
    from datetime import datetime, timedelta, timezone

    return datetime.now(timezone.utc) + timedelta(minutes=10)


def _stub_task(**kw):
    base = dict(
        id=1,
        status="assigned",
        assigned_agent_id=7,
        source_type="user",
        raw_prompt="do it",
        description=None,
        title="t",
        review_mode="auto",
        attachment_ids=[],
        started_at=None,
    )
    base.update(kw)
    return _ns(**base)


class _FakeQ:
    def __init__(self, result):
        self._r = result

    def filter(self, *a, **k):
        return self

    def first(self):
        return self._r

    def get(self, *_a):
        return self._r

    def with_for_update(self, *a, **k):  # F209: the redispatch's locked re-read
        return self

    def update(self, values, synchronize_session=None):
        # F195's compare-and-set on a seeded row: nothing else is deciding it here.
        return 1 if self._r is not None else 0

    def all(self):
        # A single seeded agent models the one active row the name query returns;
        # None models an empty result. P224-RVW-4's _resolve_active_agent_by_name
        # calls .all() then matches the name in Python.
        return [self._r] if self._r is not None else []


class _FakeResult:
    """Minimal Result stand-in for db.execute(...).fetchone()."""

    def __init__(self, row):
        self._row = row

    def fetchone(self):
        return self._row


class _FakeSession:
    """Returns a seeded Agent for Agent queries and a seeded BoardTask for
    everything else; records commits. add() captures a freshly-created task."""

    def __init__(self, agent=None, task=None, claim_race_lost=False):
        self._agent = agent
        self._task = task
        self.commits = 0
        # P224-RVW-5: when True, model the board dispatcher committing its
        # FOR UPDATE SKIP LOCKED claim BETWEEN this handler's SELECT and its
        # atomic in_progress write — the conditional UPDATE then matches 0 rows.
        self._claim_race_lost = claim_race_lost
        self.executes = []

    def query(self, *entities):  # a model, or F209's locked re-read of a ticket's columns
        from core.models import Agent
        if entities[0] is Agent:
            return _FakeQ(self._agent)
        return _FakeQ(self._task)

    def add(self, obj):
        self._task = obj

    def flush(self):
        # a flush gives a new row its id (F118: create's notice carries it)
        if self._task is not None and getattr(self._task, "id", None) is None:
            self._task.id = 4242

    def commit(self):
        self.commits += 1

    def refresh(self, obj, **_):  # F209: a start re-reads the row (with_for_update)
        if getattr(obj, "id", None) is None:
            obj.id = 4242

    def execute(self, statement, params=None):
        """Model P224-RVW-5's atomic claim:
        ``UPDATE board_tasks SET status='in_progress' WHERE id=:id
          AND status <> 'in_progress' RETURNING id``.
        Wins (returns a row) only when the row is not already in_progress; a
        forced ``claim_race_lost`` returns 0 rows (the dispatcher already claimed
        it) even though the earlier SELECT still saw 'assigned'.

        Only the board-task claim mutates status here. Every OTHER execute() — the
        fire-and-forget ``SELECT pg_notify(...)`` that notify_board_event issues on
        the same session — is a benign no-op returning an empty result, exactly as
        it is in Postgres (it never touches board_tasks.status)."""
        sql = str(statement)
        self.executes.append((sql, params))
        low = sql.lower()
        is_claim = "update board_tasks" in low and "returning" in low
        if not is_claim:
            return _FakeResult(None)
        task = self._task
        if self._claim_race_lost:
            if task is not None:
                task.status = "in_progress"      # the other actor already flipped it
            return _FakeResult(None)
        if task is not None and getattr(task, "status", None) != "in_progress":
            task.status = "in_progress"
            return _FakeResult((task.id,))
        return _FakeResult(None)


class _FakeReq:
    def __init__(self, body):
        self._body = body

    async def json(self):
        return self._body


# --- dispatch is NOTIFY-driven (PRD-161): create/assign fire pg_notify and
#     leave the task 'assigned'; the dispatch loop claims + runs it. The inline
#     _dispatch_on_assign and the _should_dispatch_on_assign predicate are gone.

def test_create_with_assignee_notifies_dispatch(monkeypatch):
    from api import board_task_create, board_tasks as bt
    notifies = []
    monkeypatch.setattr(board_task_create, "notify_task_available", lambda db, **kw: notifies.append(kw))

    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    db = _FakeSession(agent=_ns(id=7))
    req = _FakeReq({"title": "ship it", "assigned_agent_id": 7})

    result = asyncio.run(bt.create_task(req, ctx=ctx, db=db))

    assert len(notifies) == 1, "create-with-assignee must notify the dispatch loop"
    assert notifies[0]["task_id"] == 4242
    # The loop claims it (assigned -> in_progress); the handler leaves it assigned.
    assert result["status"] == "assigned"


def test_assign_endpoint_notifies_dispatch(monkeypatch):
    from api import board_tasks as bt
    from core.models.core import BoardTask
    notifies = []
    monkeypatch.setattr(bt, "notify_task_available", lambda db, **kw: notifies.append(kw))

    task = BoardTask(
        id=5, workspace_id=_WS_ID, title="t", status="inbox",
        source_type="user", review_mode="auto",
    )
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    db = _FakeSession(agent=_ns(id=9), task=task)
    req = _FakeReq({"assigned_agent_id": 9})

    result = asyncio.run(bt.update_task(5, req, ctx=ctx, db=db))

    assert len(notifies) == 1, "the assign endpoint must notify the dispatch loop"
    assert result["status"] == "assigned"


def test_reassign_running_task_does_not_notify(monkeypatch):
    """A task already in_progress must not be re-dispatched: notify only fires on
    a freshly 'assigned' task (the claim query also filters status='assigned')."""
    from api import board_tasks as bt
    from core.models.core import BoardTask
    notifies = []
    monkeypatch.setattr(bt, "notify_task_available", lambda db, **kw: notifies.append(kw))

    task = BoardTask(
        id=6, workspace_id=_WS_ID, title="t", status="in_progress",
        assigned_agent_id=1, source_type="user", review_mode="auto",
    )
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    db = _FakeSession(agent=_ns(id=2), task=task)
    req = _FakeReq({"assigned_agent_id": 2})

    asyncio.run(bt.update_task(6, req, ctx=ctx, db=db))

    assert notifies == [], "a running task must not be re-dispatched on re-assign"


def test_assign_on_recipe_mirror_task_does_not_notify(monkeypatch):
    """Recipe-mirror tasks are driven by the recipe executor, never the board."""
    from api import board_tasks as bt
    from core.models.core import BoardTask
    notifies = []
    monkeypatch.setattr(bt, "notify_task_available", lambda db, **kw: notifies.append(kw))

    task = BoardTask(
        id=8, workspace_id=_WS_ID, title="t", status="inbox",
        source_type="recipe", review_mode="auto",
    )
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    db = _FakeSession(agent=_ns(id=3), task=task)
    req = _FakeReq({"assigned_agent_id": 3})

    asyncio.run(bt.update_task(8, req, ctx=ctx, db=db))

    assert notifies == [], "recipe-mirror tasks are not board-dispatched"


# --- priority ordering moved into the dispatch claim SQL (PRD-161) ---------

def test_dispatch_claim_orders_by_semantic_priority():
    """urgent > high > medium > low, encoded as data in the claim query — NOT an
    alphabetical ``ORDER BY priority`` string sort (which buries 'high' last)."""
    from services import board_dispatcher as bd
    sql = bd._PRIORITY_ORDER_SQL
    assert sql.index("'urgent'") < sql.index("'high'") < sql.index("'medium'")
    assert "THEN 0" in sql and "THEN 1" in sql and "THEN 2" in sql


def test_heartbeat_no_longer_dispatches_board_tasks():
    """The 3-task fold-in is deleted from the heartbeat (no shim): the marker
    string and the priority-order helper it used are both gone."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "services", "heartbeat_service.py")) as f:
        src = f.read()
    assert "ASSIGNED TASKS (Priority Work)" not in src
    assert "_board_task_priority_order" not in src


# --- S3: honest lifecycle (failed state, Q44 rejection feedback) -----------

def test_reject_returns_to_same_agent_with_feedback(monkeypatch):
    """Q44: a rejected review goes back to the SAME agent as 'assigned' with the
    feedback in review_feedback (carried into the redo's context), not to inbox."""
    from api import board_tasks as bt
    from core.models.core import BoardTask
    notifies = []
    monkeypatch.setattr(bt, "notify_task_available", lambda db, **kw: notifies.append(kw))

    task = BoardTask(
        id=11, workspace_id=_WS_ID, title="t", status="review",
        assigned_agent_id=5, source_type="user", review_mode="human",
    )
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    db = _FakeSession(agent=_ns(id=5), task=task)
    req = _FakeReq({"feedback": "Tighten the headline."})

    result = asyncio.run(bt.reject_task(11, req, ctx=ctx, db=db))

    assert result["status"] == "assigned", "Q44: reject returns to the same agent, not inbox"
    assert result["assigned_agent_id"] == 5
    assert task.review_feedback == "Tighten the headline."
    assert task.attempts == 0, "a human redo is a fresh attempt cycle"
    assert len(notifies) == 1, "reject must re-dispatch the task through the loop"


def test_reject_without_assigned_agent_is_422():
    from api import board_tasks as bt
    from core.models.core import BoardTask
    from fastapi import HTTPException
    import pytest as _pytest

    task = BoardTask(id=12, workspace_id=_WS_ID, title="t", status="review",
                     assigned_agent_id=None, source_type="user")
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    db = _FakeSession(task=task)
    req = _FakeReq({"feedback": "x"})

    with _pytest.raises(HTTPException) as ei:
        asyncio.run(bt.reject_task(12, req, ctx=ctx, db=db))
    assert ei.value.status_code == 422


def test_task_failed_dispatches_task_failed_notification(monkeypatch):
    """A crashed execution fires a task_failed event (not a silent done)."""
    from api import board_tasks as bt
    import core.services.notification_dispatcher as nd
    from core.models.core import BoardTask
    captured = {}

    class _FakeDispatcher:
        def __init__(self, db, ws):
            pass

        async def dispatch(self, **kw):
            captured.update(kw)
            return {}

    monkeypatch.setattr(nd, "NotificationDispatcher", _FakeDispatcher)

    task = BoardTask(id=13, workspace_id=_WS_ID, title="render report",
                     status="failed", assigned_agent_id=3, error_message="boom")
    db = _FakeSession(agent=_ns(id=3, name="ATLAS"), task=task)

    asyncio.run(bt._dispatch_task_failed(db, _WS_ID, task))

    assert captured.get("event_type") == "task_failed"
    assert captured.get("status") == "error"
    assert "boom" in (captured.get("message") or "")


# --- S4: the blocking Composio call is offloaded so it can't stall the loop --

def test_composio_execute_is_offloaded_to_thread():
    """PRD-161 S4 event-loop guard: the synchronous Composio SDK call runs via
    asyncio.to_thread inside the async executor, so one slow tool call can't
    block other in-flight board-task claims/executions."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "core", "composio", "tool_executor.py")) as f:
        src = f.read()
    # The blocking SDK call is wrapped, not called inline on the event loop.
    assert "asyncio.to_thread(" in src
    assert "self.client.execute_action," in src


# --- S5: Run-Now + SLA archive + SSE auth ----------------------------------

def test_run_now_redispatches_idle_task(monkeypatch):
    from api import board_tasks as bt
    from core.models.core import BoardTask
    notifies = []
    monkeypatch.setattr(bt, "notify_task_available", lambda db, **kw: notifies.append(kw))

    task = BoardTask(id=21, workspace_id=_WS_ID, title="t", status="failed",
                     assigned_agent_id=4, source_type="user", attempts=2)
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    db = _FakeSession(agent=_ns(id=4), task=task)

    result = bt.run_task_now(21, ctx=ctx, db=db)

    assert result["status"] == "assigned"
    assert task.attempts == 0, "Run Now resets the attempt cycle"
    assert task.lease_until is None
    assert len(notifies) == 1, "Run Now re-dispatches through the loop"


def test_run_now_requires_an_agent():
    from api import board_tasks as bt
    from core.models.core import BoardTask
    from fastapi import HTTPException
    import pytest as _p

    task = BoardTask(id=22, workspace_id=_WS_ID, title="t", status="failed", assigned_agent_id=None)
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    db = _FakeSession(task=task)
    with _p.raises(HTTPException) as ei:
        bt.run_task_now(22, ctx=ctx, db=db)
    assert ei.value.status_code == 422


def test_run_now_rejects_already_running_task():
    from api import board_tasks as bt
    from core.models.core import BoardTask
    from fastapi import HTTPException
    import pytest as _p

    # F176: running means a run holds it (a live lease), not the status word alone
    task = BoardTask(id=23, workspace_id=_WS_ID, title="t", status="in_progress", assigned_agent_id=4,
                     lease_until=_live_lease())
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    db = _FakeSession(agent=_ns(id=4), task=task)
    with _p.raises(HTTPException) as ei:
        bt.run_task_now(23, ctx=ctx, db=db)
    assert ei.value.status_code == 409


def test_sse_stream_gated_by_tasks_read_scope():
    """SSE board events ride the read-only PRD-09 TASKS_READ dep — no new scope,
    shared hybrid auth untouched (test_board_sdk_auth.py is not modified)."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(here, "api", "board_tasks.py")) as f:
        src = f.read()
    assert "async def stream_board_events(" in src
    block = src[src.index("async def stream_board_events("):][:400]
    assert "require_task_context(TASKS_READ)" in block


# ===========================================================================
# PRD-227 US-001 — agent-side board moves push SSE + blocked/failed parity
# ===========================================================================
#
# Agent-driven board writes (via platform_create/assign/update-status) must fire
# the SAME board_events NOTIFY the human PATCH path fires (api/board_tasks.py
# notify_board_event call sites: :389 task_created, :610 task_updated, :912
# status_changed) so a card an agent moves lights up the open Command Center at
# SSE latency, not on the next stale refetch — and reach status parity by adding
# 'blocked' (requires a reason) + 'failed'. The NOTIFY is fail-soft: it never
# fails the tool call. Every test mocks the DB — pure decision coverage; the
# JSONB/pg_notify round-trip is exercised at the CI live gate (test.yml).
import pytest


def _patch_notify(monkeypatch):
    """Capture agent-side board NOTIFYs. ``_notify_board_safe`` re-imports
    ``notify_board_event`` from services.board_events at call time, so patching
    the module attribute (not the handler) intercepts every producer."""
    import services.board_events as be
    calls = []
    monkeypatch.setattr(be, "notify_board_event", lambda db, **kw: calls.append(kw))
    return calls


def _fresh_task(**kw):
    """A mutable BoardTask-shaped row for status-update handler tests."""
    base = dict(
        id=1, status="assigned", assigned_agent_id=None,
        started_at=None, completed_at=None, blocked_at=None, blocked_reason=None,
        title="t", raw_prompt="do it", description="d", review_mode="auto",
        result=None, error_message=None, planning_data=None,  # a real row always has them
    )
    base.update(kw)
    return _ns(**base)


_HUMAN_PAYLOAD_KEYS = {"workspace_id", "task_id", "status", "event"}


def test_agent_create_notifies_board_event(monkeypatch):
    """platform_create_task fires task_created with the human path's payload keys."""
    calls = _patch_notify(monkeypatch)
    db = _FakeSession()  # add() captures the new task; refresh() assigns id=4242

    result = asyncio.run(
        _HANDLER.create_board_task(db, _WS_ID, {"title": "t", "description": "d"})
    )

    assert result["success"] is True
    assert len(calls) == 1, "create must push exactly one board NOTIFY on success"
    assert calls[0]["event"] == "task_created"
    assert set(calls[0].keys()) == _HUMAN_PAYLOAD_KEYS, "payload shape matches human path"
    assert calls[0]["task_id"] == 4242


def _create_watching_the_consent(monkeypatch, db, params):
    """create_board_task, recording the commits made before its consent and its wake."""
    _patch_notify(monkeypatch)
    seen = _ns(staged=[], woken=[])
    monkeypatch.setattr(_HANDLER, "_consent_for_chat_filed",
                        lambda session, ws, task, given: seen.staged.append((session.commits, task.id, task.status)))
    monkeypatch.setattr(_HANDLER, "_notify_dispatch_safe",
                        lambda session, ws, task_id: seen.woken.append((session.commits, task_id)))
    seen.result = asyncio.run(_HANDLER.create_board_task(db, _WS_ID, params))
    return seen


def test_agent_create_stages_an_assigned_cards_consent_before_its_commit(monkeypatch):
    """A card Auto files and assigns for the operator in chat commits with its consent.
    Committed first, the dispatcher could claim it before its grant existed and park it."""
    db = _FakeSession(agent=_ns(id=9, name="ATLAS"))
    seen = _create_watching_the_consent(monkeypatch, db, {
        "title": "Chase the October invoice", "description": "d", "assigned_agent_name": "ATLAS",
        "_user_id": "user_owner"})
    assert seen.result["success"] is True
    assert seen.staged == [(0, 4242, "assigned")]        # on the flushed card, before any commit
    assert seen.woken == [(1, 4242)] and db.commits == 2  # the wake still rides the second commit


def test_agent_create_in_the_inbox_records_no_consent(monkeypatch):
    db = _FakeSession()
    seen = _create_watching_the_consent(monkeypatch, db, {"title": "t", "description": "d", "_user_id": "user_owner"})
    assert seen.result["success"] is True
    assert seen.staged == [] and seen.woken == [] and db.commits == 2


def test_agent_assign_notifies_board_event(monkeypatch):
    """platform_assign_task fires task_updated once the assignment commits."""
    from core.models.core import BoardTask
    calls = _patch_notify(monkeypatch)
    task = BoardTask(id=5, workspace_id=_WS_ID, title="t", status="inbox", source_type="user")
    db = _FakeSession(agent=_ns(id=9, name="ATLAS"), task=task)

    result = asyncio.run(
        _HANDLER.assign_board_task(db, _WS_ID, {"task_id": 5, "agent_name": "ATLAS"})
    )

    assert result["success"] is True
    assert len(calls) == 1
    assert calls[0]["event"] == "task_updated"
    assert calls[0]["status"] == "assigned"
    assert set(calls[0].keys()) == _HUMAN_PAYLOAD_KEYS


def test_agent_update_status_notifies_board_event(monkeypatch):
    """platform_update_task_status fires status_changed — the same event name the
    human drag-and-drop PATCH emits (api/board_tasks.py:912)."""
    calls = _patch_notify(monkeypatch)
    db = _FakeSession(task=_fresh_task(id=3, status="assigned", result="A first draft."))  # F259: work to review

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "review"})
    )

    assert result["success"] is True
    assert len(calls) == 1
    assert calls[0]["event"] == "status_changed"
    assert calls[0]["status"] == "review"
    assert set(calls[0].keys()) == _HUMAN_PAYLOAD_KEYS


def test_agent_blocked_requires_reason():
    """'blocked' without a reason is rejected before any DB read (pure)."""
    result = asyncio.run(
        _HANDLER.update_board_task_status(_FakeSession(task=None), _WS_ID,
                                          {"task_id": 3, "status": "blocked"})
    )
    assert result["success"] is False
    assert "blocked_reason" in result["error"]


def test_agent_blocked_sets_reason_and_timestamp(monkeypatch):
    """'blocked' with a reason sets blocked_at + blocked_reason, mirroring the
    HTTP path (api/board_tasks.py:548-553)."""
    calls = _patch_notify(monkeypatch)
    task = _fresh_task(id=3, status="in_progress")
    db = _FakeSession(task=task)

    result = asyncio.run(
        _HANDLER.update_board_task_status(
            db, _WS_ID, {"task_id": 3, "status": "blocked", "blocked_reason": "waiting on API key"}
        )
    )

    assert result["success"] is True
    assert task.status == "blocked"
    assert task.blocked_reason == "waiting on API key"
    assert task.blocked_at is not None
    assert calls[0]["status"] == "blocked"


def test_agent_unblock_clears_blocked_fields(monkeypatch):
    """Transitioning away from blocked clears blocked_at + blocked_reason
    (api/board_tasks.py:551-553, 900-902)."""
    _patch_notify(monkeypatch)
    task = _fresh_task(id=3, status="blocked", blocked_at="2026-08-27T00:00:00Z",
                       blocked_reason="was waiting", result="A first draft.")  # F259: Review needs work on it
    db = _FakeSession(task=task)

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "review"})
    )

    assert result["success"] is True
    assert task.blocked_at is None
    assert task.blocked_reason is None


def test_agent_failed_accepted(monkeypatch):
    """'failed' is accepted (status parity with the HTTP path)."""
    _patch_notify(monkeypatch)
    task = _fresh_task(id=3, status="in_progress")
    db = _FakeSession(task=task)

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "failed"})
    )

    assert result["success"] is True
    assert task.status == "failed"


@pytest.mark.parametrize("status", [
    # Every literal in api.board_tasks.VALID_STATUSES — all must pass validation.
    "inbox", "assigned", "in_progress", "review", "blocked", "done", "failed",
    # Not in the set — all must be rejected identically to the HTTP path's 422.
    "garbage", "DONE", "in-progress", "cancelled", "archived",
])
def test_agent_status_validation_matches_http_path(status):
    """The agent handler accepts exactly api.board_tasks.VALID_STATUSES — proven by
    reusing that constant, so it can never drift from the HTTP path. A validation
    pass falls through to 'not found' against the empty fake DB; a validation
    reject says 'Invalid status'."""
    from api.board_tasks import VALID_STATUSES
    # blocked_reason supplied so 'blocked' clears its reason gate and we isolate
    # the status check itself.
    result = asyncio.run(
        _HANDLER.update_board_task_status(
            _FakeSession(task=None), _WS_ID,
            {"task_id": 99, "status": status, "blocked_reason": "r"},
        )
    )
    assert result["success"] is False  # no task in the fake DB
    rejected_by_validation = "Invalid status" in (result.get("error") or "")
    assert rejected_by_validation == (status not in VALID_STATUSES)


def test_agent_notify_failure_is_fail_soft(monkeypatch):
    """A forced NOTIFY failure must NOT fail the tool call — fail-soft exactly
    like services/board_events.py:38-70."""
    import services.board_events as be

    def _boom(db, **kw):
        raise RuntimeError("pg_notify down")

    monkeypatch.setattr(be, "notify_board_event", _boom)
    task = _fresh_task(id=3, status="assigned", result="A first draft.")  # F259: Review needs work on it
    db = _FakeSession(task=task)

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "review"})
    )

    assert result["success"] is True, "NOTIFY blew up but the status write succeeded"
    assert task.status == "review"


def test_agent_in_progress_reset_leaves_blocked_transition_unchanged(monkeypatch):
    """AC3 guard: the in_progress terminal-field reset does not disturb the
    blocked/failed transitions US-001 added — a blocked move still sets
    blocked_at/blocked_reason and does NOT clear error_message/result."""
    _patch_notify(monkeypatch)
    task = _fresh_task(
        id=3, status="in_progress",
        error_message="mid-run detail", result="draft",
    )
    db = _FakeSession(task=task)

    result = asyncio.run(
        _HANDLER.update_board_task_status(
            db, _WS_ID, {"task_id": 3, "status": "blocked", "blocked_reason": "waiting on API key"}
        )
    )

    assert result["success"] is True
    assert task.status == "blocked"
    assert task.blocked_at is not None and task.blocked_reason == "waiting on API key"
    # The in_progress-only reset must not have fired on a blocked move.
    assert task.error_message == "mid-run detail"
    assert task.result == "draft"
def _patch_dispatch(monkeypatch):
    """Capture chat-side dispatch NOTIFYs. ``_notify_dispatch_safe`` re-imports
    ``notify_task_available`` from services.board_dispatcher at call time, so
    patching the module attribute (not the handler) intercepts it."""
    import services.board_dispatcher as bd
    calls = []
    monkeypatch.setattr(bd, "notify_task_available", lambda db, **kw: calls.append(kw))
    return calls


def test_agent_create_assigned_notifies_dispatch(monkeypatch):
    """A chat-created ticket with a resolvable agent lands 'assigned' and wakes the
    dispatch loop (mirrors api/board_tasks.py:397-398)."""
    _patch_notify(monkeypatch)  # silence the board-event NOTIFY
    dispatch = _patch_dispatch(monkeypatch)
    db = _FakeSession(agent=_ns(id=7, name="ATLAS"))  # refresh() assigns id=4242

    result = asyncio.run(
        _HANDLER.create_board_task(
            db, _WS_ID,
            {"title": "chase invoices", "description": "d", "assigned_agent_name": "ATLAS"},
        )
    )

    assert result["success"] is True
    assert result["status"] == "assigned"
    assert len(dispatch) == 1, "an assigned chat-created ticket must wake the dispatch loop"
    assert dispatch[0]["task_id"] == 4242
    assert dispatch[0]["workspace_id"] == _WS_ID


def test_agent_create_unassigned_does_not_notify_dispatch(monkeypatch):
    """No agent → the ticket lands 'inbox', which the dispatch loop never claims,
    so no dispatch NOTIFY fires (only the board-event NOTIFY does)."""
    _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    db = _FakeSession()  # no agent to resolve

    result = asyncio.run(
        _HANDLER.create_board_task(db, _WS_ID, {"title": "t", "description": "d"})
    )

    assert result["success"] is True
    assert result["status"] == "inbox"
    assert dispatch == [], "an unassigned (inbox) ticket must not wake the dispatch loop"


def test_agent_assign_notifies_dispatch(monkeypatch):
    """platform_assign_task moves an inbox task to 'assigned' and wakes the dispatch
    loop (mirrors api/board_tasks.py:624-632)."""
    from core.models.core import BoardTask
    _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    task = BoardTask(id=5, workspace_id=_WS_ID, title="t", status="inbox", source_type="user")
    db = _FakeSession(agent=_ns(id=9, name="ATLAS"), task=task)

    result = asyncio.run(
        _HANDLER.assign_board_task(db, _WS_ID, {"task_id": 5, "agent_name": "ATLAS"})
    )

    assert result["success"] is True
    assert result["status"] == "assigned"
    assert len(dispatch) == 1, "assignment must wake the dispatch loop"
    assert dispatch[0]["task_id"] == 5


def test_agent_assign_on_recipe_task_does_not_notify_dispatch(monkeypatch):
    """Recipe-mirror tasks are driven by the recipe executor, never the board
    dispatch loop — assignment must not wake it (mirrors api/board_tasks.py:628)."""
    from core.models.core import BoardTask
    _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    task = BoardTask(id=8, workspace_id=_WS_ID, title="t", status="inbox", source_type="recipe")
    db = _FakeSession(agent=_ns(id=3, name="ATLAS"), task=task)

    asyncio.run(_HANDLER.assign_board_task(db, _WS_ID, {"task_id": 8, "agent_name": "ATLAS"}))

    assert dispatch == [], "recipe-mirror tasks are not board-dispatched"


def test_agent_update_status_to_assigned_notifies_dispatch(monkeypatch):
    """Re-queuing a ticket to 'assigned' via platform_update_task_status wakes the
    dispatch loop so it's re-claimed on the LISTEN wake, not the fallback poll."""
    _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    db = _FakeSession(task=_fresh_task(id=3, status="blocked", assigned_agent_id=7,
                                       blocked_at="2026-08-27T00:00:00Z", blocked_reason="x"))

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "assigned"})
    )

    assert result["success"] is True
    assert result["status"] == "assigned"
    assert len(dispatch) == 1, "a re-queue to 'assigned' must wake the dispatch loop"
    assert dispatch[0]["task_id"] == 3


def test_agent_update_status_in_progress_does_not_notify_dispatch(monkeypatch):
    """Moving to in_progress launches inline (existing path); the dispatch loop
    claims only 'assigned' tasks, so in_progress must NOT wake it."""
    from api import board_tasks as bt
    _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    launches = []
    monkeypatch.setattr(bt, "_launch_task_execution", lambda **kw: launches.append(kw))
    db = _FakeSession(task=_fresh_task(id=3, status="assigned", assigned_agent_id=7))

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "in_progress"})
    )

    assert result["success"] is True
    assert len(launches) == 1, "in_progress launches inline"
    assert dispatch == [], "in_progress must not wake the dispatch loop (it claims 'assigned' only)"


# ---------------------------------------------------------------------------
# P224-RVW-2 — the ASSIGN immediate-start must not race the dispatcher into a
# DOUBLE execution. create() lands 'assigned' + wakes the dispatcher (US-001);
# the dispatcher claims the row (→ in_progress) and launches ONCE; Auto's
# back-to-back update_board_task_status(...,'in_progress') must add ZERO launches.
# ---------------------------------------------------------------------------


def test_rvw2_update_to_in_progress_skips_relaunch_when_already_in_progress(monkeypatch):
    """A row the dispatcher already claimed (status='in_progress') receiving a
    status write to 'in_progress' launches ZERO additional executions — the
    old_status guard mirrors run_task_now (api/board_tasks.py:871)."""
    from api import board_tasks as bt
    _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    launches = []
    monkeypatch.setattr(bt, "_launch_task_execution", lambda **kw: launches.append(kw))
    db = _FakeSession(task=_fresh_task(id=3, status="in_progress", assigned_agent_id=7))

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "in_progress"})
    )

    assert result["success"] is True
    assert launches == [], "already-in_progress row must not re-launch (double-exec guard)"
    assert result["triggered_execution"] is False, "no launch → triggered_execution stays honest"
    assert dispatch == [], "in_progress never wakes the dispatch loop"


def test_rvw2_normal_assigned_to_in_progress_still_launches_once(monkeypatch):
    """The guard must not break the sole-launcher happy path: an 'assigned' row
    moved to 'in_progress' with no racing claim launches exactly once."""
    from api import board_tasks as bt
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    launches = []
    monkeypatch.setattr(bt, "_launch_task_execution", lambda **kw: launches.append(kw))
    db = _FakeSession(task=_fresh_task(id=3, status="assigned", assigned_agent_id=7))

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "in_progress"})
    )

    assert len(launches) == 1, "assigned→in_progress with no prior claim launches once"
    assert result["triggered_execution"] is True


def test_rvw2_create_then_claim_then_update_yields_single_launch(monkeypatch):
    """The full ASSIGN sequence — create('assigned') → dispatcher claim → Auto's
    update('in_progress') — yields EXACTLY ONE launch (the claim's), never two."""
    from api import board_tasks as bt
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    launches = []
    monkeypatch.setattr(bt, "_launch_task_execution", lambda **kw: launches.append(kw))

    # 1. Auto files the ticket: it lands 'assigned' and hands off to the dispatcher
    #    (US-001 NOTIFY) — create never launches inline.
    db = _FakeSession(agent=_ns(id=7, name="ATLAS"))
    asyncio.run(_HANDLER.create_board_task(
        db, _WS_ID, {"title": "t", "description": "d", "assigned_agent_name": "ATLAS"}))
    assert launches == [], "create(assigned) hands off to the dispatcher, no inline launch"

    # 2. The board dispatcher claims the row: FOR UPDATE SKIP LOCKED flips it to
    #    in_progress and launches once (its own path, simulated here).
    claimed = db._task
    claimed.status = "in_progress"
    launches.append({"by": "dispatcher_claim"})

    # 3. Auto's back-to-back status write to in_progress must NOT launch again.
    asyncio.run(_HANDLER.update_board_task_status(
        db, _WS_ID, {"task_id": claimed.id, "status": "in_progress"}))

    assert len(launches) == 1, "exactly one launch across create→claim→update (no double-exec)"


# ---------------------------------------------------------------------------
# P224-RVW-5 — RVW-2's old_status guard read an UNLOCKED pre-commit SELECT, so a
# dispatcher claim that commits BETWEEN this handler's SELECT and its write still
# double-launched. The transition is now an ATOMIC conditional UPDATE (mirroring
# board_dispatcher.claim_tasks): launch inline ONLY if THIS statement won.
# ---------------------------------------------------------------------------


def test_rvw5_claim_race_lost_between_select_and_write_launches_zero(monkeypatch):
    """The residual RVW-2 race: the SELECT still reads 'assigned' (so the stale
    old_status guard would have PASSED and launched), but the dispatcher committed
    its claim before our write. The atomic UPDATE matches 0 rows → ZERO inline
    launches, triggered_execution False, and no redundant board frame."""
    from api import board_tasks as bt
    board = _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    launches = []
    monkeypatch.setattr(bt, "_launch_task_execution", lambda **kw: launches.append(kw))
    # status='assigned' at SELECT time; claim_race_lost models the dispatcher
    # winning between the SELECT and the atomic write.
    db = _FakeSession(
        task=_fresh_task(id=3, status="assigned", assigned_agent_id=7),
        claim_race_lost=True,
    )

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "in_progress"})
    )

    assert launches == [], "lost the atomic claim → the dispatcher already launched; zero here"
    assert result["triggered_execution"] is False, "no launch → triggered_execution honest"
    assert result["status"] == "in_progress"
    assert board == [], "no redundant status_changed frame when we didn't win the claim"
    assert dispatch == [], "in_progress never wakes the dispatch loop"


def test_rvw5_sole_launcher_still_launches_once(monkeypatch):
    """No competing claim: the atomic UPDATE wins (status was 'assigned') and the
    handler launches exactly once — the happy path is unbroken."""
    from api import board_tasks as bt
    board = _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    launches = []
    monkeypatch.setattr(bt, "_launch_task_execution", lambda **kw: launches.append(kw))
    db = _FakeSession(task=_fresh_task(id=3, status="assigned", assigned_agent_id=7))

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "in_progress"})
    )

    assert len(launches) == 1, "won the atomic claim → launch exactly once"
    assert result["triggered_execution"] is True
    assert len(board) == 1, "the winner pushes exactly one status_changed board frame"


def test_rvw5_transition_is_an_atomic_conditional_claim_not_a_stale_read(monkeypatch):
    """The in_progress transition must run the atomic conditional UPDATE — a status
    precondition + RETURNING — not a blind ORM write gated on the stale SELECT."""
    from api import board_tasks as bt
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    monkeypatch.setattr(bt, "_launch_task_execution", lambda **kw: None)
    db = _FakeSession(task=_fresh_task(id=3, status="assigned", assigned_agent_id=7))

    asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_id": 3, "status": "in_progress"})
    )

    assert len(db.executes) == 1, "exactly one atomic claim statement is issued"
    sql, params = db.executes[0]
    assert "update board_tasks" in sql.lower()
    assert "status <> 'in_progress'" in sql, "the claim wins only if not already in_progress"
    assert "returning" in sql.lower(), "RETURNING tells us whether THIS statement won"
    assert params.get("id") == 3


def test_dispatch_notify_failure_is_fail_soft(monkeypatch):
    """A forced dispatch NOTIFY failure must NOT fail the tool call — fail-soft
    exactly like the board-event NOTIFY beside it (PRD-224 US-001)."""
    import services.board_dispatcher as bd
    _patch_notify(monkeypatch)

    def _boom(db, **kw):
        raise RuntimeError("pg_notify down")

    monkeypatch.setattr(bd, "notify_task_available", _boom)
    db = _FakeSession(agent=_ns(id=7, name="ATLAS"))

    result = asyncio.run(
        _HANDLER.create_board_task(
            db, _WS_ID,
            {"title": "t", "description": "d", "assigned_agent_name": "ATLAS"},
        )
    )

    assert result["success"] is True, "NOTIFY blew up but the create succeeded"
    assert result["status"] == "assigned"


# ===========================================================================
# PRD-224 US-005 — auto-supervision on assignment (AUTO_TICKET_WATCH)
# ===========================================================================
#
# When a ticket is created via the ASSIGN lane (the server-injected, unspoofable
# _assign_lane flag + an assigned agent), create_board_task auto-attaches a
# run_and_report board_task watch in the create transaction path so the LLM
# cannot forget it. Gated on the config dial AUTO_TICKET_WATCH (default ON, read
# through config.py only). A non-ASSIGN creation (heartbeat, recipe, plain agent
# task) carries no _assign_lane and attaches nothing. The verdict later narrates
# back into the ORIGINATING thread via the existing PRD-205 seam because the
# create captured origin_chat_id onto the watch. Pure — the watcher machinery is
# stubbed; its behaviour is locked by the PRD-204 suites.

_ORIGIN = UUID("00000000-0000-0000-0000-0000000000cc")


def _assign_params(**over):
    base = dict(
        title="chase invoices", description="Chase the overdue Q3 invoices.",
        assigned_agent_name="ATLAS", _assign_lane=True,
        _origin_chat_id=str(_ORIGIN), _created_by="user_x",
    )
    base.update(over)
    return base


def test_assign_lane_attaches_ticket_watch(monkeypatch):
    """An ASSIGN-lane assigned ticket attaches a board_task watch and confirms
    supervision, passing the description as success_criteria and the origin."""
    import modules.tools.discovery.handlers_watches as hw
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    created = []

    def _capture(db, ws, **kw):
        created.append(kw)
        return _ns(id=UUID("00000000-0000-0000-0000-0000000000dd"))

    monkeypatch.setattr(hw, "auto_create_ticket_watch", _capture)
    db = _FakeSession(agent=_ns(id=7, name="ATLAS"))  # refresh() → task id 4242

    result = asyncio.run(_HANDLER.create_board_task(db, _WS_ID, _assign_params()))

    assert result["success"] is True and result["status"] == "assigned"
    assert result["supervised"] is True
    assert result["watch_id"] == "00000000-0000-0000-0000-0000000000dd"
    assert "report back" in result["supervision"]
    assert len(created) == 1
    assert created[0]["task_id"] == 4242
    assert created[0]["success_criteria"] == "Chase the overdue Q3 invoices."
    assert created[0]["owner_agent_id"] == 7
    assert str(created[0]["origin_chat_id"]) == str(_ORIGIN)


def test_non_assign_creation_attaches_no_watch(monkeypatch):
    """No _assign_lane (heartbeat, recipe, plain agent task) → no watch, no
    supervision key on the result."""
    import modules.tools.discovery.handlers_watches as hw
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    calls = []
    monkeypatch.setattr(hw, "auto_create_ticket_watch",
                        lambda db, ws, **kw: calls.append(kw))
    db = _FakeSession(agent=_ns(id=7, name="ATLAS"))

    result = asyncio.run(_HANDLER.create_board_task(
        db, _WS_ID,
        {"title": "t", "description": "d", "assigned_agent_name": "ATLAS"},  # no _assign_lane
    ))

    assert result["success"] is True
    assert calls == [], "a non-ASSIGN creation must not auto-supervise"
    assert "supervised" not in result


def test_assign_lane_without_agent_attaches_no_watch(monkeypatch):
    """_assign_lane but no resolvable agent → the ticket lands 'inbox' and there
    is nothing to supervise (the gate requires an assigned agent)."""
    import modules.tools.discovery.handlers_watches as hw
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    calls = []
    monkeypatch.setattr(hw, "auto_create_ticket_watch",
                        lambda db, ws, **kw: calls.append(kw))
    db = _FakeSession()  # no agent resolves

    result = asyncio.run(_HANDLER.create_board_task(
        db, _WS_ID, {"title": "t", "description": "d", "_assign_lane": True},
    ))

    assert result["status"] == "inbox"
    assert calls == []
    assert "supervised" not in result


def test_auto_ticket_watch_off_attaches_nothing_and_notes_it(monkeypatch):
    """AUTO_TICKET_WATCH=False → no watch attached, and the tool result says so."""
    import config as config_module
    import modules.tools.discovery.handlers_watches as hw
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    monkeypatch.setattr(config_module.config, "AUTO_TICKET_WATCH", False)
    calls = []
    monkeypatch.setattr(hw, "auto_create_ticket_watch",
                        lambda db, ws, **kw: calls.append(kw))
    db = _FakeSession(agent=_ns(id=7, name="ATLAS"))

    result = asyncio.run(_HANDLER.create_board_task(db, _WS_ID, _assign_params()))

    assert calls == [], "dial off must not attach a watch"
    assert result["supervised"] is False
    assert "AUTO_TICKET_WATCH is off" in result["supervision"]


def test_rvw6_watch_attach_failure_while_on_is_honest(monkeypatch):
    """P224-RVW-6: dial ON but auto_create_ticket_watch returns None (it is
    fail-soft and swallows any internal error → None). The result must carry an
    HONEST supervision signal instead of silently omitting it: supervised False and
    a message that does NOT falsely claim the ticket is supervised / will report
    back. Mirrors the dial-off path's 'says so' guarantee for the attach-failure
    precondition."""
    import config as config_module
    import modules.tools.discovery.handlers_watches as hw
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    monkeypatch.setattr(config_module.config, "AUTO_TICKET_WATCH", True)          # dial ON
    monkeypatch.setattr(hw, "auto_create_ticket_watch", lambda db, ws, **kw: None)  # attach fails
    db = _FakeSession(agent=_ns(id=7, name="ATLAS"))

    result = asyncio.run(_HANDLER.create_board_task(db, _WS_ID, _assign_params()))

    assert result["success"] is True and result["status"] == "assigned"
    assert result["supervised"] is False, "a None watch under an ON dial is NOT supervised"
    assert result["supervision"], "an honest non-empty signal, never a silent omission"
    assert "report back" not in result["supervision"], "must NOT promise a report-back it can't deliver"
    assert "unwatched" in result["supervision"]
    assert "watch_id" not in result, "no watch attached → no watch_id"


def test_auto_create_ticket_watch_is_run_and_report(monkeypatch):
    """auto_create_ticket_watch creates a board_task watch and never overrides the
    policy → WatchService.create_watch's default (run_and_report) applies."""
    import modules.tools.discovery.handlers_watches as hw
    import services.watch_service as ws_mod
    monkeypatch.setattr(ws_mod.WatchService, "find_live_watch",
                        staticmethod(lambda db, **kw: None))
    captured = {}

    def _create(db, **kw):
        captured.update(kw)
        return _ns(id=UUID("00000000-0000-0000-0000-0000000000ee"))

    monkeypatch.setattr(ws_mod.WatchService, "create_watch", staticmethod(_create))

    w = hw.auto_create_ticket_watch(None, _WS_ID, task_id=42, title="Ticket: t",
                                    success_criteria="crit", owner_agent_id=7)

    assert w is not None
    assert captured["target_type"] == "board_task" and captured["watch_type"] == "board_task"
    assert captured["target_id"] == "42"
    assert captured["success_criteria"] == "crit"
    assert "policy" not in captured, "no override → create_watch default run_and_report"


def test_auto_create_ticket_watch_off_returns_none(monkeypatch):
    import config as config_module
    import modules.tools.discovery.handlers_watches as hw
    monkeypatch.setattr(config_module.config, "AUTO_TICKET_WATCH", False)
    assert hw.auto_create_ticket_watch(None, _WS_ID, task_id=1, title="t",
                                       success_criteria="c") is None


def test_assign_ticket_verdict_narrates_to_origin_thread(monkeypatch):
    """AC4 end-to-end: the create captures the origin onto the watch; when the
    ticket completes, notify_watch_verdict narrates into that ORIGINATING thread
    via the existing watch_notifications → deliver_background_message seam."""
    import modules.tools.discovery.handlers_watches as hw
    import services.watch_service as ws_mod
    import services.watch_notifications as wn
    import core.services.notification_dispatcher as nd
    import services.chat_messenger as cm

    # -- create (ASSIGN lane): real auto_create_ticket_watch, create_watch stubbed
    #    to build a watch carrying exactly what the handler passed.
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    monkeypatch.setattr(ws_mod.WatchService, "find_live_watch",
                        staticmethod(lambda db, **kw: None))
    built = {}

    def _create(db, **kw):
        built.update(kw)
        return _ns(id=UUID("00000000-0000-0000-0000-0000000000df"),
                   origin_chat_id=kw.get("origin_chat_id"))

    monkeypatch.setattr(ws_mod.WatchService, "create_watch", staticmethod(_create))
    db = _FakeSession(agent=_ns(id=7, name="ATLAS"))
    result = asyncio.run(_HANDLER.create_board_task(db, _WS_ID, _assign_params()))
    assert result["supervised"] is True
    assert built["target_type"] == "board_task"
    assert str(built["origin_chat_id"]) == str(_ORIGIN), "origin captured onto the watch"

    # -- complete: the verdict narrates into the originating thread.
    class _FakeDispatcher:
        def __init__(self, db, ws):
            pass

        async def dispatch(self, **kw):
            return None

    monkeypatch.setattr(nd, "NotificationDispatcher", _FakeDispatcher)
    delivered = []
    monkeypatch.setattr(cm, "deliver_background_message", lambda db, **kw: delivered.append(kw))

    watch = _ns(id=UUID("00000000-0000-0000-0000-0000000000df"), workspace_id=_WS_ID,
                title="Ticket: chase invoices", target_type="board_task",
                target_id="4242", status="watching", created_by="user_x",
                origin_chat_id=_ORIGIN, quality_threshold=0.8, final_score=0.9)
    ok = asyncio.run(wn.notify_watch_verdict(
        _FakeSession(), watch, score=0.9, explanation="Invoices chased.",
        passed=True, terminal_state="completed"))

    assert ok is True
    assert len(delivered) == 1, "the completed ticket narrates its verdict once"
    assert delivered[0]["chat_id"] == str(_ORIGIN), "into the ORIGINATING thread"
    assert delivered[0]["source"]["event"] == "watch_verdict"


def test_auto_ticket_watch_read_through_config_only():
    """AC3: the dial is consumed through config.AUTO_TICKET_WATCH; the raw env
    read lives ONLY in config.py. The forbidden token is built by concatenation
    so this test file itself stays clean for the diff-scope env-read guard."""
    env_read = "os." + "getenv"  # the raw-env-read token, never a literal here
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # create_board_task's supervision moved to board_task_filing (the 50-line split).
    for rel in ("modules/tools/discovery/board_task_filing.py",
                "modules/tools/discovery/handlers_watches.py"):
        with open(os.path.join(here, rel)) as f:
            src = f.read()
        assert "AUTO_TICKET_WATCH" in src            # consumed here (via config)
        assert env_read not in src                    # but never a raw env read
    with open(os.path.join(here, "modules/tools/discovery/handlers_board_tasks.py")) as f:
        assert env_read not in f.read()               # the handler reads no env either
    with open(os.path.join(here, "config.py")) as f:
        assert (env_read + '("AUTO_TICKET_WATCH"') in f.read()  # declared in config.py


# ---------------------------------------------------------------------------
# P224-RVW-4 -- the WRITE layer (create/assign) resolves an agent NAME against
# ACTIVE agents and REFUSES an ambiguous name instead of silently .first()-ing
# a Postgres-row-order pick. Agent.name has no unique constraint (only
# (workspace_id, slug)), so 'Atlas'/'atlas' can coexist; and the classifier
# matches active-only while the old write query matched any status — the two
# rosters could diverge and dispatch the wrong (or a deactivated) agent.
# ---------------------------------------------------------------------------


def _ag(id, name, status="active"):
    return _ns(id=id, name=name, status=status)


class _RosterQ:
    """An Agent query modeling the RVW-4 resolution query's ACTIVE filter: .all()
    returns only status=='active' rows (the SQL predicate the handler applies),
    leaving the handler's Python name-match + ambiguity guard to be exercised."""

    def __init__(self, agents):
        self._agents = agents

    def filter(self, *a, **k):
        return self

    def all(self):
        return [a for a in self._agents if getattr(a, "status", "active") == "active"]


class _RosterDB:
    """Fake session seeded with a full agent roster (any status) + an optional
    task. Agent queries honor the ACTIVE filter; every other query returns the
    seeded task. add()/refresh()/commit() support the create path."""

    def __init__(self, agents, task=None):
        self._agents = agents
        self._task = task
        self.commits = 0

    def query(self, *entities):  # a model, or F241's read of a ticket's columns
        from core.models import Agent
        if entities[0] is Agent:
            return _RosterQ(self._agents)
        return _FakeQ(self._task)

    def add(self, obj):
        self._task = obj

    def flush(self):
        # a flush gives a new row its id (F118: create's notice carries it)
        if self._task is not None and getattr(self._task, "id", None) is None:
            self._task.id = 4242

    def commit(self):
        self.commits += 1

    def refresh(self, obj, **_):  # F209: a start re-reads the row (with_for_update)
        if getattr(obj, "id", None) is None:
            obj.id = 4242


def test_rvw4_create_ambiguous_active_name_refuses(monkeypatch):
    """create_board_task with a name matching TWO active agents refuses — no
    arbitrary first-row pick, and no ticket is filed for a guessed agent."""
    calls = _patch_notify(monkeypatch)
    db = _RosterDB([_ag(7, "Atlas"), _ag(8, "atlas")])  # same name, both active

    result = asyncio.run(_HANDLER.create_board_task(
        db, _WS_ID,
        {"title": "chase", "description": "d", "assigned_agent_name": "Atlas"},
    ))

    assert result["success"] is False
    assert "Multiple active agents" in result["error"]
    assert db.commits == 0, "an ambiguous create commits nothing"
    assert calls == [], "and fires no board NOTIFY"


def test_rvw4_assign_ambiguous_active_name_refuses(monkeypatch):
    """assign_board_task with an ambiguous active name refuses rather than
    .first()-ing a nondeterministic row."""
    from core.models.core import BoardTask
    calls = _patch_notify(monkeypatch)
    task = BoardTask(id=5, workspace_id=_WS_ID, title="t", status="inbox", source_type="user")
    db = _RosterDB([_ag(7, "Atlas"), _ag(8, "atlas")], task=task)

    result = asyncio.run(_HANDLER.assign_board_task(db, _WS_ID, {"task_id": 5, "agent_name": "Atlas"}))

    assert result["success"] is False
    assert "Multiple active agents" in result["error"]
    assert task.assigned_agent_id is None, "no arbitrary assignment on ambiguity"
    assert calls == [], "and no board NOTIFY"


def test_rvw4_create_resolves_active_over_inactive_same_name(monkeypatch):
    """An active + inactive agent share a name: the ACTIVE one (id=7) is assigned,
    never the inactive (id=99) — the inactive is not in the roster the match runs
    over, so it is a single-match resolve, not an ambiguity."""
    _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    db = _RosterDB([_ag(7, "Atlas", "active"), _ag(99, "Atlas", "inactive")])

    result = asyncio.run(_HANDLER.create_board_task(
        db, _WS_ID,
        {"title": "chase", "description": "d", "assigned_agent_name": "Atlas"},
    ))

    assert result["success"] is True
    assert result["status"] == "assigned"  # resolved → assigned, not inbox
    assert db._task.assigned_agent_id == 7, "the ACTIVE agent, never the inactive id=99"
    assert len(dispatch) == 1, "an assigned+agent ticket wakes the dispatch loop"


def test_rvw4_assign_resolves_active_over_inactive_same_name(monkeypatch):
    """assign_board_task resolves the ACTIVE same-named agent (id=7), never the
    inactive (id=99)."""
    from core.models.core import BoardTask
    _patch_notify(monkeypatch)
    _patch_dispatch(monkeypatch)
    task = BoardTask(id=5, workspace_id=_WS_ID, title="t", status="inbox", source_type="user")
    db = _RosterDB([_ag(7, "Atlas", "active"), _ag(99, "Atlas", "inactive")], task=task)

    result = asyncio.run(_HANDLER.assign_board_task(db, _WS_ID, {"task_id": 5, "agent_name": "Atlas"}))

    assert result["success"] is True
    assert result["assigned_agent"] == "Atlas"
    assert task.assigned_agent_id == 7, "assigned to the ACTIVE agent, never the inactive id=99"


def test_rvw4_create_no_active_match_leaves_unassigned(monkeypatch):
    """A name matching only an INACTIVE agent → no active match → the ticket lands
    'inbox' (unassigned): the unchanged no-match behavior, never a stealth assign
    to a deactivated agent."""
    _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    db = _RosterDB([_ag(99, "Atlas", "inactive")])

    result = asyncio.run(_HANDLER.create_board_task(
        db, _WS_ID,
        {"title": "t", "description": "d", "assigned_agent_name": "Atlas"},
    ))

    assert result["success"] is True
    assert result["status"] == "inbox"
    assert dispatch == [], "an unassigned inbox ticket does not wake the dispatch loop"


def test_rvw4_assign_no_active_match_is_not_found(monkeypatch):
    """assign_board_task with a name matching only an inactive agent returns
    'not found' — the unchanged no-match behavior."""
    from core.models.core import BoardTask
    _patch_notify(monkeypatch)
    task = BoardTask(id=5, workspace_id=_WS_ID, title="t", status="inbox", source_type="user")
    db = _RosterDB([_ag(99, "Atlas", "inactive")], task=task)

    result = asyncio.run(_HANDLER.assign_board_task(db, _WS_ID, {"task_id": 5, "agent_name": "Atlas"}))

    assert result["success"] is False
    assert "not found" in result["error"]


def test_rvw4_single_active_match_still_resolves(monkeypatch):
    """The guard must not block a genuinely unique active match amid others —
    case-insensitively ('atlas' → 'Atlas', id=7)."""
    _patch_notify(monkeypatch)
    dispatch = _patch_dispatch(monkeypatch)
    db = _RosterDB([_ag(3, "Researcher"), _ag(7, "Atlas")])

    result = asyncio.run(_HANDLER.create_board_task(
        db, _WS_ID,
        {"title": "t", "description": "d", "assigned_agent_name": "atlas"},
    ))

    assert result["success"] is True
    assert result["status"] == "assigned"
    assert db._task.assigned_agent_id == 7
    assert len(dispatch) == 1


# ---------------------------------------------------------------------------
# 2026-09-02 -- "close ALL blocked tasks": bulk status updates, a listing that
# says how many match, and schemas that expose every real board status.
# ---------------------------------------------------------------------------


class _MultiQ:
    """A query over several tasks that honours ``BoardTask.id == N`` filters."""

    def __init__(self, tasks_by_id):
        self._tasks = tasks_by_id
        self._id = None

    def filter(self, *exprs, **kw):
        for expr in exprs:
            left, right = getattr(expr, "left", None), getattr(expr, "right", None)
            if getattr(left, "key", None) == "id" and hasattr(right, "value"):
                self._id = right.value
        return self

    def order_by(self, *a, **k):
        return self

    def limit(self, *a, **k):
        return self

    def offset(self, *a, **k):
        return self

    def first(self):
        return self._tasks.get(self._id) if self._id is not None else None

    def all(self):
        return list(self._tasks.values())

    def count(self):
        return len(self._tasks)


class _MultiSession:
    def __init__(self, tasks):
        self.tasks = {t.id: t for t in tasks}
        self.commits = 0

    def query(self, *entities):  # a model, or F241's read of a ticket's columns
        return _MultiQ(self.tasks)

    def commit(self):
        self.commits += 1


def test_bulk_status_update_closes_every_id_in_one_call(monkeypatch):
    calls = _patch_notify(monkeypatch)
    tasks = [_fresh_task(id=i, status="blocked", blocked_at=1, blocked_reason="x", result="Done.") for i in (11, 12, 13)]
    db = _MultiSession(tasks)

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_ids": [11, 12, 13], "status": "done"})
    )

    assert result["success"] is True and result["partial"] is False
    assert result["updated"] == [11, 12, 13] and result["updated_count"] == 3
    assert result["failed"] == [] and result["requested"] == 3
    assert all(t.status == "done" for t in tasks)
    assert all(t.blocked_reason is None and t.blocked_at is None for t in tasks)
    assert [c["task_id"] for c in calls] == [11, 12, 13]  # one board NOTIFY per task


def test_bulk_status_update_reports_the_ids_it_could_not_update(monkeypatch):
    _patch_notify(monkeypatch)
    db = _MultiSession([_fresh_task(id=11, status="blocked", blocked_reason="x", result="Done by hand.")])  # F259

    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_ids": [11, 999, "nope"], "status": "done"})
    )

    assert result["success"] is False and result["partial"] is True
    assert result["updated"] == [11]
    assert [f["task_id"] for f in result["failed"]] == [999, "nope"]
    assert "not found" in result["failed"][0]["error"]


def test_bulk_status_update_refuses_more_than_the_cap(monkeypatch):
    _patch_notify(monkeypatch)
    ids = list(range(1, _HANDLER.MAX_BULK_TASK_IDS + 2))
    result = asyncio.run(
        _HANDLER.update_board_task_status(_MultiSession([]), _WS_ID, {"task_ids": ids, "status": "done"})
    )
    assert result["success"] is False and "maximum" in result["error"]


def test_bulk_status_update_keeps_the_single_path_rules(monkeypatch):
    """'blocked' still needs blocked_reason — per id, through the same validation."""
    _patch_notify(monkeypatch)
    db = _MultiSession([_fresh_task(id=11, status="in_progress")])
    result = asyncio.run(
        _HANDLER.update_board_task_status(db, _WS_ID, {"task_ids": [11], "status": "blocked"})
    )
    assert result["success"] is False
    assert "blocked_reason" in result["failed"][0]["error"]


def test_single_status_update_without_any_id_names_both_forms():
    result = asyncio.run(
        _HANDLER.update_board_task_status(_MultiSession([]), _WS_ID, {"status": "done"})
    )
    assert result["success"] is False and "task_ids" in result["error"]


def test_list_tasks_total_is_the_filters_not_the_pages():
    """F424: 'total' is how many match the filter, whatever the page holds."""
    tasks = [_fresh_task(id=i, status="blocked", tags=[], description="d", priority="low",
                         assigned_agent_id=None, created_at=None, error_message=None)
             for i in range(1, 8)]
    result = asyncio.run(
        _LIST.list_board_tasks(_MultiSession(tasks), _WS_ID, {"status": "blocked", "limit": 3})
    )
    assert result["success"] is True
    assert result["total"] == 7 and result["limit"] == 3 and result["offset"] == 0
    assert result["returned"] == len(result["tasks"])


def test_list_tasks_limit_is_capped_at_the_module_maximum():
    result = asyncio.run(
        _LIST.list_board_tasks(_MultiSession([]), _WS_ID, {"limit": 10_000})
    )
    assert result["limit"] == _LIST.MAX_LIST_TASKS_LIMIT


class _StubRegistry:
    def __init__(self):
        self.actions = {}

    def register(self, action):
        self.actions[action.name] = action


def test_task_tool_schemas_expose_every_board_status_and_the_bulk_form():
    """The schemas the model sees must carry the HTTP path's full status set
    (PRD-227 fixed only the handler): 'blocked' was invisible, so 'close all the
    blocked tickets' could not even list them."""
    from api.board_tasks import VALID_STATUSES
    from modules.tools.discovery.actions_board_tasks import register_board_task_actions

    reg = _StubRegistry()
    register_board_task_actions(reg)
    list_props = reg.actions["platform_list_tasks"].parameters["properties"]
    upd = reg.actions["platform_update_task_status"].parameters
    assert list_props["status"]["enum"] == sorted(VALID_STATUSES)
    assert upd["properties"]["status"]["enum"] == sorted(VALID_STATUSES)
    assert upd["properties"]["task_ids"]["type"] == "array"
    assert "blocked_reason" in upd["properties"]
    assert upd["required"] == ["status"]  # task_id OR task_ids, validated by the handler


# --- F092 (night 3): a finished ticket can be sent back; a re-run says what it replaces

def test_a_done_ticket_can_be_sent_back_and_keeps_what_it_finished_with(monkeypatch):
    from api import board_tasks as bt
    from core.models.core import BoardTask
    monkeypatch.setattr(bt, "notify_task_available", lambda db, **kw: None)

    task = BoardTask(id=31, workspace_id=_WS_ID, title="t", status="done", assigned_agent_id=5,
                     source_type="user", result="search_knowledge: Skipped: execution limit (5)",
                     planning_data={"human_qa": []})
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    result = asyncio.run(bt.reject_task(31, _FakeReq({"feedback": "Use the brand voice guide."}),
                                        ctx=ctx, db=_FakeSession(agent=_ns(id=5), task=task)))

    assert result["status"] == "assigned" and task.review_feedback == "Use the brand voice guide."
    kept = task.planning_data["previous_runs"][0]
    assert (kept["status"], kept["why"]) == ("done", "sent back")
    assert kept["result"].startswith("search_knowledge: Skipped")
    assert task.planning_data["human_qa"] == []            # the rest of planning_data is untouched


def test_a_failed_ticket_still_cannot_be_sent_back():
    from api import board_tasks as bt
    from core.models.core import BoardTask
    from fastapi import HTTPException
    import pytest as _p

    task = BoardTask(id=34, workspace_id=_WS_ID, title="t", status="failed", assigned_agent_id=5)
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    with _p.raises(HTTPException) as ei:
        asyncio.run(bt.reject_task(34, _FakeReq({"feedback": "x"}), ctx=ctx, db=_FakeSession(task=task)))
    assert ei.value.status_code == 422
    assert ei.value.detail == "Only a ticket in review or done can be sent back (currently: failed)"


def test_run_now_on_a_done_ticket_says_it_is_a_rerun_and_keeps_the_old_result(monkeypatch):
    from api import board_tasks as bt
    from core.models.core import BoardTask
    monkeypatch.setattr(bt, "notify_task_available", lambda db, **kw: None)

    task = BoardTask(id=32, workspace_seq=12, workspace_id=_WS_ID, title="t", status="done", assigned_agent_id=4,
                     source_type="user", result="The Salt Loft gets coffee on Tuesdays.", attempts=1)
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    result = bt.run_task_now(32, ctx=ctx, db=_FakeSession(agent=_ns(id=4), task=task))

    assert result["status"] == "assigned" and result["rerun_of"] == "done"
    # PRD-252 R4: a ticket is named by its number, never its id behind a '#'
    assert result["message"] == ("Re-running ticket #0012 — it was done; its previous result is kept in "
                                 "the ticket's history.")
    assert task.planning_data["previous_runs"][0]["result"] == "The Salt Loft gets coffee on Tuesdays."


def test_run_now_on_a_running_ticket_says_what_is_happening():
    from api import board_tasks as bt
    from core.models.core import BoardTask
    from fastapi import HTTPException
    import pytest as _p

    task = BoardTask(id=33, workspace_seq=13, workspace_id=_WS_ID, title="t", status="in_progress", assigned_agent_id=4,
                     lease_until=_live_lease())
    ctx = _ns(workspace_id=_WS_ID, user=_ns(clerk_user_id="u1", id=1))
    with _p.raises(HTTPException) as ei:
        bt.run_task_now(33, ctx=ctx, db=_FakeSession(agent=_ns(id=4), task=task))
    assert ei.value.status_code == 409
    assert ei.value.detail == "Ticket #0013 is already running — nothing to start; it reports when it finishes."
