"""A scheduled task's ``last_error`` is a fixed sentence, and a later run clears it.

A failed run stored the exception's own text (``str(e)``) in ``last_error``, and
nothing cleared it: the schedule list kept showing a failure on a task that ran
fine afterwards. A failed run now stores a fixed sentence (the detail is in the
log), and recording a run (``count_the_run``) clears it.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

DETAIL = "could not connect to example-host:5432"


class _Rows:
    def __init__(self, row):
        self.row = row

    def fetchone(self):
        return self.row


class _Db:
    """Records each statement and its parameters; the first SELECT finds ``row``."""

    def __init__(self, row=None):
        self.row, self.ran, self.closed = row, [], False

    def execute(self, statement, params=None):
        self.ran.append((str(statement), dict(params or {})))
        return _Rows(self.row)

    def commit(self):
        pass

    def rollback(self):
        self.ran.append(("ROLLBACK", {}))

    def close(self):
        self.closed = True


def _task():
    return NS(id=7, description="Post the week's plan", deliver_as="chat", target_agent_id=3, max_runs=None,
              run_count=0, task_type="recurring", workspace_id="ws-b2", origin_chat_id=None, payload=None)


def test_recording_a_run_clears_the_last_error():
    from services.scheduled_task_steps import count_the_run

    db = _Db()
    count_the_run(db, _task(), 7)

    (statement, params), = db.ran
    assert "last_error = NULL" in statement and params == {"id": 7}


def test_a_failed_run_stores_a_fixed_sentence_not_the_exceptions_text(monkeypatch):
    import core.database.database as database
    from services import scheduled_task_service as service
    from services.scheduled_task_steps import RUN_FAILED

    db = _Db(_task())

    async def _fails(db, task, task_id):
        raise RuntimeError(DETAIL)

    monkeypatch.setattr(database, "SessionLocal", lambda: db)
    monkeypatch.setattr(service, "skipped_for_credits", lambda db, task, task_id: False)
    monkeypatch.setattr(service, "skipped_while_paused", lambda db, task, task_id: False)
    monkeypatch.setattr(service, "count_the_run", lambda db, task, task_id: None)
    monkeypatch.setattr("services.rooms.schedules.is_a_rooms_task", lambda db, task: False)
    monkeypatch.setattr(service.ScheduledTaskService, "_deliver", staticmethod(_fails))

    asyncio.run(service.ScheduledTaskService.execute_task(7))

    # A failed statement leaves the transaction refusing every other one, so it ends first.
    assert [statement for statement, _params in db.ran][-2] == "ROLLBACK"
    stored = [params for statement, params in db.ran if "SET last_error = :error" in statement]
    assert stored == [{"id": 7, "error": RUN_FAILED}]
    assert DETAIL not in RUN_FAILED and db.closed
