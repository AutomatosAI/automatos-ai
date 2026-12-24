"""Deleting a code project can wait long for a lock that an index run holds. The event loop goes on meanwhile:
the route is a plain ``def``, which FastAPI runs in its threadpool, and the platform action deletes on a thread.
"""
from __future__ import annotations

import asyncio
import inspect
import threading
import uuid
from types import SimpleNamespace as NS

import pytest

import api.codegraph as codegraph_api
from modules.tools.discovery import handlers_codegraph, handlers_codegraph_delete

DELETED = {"message": "Project deleted successfully", "project_name": "shop"}


class _WaitingDelete:
    """A service whose delete waits for a lock until ``lock_is_free`` is set."""

    def __init__(self):
        self.started, self.lock_is_free, self.deleted = threading.Event(), threading.Event(), []

    def delete_project(self, project_id, workspace_id=None):
        self.started.set()
        assert self.lock_is_free.wait(5), "the event loop stood still"
        self.deleted.append((project_id, workspace_id))
        return DELETED


@pytest.fixture
def service(monkeypatch):
    waiting = _WaitingDelete()
    monkeypatch.setattr(handlers_codegraph, "_service", lambda db: waiting)
    monkeypatch.setattr(handlers_codegraph_delete, "project_row", lambda db, workspace_id, project: NS(id=7))
    return waiting


def test_the_route_runs_in_the_threadpool():
    assert not inspect.iscoroutinefunction(codegraph_api.delete_project)


def test_the_loop_goes_on_while_the_action_waits_for_a_lock(service):
    workspace = uuid.uuid4()

    async def delete_and_go_on():
        call = asyncio.create_task(
            handlers_codegraph_delete.codegraph_delete_project(NS(), workspace, {"project": "shop"}))
        assert await asyncio.to_thread(service.started.wait, 5)
        assert not call.done()
        service.lock_is_free.set()  # only a loop that goes on gets here
        return await call

    assert asyncio.run(delete_and_go_on()) == {"success": True, **DELETED}
    assert service.deleted == [(7, str(workspace))]


def test_a_cancelled_call_ends_after_the_delete_that_uses_its_session(service):
    async def cancelled_while_it_waits():
        call = asyncio.create_task(
            handlers_codegraph_delete.codegraph_delete_project(NS(), uuid.uuid4(), {"project": "shop"}))
        assert await asyncio.to_thread(service.started.wait, 5)
        call.cancel()
        await asyncio.sleep(0.05)
        still_waiting = not call.done()
        service.lock_is_free.set()
        with pytest.raises(asyncio.CancelledError):
            await call
        return still_waiting, len(service.deleted)

    assert asyncio.run(cancelled_while_it_waits()) == (True, 1)
