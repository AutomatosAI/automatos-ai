"""platform_delete_playbook removes the Playbook's timer job, and platform_add_playbook_step
reads ``order`` as a place in the step list.

- The REST delete removes the timer job (``unschedule_playbook``) when scheduled runs are on;
  the tool's delete did not, so the job stayed in the scheduler until it next fired. The
  tool now removes it the same way. A clean-up that fails is said in a fixed sentence.
- ``order`` on an add was used unchecked: text failed with no reason given, and a negative
  number put the step before the last one (``list.insert``'s negative index). An order that
  is not a whole number from 0 to the number of steps is now refused, saying what it is,
  and nothing is added. No order, or null, still adds the step at the end.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

WS = UUID("00000000-0000-0000-0000-0000000000b2")
DETAIL = "connection to example-host:5432 refused"
FIRST, SECOND, NEW = "Plan the week.", "Send the plan.", "Check the plan."


# ── the delete ───────────────────────────────────────────────────────────────

class _Query:
    def __init__(self, found):
        self.found = found

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self.found


class _Db:
    def __init__(self, found):
        self.found, self.deleted = found, []

    def query(self, *models):
        return _Query(self.found)

    def delete(self, row):
        self.deleted.append(row)

    def flush(self):
        pass


def _no_memory_service():
    raise RuntimeError("no memory service in this test")


@pytest.fixture
def deleting(monkeypatch):
    """A scheduler that records each removed job, scheduled runs on, and no memory service."""
    from api import workflow_recipes
    from config import config
    from services import playbook_scheduler

    removed = []
    monkeypatch.setattr(config, "RECIPE_SCHEDULER_ENABLED", True)
    monkeypatch.setattr(playbook_scheduler, "get_playbook_scheduler",
                        lambda: NS(unschedule_playbook=removed.append))
    monkeypatch.setattr(workflow_recipes, "_cleanup_trigger_subscriptions", lambda playbook_id, db: None)
    monkeypatch.setattr("modules.memory.unified_memory_service.get_unified_memory_service", _no_memory_service)
    return removed


def _delete(playbook):
    from modules.tools.discovery.handlers_playbooks import delete_playbook

    db = _Db(playbook)
    return asyncio.run(delete_playbook(db, WS, {"playbook_id": playbook.id})), db


def _playbook():
    return NS(id=81, name="Weekly plan", workspace_id=WS, template_id="weekly-plan", steps=[], is_system=False)


def test_deleting_a_playbook_removes_its_timer_job(deleting):
    playbook = _playbook()

    reply, db = _delete(playbook)

    assert reply["success"] is True and db.deleted == [playbook]
    assert deleting == [81]
    assert "Timer removed" in reply["cleanup"]


def test_a_trigger_clean_up_that_fails_is_said_without_its_detail(deleting, monkeypatch):
    from api import workflow_recipes

    def _fails(playbook_id, db):
        raise RuntimeError(DETAIL)

    monkeypatch.setattr(workflow_recipes, "_cleanup_trigger_subscriptions", _fails)

    reply, _ = _delete(_playbook())

    assert reply["success"] is True and "Trigger cleanup failed" in reply["cleanup"]
    assert DETAIL not in " ".join(reply["cleanup"])


class _RunDb(_Db):
    def __init__(self, found):
        super().__init__(found)
        self.added = []

    def add(self, row):
        self.added.append(row)

    def commit(self):
        pass

    def rollback(self):
        pass


def test_a_run_that_cannot_launch_is_said_and_stored_without_its_detail(monkeypatch):
    from modules.tools.discovery.handlers_playbooks import execute_playbook

    def _launch(**kwargs):
        raise RuntimeError(DETAIL)

    async def _allowed(workspace_id, db):
        return NS(allowed=True)

    monkeypatch.setattr("services.playbook_engine.get_playbook_engine", lambda: NS(launch=_launch))
    monkeypatch.setattr("services.concurrency_guard.check_concurrency", _allowed)
    db = _RunDb(NS(**{**vars(_playbook()), "inputs": None, "description": "Plan the week", "tags": []}))

    reply = asyncio.run(execute_playbook(db, WS, {"playbook_id": 81}))

    assert reply == {"success": False, "error": "Playbook triggered but failed to launch."}
    run = db.added[0]
    assert (run.status, run.error_message) == ("failed", "Failed to enqueue the run.")


# ── the add ──────────────────────────────────────────────────────────────────

def _step(n, prompt):
    return {"step_id": f"s{n}", "step_number": n, "prompt_template": prompt, "agent_id": None,
            "error_handling": "stop", "output_key": None}


@pytest.fixture
def shop(db_session, seed_workspace):
    from core.models.core import WorkflowTemplate

    ws = UUID(seed_workspace())
    steps = [_step(1, FIRST), _step(2, SECOND)]
    made = WorkflowTemplate(template_id=f"order-{uuid4().hex[:8]}", name=f"Plan {uuid4().hex[:6]}",
                            workspace_id=ws, description="Plan and send the week",
                            template_definition={"steps": list(steps)}, steps=list(steps), created_by="order")
    db_session.add(made)
    db_session.flush()
    return NS(db=db_session, ws=ws, playbook=made)


def _add(shop, **params):
    from modules.tools.discovery import handlers_playbooks

    return asyncio.run(handlers_playbooks.add_playbook_step(
        shop.db, shop.ws, {"playbook_id": shop.playbook.id, "prompt_template": NEW, **params}))


def _prompts(shop):
    return [step["prompt_template"] for step in shop.playbook.steps]


@pytest.mark.parametrize("order", [-1, 3, "1", 1.5, True], ids=["negative", "past the end", "text", "a fraction",
                                                               "a bool"])
def test_an_order_that_is_not_a_place_is_refused_and_nothing_is_added(shop, order):
    reply = _add(shop, order=order)

    assert reply == {"success": False, "error": ("order is the new step's 0-based place in the step list: a "
                                                 "whole number from 0 (first) to 2 (last). No step was added.")}
    assert _prompts(shop) == [FIRST, SECOND]


@pytest.mark.parametrize("params, prompts", [
    ({"order": 0}, [NEW, FIRST, SECOND]),
    ({"order": 2}, [FIRST, SECOND, NEW]),
    ({"order": None}, [FIRST, SECOND, NEW]),
    ({}, [FIRST, SECOND, NEW]),
], ids=["first", "last", "null", "none given"])
def test_an_order_from_0_to_the_end_puts_the_step_there(shop, params, prompts):
    reply = _add(shop, **params)

    assert reply["success"] is True
    assert _prompts(shop) == prompts
