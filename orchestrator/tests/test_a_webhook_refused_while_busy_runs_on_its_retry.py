"""An event refused at a Playbook's webhook address is accepted when its sender retries it.

The event was marked as seen before the workspace's limit of runs was checked, so a 429 was
followed by 200 "duplicate" on every retry: the sender stopped, and the run never happened.
The mark of an event that starts no run is taken back now; one that already has its run stays a
duplicate, also while the workspace is full. Events that arrive together do not pass the limit
together: each one is counted against the runs the others started.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest
from fastapi import HTTPException

from tests import test_f277_a_playbook_is_found_by_the_number_the_list_shows as f277
from tests import test_p2w2_webhook_dedup as dedup

cafe = f277.cafe              # a workspace with its playbooks and a recording engine
fake_redis = dedup.fake_redis  # the store the seen events are marked in


@pytest.fixture
def hook(cafe, fake_redis, monkeypatch):
    """A playbook with a webhook address, in a workspace with room for one run."""
    from config import config
    from core.models.workspaces import Workspace

    monkeypatch.setattr(config, "WEBHOOK_SECRET", None)
    workspace = cafe.db.query(Workspace).filter(Workspace.id == cafe.ws).one()
    workspace.plan_limits = {"max_concurrent_total": 1, "max_concurrent_running": 1, "max_concurrent_pending": 1}
    playbook = f277._playbook(cafe)
    playbook.schedule_config = {"type": "trigger", "trigger_config": {}, "webhook_id": uuid.uuid4().hex}
    cafe.db.flush()
    return playbook


def _run_going(cafe, playbook):
    """Another run of the workspace, taking its one place."""
    from core.models.core import RecipeExecution

    run = RecipeExecution(execution_id=f"exec-{uuid.uuid4().hex[:12]}", recipe_id=playbook.id,
                          workspace_id=cafe.ws, status="running")
    cafe.db.add(run)
    cafe.db.flush()
    return run


def _ends(cafe, run):
    run.status = "completed"
    cafe.db.flush()


def _started_run(cafe, execution_id):
    from core.models.core import RecipeExecution

    return cafe.db.query(RecipeExecution).filter(RecipeExecution.execution_id == execution_id).one()


def _delivery(cafe, playbook, event_id):
    from api.workflow_recipes import recipe_webhook

    request = dedup._make_request({"content-type": "application/json", "webhook-id": event_id}, b'{"order": 7}')
    return recipe_webhook(playbook.schedule_config["webhook_id"], request=request, db=cafe.db)


def _deliver(cafe, playbook, event_id):
    return asyncio.run(_delivery(cafe, playbook, event_id))


def _deliver_together(cafe, playbook, event_ids):
    """What each event is answered, a refusal as its status code, when one worker gets them at once."""
    async def _burst():
        return await asyncio.gather(*(_delivery(cafe, playbook, event_id) for event_id in event_ids),
                                    return_exceptions=True)

    return [answer.status_code if isinstance(answer, HTTPException) else answer["status"]
            for answer in asyncio.run(_burst())]


def _refused(cafe, playbook, event_id):
    with pytest.raises(HTTPException) as refusal:
        _deliver(cafe, playbook, event_id)
    return refusal.value.status_code


def test_an_event_refused_at_the_run_limit_runs_when_it_is_sent_again(cafe, hook):
    other = _run_going(cafe, hook)
    assert _refused(cafe, hook, "evt_busy") == 429
    assert _refused(cafe, hook, "evt_busy") == 429       # still full: refused again, never "duplicate"
    _ends(cafe, other)

    answer = _deliver(cafe, hook, "evt_busy")

    assert answer["status"] == "started"
    assert [run["recipe_execution_id"] for run in cafe.launched] == [answer["execution_id"]]


def test_an_event_sent_to_a_playbook_without_steps_runs_once_it_has_them(cafe, hook):
    steps, hook.steps = hook.steps, []
    cafe.db.flush()
    assert _refused(cafe, hook, "evt_early") == 400
    hook.steps = steps
    cafe.db.flush()

    assert _deliver(cafe, hook, "evt_early")["status"] == "started"


def test_an_event_that_has_its_run_is_a_duplicate_also_while_the_workspace_is_full(cafe, hook):
    assert _deliver(cafe, hook, "evt_slow")["status"] == "started"     # its own run takes the one place

    assert _deliver(cafe, hook, "evt_slow") == {"status": "duplicate", "event_id": "evt_slow"}
    assert _refused(cafe, hook, "evt_other") == 429                    # another event is not a repeat
    assert len(cafe.launched) == 1


def test_an_event_that_ran_is_a_duplicate_when_there_is_room_again(cafe, hook):
    started = _deliver(cafe, hook, "evt_done")
    _ends(cafe, _started_run(cafe, started["execution_id"]))

    assert _deliver(cafe, hook, "evt_done") == {"status": "duplicate", "event_id": "evt_done"}
    assert len(cafe.launched) == 1


def test_events_that_arrive_together_do_not_pass_the_run_limit_together(cafe, hook):
    events = ["evt_a", "evt_b", "evt_c"]

    answers = _deliver_together(cafe, hook, events)

    assert sorted(answers, key=str) == [429, 429, "started"]        # there is room for one
    assert len(cafe.launched) == 1

    _ends(cafe, _started_run(cafe, cafe.launched[0]["recipe_execution_id"]))
    refused = events[answers.index(429)]
    assert _deliver(cafe, hook, refused)["status"] == "started"     # a refused one runs when it is sent again
