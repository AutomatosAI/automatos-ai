"""The workspace worker waits on its queues: one blocking read of all four, not four reads twice a second."""
from __future__ import annotations

import json
import logging

import pytest

from tests.helpers_workspace_worker import load_worker_main

TASK = {"task_id": "3f0c2d4e-0000-4000-8000-000000000001", "workspace_id": "3f0c2d4e-0000-4000-8000-0000000000aa"}
HIGHEST_FIRST = ("workspace:tasks:critical", "workspace:tasks:high", "workspace:tasks:normal", "workspace:tasks:low")


class _Queues:
    """The worker's Redis: each BRPOP takes the next answer, or raises it."""

    def __init__(self, *answers, takes_back=True):
        self.answers, self.asked, self.put_back, self.takes_back = list(answers), [], [], takes_back

    async def rpush(self, key, body):
        if not self.takes_back:
            raise ConnectionError("redis is stopping too")
        self.put_back.append((key, body))

    async def brpop(self, keys, timeout):
        self.asked.append((tuple(keys), timeout))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def worker(monkeypatch, tmp_path):
    main = load_worker_main(monkeypatch, tmp_path)
    monkeypatch.setattr(main, "BUSY_WAIT_SECONDS", 0)
    made = main.WorkspaceWorker()
    made.main = main
    return made


@pytest.mark.asyncio
async def test_one_wait_covers_the_four_queues_highest_priority_first(worker):
    worker._redis = _Queues(("workspace:tasks:high", json.dumps(TASK)))
    assert await worker._dequeue_task() == TASK
    assert worker._redis.asked == [(HIGHEST_FIRST, worker.main.QUEUE_WAIT_SECONDS)]
    assert worker.main.QUEUE_WAIT_SECONDS > 0  # 0 would wait for ever, and a shutdown with it


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, said", [
    (None, None),
    (ConnectionError("redis is restarting"), "Redis dequeue error"),
    (("workspace:tasks:low", "not json"), "Invalid task payload"),
    (("workspace:tasks:low", "{}"), "Invalid task payload"),
    (("workspace:tasks:low", "123"), "Invalid task payload"),
    (("workspace:tasks:low", '{"task_id": null, "workspace_id": null}'), "Invalid task payload"),
])
async def test_nothing_to_run_is_none_and_a_fault_is_logged(worker, caplog, answer, said):
    worker._redis = _Queues(answer)
    with caplog.at_level(logging.WARNING, logger="workspace-worker"):
        assert await worker._dequeue_task() is None
    assert (said is None and not caplog.records) or said in caplog.text


@pytest.mark.asyncio
async def test_a_task_that_arrives_while_the_worker_stops_goes_back_to_the_front_of_its_queue(worker):
    worker._running = False
    worker._redis = _Queues(("workspace:tasks:high", json.dumps(TASK)))
    assert await worker._dequeue_task() is None
    assert worker._redis.put_back == [("workspace:tasks:high", json.dumps(TASK))]  # tasks are taken from this end


@pytest.mark.asyncio
async def test_a_task_that_cannot_go_back_is_run_before_the_worker_stops(worker, caplog):
    worker._running = False
    worker._redis = _Queues(("workspace:tasks:high", json.dumps(TASK)), takes_back=False)
    with caplog.at_level(logging.ERROR, logger="workspace-worker"):
        assert await worker._dequeue_task() == TASK
    assert "could not go back to workspace:tasks:high" in caplog.text
