"""A job that is still running is not handed to another worker, and a stopping worker lets it end.

* A lease renewal that fails (the database restarted, the pool ran dry) is tried again, soon: one failure used to
  end the renewals for good, so the lease ran out and a second worker ran the same job.
* A renewal that answers "not yours any more" still ends them.
* A job that ended while the database did not answer is marked done once it does, and is not run again.
* A stopped worker claims nothing more, waits for its running jobs and leaves the ones that do not end in time to
  their leases. The shutdown never waits longer than that and never fails because the worker had.

No database: the queue's calls are stand-ins.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest

from core.jobs import queue
from core.jobs import worker as jobs_worker
from core.jobs.registry import JobKind

LEASE = 60


def _job() -> queue.Job:
    return queue.Job(id=uuid.uuid4(), kind="test.long", workspace_id=None, payload={}, attempts=1, max_attempts=1,
                     claim_id=uuid.uuid4())


async def _nothing(job) -> None:
    return None


def _spec(handler=_nothing, kind="test.long") -> JobKind:
    return JobKind(kind=kind, handler=handler, lease_seconds=LEASE)


# ── the lease ────────────────────────────────────────────────────────────────

def _renewals(monkeypatch, *answers):
    """``_keep_renewed`` run against ``answers`` (an exception is raised): the pauses before each renewal."""
    left, waits = list(answers), []

    def renew(work, *args):
        assert work is queue.renew
        answer = left.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def no_wait(seconds):
        waits.append(seconds)

    async def in_place(work, *args):
        return work(*args)

    monkeypatch.setattr(jobs_worker, "on_own_session", renew)
    monkeypatch.setattr(jobs_worker.asyncio, "sleep", no_wait)
    monkeypatch.setattr(jobs_worker.asyncio, "to_thread", in_place)
    asyncio.run(jobs_worker.JobWorker("w-test")._keep_renewed(_spec(), _job()))
    assert left == [], "every renewal was asked for"
    return waits


def test_a_renewal_that_fails_is_tried_again_soon_and_the_lease_goes_on(monkeypatch):
    waits = _renewals(monkeypatch, True, RuntimeError("the pool ran dry"), True, False)

    every, soon = LEASE / 3, jobs_worker.RENEW_RETRY_SECONDS
    assert waits == [every, every, soon, every] and soon < every


def test_a_claim_that_was_lost_ends_the_renewals(monkeypatch):
    assert _renewals(monkeypatch, False) == [LEASE / 3]


def test_a_job_that_ended_is_marked_done_when_the_database_answers_again(monkeypatch):
    ran, answers = [], [RuntimeError("the database restarted"), RuntimeError("the pool ran dry"), True]

    def queued(work, *args):
        assert work is queue.complete, "a job that ended is never failed"
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def handler(job):
        ran.append(job.id)

    monkeypatch.setattr(jobs_worker, "on_own_session", queued)
    monkeypatch.setattr(jobs_worker, "RENEW_RETRY_SECONDS", 0.01)
    asyncio.run(jobs_worker.JobWorker("w-test")._run(_spec(handler), _job()))

    assert len(ran) == 1 and answers == [], "asked again until it answered"


# ── the shutdown ─────────────────────────────────────────────────────────────

def _app(task=None, stop=None):
    return NS(state=NS(job_worker_task=task, job_worker_stop=stop))


async def _worker_running(handler, monkeypatch):
    """(the worker, its stop event, its task) with one job of ``handler``'s started by its first tick."""
    recorded, claims = [], [[_job()]]

    def queued(work, *args):
        if work is queue.waiting:
            return frozenset({"test.long"}), False
        if work is queue.claim:
            return claims.pop(0) if claims else []
        if work is queue.complete:
            recorded.append(args[0].id)
        return True

    monkeypatch.setattr(jobs_worker, "on_own_session", queued)
    monkeypatch.setattr(jobs_worker, "registered", lambda: ("test.long",))
    monkeypatch.setattr(jobs_worker, "kind_of", lambda kind: _spec(handler))
    worker, stop = jobs_worker.JobWorker("w-test"), asyncio.Event()
    task = asyncio.create_task(worker.run(stop, 0.5, 7))
    while not worker.inflight():
        await asyncio.sleep(0.01)
    return worker, stop, task, recorded


def test_a_stopping_worker_waits_for_its_running_job_and_records_it(monkeypatch):
    async def run():
        release = asyncio.Event()

        async def handler(job):
            await release.wait()

        worker, stop, task, recorded = await _worker_running(handler, monkeypatch)
        stopping = asyncio.create_task(jobs_worker.stop_job_worker(_app(task, stop)))
        await asyncio.sleep(0.05)
        assert not stopping.done() and recorded == [], "the shutdown waits for the job"
        release.set()
        await stopping
        assert len(recorded) == 1 and worker.inflight() == 0 and task.done()

    asyncio.run(run())


def test_a_job_that_does_not_end_in_time_is_left_to_its_lease(monkeypatch):
    monkeypatch.setattr(jobs_worker, "DRAIN_SECONDS", 0.05)

    async def run():
        async def handler(job):
            await asyncio.Event().wait()

        worker, stop, task, recorded = await _worker_running(handler, monkeypatch)
        await jobs_worker.stop_job_worker(_app(task, stop))
        assert task.done() and worker.inflight() == 1 and recorded == [], "neither done nor failed is written"

    asyncio.run(run())


def test_a_worker_told_to_stop_during_a_tick_claims_no_more(monkeypatch):
    claimed = []
    worker = jobs_worker.JobWorker("w-test")
    worker._stop = asyncio.Event()

    def queued(work, *args):
        if work is queue.waiting:
            return frozenset({"test.a", "test.b"}), False
        claimed.append(args[0].kind)
        worker._stop.set()  # the stop comes while the first kind is claimed
        return []

    monkeypatch.setattr(jobs_worker, "on_own_session", queued)
    monkeypatch.setattr(jobs_worker, "registered", lambda: ("test.a", "test.b"))
    monkeypatch.setattr(jobs_worker, "kind_of", lambda kind: _spec(kind=kind))

    assert asyncio.run(worker.tick()) == 0 and claimed == ["test.a"]


@pytest.mark.parametrize("ending", ["never started", "failed"])
def test_the_shutdown_goes_on_without_a_worker_and_after_one_that_failed(ending):
    async def run():
        if ending == "never started":
            await jobs_worker.stop_job_worker(NS(state=NS()))
            return

        async def broken():
            raise RuntimeError("the worker broke")

        task = asyncio.create_task(broken())
        await jobs_worker.stop_job_worker(_app(task, asyncio.Event()))
        assert task.done()

    asyncio.run(run())
