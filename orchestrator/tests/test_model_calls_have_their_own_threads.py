"""Model calls wait in a pool of their own, not on the event loop's default executor.

The default executor has few threads on a small server and every other blocking piece of work in the
process shares it, so a handful of slow answers held up a new turn's request, and everything else.
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from core.llm.clients.base import run_blocking, start_blocking
from core.llm.clients.call_pool import MODEL_CALL_THREADS, model_call_pool

WAIT_SECONDS = 5.0
SLOW_ANSWERS = 8


def test_a_model_call_runs_on_the_model_calls_pool():
    name = asyncio.run(run_blocking(lambda: threading.current_thread().name))
    assert name.startswith("model-call")
    assert model_call_pool() is model_call_pool() and model_call_pool()._max_workers == MODEL_CALL_THREADS


def test_a_caller_with_a_pool_of_its_own_keeps_it():
    async def run(pool):
        return await start_blocking(lambda: threading.current_thread().name, executor=pool)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="its-own") as pool:
        assert asyncio.run(run(pool)).startswith("its-own")


def test_answers_in_progress_do_not_hold_up_other_work_or_the_next_call():
    """One thread on the default executor, and more answers in progress than it could ever hold."""
    answered = threading.Event()

    async def run():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        slow = [asyncio.ensure_future(run_blocking(answered.wait, WAIT_SECONDS)) for _ in range(SLOW_ANSWERS)]
        await asyncio.sleep(0)
        try:
            other = await asyncio.wait_for(asyncio.to_thread(lambda: "read"), WAIT_SECONDS / 2)
            call = await asyncio.wait_for(run_blocking(lambda: "sent"), WAIT_SECONDS / 2)
        finally:
            answered.set()
        await asyncio.gather(*slow)
        return other, call

    assert asyncio.run(run()) == ("read", "sent")
