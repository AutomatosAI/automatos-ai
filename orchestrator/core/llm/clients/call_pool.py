"""The threads the model calls wait in.

A provider's SDK call blocks its thread until the answer is there, often for a minute or more. On
the event loop's default executor those threads were shared with every other blocking piece of work
in the process (file reads, database checks, DNS), and there are few of them: on a small server a
handful of answers in progress left none, and a new chat turn waited before its request was sent.

So the model calls have a pool of their own. It bounds how many run at once in one process; the
calls past it wait their turn, and nothing else in the process waits with them.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

# Model calls in progress in one process. The threads only wait on the network, and are started as
# they are needed.
MODEL_CALL_THREADS = 64

_lock = threading.Lock()
_pool: Optional[ThreadPoolExecutor] = None


def model_call_pool() -> ThreadPoolExecutor:
    """This process's pool for model calls, made at the first one (so a process that is forked
    before it makes a call never inherits the pool without its threads)."""
    global _pool
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=MODEL_CALL_THREADS, thread_name_prefix="model-call")
        return _pool


__all__ = ["MODEL_CALL_THREADS", "model_call_pool"]
