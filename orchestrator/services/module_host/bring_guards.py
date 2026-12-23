"""PRD-290 §5.2 (US-102, US-103): what keeps bringing a module's documents in safe when two requests meet, and
when it is called where it can't run.

* **The workspace's agent count** (``hold_agent_count``). ``bring_in`` waits for the workspace's agent-count lock
  (``agent_quota.hold_agent_count``: the key every create path's quota check takes) before it counts the agents
  it adds, so two modules switched on at once in one workspace can't both pass the plan's limit.
* **The module's source rows** (``hold_module_sources``). ``bring_in`` and a replacement wait for the module's
  own lock (``MODULE_SOURCES_LOCK_NAMESPACE`` and the module id, hashed) before they write the module's source
  rows, so two workspaces that switch the same module on at once write each source row once.

Both are transaction locks (``pg_advisory_xact_lock``): they end with the switch's transaction. Lock order, kept by
every path: the package row, the workspace's row for the module, the rows of the modules it needs, the workspace's
agent count, the module's source rows. A replacement takes only the package row and the module's source rows.

* **No running event loop** (``require_no_running_loop``, ``run_without_a_loop``). The shared installer is
  ``async``; a switch and a replacement are plain ``def`` routes run in the threadpool, so they run it on a loop of
  their own (``asyncio.run``). Called from inside a running loop, ``asyncio.run`` would fail half way through the
  writes; these say so first, with a ``RuntimeError`` naming the caller, before anything is written.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Coroutine, TypeVar

from sqlalchemy import text
from sqlalchemy.orm import Session

from services.agent_quota import hold_agent_count

T = TypeVar("T")

# 'msrc': the namespace of one module's source-row lock; the second key is the module id, hashed.
MODULE_SOURCES_LOCK_NAMESPACE = 0x6D737263
_SOURCES_LOCK = text("SELECT pg_advisory_xact_lock(:namespace, hashtext(:module_id))")

LOOP_RUNNING = ("{what} runs the shared installer on an event loop of its own, so it is called from synchronous "
                "code with no event loop running in its thread (a plain def route, a worker thread); it was "
                "called from inside a running loop, and nothing was written.")


def hold_module_sources(db: Session, module_id: str) -> None:
    """Wait for, then hold until the transaction ends, the lock on the module's source rows (module docstring)."""
    db.execute(_SOURCES_LOCK, {"namespace": MODULE_SOURCES_LOCK_NAMESPACE, "module_id": module_id})


def require_no_running_loop(what: str) -> None:
    """``RuntimeError`` naming ``what`` when an event loop is running in this thread (module docstring)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(LOOP_RUNNING.format(what=what))


def run_without_a_loop(what: str, make: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """``make()``'s coroutine run to its end on a loop of its own; ``RuntimeError`` naming ``what``, before the
    coroutine is made, when a loop is already running in this thread."""
    require_no_running_loop(what)
    return asyncio.run(make())


__all__ = ["LOOP_RUNNING", "MODULE_SOURCES_LOCK_NAMESPACE", "hold_agent_count", "hold_module_sources",
           "require_no_running_loop", "run_without_a_loop"]
