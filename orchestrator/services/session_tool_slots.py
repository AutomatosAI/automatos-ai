"""F330 (night 9c): how many session tool calls run at once in this process.

Night 9c, build 18 (4 Oct, ~20:20Z): 26 cards were filed at once and the CLI
host had no ``--max-sessions`` cap, so up to 26 Claude Code sessions called
``query_database`` and the other session tools together, beside Auto's chats.
Twelve minutes in, the pool (10 + 20) was gone: 29 connections "idle in
transaction" for 12+ minutes, the loop watchdog showed the event loop stuck in
``pool._do_get``, and /health timed out.

Each call held its request's connection while the tool ran (an NL2SQL model
call lasts seconds) and the tool then opened sessions of its own, on the event
loop. With as many calls as the pool has connections, every connection belonged
to a call waiting for one more, and the wait itself held the loop, so no call
could ever give one back.

A tool call now first takes one of ``SESSION_TOOL_CONCURRENCY`` slots, so a
burst queues HERE, holding no connection, and at most that many calls use the
pool at once. Auth and the call counter are short and run before the slot, off
the loop (``api/session_tools.py``).

PRD-299: POST /api/v1/mcp has slots of its own (``MCP_SERVER_CONCURRENCY``), and many keys
share them. One key holds ``key_slot_count()`` of them at most, so the calls one key has
running leave the other keys' calls a slot; the rest of its burst waits on the key's own
share, holding none of the route's.
"""
from __future__ import annotations

import asyncio
import contextlib
import weakref
from typing import AsyncIterator, Dict

from config import config

# A semaphore belongs to the loop it first waits on; each loop (a test's
# ``asyncio.run``) gets its own, sized when that loop first asks. Each setting
# that sizes a pool (``SESSION_TOOL_CONCURRENCY``, PRD-299's ``MCP_SERVER_CONCURRENCY``)
# has a pool of its own on that loop, so one surface's burst never takes the other's slots.
_SLOTS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[str, asyncio.Semaphore]]" = (
    weakref.WeakKeyDictionary()
)
# A key's own semaphore on each loop, kept only while one of its calls waits on or holds it
# (weak values), so the table never grows with the keys that have called.
_KEY_SLOTS: (
    "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, weakref.WeakValueDictionary[str, asyncio.Semaphore]]"
) = weakref.WeakKeyDictionary()
MIN_SLOTS = 1
SESSION_SETTING = "SESSION_TOOL_CONCURRENCY"
MCP_SERVER_SETTING = "MCP_SERVER_CONCURRENCY"
KEY_SHARE = 2  # one key holds at most one in this many of the route's slots


def slot_count(setting: str = SESSION_SETTING) -> int:
    """The number of slots ``setting`` configures, never fewer than one."""
    return max(MIN_SLOTS, int(getattr(config, setting, MIN_SLOTS) or MIN_SLOTS))


def _semaphore(setting: str) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    pools = _SLOTS.get(loop)
    if pools is None:
        pools = {}
        _SLOTS[loop] = pools
    slots = pools.get(setting)
    if slots is None:
        slots = asyncio.Semaphore(slot_count(setting))
        pools[setting] = slots
    return slots


@contextlib.asynccontextmanager
async def session_tool_slot() -> AsyncIterator[None]:
    """Hold one slot for the length of a session tool call."""
    async with _semaphore(SESSION_SETTING):
        yield


def key_slot_count() -> int:
    """How many of the route's slots one key may hold at once, never fewer than one."""
    return max(MIN_SLOTS, slot_count(MCP_SERVER_SETTING) // KEY_SHARE)


def _key_semaphore(holder: str) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    held = _KEY_SLOTS.get(loop)
    if held is None:
        held = weakref.WeakValueDictionary()
        _KEY_SLOTS[loop] = held
    slots = held.get(holder)
    if slots is None:
        slots = asyncio.Semaphore(key_slot_count())
        held[holder] = slots
    return slots


@contextlib.asynccontextmanager
async def mcp_server_slot(holder: str) -> AsyncIterator[None]:
    """Hold one of ``MCP_SERVER_CONCURRENCY`` slots for the length of a call on POST /api/v1/mcp.
    ``holder`` (the key) takes one of its own share first, so a call it has waiting holds no slot."""
    async with _key_semaphore(holder), _semaphore(MCP_SERVER_SETTING):
        yield
