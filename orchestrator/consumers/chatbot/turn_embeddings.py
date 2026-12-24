"""What a chat turn reads or asks for once: its settings, and the embedding of each text.

One wrapper on ``StreamingChatService._stream_response_with_agent_scoped``.

* The system settings (always): a thread loads them all in one query as the turn starts, off the
  event loop, and every settings read of the turn is answered from it
  (``core.llm.settings_snapshot``). The next turn reads them again, so a saved setting counts
  there; work the turn leaves behind reads the database. The chat route starts it earlier
  (``reads_its_settings_once``), once the turn holds its chat's queue, so that AutoBrain's verdict
  reads from it too; the reply then shares that one.
* The embeddings (voice latency D-3), while ``TURN_EMBED_ONCE`` is true: the turn runs inside
  ``core.llm.embed_once.turn_scope()``, where memory L3 and L2, the knowledge search and the
  owner's-documents leg share one embedding of the same text instead of asking the provider
  each. The scope closes with the turn, so work that outlives it embeds as it always did. While
  the switch is false no scope is opened.
"""
from __future__ import annotations

import asyncio
import contextlib
import functools
from typing import Any, AsyncGenerator, Callable

from config import config
from core.llm import embed_once
from core.llm.settings_snapshot import SettingsSnapshot, current, reading_from

Stream = Callable[..., AsyncGenerator[Any, None]]


async def _next_frame(frames: AsyncGenerator[Any, None], snapshot: SettingsSnapshot) -> Any:
    """The turn's next frame, made while its settings come from ``snapshot``."""
    with reading_from(snapshot):
        return await anext(frames)


async def reads_its_settings_once(turn: AsyncGenerator[Any, None]) -> AsyncGenerator[Any, None]:
    """``turn``'s frames, each made while its settings come from one snapshot, loaded in a thread as the
    turn starts. The snapshot is in reach only while a frame is being made, never while one is handed on,
    and it closes with the turn. Inside a turn that has one already, its frames come from that one."""
    shared = current()
    snapshot = shared or SettingsSnapshot()
    if shared is None:
        asyncio.get_running_loop().run_in_executor(None, snapshot.load_ahead)
    try:
        async with contextlib.aclosing(turn) as frames:
            while True:
                try:
                    frame = await _next_frame(frames, snapshot)
                except StopAsyncIteration:
                    return
                yield frame
    finally:
        if shared is None:
            snapshot.close()


def embeds_each_text_once(turn: Stream) -> Stream:
    """Wrap the turn: its settings are read once and, with ``TURN_EMBED_ONCE`` on, its frames pass
    through inside one embedding scope. The turn is closed here, in the task that closes this
    wrapper, so the scope never closes ahead of the turn it belongs to."""
    @functools.wraps(turn)
    async def wrapped(chat: Any, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        scope = embed_once.turn_scope() if config.TURN_EMBED_ONCE else contextlib.nullcontext()
        with scope:
            async with contextlib.aclosing(reads_its_settings_once(turn(chat, *args, **kwargs))) as chunks:
                async for chunk in chunks:
                    yield chunk
    return wrapped


__all__ = ["embeds_each_text_once", "reads_its_settings_once"]
