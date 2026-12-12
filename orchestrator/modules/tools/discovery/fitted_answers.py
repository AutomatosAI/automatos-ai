"""An answer that reaches the model whole: as many whole items as fit what a chat turn keeps of one tool's answer.

A chat turn keeps 2,000 tokens of one tool's answer (``consumers/chatbot/tool_cut.py``, PRD-157 S3), and a
``platform_*`` answer reaches the model as its indent=2 JSON (``ToolResultFormatter.format_for_llm``). An answer
over that is cut part-way, and the model never learns what it lost (PRD-300, 12 Dec 2026: the dashboard guide's
rules and example were never read). The budget is not raised; the answer is made to fit, as F442 (``board_page``)
and F443 (``chat_history_read``) do.

``fitted_page`` lists items from ``offset``: the most whole items whose whole answer, measured as the model reads it,
fits ``PAGE_TOKENS``. When it shows fewer than all of them, the answer carries ``page`` (``total``, ``offset``,
``shown``, ``next_offset``) and ``read_on``, a sentence that says which call reads the rest. An item too long to
fit alone is given as its stand-in (``too_long``), so the next offset always moves on.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from core.context_guard import count_tokens
from modules.tools.formatting.board_page import PAGE_TOKENS
from modules.tools.formatting.generated_document_summary import DEFAULT_MAX_CHARS

PAGE_KEY = "page"
READ_ON_KEY = "read_on"
SUCCESS_KEY = "success"
HEADING_CHARS = 200     # room for the formatter's "Tool: ...\nStatus: success\n\n" before its character cut
ALL_SHOWN = "That is the last of them."
NOTHING_AT = "There is nothing at offset {offset}: there are {total} in all."
BAD_OFFSET = "offset must be a whole number from 0, as a page's next_offset gives it. Nothing was read."

Answer = Dict[str, Any]
Build = Callable[[List[Any], Answer], Answer]


@dataclass(frozen=True)
class Window:
    """Where a page starts and how many items there are in all: ``items`` start at ``offset`` of ``total``."""

    items: Sequence[Any]
    offset: int
    total: int


def as_the_model_reads(answer: Mapping[str, Any]) -> str:
    """The answer as the result formatter gives a ``platform_*`` answer to the model: its JSON, indent 2, success
    left out (the formatter's own two heading lines are inside ``PAGE_TOKENS``'s room under the cut)."""
    return json.dumps({key: value for key, value in answer.items() if key != SUCCESS_KEY}, default=str, indent=2)


def fits(answer: Mapping[str, Any]) -> bool:
    """Whether the chat keeps ``answer`` whole: within ``PAGE_TOKENS`` and the formatter's character cut."""
    text = as_the_model_reads(answer)
    return len(text) <= DEFAULT_MAX_CHARS - HEADING_CHARS and count_tokens(text) <= PAGE_TOKENS


def offset_of(params: Mapping[str, Any]) -> Optional[int]:
    """The ``offset`` the call gives (0 when it gives none), or None when it is not a whole number from 0."""
    value = params.get("offset")
    if value is None or value == "":
        return 0
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal():   # never "²" or "٣"
        return int(value.strip())
    return value if isinstance(value, int) and value >= 0 else None


def _paging(window: Window, shown: int, read_on: str) -> Answer:
    """``page`` and ``read_on`` when the page does not show every item from 0; nothing when it does."""
    after = window.offset + shown
    if window.offset == 0 and after >= window.total:
        return {}
    next_offset = after if after < window.total else None
    if not window.items:
        said = NOTHING_AT.format(offset=window.offset, total=window.total)
    else:
        said = ALL_SHOWN if next_offset is None else read_on.format(next_offset=next_offset)
    return {PAGE_KEY: {"total": window.total, "offset": window.offset, "shown": shown, "next_offset": next_offset},
            READ_ON_KEY: said}


def _answer(build: Build, window: Window, shown: int, read_on: str) -> Answer:
    return build(list(window.items[:shown]), _paging(window, shown, read_on))


def fitted_page(build: Build, window: Window, read_on: str,
                too_long: Callable[[Any], Any]) -> Answer:
    """The answer ``build(items shown, paging)`` with the most whole items of ``window`` that fit (module
    docstring). ``read_on`` is a sentence with ``{next_offset}``; ``too_long(item)`` is the stand-in of an item that
    does not fit alone. Every item at once is tried first: shown whole it carries no paging, so it can fit where one
    item fewer, which carries it, does not."""
    if fits(_answer(build, window, len(window.items), read_on)):
        return _answer(build, window, len(window.items), read_on)
    low, high = 0, len(window.items)
    while low < high:   # the most items whose whole answer fits
        middle = (low + high + 1) // 2
        if fits(_answer(build, window, middle, read_on)):
            low = middle
        else:
            high = middle - 1
    if low == 0 and window.items:
        first = Window([too_long(window.items[0]), *window.items[1:]], window.offset, window.total)
        return _answer(build, first, 1, read_on)
    return _answer(build, window, low, read_on)


def window_from(items: Sequence[Any], offset: int) -> Window:
    """``items`` from ``offset``, of all of them."""
    return Window(list(items[offset:]), offset, len(items))


__all__ = [
    "ALL_SHOWN", "BAD_OFFSET", "NOTHING_AT", "PAGE_KEY", "READ_ON_KEY", "Window", "as_the_model_reads", "fits",
    "fitted_page", "offset_of", "window_from",
]
