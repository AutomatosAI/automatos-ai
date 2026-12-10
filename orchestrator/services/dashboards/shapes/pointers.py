"""PRD-300 §5.6: the JSON Pointers (RFC 6901) a shape uses to find its rows and its fields.

A pointer is the empty text (the whole value) or text that starts with ``/``, at most ``POINTER_MAX_CHARS``
characters and ``POINTER_MAX_SEGMENTS`` segments. In a segment ``~1`` is ``/`` and ``~0`` is ``~``; any other ``~``
is not a pointer. Reading a pointer walks objects by key and lists by index (``0``, ``1``, ... with no leading zero)
and never fails: a key or an index that is not there gives ``MISSING``, which is not ``None`` (``None`` is a value
an answer can hold).
"""
from __future__ import annotations

import re
from typing import Any, Optional, Tuple

POINTER_MAX_CHARS = 256
POINTER_MAX_SEGMENTS = 16
SEPARATOR = "/"
BAD_ESCAPE = re.compile(r"~(?![01])")
LIST_INDEX = re.compile(r"0|[1-9][0-9]*")

NOT_TEXT = "is not text: a pointer is text such as \"/orders\" or \"/total\""
NOT_ROOTED = "does not start with \"/\": a pointer is the empty text or text that starts with \"/\""
TOO_LONG = f"is longer than {POINTER_MAX_CHARS} characters"
TOO_DEEP = f"has more than {POINTER_MAX_SEGMENTS} parts"
ESCAPE = "holds a \"~\" that is not \"~0\" or \"~1\", the only two escapes a pointer has"


class _Missing:
    """What a pointer reads where nothing is: not ``None``, which an answer may hold as a value."""

    def __repr__(self) -> str:
        return "MISSING"


MISSING: Any = _Missing()


def pointer_problem(value: Any) -> Optional[str]:
    """Why ``value`` is not a pointer, as the end of a sentence ("is not text: ..."), or None when it is one."""
    if not isinstance(value, str):
        return NOT_TEXT
    if len(value) > POINTER_MAX_CHARS:
        return TOO_LONG
    if value and not value.startswith(SEPARATOR):
        return NOT_ROOTED
    if value.count(SEPARATOR) > POINTER_MAX_SEGMENTS:
        return TOO_DEEP
    if BAD_ESCAPE.search(value) is not None:
        return ESCAPE
    return None


def segments_of(pointer: str) -> Tuple[str, ...]:
    """The pointer's segments, unescaped (``~1`` before ``~0``, as RFC 6901 says). The empty pointer has none."""
    if not pointer:
        return ()
    return tuple(part.replace("~1", "/").replace("~0", "~") for part in pointer.split(SEPARATOR)[1:])


def read_pointer(value: Any, pointer: str) -> Any:
    """What ``pointer`` points at in ``value``, or ``MISSING`` when it points at nothing."""
    found = value
    for segment in segments_of(pointer):
        found = _step(found, segment)
        if found is MISSING:
            return MISSING
    return found


def _step(value: Any, segment: str) -> Any:
    """One segment down: an object's key, or a list's index; ``MISSING`` when there is none."""
    if isinstance(value, dict):
        return value.get(segment, MISSING)
    if isinstance(value, list) and LIST_INDEX.fullmatch(segment) is not None:
        index = int(segment)
        return value[index] if index < len(value) else MISSING
    return MISSING


__all__ = ["MISSING", "POINTER_MAX_CHARS", "POINTER_MAX_SEGMENTS", "pointer_problem", "read_pointer", "segments_of"]
