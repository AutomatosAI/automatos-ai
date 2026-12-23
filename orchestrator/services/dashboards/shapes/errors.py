"""PRD-300 §5.6: the one error the shapes raise, and how a refusal quotes a name it was given.

A shape is checked when a dashboard's version is saved, and applied to an answer on every run. Both refuse with
``ShapeRefused``: one sentence a person (or Auto) can act on. A name quoted in a sentence came from outside, so it
goes through ``shown``: control and other unsafe characters replaced, cut to a few dozen characters, in quotes. A
number is written as it is; any other value that is not text is named by its type, never written out.
"""
from __future__ import annotations

import unicodedata
from typing import Any

from services.dashboards.shapes.values import number_of, type_name

QUOTE_MAX_CHARS = 40
QUOTE_REPLACEMENT = "?"
CUT_MARK = "…"
# Unicode categories a quoted name never carries: controls, format characters, surrogates, unassigned, private use.
UNSAFE_CATEGORIES = frozenset(("Cc", "Cf", "Cs", "Cn", "Co"))
ARTICLES = {"object": "an object", "other": "a value of another kind", "nothing": "nothing"}


class ShapeRefused(Exception):
    """A shape that is not allowed, or an answer a shape cannot read. ``message`` is one sentence for a person."""

    message: str

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def shown(value: Any) -> str:
    """``value`` as a refusal may quote it: text safe and cut, in double quotes; a number as it is; anything else
    by its type."""
    if isinstance(value, str):
        safe = "".join(QUOTE_REPLACEMENT if _unsafe(char) else char for char in value[:QUOTE_MAX_CHARS])
        cut = CUT_MARK if len(value) > QUOTE_MAX_CHARS else ""
        return f'"{safe}{cut}"'
    if number_of(value) is not None:
        return repr(value)[:QUOTE_MAX_CHARS]
    name = type_name(value)
    return ARTICLES.get(name, f"a {name}")


def _unsafe(char: str) -> bool:
    """True for a character a person cannot read in a sentence (a control, a format character and the like)."""
    return unicodedata.category(char) in UNSAFE_CATEGORIES


__all__ = ["ShapeRefused", "shown"]
