"""PRD-300 §5.2: ``format``, how a ``Stat``, a ``Chart`` or a ``Table`` column writes its numbers.

``{style, currency?, digits?, compact?}``: ``style`` is one of ``FORMAT_STYLES``; ``currency`` is three upper-case
letters (an ISO 4217 code) and is given exactly when the style is ``currency``; ``digits`` is 0 to 6 places after
the point; ``compact`` asks for the short form (12K). Formatting is the component's own work: nothing here runs.

``date`` and ``datetime`` (11 Dec 2026, the owner's answer on raw "Made" times): the value is a time written in ISO
8601, and the browser shows its day, or its day and its hours and minutes, in the reader's own time zone and
language. A value that does not read as such a time, a number among them, is shown as written.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from services.a2ui_pages.kinds import Choice, Field, Fields, Flag, Number, Text, ValueOff

FORMAT_STYLES = ("number", "currency", "percent", "duration", "date", "datetime")
CURRENCY_STYLE = "currency"
STYLE_KEY, CURRENCY_KEY = "style", "currency"
CURRENCY_PATTERN = r"^[A-Z]{3}$"
CURRENCY_LENGTH = 3
DIGITS_MAX = 6

FORMAT_FIELDS = Fields((
    Field(STYLE_KEY, Choice(FORMAT_STYLES)),
    Field(CURRENCY_KEY, Text(CURRENCY_LENGTH, min_len=CURRENCY_LENGTH, pattern=CURRENCY_PATTERN,
                             form="three upper-case letters, such as EUR"), required=False),
    Field("digits", Number(0, DIGITS_MAX, integer=True), required=False),
    Field("compact", Flag(), required=False),
))

CURRENCY_MISSING = "has the style currency and no currency: give its three upper-case letters, such as EUR"
CURRENCY_NOT_TAKEN = "gives a currency with a style that is not currency: only the style currency takes one"


@dataclass(frozen=True)
class Format:
    """The kind of ``format``: its fields, and a currency exactly when the style is currency."""

    def check(self, value: Any, path: str) -> None:
        FORMAT_FIELDS.check(value, path)
        is_currency = value[STYLE_KEY] == CURRENCY_STYLE
        if is_currency and CURRENCY_KEY not in value:
            raise ValueOff(path, CURRENCY_MISSING)
        if not is_currency and CURRENCY_KEY in value:
            raise ValueOff(path, CURRENCY_NOT_TAKEN)

    def schema(self) -> Dict[str, Any]:
        written = FORMAT_FIELDS.schema()
        written["allOf"] = [{
            "if": {"properties": {STYLE_KEY: {"const": CURRENCY_STYLE}}, "required": [STYLE_KEY]},
            "then": {"required": [CURRENCY_KEY]},
            "else": {"not": {"required": [CURRENCY_KEY]}},
        }]
        return written


FORMAT = Format()

__all__ = ["CURRENCY_STYLE", "DIGITS_MAX", "FORMAT", "FORMAT_STYLES", "Format"]
