"""One starter test case of a stored prompt (PRD-294 §4.5).

A case is an input and the checks an answer must meet. Test runs each case with a draft of the prompt and with
its live version, so a case is written to tell a good version of that prompt from a bad one.

* ``input``: for a whole prompt, the values its call site fills in or sends beside it, by name; for a section
  of Auto's system prompt, ``{"message": "<what a person types to Auto>"}``.
* ``must_contain`` / ``must_not_contain``: literal text the code needs in the answer, or forbids.
* ``expectation``: one sentence a judge reads and answers pass or fail from the answer alone.

The cases are examples written for the product: every name in them is invented.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class StarterCase:
    """A written test case for one stored prompt. ``input`` is held read-only, the checks as tuples."""

    name: str
    input: Mapping[str, str]
    must_contain: Tuple[str, ...] = ()
    must_not_contain: Tuple[str, ...] = ()
    expectation: Optional[str] = None

    def __post_init__(self) -> None:
        # Frozen at construction: a case is shared data, never changed after it is made.
        object.__setattr__(self, "input", MappingProxyType(dict(self.input)))
        object.__setattr__(self, "must_contain", tuple(self.must_contain))
        object.__setattr__(self, "must_not_contain", tuple(self.must_not_contain))


def chat_case(name: str, message: str, expectation: str) -> StarterCase:
    """A case for a section of Auto's system prompt: the chat message a person sends, and what Auto should do."""
    return StarterCase(name=name, input={"message": message}, expectation=expectation)


def as_json(value: Any) -> str:
    """``value`` as the JSON text a call site sends, for inputs that are structured data."""
    return json.dumps(value, ensure_ascii=False)


def by_slug(*pairs: Tuple[str, Tuple[StarterCase, ...]]) -> Mapping[str, Tuple[StarterCase, ...]]:
    """A read-only map of prompt slug to its cases; a slug given twice is a mistake and raises ``ValueError``."""
    table: dict = {}
    for slug, cases in pairs:
        if slug in table:
            raise ValueError(f"Starter cases for {slug!r} are given twice")
        table = {**table, slug: tuple(cases)}
    return MappingProxyType(table)
