"""What a renderer answers, and what every renderer shares (PRD-294 §4.5).

A renderer rebuilds the call one stored prompt's call site makes, with a given text in place of the stored one,
from a test case's input: ``RenderedCall`` holds the messages and the tool definitions sent with them. A renderer
calls no model, writes nothing, sends nothing and runs no tool; it reads the operator's workspace only where its
call site does, on a session of its own that is rolled back and closed when the build ends.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Mapping, Tuple

from core.services.prompt_contracts import get_contract
from core.services.prompt_contracts.case_input import case_input_refusal


@dataclass(frozen=True)
class RenderedCall:
    """The call a call site would make: its messages, with the given text in place of the stored prompt, and the
    tool definitions sent with them (Auto's sections, a check-in). A tool call in the answer is shown, never run."""

    messages: Tuple[Mapping[str, Any], ...]
    tools: Tuple[Mapping[str, Any], ...] = ()


class RenderError(ValueError):
    """The call cannot be rebuilt: the words say why, for the person who started the test."""


class CaseInputError(RenderError):
    """A case's input names other keys than the prompt takes; the words name the keys it takes."""


def checked_input(slug: str, case_input: Mapping[str, str]) -> Mapping[str, str]:
    """``case_input`` when it names exactly the keys ``slug`` takes (``case_input_keys``); else ``CaseInputError``."""
    refusal = case_input_refusal(slug, case_input.keys())
    if refusal is not None:
        raise CaseInputError(f"Prompt {slug!r}: {refusal}")
    return case_input


def placeholders_of(slug: str, case_input: Mapping[str, str]) -> Dict[str, str]:
    """A whole prompt's case values for the names its contract fills in; they go through ``fill_prompt``."""
    return {name: case_input[name] for name in get_contract(slug).placeholders}


def system_user(system: str, user: str) -> Tuple[Mapping[str, str], ...]:
    """A system message, then a user message."""
    return ({"role": "system", "content": system}, {"role": "user", "content": user})


def user_only(user: str) -> Tuple[Mapping[str, str], ...]:
    """One user message: the call sites whose stored text is the user prompt."""
    return ({"role": "user", "content": user},)


@contextmanager
def workspace_session() -> Iterator[Any]:
    """A session for the reads a build makes; rolled back and closed when it ends, so a build never writes."""
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        yield db
    finally:
        db.rollback()
        db.close()
