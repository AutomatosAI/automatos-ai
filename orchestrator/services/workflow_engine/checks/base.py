"""What a check is, what it is called with, and the three ways it can go wrong."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Optional
from uuid import UUID

from services.workflow_engine.format.spec import CheckSpec

DEFAULT_TIMEOUT_SECONDS = 30.0


class CheckFailed(RuntimeError):
    """The call was answered, and the answer is no. Calling again would not help. The message is shown to people."""


class NoAnswer(RuntimeError):
    """The other system could not be reached, or was too busy. A read is tried again."""


class CannotTell(RuntimeError):
    """Whether the change was made cannot be told. A person has to say."""


@dataclass(frozen=True)
class Call:
    """One call of a check. ``acts_for`` is the person whose permission a change is made with: someone whose yes was
    counted, or who started the run. It is None for a check that needs no permission."""

    workspace_id: UUID
    run_id: UUID
    step: str
    inputs: Mapping[str, Any]
    acts_for: Optional[int] = None


Answer = Mapping[str, Any]


@dataclass(frozen=True)
class Check:
    """One fixed call.

    ``title`` names it for a person who has never seen the file. ``says`` says what one call does, with its inputs in
    braces: ``Merge pull request {number} in {repo}``.

    ``do`` makes the call. It gets no database session, because none may be open meanwhile; one that needs the database
    opens its own for a moment. It raises ``CheckFailed`` or ``NoAnswer``.

    A check that changes something also has ``already``: the answer ``do`` would have given if the change is there, or None
    if it surely is not. It raises ``NoAnswer`` or ``CannotTell``. And ``permission`` is the workspace permission the
    change needs today, when a person makes it by hand.
    """

    spec: CheckSpec
    title: str
    says: str
    do: Callable[[Call], Awaitable[Answer]]
    already: Optional[Callable[[Call], Awaitable[Optional[Answer]]]] = None
    permission: Optional[str] = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if self.spec.changes and (self.already is None or self.permission is None):
            raise ValueError(f"{self.title}: a check that changes something says how to ask if it is done, and who may")
