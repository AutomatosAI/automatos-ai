"""What a check is, what it is called with, and the ways it can go wrong."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from services.workflow_engine.format.spec import CheckSpec

DEFAULT_TIMEOUT_SECONDS = 30.0
NOT_GIVEN = "(not in the file)"


class CheckFailed(RuntimeError):
    """The call was answered, and the answer is no. Calling again would not help. The message is shown to people."""


class NoAnswer(RuntimeError):
    """The other system could not be reached, or was too busy. A read is tried again."""


class CannotTell(RuntimeError):
    """Whether the change was made cannot be told. A person has to say."""


class NotYet(RuntimeError):
    """The change was asked for, and is under way. It is looked for again later. The message says what it waits for."""


class NotMade(RuntimeError):
    """The change was asked for, and it has ended without being there. The message says why."""


@dataclass(frozen=True)
class Call:
    """One call of a check. ``acts_for`` is the person whose permission a change is made with: someone whose yes was
    counted, or who started the run. It is None for a check that needs no permission."""

    workspace_id: UUID
    run_id: UUID
    step: str
    inputs: Mapping[str, Any]
    acts_for: Optional[int] = None
    account: Optional[str] = None
    declared_gives: Optional[Mapping[str, Any]] = None
    is_recovery: bool = False


Answer = Mapping[str, Any]


@dataclass(frozen=True)
class Ticket:
    """A record in another system whose status may approve something: what its check gives, all that it says it is about, the
    accounts that set its status, and the account that this workspace itself uses there."""

    gave: Answer
    says: str
    set_by: Sequence[str]
    ours: str


@dataclass(frozen=True)
class Check:
    """One fixed call.

    ``title`` names it for a person who has never seen the file. ``says`` says what one call does, with its inputs in
    braces: ``Merge pull request {number} in {repo}``.

    ``do`` makes the call. It gets no database session, because none may be open meanwhile; one that needs the database
    opens its own for a moment. It raises ``CheckFailed`` or ``NoAnswer``.

    A check that changes something also has ``already``: the answer ``do`` would have given if the change is there, or None
    if it surely is not. It raises ``NoAnswer`` or ``CannotTell``. One that takes long also raises ``NotYet``, from both, and then
    ``NotMade`` if nothing came of it. And ``permission`` is the workspace permission the
    change needs today, when a person makes it by hand. ``gone``: a file names it, and the workspace does not have it any more.
    """

    spec: CheckSpec
    title: str
    says: str
    do: Callable[[Call], Awaitable[Answer]]
    already: Optional[Callable[[Call], Awaitable[Optional[Answer]]]] = None
    permission: Optional[str] = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    gone: bool = False
    # Withdraw what was asked for, if nobody has begun on it. ``already`` then says how it ended.
    take_back: Optional[Callable[[Call], Awaitable[None]]] = None
    # What the call goes through, for the record of a change that rests on its answer.
    source: Optional[Callable[[], Mapping[str, Any]]] = None
    # Asking it again only looks again, so what a change rests on can be read once more just before it.
    looks: bool = False
    # For a check whose record can be an approval (``CheckSpec.ticket``).
    ticket: Optional[Callable[[Call], Awaitable[Ticket]]] = None

    # What the format asks of a check (``format.spec.CheckSpec``), so that one mapping serves the format and the engine.
    @property
    def takes(self) -> Mapping[str, Any]:
        return self.spec.takes

    @property
    def optional_takes(self) -> Mapping[str, Any]:
        return self.spec.optional_takes

    @property
    def gives(self) -> Mapping[str, Any]:
        return self.spec.gives

    @property
    def changes(self) -> bool:
        return self.spec.changes

    @property
    def signed(self) -> bool:
        return self.spec.signed

    @property
    def reverses(self) -> Tuple[str, ...]:
        return self.spec.reverses

    def in_words(self, given: Mapping[str, str]) -> str:
        """What one call with these inputs does. A file that was saved before the check asked for one of them can still be read."""
        defaults = {**dict.fromkeys(self.spec.takes, NOT_GIVEN), **dict.fromkeys(self.spec.optional_takes, NOT_GIVEN)}
        return self.says.format_map({**defaults, **given})

    def has_what_it_needs(self, inputs: Mapping[str, Any]) -> None:
        """Raises ``CheckFailed`` for the call of such a file."""
        missing = [name for name in self.spec.takes if name not in inputs]
        if missing:
            raise CheckFailed(f"The workflow was saved before this step needed: {', '.join(missing)}. Save it again with that")

    def __post_init__(self) -> None:
        if self.spec.changes and (self.already is None or self.permission is None):
            raise ValueError(f"{self.title}: a check that changes something says how to ask if it is done, and who may")
