"""What can be wrong with a workflow file, and where."""
from __future__ import annotations

from typing import Any, Optional, Tuple

Path = Tuple[Any, ...]


class Fault(ValueError):
    """Something in the body is wrong. ``path`` says where, so that ``parse`` can name the line."""

    def __init__(self, message: str, path: Path = ()) -> None:
        super().__init__(message)
        self.path = path


class WrongType(Fault):
    """A value, or a use of one, is not of the kind it should be."""


class BadWorkflow(ValueError):
    """The file cannot be saved. ``line`` counts from 1, and is None when no single line is at fault."""

    def __init__(self, message: str, line: Optional[int] = None) -> None:
        super().__init__(f"line {line}: {message}" if line else message)
        self.message, self.line = message, line


class MissingFact(LookupError):
    """A ``${...}`` names something this run does not know."""
