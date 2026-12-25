"""The text search of a workspace: ``grep`` for a pattern, and for the pattern as it is written.

A pattern is an extended regular expression, so ``TODO|FIXME`` finds either word. Code is
searched for as well: to a regular expression ``run(x)`` is a group, which finds ``runx``,
and ``print(`` is a fault. When such a pattern finds nothing, the answer is that of a second
search for the same characters as plain text. A fault in a pattern that was meant as a regular
expression, such as ``def on(|def off(``, is still said: its plain text is not what was asked for.
"""

from __future__ import annotations

import shlex
from typing import Any, Awaitable, Callable, Dict

# What a regular expression reads as more than itself. ``|`` is left out: it separates words to find.
REGEX_CHARACTERS = frozenset("(){}+?[*.^$\\")
# The signs that a pattern was meant as a regular expression. A bracket or a dot is as likely to be code.
REGEX_OPERATORS = frozenset("|*+?^$\\")
NO_MATCH, FAULT = 1, 2   # grep's exit codes; a fault is a pattern it cannot read, or a file

RunCommand = Callable[[str], Awaitable[Dict[str, Any]]]


async def search(run: RunCommand, pattern: str, include: str = "") -> Dict[str, Any]:
    """Search the folder ``run`` works in; ``run`` runs one command line that no shell reads.

    A search that was stopped, or that never started, is not tried again.
    """
    found = await run(_command_line("-rnsE", pattern, include))
    if not (_found_nothing(found) and REGEX_CHARACTERS.intersection(pattern)):
        return found
    as_written = await run(_command_line("-rnsF", pattern, include))
    refused = found.get("exit_code") == FAULT and REGEX_OPERATORS.intersection(pattern)
    return found if refused and _found_nothing(as_written) else as_written


def _found_nothing(result: Dict[str, Any]) -> bool:
    return result.get("exit_code") in (NO_MATCH, FAULT) and not result.get("stdout")


def _command_line(flags: str, pattern: str, include: str) -> str:
    """``-s`` in ``flags`` keeps an unreadable file from reading like a bad pattern on stderr."""
    filters = [f"--include={include}"] if include else []
    return shlex.join(["grep", flags, *filters, "--", pattern, "."])
