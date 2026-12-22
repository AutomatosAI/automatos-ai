"""The server's sentences as a person at a command line reads them.

The server names its own tools in what it answers (``platform_save_dashboard``), the same sentence whoever calls. At a
command line the tool is a command, so a tool with a curated command is named by it: ``automatos dashboards create``.
A tool with several commands names the first and the others after it. A tool with none keeps its name, which
``automatos run`` takes.
"""
from __future__ import annotations

import re
from typing import Any, Dict, FrozenSet, List, Mapping

from automatos_cli.verbs import CURATED_VERBS

TOOL_NAME = re.compile(r"\bplatform_[a-z_]+\b")
# What a person wrote: handed back exactly as it is stored.
KEPT_AS_STORED: FrozenSet[str] = frozenset({
    "document", "document_data", "document_pieces", "title", "described_as", "label", "note",
})


def _commands() -> Dict[str, str]:
    """Each curated tool with the command, or commands, that call it."""
    verbs: Dict[str, List[str]] = {}
    for spec in CURATED_VERBS:
        verbs.setdefault(spec.action, []).append(spec.command)
    named = {}
    for action, (first, *others) in verbs.items():
        also = f" (or {', '.join(command.split()[-1] for command in others)})" if others else ""
        named[action] = f"'automatos {first}'{also}"
    return named


COMMANDS: Mapping[str, str] = _commands()


def in_commands(text: str) -> str:
    """``text`` with each tool that has a command named by it."""
    return TOOL_NAME.sub(lambda found: COMMANDS.get(found.group(0), found.group(0)), text)


def reworded(data: Any) -> Any:
    """``data`` with every sentence in commands (``in_commands``), a stored document as it is; a new value."""
    if isinstance(data, str):
        return in_commands(data)
    if isinstance(data, Mapping):
        return {key: value if key in KEPT_AS_STORED else reworded(value) for key, value in data.items()}
    if isinstance(data, list):
        return [reworded(item) for item in data]
    return data


__all__ = ["COMMANDS", "in_commands", "reworded"]
