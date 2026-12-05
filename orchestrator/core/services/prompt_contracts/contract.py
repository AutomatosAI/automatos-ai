"""What a stored prompt promises its call site (PRD-294 §4.2).

A contract names one stored prompt: its slug, what uses it, the module that sends it, the names the
code fills in, the code's own text (``default``: the seed, and what "Reset to default" returns to)
and how the call site picks its model (``route``). A placeholder is a plain ``{identifier}`` in the
text; every other brace is text (a JSON example, ``{{``) and is sent exactly as written.

This module is text and data only: it imports nothing from the code that sends the prompts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import FrozenSet, Mapping, Optional

# A placeholder: a brace, a plain identifier, a brace. Nothing else in a prompt is ever replaced.
PLACEHOLDER_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def placeholder_names(text: str) -> FrozenSet[str]:
    """The plain ``{identifier}`` names in ``text``; braces around anything else are not names."""
    return frozenset(PLACEHOLDER_PATTERN.findall(text))


def substitute(text: str, declared: FrozenSet[str], values: Mapping[str, object]) -> str:
    """``text`` with each ``{name}`` of ``declared`` replaced by ``str(values[name])``, in one pass.

    Every other brace stays exactly as written, and a filled-in value is never read again for names.
    """
    def _one(match: re.Match) -> str:
        name = match.group(1)
        return str(values[name]) if name in declared else match.group(0)

    return PLACEHOLDER_PATTERN.sub(_one, text)


@dataclass(frozen=True)
class PromptRoute:
    """How a call site picks its model: the service name it gives ``create_llm_manager`` (read with
    ``core.llm.call_map.manager_route``) and, when it passes a model of its own, where that model is set."""

    service: str
    model_setting: Optional[str] = None


@dataclass(frozen=True)
class PromptContract:
    """One stored prompt, as its call site uses it. ``placeholders`` must be exactly the names in ``default``."""

    slug: str
    display_name: str
    category: str
    used_by: str
    call_site: str
    placeholders: FrozenSet[str]
    default: str
    route: PromptRoute

    def __post_init__(self) -> None:
        found = placeholder_names(self.default)
        if found != self.placeholders:
            raise ValueError(
                f"Prompt contract {self.slug!r}: its default names {sorted(found)}, "
                f"its placeholders are {sorted(self.placeholders)}"
            )
