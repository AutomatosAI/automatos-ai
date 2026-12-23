"""The words a workspace's prompt sends, read out of the rows that hold them (PRD-307 §4.3). Pure.

* An agent's persona: its custom prompt when it uses one that has text, else its assigned persona's prompt, else
  nothing; the rule the prompt builder reads by (``modules.context.sections.identity``).
* A Playbook step: its ``prompt_template``. A step that has none (a document step) has no words of its own.

A step is named by :func:`step_key`: its ``step_id`` where that can stand in a web address, else a digest of it.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

STEP_PROMPT = "prompt_template"
STEP_ID = "step_id"
DIGEST_CHARS = 32
LARGEST_ID = 2_147_483_647  # an id column is a Postgres integer
_PLAIN_KEY = re.compile(r"[A-Za-z0-9_-]{1,64}")
_NUMBER = re.compile(r"[0-9]{1,10}")


@dataclass(frozen=True)
class StepWords:
    """One step's prompt, its key, and where it stands in the Playbook (from 0)."""

    key: str
    index: int
    prompt: str
    step_id: str = ""  # the id the step is stored with


def same_words(one: Optional[str], other: Optional[str]) -> bool:
    """Whether two texts say the same to the model: the prompt builder trims them."""
    return (one or "").strip() == (other or "").strip()


def persona_words(use_custom: Any, custom_prompt: Optional[str], persona_prompt: Optional[str]) -> str:
    """What an agent's persona says."""
    if use_custom and (custom_prompt or "").strip():
        return str(custom_prompt)
    return str(persona_prompt) if (persona_prompt or "").strip() else ""


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:DIGEST_CHARS]


def step_key(step: Mapping[str, Any], index: int) -> str:
    """The step's name in its history. A step stored without an id takes the one the runner gives it."""
    said = str(step.get(STEP_ID) or f"step-{index + 1}")
    if _PLAIN_KEY.fullmatch(said):
        return said
    return _digest(said)


def steps_with_words(steps: Any) -> List[StepWords]:
    """The steps that have a prompt, in order. Of two steps with one id, the first is named by it and the second by
    its place besides, so a change of either is seen."""
    found: Dict[str, StepWords] = {}
    for index, step in enumerate(steps if isinstance(steps, list) else ()):
        if isinstance(step, Mapping) and isinstance(step.get(STEP_PROMPT), str):
            said = step_key(step, index)
            key = said if said not in found else _digest(f"{said}#{index}")
            found[key] = StepWords(key, index, step[STEP_PROMPT], str(step.get(STEP_ID) or ""))
    return list(found.values())


def with_step_words(steps: List[Any], index: int, prompt: str) -> List[Any]:
    """``steps`` as a new list, step ``index`` with ``prompt``; nothing else changes."""
    return [{**step, STEP_PROMPT: prompt} if at == index else step for at, step in enumerate(steps)]


def in_run_order(steps: List[Any], stored_at: int) -> Tuple[Tuple[Mapping[str, Any], ...], int]:
    """The Playbook's steps in the order a run takes them, and the place among them of the one ``stored_at``."""
    places = sorted(range(len(steps)), key=lambda at: steps[at].get("order", 0))
    return tuple(steps[at] for at in places), places.index(stored_at)


def step_target_id(playbook_id: Any, key: str) -> str:
    """The ``target_id`` of a Playbook's step."""
    return f"{playbook_id}:{key}"


def read_id(text: str) -> Optional[int]:
    """The row id ``text`` spells, or None when it spells none."""
    number = int(text) if _NUMBER.fullmatch(text) else None
    return number if number is not None and number <= LARGEST_ID else None


def read_step_target(target_id: str) -> Optional[Tuple[int, str]]:
    """(Playbook id, step) out of a ``target_id``, or None when it is not one. The step is named by its key or,
    as a caller may write it, by its own ``step_id``."""
    playbook, _, step = target_id.partition(":")
    playbook_id = read_id(playbook)
    return (playbook_id, step) if playbook_id is not None and step else None


__all__ = ["StepWords", "in_run_order", "persona_words", "read_id", "read_step_target", "same_words", "step_key", "step_target_id",
           "steps_with_words", "with_step_words"]
