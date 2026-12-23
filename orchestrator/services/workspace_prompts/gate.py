"""Whether a changed prompt may go live untested (PRD-307 §4.3): ``PROMPT_REQUIRE_PASSING_EVAL``.

Off, the default, a changed prompt goes live as it always did (PRD-294 D18), tested or not, and its record says
which. On, for the whole install, a version goes live only when its latest finished test passed every case:

* **Make live** of a draft, a stored prompt's (``core.services.prompt_versions``) and a workspace's alike;
* **a save where the words are edited** (the agent's page, the Playbook's editor, a tool, a key) is refused when it
  changes words that are in use, or that have a history: the change belongs in a draft that is tested first.

What stays allowed with it on: Roll back and Reset to default, which bring back words that were live before or that
Automatos ships; the first words of an agent that has no history yet, and a new step's (a step is known by its id, so
one taken out and added again is new); taking a persona away; a personality of Auto's that Automatos ships; and what
brings words in from outside (:func:`ungated`): the install's own updates, a module's newer default and a workspace
import. ``words_changed`` records all of them. It guards against a slip, not against a person who may edit the agent
or the Playbook and means to go round it.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Optional

from fastapi import HTTPException

from core.models.workspace_prompts import AGENT_PERSONA

CONFLICT = 409
_UNGATED = "prd307_words_not_gated"
_WHERE = {AGENT_PERSONA: "This persona", "playbook_step": "This step's prompt"}
REFUSED = ("{what} is in use, and on this install a changed prompt goes live only after it passes its tests. Save the "
           "new words as a draft in Versions and tests, test it, then make it live. Nothing was changed.")
NEEDS_A_PASS = ("On this install a version goes live only after it passes every one of its test cases. "
                "Test this draft first: its latest finished test must have no failed case.")


class PromptGateRefused(HTTPException):
    """A change of words that must be tested first. An HTTP refusal, because it is raised while the change is being
    saved: every route hands one on as it is. ``str`` is its sentence, for a tool's answer."""

    def __init__(self, kind: str) -> None:
        super().__init__(status_code=CONFLICT, detail=REFUSED.format(what=_WHERE.get(kind, "This prompt")))

    def __str__(self) -> str:
        return str(self.detail)


def needs_a_passing_test() -> bool:
    """Whether this install makes a changed prompt live only once its tests pass."""
    from config import config

    return bool(config.PROMPT_REQUIRE_PASSING_EVAL)


def passed_every_case(run: Optional[Any]) -> bool:
    """Whether ``run``, a version's latest finished test (None: it has none), passed every case it ran."""
    return run is not None and bool(run.cases_run) and not run.draft_failed


def refusal_to_go_live(run: Optional[Any]) -> Optional[str]:
    """Why a draft whose latest finished test is ``run`` may not go live, or None when it may."""
    return NEEDS_A_PASS if needs_a_passing_test() and not passed_every_case(run) else None


@contextmanager
def ungated(db: Any) -> Iterator[None]:
    """Around words the workspace brings with it or the install updates: recorded, never refused. What the block
    changed is flushed inside it."""
    before = db.info.get(_UNGATED, False)
    db.info[_UNGATED] = True
    try:
        yield
        db.flush()
    finally:
        db.info[_UNGATED] = before


def someone_asked(db: Any) -> bool:
    """Whether a person, a key or an agent is making the change being saved, and not the install by itself."""
    from core.workspaces.audit_actor import held_agent, request_actor

    if db.info.get(_UNGATED):
        return False
    return held_agent() is not None or request_actor(db) is not None


__all__ = ["NEEDS_A_PASS", "PromptGateRefused", "needs_a_passing_test", "passed_every_case", "refusal_to_go_live",
           "someone_asked", "ungated"]
