"""The workspace's own prompts, found in their workspace, and new words put in place (PRD-307 §4.3).

A target is named by its kind and an id:

* ``agent_persona``: an agent's id, or ``auto`` for the workspace's own Auto (its soul, Settings → Auto);
* ``playbook_step``: ``<Playbook id>:<step>``, the step by its key (``words.step_key``) or its ``step_id``.

``find_target`` reads the words the prompt sends now, with the row locked when a change follows, so a change and
its version are made by one caller at a time: whoever edits the agent or the Playbook takes the same lock.
``put_in_place`` writes a version's words where the agent or the Playbook reads them, and nothing else: an agent
keeps its assigned persona beside its own words, and has neither once its words are taken away.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.core import Agent, WorkflowTemplate
from core.models.workspace_prompts import AGENT_PERSONA, PLAYBOOK_STEP
from core.services.prompt_versions import NOT_FOUND, PromptChangeRefused
from services.orchestrator_auto_agent import auto_row, is_workspace_auto, mark_soul_custom
from services.workspace_prompts.capture import applying
from services.workspace_prompts.words import (
    StepWords, in_run_order, persona_words, read_id, read_step_target, step_target_id, steps_with_words,
    with_step_words,
)

AUTO = "auto"
WORKSPACE_PLAYBOOK = "workspace"
AGENT_NOT_FOUND = "Agent not found in this workspace."
STEP_NOT_FOUND = "This Playbook has no such step in this workspace, or the step has no prompt."
NO_SUCH_KIND = "There is no such kind of prompt."


@dataclass(frozen=True)
class Target:
    """One of the workspace's prompts, as it is now: plain values, never a session's rows."""

    kind: str
    target_id: str
    workspace_id: Any
    name: str
    words: str
    agent_id: Optional[int] = None  # the agent whose persona it is
    playbook_id: Optional[int] = None  # the Playbook whose step it is
    playbook_name: str = ""
    is_auto: bool = False
    step: Optional[StepWords] = None
    steps: Tuple[Mapping[str, Any], ...] = ()  # the Playbook's steps in the order a run takes them
    place: int = 0  # the step's place among them

    @property
    def key(self) -> Dict[str, Any]:
        """The columns every row about this target carries."""
        return {"workspace_id": self.workspace_id, "target_kind": self.kind, "target_id": self.target_id,
                "agent_id": self.agent_id, "playbook_id": self.playbook_id}


def _row(query: Any, lock: bool) -> Any:
    """The query's row; with ``lock``, held for a change and read again, whatever the session had of it."""
    return (query.populate_existing().with_for_update(key_share=True) if lock else query).first()


def _agent(db: Session, workspace_id: Any, target_id: str, lock: bool) -> Optional[Agent]:
    auto = auto_row(db, workspace_id) if target_id == AUTO else None
    agent_id = auto.id if auto is not None else read_id(target_id)
    if agent_id is None:
        return None
    return _row(db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == workspace_id), lock)


def _persona_target(db: Session, workspace_id: Any, target_id: str, lock: bool) -> Target:
    agent = _agent(db, workspace_id, target_id, lock)
    if agent is None:
        raise PromptChangeRefused(NOT_FOUND, AGENT_NOT_FOUND)
    assigned = agent.persona.system_prompt if agent.persona is not None else None
    return Target(AGENT_PERSONA, str(agent.id), agent.workspace_id, agent.name,
                  persona_words(agent.use_custom_persona, agent.custom_persona_prompt, assigned), agent_id=agent.id,
                  is_auto=is_workspace_auto(agent))


def _playbook(db: Session, workspace_id: Any, playbook_id: int, lock: bool) -> Optional[WorkflowTemplate]:
    return _row(db.query(WorkflowTemplate).filter(
        WorkflowTemplate.id == playbook_id, WorkflowTemplate.workspace_id == workspace_id,
        WorkflowTemplate.owner_type == WORKSPACE_PLAYBOOK, WorkflowTemplate.is_system.isnot(True)), lock)


def _named_step(steps: Any, name: str) -> Optional[StepWords]:
    found = steps_with_words(steps)
    return next((step for step in found if step.key == name), None) or next(
        (step for step in found if step.step_id == name), None)


def _step_target(db: Session, workspace_id: Any, target_id: str, lock: bool) -> Target:
    playbook_id, name = read_step_target(target_id) or (None, "")
    playbook = _playbook(db, workspace_id, playbook_id, lock) if playbook_id is not None else None
    step = _named_step(playbook.steps, name) if playbook is not None else None
    if playbook is None or step is None:
        raise PromptChangeRefused(NOT_FOUND, STEP_NOT_FOUND)
    steps, place = in_run_order(playbook.steps, step.index)
    return Target(PLAYBOOK_STEP, step_target_id(playbook.id, step.key), playbook.workspace_id,
                  f"{playbook.name}, step {place + 1}", step.prompt, playbook_id=playbook.id,
                  playbook_name=playbook.name, step=step, steps=steps, place=place)


_FINDERS = {AGENT_PERSONA: _persona_target, PLAYBOOK_STEP: _step_target}


def find_target(db: Session, workspace_id: Any, kind: str, target_id: str, *, lock: bool = False) -> Target:
    """The prompt ``target_id`` of ``workspace_id``, its row held for a change when ``lock``; 404 when the
    workspace has none."""
    finder = _FINDERS.get(kind)
    if finder is None:
        raise PromptChangeRefused(NOT_FOUND, NO_SUCH_KIND)
    return finder(db, workspace_id, target_id, lock)


def _put_persona(db: Session, target: Target, words: str) -> None:
    agent = db.get(Agent, target.agent_id)
    spoken = bool(words.strip())
    agent.custom_persona_prompt = words if spoken else None
    agent.use_custom_persona = spoken
    if spoken:
        mark_soul_custom(agent)
    else:
        agent.persona_id = None


def _put_step(db: Session, target: Target, words: str) -> None:
    playbook = db.get(WorkflowTemplate, target.playbook_id)
    playbook.steps = with_step_words(playbook.steps, target.step.index, words)
    playbook.lock_version = int(playbook.lock_version or 1) + 1
    playbook.updated_at = datetime.now()


def put_in_place(db: Session, target: Target, words: str) -> None:
    """``words`` where the agent or the Playbook reads them. The caller holds the row (``find_target`` with
    ``lock``) and writes the version; nothing is committed here."""
    with applying(db):
        (_put_persona if target.kind == AGENT_PERSONA else _put_step)(db, target, words)


__all__ = ["AUTO", "Target", "find_target", "put_in_place"]
