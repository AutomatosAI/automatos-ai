"""The test cases of a workspace's own prompt (PRD-307 §4.3): list, add, edit, delete, and what a case gives.

A case names what the prompt's call is built from, all of it, so a test never sends a blank nobody noticed:

* **An agent's persona**: ``message``, the chat message the agent answers.
* **A Playbook step**: ``input``, what the run was given (its trigger's text, or what a person typed); after the
  first step ``previous_steps``, what the earlier steps answered; and every name the step's words read, the live
  ones' and the drafts' (``{input.<field>}``, ``{{name}}``, an earlier step's ``{output_key}``). A value may be
  empty; a name may not be missing.

Otherwise a case is a stored prompt's (``core.services.prompt_cases``): the same body, the same checks, one name per
prompt. There are no starter cases: a deleted case is gone.
"""
from __future__ import annotations

from datetime import datetime
from typing import FrozenSet, List, Tuple
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Query, Session

from core.models.system_prompts import VERSION_DRAFT, PromptCaseBody
from core.models.workspace_prompts import AGENT_PERSONA, WorkspacePromptTestCase, WorkspacePromptVersion, of_target
from core.services.playbook_placeholders import placeholder_names
from core.services.prompt_cases import CASE_NOT_FOUND, NAME_TAKEN, case_fields
from core.services.prompt_contracts.case_input import CHAT_INPUT, input_refusal
from core.services.prompt_versions import CONFLICT, NOT_FOUND, UNPROCESSABLE, PromptChangeRefused
from services.workspace_prompts.targets import Target
from services.workspace_prompts.versions import Prompt, found, versions_of

STEP_INPUT = "input"
PREVIOUS_STEPS = "previous_steps"
OUTPUT_KEY = "output_key"


def earlier_output_keys(target: Target) -> Tuple[str, ...]:
    """The names under which the steps before this one store their answers."""
    return tuple(str(step.get(OUTPUT_KEY) or f"step_{step.get('order', place + 1)}")
                 for place, step in enumerate(target.steps[:target.place]))


def names_read(target: Target, words: str) -> FrozenSet[str]:
    """Every name a case must give for ``words`` to become the target's call."""
    if target.kind == AGENT_PERSONA:
        return CHAT_INPUT
    always = {STEP_INPUT, PREVIOUS_STEPS} if target.place else {STEP_INPUT}
    return placeholder_names(words, earlier_output_keys(target)) | always


def case_keys(db: Session, target: Target) -> FrozenSet[str]:
    """What a case of the target gives: the names read by the words in use and by every draft."""
    drafts = versions_of(db, target).filter(WorkspacePromptVersion.status == VERSION_DRAFT).all()
    return frozenset().union(*(names_read(target, words) for words in (target.words, *(d.content for d in drafts))))


def cases_of(db: Session, target: Target) -> Query:
    """The target's cases, oldest first."""
    return (db.query(WorkspacePromptTestCase)
            .filter(*of_target(WorkspacePromptTestCase, target.workspace_id, target.kind, target.target_id))
            .order_by(WorkspacePromptTestCase.created_at, WorkspacePromptTestCase.name))


def list_cases(db: Session, prompt: Prompt) -> List[WorkspacePromptTestCase]:
    """The prompt's cases, oldest first."""
    return cases_of(db, found(db, prompt)).all()


def _find(db: Session, target: Target, case_id: UUID) -> WorkspacePromptTestCase:
    case = cases_of(db, target).filter(WorkspacePromptTestCase.id == case_id).first()
    if case is None:
        raise PromptChangeRefused(NOT_FOUND, CASE_NOT_FOUND)
    return case


def _checked(db: Session, target: Target, body: PromptCaseBody) -> None:
    refusal = input_refusal(case_keys(db, target), body.input)
    if refusal is not None:
        raise PromptChangeRefused(UNPROCESSABLE, refusal)


def _committed(db: Session, case: WorkspacePromptTestCase) -> WorkspacePromptTestCase:
    try:
        db.commit()
    except IntegrityError as clash:
        db.rollback()
        raise PromptChangeRefused(CONFLICT, NAME_TAKEN) from clash
    db.refresh(case)
    return case


def add_case(db: Session, prompt: Prompt, body: PromptCaseBody, user_id: int | None) -> WorkspacePromptTestCase:
    """A new case, refused when it does not give exactly what the prompt reads."""
    target = found(db, prompt)
    _checked(db, target, body)
    case = WorkspacePromptTestCase(**target.key, created_by=user_id, **case_fields(body))
    db.add(case)
    return _committed(db, case)


def edit_case(db: Session, prompt: Prompt, case_id: UUID, body: PromptCaseBody) -> WorkspacePromptTestCase:
    """The case replaced by ``body``; who made it stays."""
    target = found(db, prompt)
    case = _find(db, target, case_id)
    _checked(db, target, body)
    for name, value in {**case_fields(body), "updated_at": datetime.utcnow()}.items():
        setattr(case, name, value)
    return _committed(db, case)


def delete_case(db: Session, prompt: Prompt, case_id: UUID) -> None:
    """Delete a case. The runs that ran it keep their results."""
    db.delete(_find(db, found(db, prompt), case_id))
    db.commit()


__all__ = [
    "PREVIOUS_STEPS", "STEP_INPUT", "add_case", "case_keys", "cases_of", "delete_case", "earlier_output_keys",
    "edit_case", "list_cases", "names_read",
]
