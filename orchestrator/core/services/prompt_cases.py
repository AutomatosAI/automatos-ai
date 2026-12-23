"""A stored prompt's test cases (PRD-294 §4.5): list, add, edit and delete.

* A case's input names exactly the keys the prompt takes (``case_input_keys``: ``message`` for a section
  of Auto's prompt; else the contract's placeholders and its call site's own inputs). A key outside them,
  or one left out, is refused with one sentence naming the keys it takes (``case_input_refusal``), and
  nothing is stored: the runner rebuilds the call from every one of them. Sizes and "at least one check"
  are the body's (``PromptCaseBody``).
* A name is unique among the prompt's cases; a clash is refused, changing nothing.
* **Starter cases** (written by ``core/seeds/seed_prompt_test_cases.py``, ``seeded_as`` set) can be
  edited and deleted like any other. Editing keeps ``seeded_as``, so the seed, which never rewrites a
  case, leaves the edit as it is, renamed or not.
* **Deleting.** A case a person added is deleted. A starter case is marked deleted (``deleted_at``) and
  kept, hidden from every reader: the seed finds its ``seeded_as`` and does not write it again, so a
  deleted starter case stays deleted on every later boot. To have it back, add it again by hand.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Query, Session

from core.models.system_prompts import PromptCaseBody, SystemPromptTestCase
from core.services.prompt_contracts.case_input import case_input_refusal
from core.services.prompt_versions import (
    CONFLICT,
    NOT_FOUND,
    UNPROCESSABLE,
    PromptChangeRefused,
    find_prompt,
)

CASE_NOT_FOUND = "Test case not found."
NAME_TAKEN = "Another test case of this prompt has that name."


def _cases(db: Session, prompt_id: UUID) -> Query:
    """The prompt's cases a reader sees: never a deleted starter case."""
    return db.query(SystemPromptTestCase).filter(SystemPromptTestCase.prompt_id == prompt_id,
                                                 SystemPromptTestCase.deleted_at.is_(None))


def case_fields(body: PromptCaseBody) -> Dict[str, object]:
    """The columns a body writes on a case, a stored prompt's or a workspace's own (PRD-307 §4.3)."""
    return {
        "name": body.name,
        "input": dict(body.input),
        "must_contain": list(body.must_contain),
        "must_not_contain": list(body.must_not_contain),
        "expectation": body.expectation,
    }


def _checked_input(db: Session, prompt_id: UUID, body: PromptCaseBody) -> None:
    refusal = case_input_refusal(find_prompt(db, prompt_id).slug, body.input)
    if refusal is not None:
        raise PromptChangeRefused(UNPROCESSABLE, refusal)


def _committed(db: Session, case: SystemPromptTestCase) -> SystemPromptTestCase:
    try:
        db.commit()
    except IntegrityError as clash:
        db.rollback()
        raise PromptChangeRefused(CONFLICT, NAME_TAKEN) from clash
    db.refresh(case)
    return case


def list_cases(db: Session, prompt_id: UUID) -> List[SystemPromptTestCase]:
    """The prompt's cases, oldest first; 404 when there is no such prompt."""
    find_prompt(db, prompt_id)
    return _cases(db, prompt_id).order_by(SystemPromptTestCase.created_at, SystemPromptTestCase.name).all()


def find_case(db: Session, prompt_id: UUID, case_id: UUID) -> SystemPromptTestCase:
    """Case ``case_id`` of prompt ``prompt_id``; 404 when it is not one of its cases, or was deleted."""
    case = _cases(db, prompt_id).filter(SystemPromptTestCase.id == case_id).first()
    if case is None:
        raise PromptChangeRefused(NOT_FOUND, CASE_NOT_FOUND)
    return case


def add_case(db: Session, prompt_id: UUID, body: PromptCaseBody, user_id: int) -> SystemPromptTestCase:
    """A new case of the prompt, made by ``user_id``; refused when its input does not fit the prompt."""
    _checked_input(db, prompt_id, body)
    case = SystemPromptTestCase(prompt_id=prompt_id, created_by=user_id, **case_fields(body))
    db.add(case)
    return _committed(db, case)


def edit_case(db: Session, prompt_id: UUID, case_id: UUID, body: PromptCaseBody) -> SystemPromptTestCase:
    """The case replaced by ``body``; who made it, and ``seeded_as``, stay."""
    case = find_case(db, prompt_id, case_id)
    _checked_input(db, prompt_id, body)
    for name, value in {**case_fields(body), "updated_at": datetime.utcnow()}.items():
        setattr(case, name, value)
    return _committed(db, case)


def delete_case(db: Session, prompt_id: UUID, case_id: UUID) -> None:
    """Delete a case: a starter case is marked deleted and kept, so the seed never writes it again."""
    case = find_case(db, prompt_id, case_id)
    if case.seeded_as is None:
        db.delete(case)
    else:
        case.deleted_at = datetime.utcnow()
    db.commit()


__all__ = ["CASE_NOT_FOUND", "NAME_TAKEN", "add_case", "case_fields", "delete_case", "edit_case", "find_case", "list_cases"]
