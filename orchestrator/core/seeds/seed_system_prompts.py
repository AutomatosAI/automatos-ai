"""The stored prompts, seeded from their contracts (PRD-294 §4.2, US-105).

Run by the boot leader's "System prompts" stage (``core/seeds/leader_stage.py``). Each run:

* writes a contract's prompt row and its version 1, live, from the contract's ``default`` when its
  slug is absent;
* keeps the row's display name, category, description and placeholder list in step with the
  contract. The text a person saved is never touched;
* gives each of the seven kept slugs, once, the contract's ``default`` as a new live version with
  ``KEPT_RESET_REASON``, by the system; the versions before it stay, archived;
* deletes the rows of the eight retired slugs, with their versions.

A second run changes nothing: a slug seeded here carries ``SEEDED_NOTE`` on its version 1, and a
kept slug reset here carries ``KEPT_RESET_REASON``, so neither is reset again.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.system_prompts import CHANGE_RESET, SystemPrompt, SystemPromptChange, SystemPromptVersion
from core.services.prompt_contracts.contract import PromptContract
from core.services.prompt_contracts.registry import CONTRACTS

logger = logging.getLogger(__name__)

SYSTEM_AUTHOR = "system"
LIVE = "active"
ARCHIVED = "archived"
SEEDED_NOTE = "Seeded from the text the code sends"
KEPT_RESET_REASON = "The code now reads this prompt: reset to the text it sends"
# The type each placeholder is listed with: every value is filled in as text.
PLACEHOLDER_TYPE = "str"

# Seeded before the contracts; their stored text was never what the code sent (PRD-294 §4.2).
KEPT_SLUGS = frozenset({
    "chatbot-friendly", "chatbot-professional", "chatbot-technical",
    "routing-classifier", "complexity-analyzer", "task-decomposer", "quality-assessor",
})
# Seeded before the contracts with no call site; removed with their versions.
RETIRED_SLUGS = frozenset({
    "agent-selector", "master-orchestrator", "memory-injection", "nl2sql-generator",
    "persona-executive-assistant", "persona-data-analyst", "persona-code-reviewer", "persona-creative-writer",
})


@dataclass(frozen=True)
class PromptSeedResult:
    """What one run of the seed changed."""

    created: int = 0
    updated: int = 0
    reset: int = 0
    removed: int = 0

    @property
    def changed(self) -> bool:
        return any((self.created, self.updated, self.reset, self.removed))


def placeholder_list(contract: PromptContract) -> Dict[str, str]:
    """The ``variables`` a prompt row lists: each name the code fills in."""
    return {name: PLACEHOLDER_TYPE for name in sorted(contract.placeholders)}


def _contract_fields(contract: PromptContract) -> Dict[str, object]:
    return {
        "display_name": contract.display_name,
        "category": contract.category,
        "description": contract.used_by,
        "variables": placeholder_list(contract),
    }


def _create(db: Session, contract: PromptContract) -> None:
    prompt = SystemPrompt(slug=contract.slug, is_active=True, **_contract_fields(contract))
    db.add(prompt)
    db.flush()
    db.add(SystemPromptVersion(prompt_id=prompt.id, version_number=1, content=contract.default,
                               change_note=SEEDED_NOTE, status=LIVE, created_by=SYSTEM_AUTHOR))


def _keep_in_step(prompt: SystemPrompt, contract: PromptContract) -> bool:
    """Set the row's described fields to the contract's; True when one differed."""
    wanted = _contract_fields(contract)
    stale = {name: value for name, value in wanted.items() if getattr(prompt, name) != value}
    for name, value in stale.items():
        setattr(prompt, name, value)
    return bool(stale)


def _needs_reset(db: Session, prompt: SystemPrompt) -> bool:
    """A kept slug not yet reset: none of its versions was seeded or reset from the contract."""
    marked = (
        db.query(SystemPromptVersion.id)
        .filter(SystemPromptVersion.prompt_id == prompt.id,
                SystemPromptVersion.change_note.in_((SEEDED_NOTE, KEPT_RESET_REASON)))
        .first()
    )
    return marked is None


def _reset_to_default(db: Session, prompt: SystemPrompt, contract: PromptContract) -> None:
    """The contract's default as the prompt's new live version; the live one before it is archived.

    The change goes in the prompt's record too, made by the system, so its history shows why the text moved.
    """
    versions = db.query(SystemPromptVersion).filter(SystemPromptVersion.prompt_id == prompt.id)
    highest = versions.with_entities(func.max(SystemPromptVersion.version_number)).scalar()
    live_before = (versions.filter(SystemPromptVersion.status == LIVE)
                   .with_entities(func.max(SystemPromptVersion.version_number)).scalar())
    versions.filter(SystemPromptVersion.status == LIVE).update(
        {SystemPromptVersion.status: ARCHIVED}, synchronize_session=False)
    number = (highest or 0) + 1
    db.add(SystemPromptVersion(prompt_id=prompt.id, version_number=number, content=contract.default,
                               change_note=KEPT_RESET_REASON, status=LIVE, created_by=SYSTEM_AUTHOR))
    db.add(SystemPromptChange(prompt_id=prompt.id, to_version=number, from_version=live_before,
                              action=CHANGE_RESET, reason=KEPT_RESET_REASON, made_by=None))


def _seed_one(db: Session, contract: PromptContract, prompt: Optional[SystemPrompt]) -> PromptSeedResult:
    if prompt is None:
        _create(db, contract)
        return PromptSeedResult(created=1)
    updated = int(_keep_in_step(prompt, contract))
    if contract.slug in KEPT_SLUGS and _needs_reset(db, prompt):
        _reset_to_default(db, prompt, contract)
        return PromptSeedResult(updated=updated, reset=1)
    return PromptSeedResult(updated=updated)


def _remove_retired(db: Session) -> int:
    """Delete the retired slugs' rows; their versions go with them. None present: nothing to do."""
    retired = db.query(SystemPrompt).filter(SystemPrompt.slug.in_(sorted(RETIRED_SLUGS))).all()
    for prompt in retired:
        db.delete(prompt)
    return len(retired)


def _sum(results: Iterable[PromptSeedResult]) -> PromptSeedResult:
    rows = tuple(results)
    return PromptSeedResult(
        created=sum(r.created for r in rows), updated=sum(r.updated for r in rows),
        reset=sum(r.reset for r in rows), removed=sum(r.removed for r in rows),
    )


def seed_system_prompts(db: Session) -> PromptSeedResult:
    """Bring the stored prompts in step with the contracts; commit when anything changed."""
    existing = {
        prompt.slug: prompt
        for prompt in db.query(SystemPrompt).filter(SystemPrompt.slug.in_(sorted(CONTRACTS))).all()
    }
    results = [_seed_one(db, contract, existing.get(slug)) for slug, contract in CONTRACTS.items()]
    result = _sum([*results, PromptSeedResult(removed=_remove_retired(db))])
    if result.changed:
        db.commit()
        logger.info("System prompts seeded: %d created, %d updated, %d reset to the code's text, %d removed",
                    result.created, result.updated, result.reset, result.removed)
    return result
