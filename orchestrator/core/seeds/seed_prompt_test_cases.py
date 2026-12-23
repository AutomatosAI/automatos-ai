"""The stored prompts' starter test cases, seeded insert-if-absent (PRD-294 §4.5, US-201).

Run by the boot leader's "System prompts" stage, after ``seed_system_prompts`` (``core/seeds/leader_stage.py``),
from ``STARTER_CASES`` (``core/seeds/prompt_test_cases/``). Each run, for each starter case:

* writes it when its prompt has no case seeded under its name (``seeded_as``), with ``seeded_as`` set to
  that name and no author (``created_by`` NULL: the seed);
* never rewrites a case: one a person edited, renamed or deleted is left as it is. A deleted starter
  case is kept, marked deleted (``core/services/prompt_cases.py``), so it is never written again;
* skips, with a warning, a slug that has no stored prompt, a case whose name another case of the prompt
  already holds, a case with no check, and a case whose input does not name exactly the keys the prompt
  takes (``case_input_refusal``, the rule the case routes apply).

A second run changes nothing.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.models.system_prompts import SystemPrompt, SystemPromptTestCase, has_a_check
from core.seeds.prompt_test_cases.table import STARTER_CASES
from core.seeds.prompt_test_cases.case import StarterCase
from core.services.prompt_contracts.case_input import case_input_refusal

logger = logging.getLogger(__name__)

Starters = Mapping[str, Tuple[StarterCase, ...]]


@dataclass(frozen=True)
class CaseSeedResult:
    """What one run of the seed wrote and skipped."""

    created: int = 0
    skipped: int = 0


def _refusal(slug: str, case: StarterCase, names_in_use: frozenset) -> Optional[str]:
    """Why ``case`` is not written for ``slug``; None when it is."""
    if case.name in names_in_use:
        return "another case of the prompt has that name"
    if not has_a_check(list(case.must_contain), list(case.must_not_contain), case.expectation):
        return "it has no check"
    return case_input_refusal(slug, case.input)


def _seed_prompt(db: Session, prompt: SystemPrompt, cases: Tuple[StarterCase, ...]) -> CaseSeedResult:
    rows = db.query(SystemPromptTestCase).filter(SystemPromptTestCase.prompt_id == prompt.id).all()
    seeded = frozenset(row.seeded_as for row in rows if row.seeded_as is not None)
    in_use = frozenset(row.name for row in rows if row.deleted_at is None)
    created = skipped = 0
    for case in (case for case in cases if case.name not in seeded):
        refusal = _refusal(prompt.slug, case, in_use)
        if refusal is not None:
            logger.warning("Starter test case %r of prompt %s not seeded: %s", case.name, prompt.slug, refusal)
            skipped += 1
            continue
        db.add(SystemPromptTestCase(
            prompt_id=prompt.id, name=case.name, input=dict(case.input), must_contain=list(case.must_contain),
            must_not_contain=list(case.must_not_contain), expectation=case.expectation, seeded_as=case.name,
            created_by=None))
        in_use = in_use | {case.name}
        created += 1
    return CaseSeedResult(created=created, skipped=skipped)


def seed_prompt_test_cases(db: Session, starters: Optional[Starters] = None) -> CaseSeedResult:
    """Write the starter cases each stored prompt does not have yet; commit when any was written."""
    table = STARTER_CASES if starters is None else starters
    prompts = {p.slug: p for p in db.query(SystemPrompt).filter(SystemPrompt.slug.in_(sorted(table))).all()}
    missing = sorted(set(table) - set(prompts))
    for slug in missing:
        logger.warning("Starter test cases for %s not seeded: no stored prompt has that slug", slug)
    results = [_seed_prompt(db, prompts[slug], table[slug]) for slug in sorted(prompts)]
    result = CaseSeedResult(created=sum(r.created for r in results),
                            skipped=sum(r.skipped for r in results) + sum(len(table[slug]) for slug in missing))
    if result.created:
        db.commit()
        logger.info("Prompt test cases seeded: %d created, %d skipped", result.created, result.skipped)
    return result


__all__ = ["CaseSeedResult", "seed_prompt_test_cases"]
