"""The suggested model this release names for each provider (PRD-287 R12, US-205).

Automatos names one suggested model for each provider in each release; a system admin can change it
(``api/suggested_models.py``). This seed applies each of this release's names
(``core.llm.suggested_models.RELEASE_SUGGESTED_MODELS``, where each name's source is written down) through the
one rule that applies a release's name (``seed_one``): a provider's suggested model is set only where that
provider has none, or where the one it has is no longer active (its provider retired it, or a lock set it
inactive). It never replaces a suggested model that is still active, so an admin's choice stands. It marks
only a row the catalogue already holds, active and the install's own: it adds no catalogue row.

Under an install lock the lock's default model is its provider's suggested one, set by the lock's catalogue
sync (``bedrock_catalog``, ``own_server_lock``); the rows of every other provider are inactive there, so this
seed marks none of them.

The boot leader runs it after the lock's catalogue section (``core/seeds/leader_stage.py``), once for each
release's seeds (the leader stage's fingerprint). The caller commits.
"""
from __future__ import annotations

import logging
from typing import Dict

from sqlalchemy.orm import Session

from core.llm import suggested_models as suggested

logger = logging.getLogger(__name__)


def seed_suggested_models(db: Session) -> Dict[str, int]:
    """This release's suggested model for each provider it names; ``{"set", "kept", "not_in_catalogue"}``
    counted over ``RELEASE_SUGGESTED_MODELS``. The caller commits."""
    counts = {suggested.SET: 0, suggested.KEPT: 0, suggested.NOT_IN_CATALOGUE: 0}
    for provider, model_id in suggested.RELEASE_SUGGESTED_MODELS:
        outcome = suggested.seed_one(db, provider, model_id)
        counts = {**counts, outcome: counts[outcome] + 1}
        if outcome == suggested.NOT_IN_CATALOGUE:
            logger.info("Suggested model: %s names %s, which its catalogue does not hold active yet", provider, model_id)
    logger.info("Suggested models: %(set)d set, %(kept)d kept, %(not_in_catalogue)d not in the catalogue", counts)
    return counts


__all__ = ["seed_suggested_models"]
