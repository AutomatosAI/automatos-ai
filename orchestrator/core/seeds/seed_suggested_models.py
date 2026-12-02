"""The suggested model this release names for each provider (PRD-287 R12, US-205).

Automatos names one suggested model for each provider in each release; a system admin can change it
(``api/suggested_models.py``). This seed sets a provider's suggested model only where that provider has
none, or where the one it has is no longer active (its provider retired it, or a lock set it inactive). It
never replaces a suggested model that is still active, so an admin's choice stands. It marks only a row the
catalogue already holds, active and the install's own: it adds no catalogue row.

Each name below comes from what the repository already named as a provider's starter or default model,
never a new pick:

* Anthropic: the platform's default route (``core/llm/defaults.py``: ``DEFAULT_LLM_PROVIDER``,
  ``DEFAULT_LLM_MODEL``), whose row ``seed_claude_list_prices`` seeds.
* OpenAI and Google: the one starter of each that the first catalogue seed marked ``is_default``
  (``alembic/versions/20260214_seed_llm_models.py``).
* OpenRouter: the default model the install itself sends through OpenRouter: the cross-model verifier's
  default (``core/llm/defaults.py``: ``VERIFIER_FALLBACK_MODEL``, an OpenRouter id), which is also the
  default of web search's OpenRouter model.

The other providers get none from this seed. Under an install lock the lock's default model is its
provider's suggested one, set by the lock's catalogue sync (``bedrock_catalog``, ``own_server_lock``); the
rows of every other provider are inactive there, so this seed marks none of them.

The boot leader runs it after the lock's catalogue section (``core/seeds/leader_stage.py``), once for each
release's seeds (the leader stage's fingerprint). The caller commits.
"""
from __future__ import annotations

import logging
from typing import Dict, Tuple

from sqlalchemy.orm import Session

from core.llm.defaults import DEFAULT_LLM_MODEL, DEFAULT_LLM_PROVIDER, VERIFIER_FALLBACK_MODEL
from core.llm.suggested_models import active_install_row, mark_suggested, suggested_row

logger = logging.getLogger(__name__)

# (serving provider, model id): this release's suggested model for each provider it names.
RELEASE_SUGGESTED_MODELS: Tuple[Tuple[str, str], ...] = (
    (DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL),
    ("openai", "gpt-4o-mini"),
    ("google", "gemini-2.0-flash"),
    ("openrouter", VERIFIER_FALLBACK_MODEL),
)

SET = "set"                  # the provider had none, or an inactive one: this release's model is marked
KEPT = "kept"                # the provider's suggested model is active: left as it is
NOT_IN_CATALOGUE = "not_in_catalogue"  # the named model has no active row of the install yet: nothing marked


def seed_one(db: Session, provider: str, model_id: str) -> str:
    """Mark ``model_id`` as ``provider``'s suggested model where the provider has no active one. Returns
    ``SET``, ``KEPT`` or ``NOT_IN_CATALOGUE``. Flushes, commits nothing."""
    if suggested_row(db, provider, active_only=True) is not None:
        return KEPT
    row = active_install_row(db, provider, model_id)
    if row is None:
        return NOT_IN_CATALOGUE
    mark_suggested(db, row)
    return SET


def seed_suggested_models(db: Session) -> Dict[str, int]:
    """This release's suggested model for each provider it names; ``{"set", "kept", "not_in_catalogue"}``
    counted over ``RELEASE_SUGGESTED_MODELS``. The caller commits."""
    counts = {SET: 0, KEPT: 0, NOT_IN_CATALOGUE: 0}
    for provider, model_id in RELEASE_SUGGESTED_MODELS:
        outcome = seed_one(db, provider, model_id)
        counts = {**counts, outcome: counts[outcome] + 1}
        if outcome == NOT_IN_CATALOGUE:
            logger.info("Suggested model: %s names %s, which its catalogue does not hold active yet", provider, model_id)
    logger.info("Suggested models: %(set)d set, %(kept)d kept, %(not_in_catalogue)d not in the catalogue", counts)
    return counts


__all__ = ["KEPT", "NOT_IN_CATALOGUE", "RELEASE_SUGGESTED_MODELS", "SET", "seed_one", "seed_suggested_models"]
