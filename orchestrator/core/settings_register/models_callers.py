"""PRD-293 §4.8, D30 and US-413: the model settings three callers read for themselves, in Models' Advanced card.

Memory distilling, the blog cover image and a Mission task's verifier each read their own model (and
the first two a provider, PRD-285 US-202) from ``config.py``: the row, then the environment variable,
then the caller's default. No seed wrote them before US-413; each is now seeded empty, which its
reader treats as no row, so the environment and the caller's default apply as they did. A stored
value wins over the environment, as it always has: these keys read the row first, not in the order of
§4.6, so none names an environment twin (``SettingEntry.env``); the help says which variable applies.

Under an install's model lock the seed writes a new row of these empty too (every lock allows empty);
``core/seeds/install_policy_seed.reconcile_caller_settings`` keeps reconciling a stored value the lock
refuses, as before.
"""
from __future__ import annotations

from core.settings_register.entry import OPERATOR, SettingEntry, seed_fields

SECTION = "models"

_CONFIG = "orchestrator/config.py"
_EMPTY = ""


def _caller(category: str, key: str, label: str, description: str, help: str) -> SettingEntry:
    return SettingEntry(
        category=category, key=key, section=SECTION, label=label, changed_by=OPERATOR, readers=(_CONFIG,),
        default=_EMPTY, advanced=True, help=help, seed=seed_fields("string", description),
    )


_MEMORY = (
    _caller(
        "memory", "distill_model", "Model that writes memories",
        "The model that distils each chat turn into long-term memories. Empty: MEMORY_DISTILL_MODEL, else "
        "the System model.",
        "The model that distils each chat turn into long-term memories; empty uses MEMORY_DISTILL_MODEL, "
        "else the System model.",
    ),
    _caller(
        "memory", "distill_provider", "Provider for the memory model",
        "The provider memory distilling runs on. Empty: MEMORY_DISTILL_PROVIDER, else worked out from the "
        "model's name (a name alone never selects your own model server).",
        "The provider the memory model runs on; empty uses MEMORY_DISTILL_PROVIDER, else works it out from "
        "the model's name.",
    ),
)

_BLOG_COVER = (
    _caller(
        "content_creation", "blog_cover_model", "Model for blog cover images",
        "The image model blog cover images are made with. Empty: BLOG_COVER_MODEL, else the default image "
        "model.",
        "The image model blog cover images are made with; empty uses BLOG_COVER_MODEL, else the default "
        "image model.",
    ),
    _caller(
        "content_creation", "blog_cover_provider", "Provider for blog cover images",
        "The provider blog cover images are made on. Empty: BLOG_COVER_PROVIDER, else openrouter. Your own "
        "model server makes no images.",
        "The provider blog cover images are made on; empty uses BLOG_COVER_PROVIDER, else openrouter.",
    ),
)

_VERIFIER = (
    _caller(
        "coordination", "verifier_model_mapping", "Which model checks a Mission task",
        "The model that checks a Mission task's result, by the family or tier of the model that did the "
        "task: family=model pairs, separated by commas. Empty: COORDINATOR_VERIFIER_MODEL_MAPPING, else the "
        "System model vendor's mapping.",
        "The model that checks a Mission task's result, by the model family that did it (family=model, "
        "comma-separated); empty uses COORDINATOR_VERIFIER_MODEL_MAPPING, else the System model vendor's.",
    ),
    _caller(
        "coordination", "verifier_fallback_model", "Model that checks a task no mapping covers",
        "The model that checks a Mission task's result when the mapping names none for it. Empty: "
        "COORDINATOR_VERIFIER_FALLBACK_MODEL, else the System model vendor's.",
        "The model that checks a Mission task's result when the mapping names none for it; empty uses "
        "COORDINATOR_VERIFIER_FALLBACK_MODEL, else the System model vendor's.",
    ),
)

CALLER_ENTRIES: tuple[SettingEntry, ...] = (*_MEMORY, *_BLOG_COVER, *_VERIFIER)

__all__ = ["CALLER_ENTRIES"]
