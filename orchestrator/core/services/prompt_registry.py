"""The stored prompts' reader (PRD-294 §4.2, §4.4).

A call site asks ``live_prompt(slug)`` for the text it sends and gets it with the number of the
version that served it. The text is the prompt's live version in ``system_prompt_versions``, kept in
a per-process cache for ``PROMPT_CACHE_SECONDS``; a change made through the prompts routes clears its
slug at once in the process that made it (``clear_cache``).

When the store cannot be read, or holds no live version of the slug, the call site gets its
contract's ``default`` with version ``None``, and a warning naming the slug is logged. A slug with
no contract is not a stored prompt and raises ``KeyError``.

The text comes back unfilled: the call site fills it with
``core.services.prompt_contracts.fill_prompt``.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

from sqlalchemy.exc import SQLAlchemyError

from core.database.database import SessionLocal
from core.services.prompt_contracts import get_contract

logger = logging.getLogger(__name__)

# How long one process sends a prompt's text before it reads the store again.
PROMPT_CACHE_SECONDS = 60.0
LIVE_STATUS = "active"


@dataclass(frozen=True)
class LivePrompt:
    """The text a call site sends for ``slug`` and the stored version it came from.

    ``version`` is ``None`` when the text is the contract's default because the store gave none.
    """

    slug: str
    text: str
    version: Optional[int]


@dataclass(frozen=True)
class _Cached:
    prompt: LivePrompt
    read_at: float


class PromptRegistry:
    """Reads stored prompts' live versions, with a per-process cache of ``cache_seconds``."""

    def __init__(self, cache_seconds: float = PROMPT_CACHE_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._cache: Dict[str, _Cached] = {}

    def live(self, slug: str) -> LivePrompt:
        """The live text of ``slug`` and its version number, from the cache while it is fresh."""
        default = get_contract(slug).default
        now = self._clock()
        cached = self._cache.get(slug)
        if cached is not None and now - cached.read_at < self._cache_seconds:
            return cached.prompt
        prompt = _read_live(slug, default)
        self._cache = {**self._cache, slug: _Cached(prompt=prompt, read_at=now)}
        return prompt

    def clear_cache(self, slug: Optional[str] = None) -> None:
        """Forget one slug's text, or every slug's, so the next read goes to the store."""
        self._cache = {key: value for key, value in self._cache.items() if slug and key != slug}


def _read_live(slug: str, default: str) -> LivePrompt:
    """The stored live version of ``slug``; the contract's default, with a warning, when there is none."""
    try:
        stored = _load_live_version(slug)
    except SQLAlchemyError:
        logger.warning("Prompt %s: the store could not be read, so the code's default text is sent",
                       slug, exc_info=True)
        return LivePrompt(slug=slug, text=default, version=None)
    if stored is None:
        logger.warning("Prompt %s has no live version in the store, so the code's default text is sent", slug)
        return LivePrompt(slug=slug, text=default, version=None)
    text, version = stored
    return LivePrompt(slug=slug, text=text, version=version)


def _load_live_version(slug: str) -> Optional[Tuple[str, int]]:
    """The live version's text and number for an active prompt ``slug``, or None."""
    from core.models.system_prompts import SystemPrompt, SystemPromptVersion

    db = SessionLocal()
    try:
        row = (
            db.query(SystemPromptVersion.content, SystemPromptVersion.version_number)
            .join(SystemPrompt, SystemPromptVersion.prompt_id == SystemPrompt.id)
            .filter(
                SystemPrompt.slug == slug,
                SystemPrompt.is_active.is_(True),
                SystemPromptVersion.status == LIVE_STATUS,
            )
            .order_by(SystemPromptVersion.version_number.desc())
            .first()
        )
        return (row.content, row.version_number) if row else None
    finally:
        db.close()


# The process's one registry.
prompt_registry = PromptRegistry()


def live_prompt(slug: str) -> LivePrompt:
    """The text a call site sends for the stored prompt ``slug``, with the version that served it."""
    return prompt_registry.live(slug)
