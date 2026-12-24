"""The stored prompts' reader (PRD-294 §4.2, §4.4).

A call site asks ``live_prompt(slug)`` for the text it sends and gets it with the number of the
version that served it. The text is the prompt's live version in ``system_prompt_versions``, kept in
a per-process cache for ``PROMPT_CACHE_SECONDS``; a change made through the prompts routes clears its
slug at once in the process that made it (``clear_cache``), and every other process reads it again
within the cache's life. A read in flight when the cache is cleared does not write its (older) text into
the cache (a generation count, ``PromptRegistry``).

When the store cannot be read, or holds no live version of the slug, the call site gets its
contract's ``default`` with version ``None``, and a warning naming the slug is logged. A slug with
no contract is not a stored prompt and raises ``KeyError``.

The text comes back unfilled: the call site fills it with
``core.services.prompt_contracts.fill_prompt``.

**Which version served a call** (§4.4). Every read is noted, slug and version, in the reads of the
scope it was made in (``PromptReads``, held in a context variable). The model call that follows
takes them (``take_prompt_versions``, in ``LLMManager``'s usage write) and its ``llm_usage`` row
carries them as ``prompt_versions``; the next call starts empty. One ``PromptReads`` is shared by
every context copied from the scope that made it, so a read in a gathered task or a worker thread
(``asyncio.to_thread``) reaches a model call made back on the caller's task, when the scope was made
above both (``collect_prompt_reads``). With no scope in force, a read makes one in its own context,
which reaches a model call made in that same context only.

**Read off the event loop, then built on it.** An async path whose prompt is built by synchronous code reads
the slugs it uses in a worker thread first (``prompts_read_off_loop``): for the block, ``live_prompt`` answers
each from that read, so the build makes no store read on the event loop. A path that already reads in a worker
thread, or a plain ``def`` route, needs nothing.

**A given text for one build** (§4.5). A prompt test builds a call with a draft in place of the live
text: ``given_prompt_text(slug, text)`` makes ``live_prompt(slug)`` answer ``text`` (version ``None``)
for the block, in the context that entered it and the tasks and worker threads started from it. It is a
context variable, set for the block and reset when it ends: the cache never holds the given text, no read
is noted for it, and a chat turn or another test, each in a context of its own, never sees it.
"""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import AsyncIterator, Callable, Iterable, Iterator, Mapping, Optional, Sequence, Tuple

from sqlalchemy.exc import SQLAlchemyError

from core.database.database import SessionLocal
from core.services.prompt_contracts import get_contract

logger = logging.getLogger(__name__)

# How long one process sends a prompt's text before it reads the store again (PRD-294 D8).
PROMPT_CACHE_SECONDS = 5.0
LIVE_STATUS = "active"

NO_READS: Mapping[str, Optional[int]] = MappingProxyType({})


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


NO_CACHE: Mapping[str, _Cached] = MappingProxyType({})


class PromptReads:
    """The stored prompts read in one scope since its last model call: slug to version (None: the default).

    Shared by reference by every context copied from the scope that holds it, so a read in a gathered
    task or a worker thread is seen by the model call that follows. Each change replaces the mapping
    under a lock; ``take`` hands the reads over and starts the scope empty again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._versions: Mapping[str, Optional[int]] = NO_READS

    def note(self, slug: str, version: Optional[int]) -> None:
        """Record that ``slug`` was read at ``version``."""
        with self._lock:
            self._versions = MappingProxyType({**self._versions, slug: version})

    def take(self) -> Mapping[str, Optional[int]]:
        """The reads so far; the scope holds none after."""
        with self._lock:
            taken, self._versions = self._versions, NO_READS
        return taken


_reads_var: ContextVar[Optional[PromptReads]] = ContextVar("prompt_reads", default=None)


def _reads_in_scope() -> PromptReads:
    """The reads of the scope in force; with none, a new one for this context."""
    reads = _reads_var.get()
    if reads is None:
        reads = PromptReads()
        _reads_var.set(reads)
    return reads


@contextmanager
def collect_prompt_reads() -> Iterator[None]:
    """Make the block a scope whose reads every task and thread started inside it share.

    Inside a scope already in force it changes nothing, so a read in the outer scope still reaches a
    model call made in an inner one.
    """
    if _reads_var.get() is not None:
        yield
        return
    token = _reads_var.set(PromptReads())
    try:
        yield
    finally:
        try:
            _reads_var.reset(token)
        except ValueError:
            # Closed from another task (an async generator's scope): its token is not this context's.
            _reads_var.set(None)


def take_prompt_versions() -> Mapping[str, Optional[int]]:
    """The stored prompts read in this scope since the last model call, by slug; the scope is emptied."""
    reads = _reads_var.get()
    return reads.take() if reads is not None else NO_READS


class PromptRegistry:
    """Reads stored prompts' live versions, with a per-process cache of ``cache_seconds``.

    **A read in flight never caches stale text.** ``clear_cache`` moves a generation count; a read notes the
    generation when it starts and writes its result to the cache only if the count has not moved. A read that
    went to the store before a change committed, and returns after the change cleared the cache, still answers
    its own caller, but leaves the cache empty, so the next read goes to the store. The lock guards only the
    count and the swap of the cache's mapping; the store is never read under it.
    """

    def __init__(self, cache_seconds: float = PROMPT_CACHE_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._generation = 0
        self._cache: Mapping[str, _Cached] = NO_CACHE

    def live(self, slug: str) -> LivePrompt:
        """The live text of ``slug`` and its version number, from the cache while it is fresh."""
        prompt = self._fresh_or_read(slug)
        _reads_in_scope().note(prompt.slug, prompt.version)
        return prompt

    def _fresh_or_read(self, slug: str) -> LivePrompt:
        default = get_contract(slug).default
        now = self._clock()
        with self._lock:
            cached, generation = self._cache.get(slug), self._generation
        if cached is not None and now - cached.read_at < self._cache_seconds:
            return cached.prompt
        prompt = _read_live(slug, default)
        with self._lock:
            if self._generation == generation:
                self._cache = MappingProxyType({**self._cache, slug: _Cached(prompt=prompt, read_at=now)})
        return prompt

    def live_many(self, slugs: Iterable[str]) -> Mapping[str, LivePrompt]:
        """``live`` for several slugs at once: those the cache cannot answer are read in one query."""
        defaults = {slug: get_contract(slug).default for slug in slugs}
        now = self._clock()
        with self._lock:
            cache, generation = self._cache, self._generation
        fresh = {slug: cache[slug].prompt for slug in defaults
                 if slug in cache and now - cache[slug].read_at < self._cache_seconds}
        read = _read_live_many({slug: default for slug, default in defaults.items() if slug not in fresh})
        with self._lock:
            if self._generation == generation:
                self._cache = MappingProxyType(
                    {**self._cache, **{slug: _Cached(prompt=prompt, read_at=now) for slug, prompt in read.items()}})
        found = {**fresh, **read}
        for prompt in found.values():
            _reads_in_scope().note(prompt.slug, prompt.version)
        return MappingProxyType({slug: found[slug] for slug in defaults})

    def clear_cache(self, slug: Optional[str] = None) -> None:
        """Forget one slug's text, or every slug's, so the next read goes to the store; a read in flight
        started before this does not write its text to the cache."""
        with self._lock:
            self._generation += 1
            self._cache = MappingProxyType(
                {key: value for key, value in self._cache.items() if slug and key != slug})


def _read_live(slug: str, default: str) -> LivePrompt:
    """The stored live version of ``slug``; the contract's default, with a warning, when there is none."""
    try:
        stored = _load_live_version(slug)
    except SQLAlchemyError:
        _warn_store_unreadable((slug,))
        return LivePrompt(slug=slug, text=default, version=None)
    return _stored_or_default(slug, default, stored)


def _read_live_many(defaults: Mapping[str, str]) -> Mapping[str, LivePrompt]:
    """``_read_live`` for each slug of ``defaults`` (slug to its contract's default), in one query."""
    if not defaults:
        return {}
    try:
        stored = _load_live_versions(tuple(defaults))
    except SQLAlchemyError:
        _warn_store_unreadable(defaults)
        return {slug: LivePrompt(slug=slug, text=default, version=None) for slug, default in defaults.items()}
    return {slug: _stored_or_default(slug, default, stored.get(slug)) for slug, default in defaults.items()}


def _warn_store_unreadable(slugs: Iterable[str]) -> None:
    logger.warning("Prompt %s: the store could not be read, so the code's default text is sent",
                   ", ".join(slugs), exc_info=True)


def _stored_or_default(slug: str, default: str, stored: Optional[Tuple[str, int]]) -> LivePrompt:
    if stored is None:
        logger.warning("Prompt %s has no live version in the store, so the code's default text is sent", slug)
        return LivePrompt(slug=slug, text=default, version=None)
    text, version = stored
    return LivePrompt(slug=slug, text=text, version=version)


def _load_live_version(slug: str) -> Optional[Tuple[str, int]]:
    """The live version's text and number for an active prompt ``slug``, or None."""
    return _load_live_versions((slug,)).get(slug)


def _load_live_versions(slugs: Sequence[str]) -> Mapping[str, Tuple[str, int]]:
    """The live version's text and number of each active prompt in ``slugs``; one with none is left out."""
    from core.models.system_prompts import SystemPrompt, SystemPromptVersion

    db = SessionLocal()
    try:
        rows = (
            db.query(SystemPrompt.slug, SystemPromptVersion.content, SystemPromptVersion.version_number)
            .join(SystemPromptVersion, SystemPromptVersion.prompt_id == SystemPrompt.id)
            .filter(
                SystemPrompt.slug.in_(slugs),
                SystemPrompt.is_active.is_(True),
                SystemPromptVersion.status == LIVE_STATUS,
            )
            .order_by(SystemPromptVersion.version_number)  # the highest number is kept
            .all()
        )
        return {row.slug: (row.content, row.version_number) for row in rows}
    finally:
        db.close()


# The process's one registry.
prompt_registry = PromptRegistry()


NO_GIVEN_TEXTS: Mapping[str, str] = MappingProxyType({})
_given_texts_var: ContextVar[Mapping[str, str]] = ContextVar("given_prompt_texts", default=NO_GIVEN_TEXTS)


@contextmanager
def given_prompt_text(slug: str, text: str) -> Iterator[None]:
    """For the block, ``live_prompt(slug)`` answers ``text`` in this context and those copied from it.

    A slug with no contract raises ``KeyError``. The registry's cache and every other context are untouched.
    """
    get_contract(slug)
    token = _given_texts_var.set(MappingProxyType({**_given_texts_var.get(), slug: text}))
    try:
        yield
    finally:
        _given_texts_var.reset(token)


NO_PROMPTS_READ: Mapping[str, LivePrompt] = MappingProxyType({})
_read_prompts_var: ContextVar[Mapping[str, LivePrompt]] = ContextVar("prompts_read_off_loop",
                                                                     default=NO_PROMPTS_READ)


def read_prompts(slugs: Iterable[str]) -> Mapping[str, LivePrompt]:
    """Each slug's live prompt, read now: one store read for those the cache cannot answer, so call it off
    the event loop. A slug whose text this context already has (``live_prompt``) is answered from that."""
    wanted = tuple(slugs)
    held = {**_given_texts_var.get(), **_read_prompts_var.get()}
    read = prompt_registry.live_many(slug for slug in wanted if slug not in held)
    return MappingProxyType({slug: live_prompt(slug) if slug in held else read[slug] for slug in wanted})


@asynccontextmanager
async def prompts_read_off_loop(slugs: Iterable[str]) -> AsyncIterator[Mapping[str, LivePrompt]]:
    """Read ``slugs`` in a worker thread; for the block, ``live_prompt`` answers each from that read.

    The one way an async path that builds a prompt with synchronous code reads its stored prompts (AGENTS.md:
    no blocking work on the event loop): the build that follows on the event loop makes no store read, even when
    the cache's life ends, or a change clears it, between the read and the build. Each answer is noted as a read
    in the caller's scope, as a cache hit is. A slug with no contract raises ``KeyError`` from the read.
    """
    read = await asyncio.to_thread(read_prompts, tuple(slugs))
    token = _read_prompts_var.set(MappingProxyType({**_read_prompts_var.get(), **read}))
    try:
        yield read
    finally:
        _read_prompts_var.reset(token)


def live_prompt(slug: str) -> LivePrompt:
    """The text a call site sends for the stored prompt ``slug``, with the version that served it.

    Inside ``given_prompt_text(slug, ...)`` it is the given text, version ``None``, and no read is noted. Inside
    ``prompts_read_off_loop`` naming ``slug`` it is what that block read, with no store read.
    """
    given = _given_texts_var.get().get(slug)
    if given is not None:
        return LivePrompt(slug=slug, text=given, version=None)
    already = _read_prompts_var.get().get(slug)
    if already is not None:
        _reads_in_scope().note(already.slug, already.version)
        return already
    return prompt_registry.live(slug)
