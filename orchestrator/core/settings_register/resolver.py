"""Where an install-wide setting's value comes from: one order for every setting (PRD-293 §4.6, D24).

For a setting whose register entry names an environment twin (``SettingEntry.env``):

1. **Set here.** The row's ``set_at`` is not null: a person saved it on a screen or through Auto's settings
   tool. Its value wins.
2. **The environment.** The twin holds a value in the environment (``config.environment_sets``): the value the
   reader passes as ``env_value``.
3. **The default.** The row's stored value when it holds one (a seeded row carries its default as its value),
   else the reader's ``default``. A stored value on a row with no ``set_at`` is never applied over the
   environment.

The install's lock (``config.SETTINGS_ENVIRONMENT_LOCK``) makes every setting the environment sets read-only:
the environment's value applies, and a write or a reset is refused with ``LOCKED_MESSAGE``. A setting only the
environment sets (``changed_by == "environment"``) is locked whatever the lock says, and refused with
``ENVIRONMENT_ONLY_MESSAGE``.

A setting with no environment twin in the register keeps the read it has always had: the stored row, then the
reader's ``env_value``, then ``default``, read through ``core.llm.manager`` each time.

The rows of settings with a twin are read through an in-process cache of ``CACHE_SECONDS``. ``forget`` drops it:
every save and reset in this process calls it, so this process sees the change at once and every other within
``CACHE_SECONDS``, without a restart. A read that fails is logged once, with its traceback, and remembered for
``FAILED_READ_SECONDS``: meanwhile every read of that setting answers the environment or the default from
memory, without asking the database again and without another log line, so a database that is away is not
asked, and the log not written, once per caller. A ``strict`` read is never answered from a remembered failure:
it reads, and raises ``SettingReadFailed`` when that read fails. ``forget`` drops remembered failures too, and
whatever another module of this process holds that it made from these settings (``after_forget``).

A reader that must not read the database at all (one on the event loop) keeps its own copy of a row, read
elsewhere with ``read_row``, and asks ``value_of_row`` and ``source_of_stored`` with it: the same order, no read.

Three seams for tests: ``_entry_for`` (the register lookup), ``_session_scope`` (where a read gets its session)
and ``_clock`` (the time a remembered failure is measured with).
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, ContextManager, Dict, Iterator, List, Mapping, Optional, Tuple

from cachetools import TTLCache
from sqlalchemy.orm import Session

from config import config
from core.settings_register import SettingEntry, entry_for
from core.settings_register.running import running_value
from core.settings_register.shape import shape_refusal

logger = logging.getLogger(__name__)

SOURCE_DEFAULT = "default"
SOURCE_HERE = "here"
SOURCE_ENVIRONMENT = "environment"
# ``SettingEntry.changed_by`` of a setting no screen and no tool may change.
CHANGED_BY_ENVIRONMENT = "environment"

ENVIRONMENT_ONLY_MESSAGE = "Set by the environment."
LOCKED_MESSAGE = "Set by the environment. Locked for this install."
REFUSED_STATUS = 409  # a write or reset of a setting the environment holds
INVALID_VALUE_STATUS = 422  # a value a setting's check refuses

CACHE_SECONDS = 30
CACHE_ENTRIES = 1024
# How long a failed read of a setting's row is remembered: the fallback is answered from memory meanwhile.
FAILED_READ_SECONDS = 5.0
TRUE_WORDS = frozenset({"1", "true", "yes", "on"})


class SettingReadFailed(RuntimeError):
    """A strict read (``setting_value(..., strict=True)``) could not read the setting's row."""


@dataclass(frozen=True)
class StoredRow:
    """What a setting's row holds: its value, and whether a person set it here (``set_at`` is not null)."""
    value: Optional[str]
    set_here: bool


@dataclass(frozen=True)
class WriteRefusal:
    """Why a write or a reset of a setting is refused: the HTTP status and the words a person reads."""
    status_code: int
    message: str


# A value check: the words refusing ``value``, or None when it may be saved.
ValueCheck = Callable[[str], Optional[str]]

# The checks a value must pass before a route or Auto's settings tool saves it, by (category, key). Every
# save path asks ``write_refusal``, which consults this table first and then the register's type and range
# for every setting (``shape.shape_refusal``): a setting that needs more than its type and range (a floor
# on a limit, say) gets one entry here.
def _request_limit_floor(value: str) -> Optional[str]:
    """Refuses a request limit under the floor a working install needs (imported here: that module reads this one)."""
    from core.auth.request_limits import floor_refusal

    return floor_refusal(value)


VALUE_CHECKS: Mapping[Tuple[str, str], ValueCheck] = MappingProxyType({
    ("api_rate_limiting", "requests_per_minute"): _request_limit_floor,
    ("api_rate_limiting", "server_key_requests_per_minute"): _request_limit_floor,
})

_NO_ROW = StoredRow(value=None, set_here=False)


@contextmanager
def _own_session() -> Iterator[Session]:
    """A session of the resolver's own, closed after the read."""
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Seams: the register lookup, where a read gets its session, and the clock. Tests replace them.
_entry_for: Callable[[str, str], Optional[SettingEntry]] = entry_for
_session_scope: Callable[[], ContextManager[Session]] = _own_session
_clock: Callable[[], float] = time.monotonic

_cache: TTLCache = TTLCache(maxsize=CACHE_ENTRIES, ttl=CACHE_SECONDS)
# (category, key) -> the ``_clock`` time until which its failed read is remembered, under ``_cache_lock``.
_failed: Dict[Tuple[str, str], float] = {}
_cache_lock = threading.Lock()
# How many times the cache has been forgotten, under ``_cache_lock``: a read caches its answer only if this
# has not moved since it began, so a read begun before a save never stores its answer over the save.
_generation: List[int] = [0]
# What ``forget`` calls once the cache is dropped (``after_forget``).
_dropped_too: List[Callable[[], None]] = []


# ---------------------------------------------------------------------------
# The register's word on a setting
# ---------------------------------------------------------------------------


def _environment_only(entry: Optional[SettingEntry]) -> bool:
    return entry is not None and entry.changed_by == CHANGED_BY_ENVIRONMENT


def _environment_sets(entry: Optional[SettingEntry]) -> bool:
    return entry is not None and bool(entry.env) and config.environment_sets(entry.env)


def _locked(entry: Optional[SettingEntry]) -> bool:
    return _environment_only(entry) or (bool(config.SETTINGS_ENVIRONMENT_LOCK) and _environment_sets(entry))


def _source(entry: Optional[SettingEntry], set_here: bool) -> str:
    if _locked(entry):
        return SOURCE_ENVIRONMENT
    if set_here:
        return SOURCE_HERE
    if _environment_sets(entry):
        return SOURCE_ENVIRONMENT
    return SOURCE_DEFAULT


def is_locked(category: str, key: str) -> bool:
    """True when no screen and no tool may change the setting: only the environment sets it, or the install's
    lock is on and the environment sets it."""
    return _locked(_entry_for(category, key))


def source_of(category: str, key: str) -> str:
    """Where the setting's value comes from: ``"here"``, ``"environment"`` or ``"default"`` (cached read)."""
    return source_of_stored(category, key, _stored(category, key))


def source_of_stored(category: str, key: str, row: Optional[StoredRow]) -> str:
    """``source_of`` for a ``StoredRow`` already in hand (None: no row read yet, answered as a failed read):
    no read."""
    return _source(_entry_for(category, key), row is not None and row.set_here)


def source_of_row(category: str, key: str, set_at: Any) -> str:
    """``source_of`` for a row already in hand, from its ``set_at``: no read."""
    return _source(_entry_for(category, key), set_at is not None)


def environment_value(category: str, key: str) -> Optional[str]:
    """The value the environment gives the setting, as text, for a screen to show; None when the register
    names no twin, the environment does not set it, the setting is a secret, or the value cannot be read.
    Read from ``config``'s attribute of the twin's name."""
    entry = _entry_for(category, key)
    if entry is None or entry.secret or not _environment_sets(entry):
        return None
    try:
        value = getattr(config, entry.env, None)
    except Exception:
        logger.exception("The environment's value of %s.%s could not be read", category, key)
        return None
    if value is None:
        return None
    return str(value).lower() if isinstance(value, bool) else str(value)


def write_refusal(category: str, key: str, value: Optional[str] = None) -> Optional[WriteRefusal]:
    """Why a save of ``value`` to the setting (a reset, when ``value`` is None) is refused, or None when it
    may go ahead. Every route and Auto's settings tool ask this before they write."""
    entry = _entry_for(category, key)
    if _environment_only(entry):
        return WriteRefusal(REFUSED_STATUS, ENVIRONMENT_ONLY_MESSAGE)
    if _locked(entry):
        return WriteRefusal(REFUSED_STATUS, LOCKED_MESSAGE)
    if value is None:
        return None
    check = VALUE_CHECKS.get((category, key))
    words = (check(value) if check is not None else None) or shape_refusal(entry, value)
    return WriteRefusal(INVALID_VALUE_STATUS, words) if words else None


def process_value(category: str, key: str) -> Optional[str]:
    """For a setting only the environment sets (D12): the value this process runs with, as text, for a screen
    to show in place of the stored row; None for any other setting, a secret, or a value that cannot be read."""
    entry = _entry_for(category, key)
    if not _environment_only(entry) or getattr(entry, "secret", False):
        return None
    try:
        return running_value(entry)
    except Exception:
        logger.exception("The value this process runs %s.%s with could not be read", category, key)
        return None


# ---------------------------------------------------------------------------
# The value
# ---------------------------------------------------------------------------


def setting_value(category: str, key: str, env_value: Any, default: Any, *, strict: bool = False) -> Any:
    """The setting's value in the one order (module docstring). A row's text is typed like ``default`` (bool,
    int, float), else returned as text. Never raises, unless ``strict``: then a failed read raises
    ``SettingReadFailed`` and nothing is cached."""
    entry = _entry_for(category, key)
    if entry is None or not (entry.env or _environment_only(entry)):
        return _value_without_twin(category, key, env_value, default, strict)
    if _locked(entry):
        return env_value if _environment_sets(entry) else default
    return _value_in_order(category, key, entry, _stored(category, key, strict=strict), env_value, default)


def value_of_row(category: str, key: str, row: Optional[StoredRow], env_value: Any, default: Any) -> Any:
    """``setting_value`` of a setting with an environment twin, from a ``StoredRow`` already in hand (None: no
    row read yet, answered as a failed read is): the same order, typed the same way, and no read."""
    entry = _entry_for(category, key)
    if _locked(entry):
        return env_value if _environment_sets(entry) else default
    return _value_in_order(category, key, entry, row, env_value, default)


def _value_in_order(category: str, key: str, entry: Optional[SettingEntry], row: Optional[StoredRow],
                    env_value: Any, default: Any) -> Any:
    """Set here, then the environment, then the stored value or ``default`` (the module docstring)."""
    if row is not None and row.set_here:
        applied, value = _typed_row(category, key, row.value, default)
        if applied:
            return value
    if _environment_sets(entry):
        return env_value
    return _stored_or_default(category, key, row, default)


def _value_without_twin(category: str, key: str, env_value: Any, default: Any, strict: bool) -> Any:
    """The read a setting with no environment twin has always had: the stored row, then ``env_value``, then
    ``default``."""
    from core.llm import manager

    if strict:
        try:
            stored = manager.read_system_setting(category, key)
        except Exception as exc:
            logger.exception("The setting %s.%s could not be read", category, key)
            raise SettingReadFailed(f"{category}.{key}") from exc
    else:
        stored = manager.get_system_setting(category, key)
    if stored is not None and str(stored).strip():
        applied, value = _typed_row(category, key, stored, default)
        if applied:
            return value
    if env_value is not None and str(env_value).strip():
        return env_value
    return default


def _stored_or_default(category: str, key: str, row: Optional[StoredRow], default: Any) -> Any:
    if row is None or not (row.value or "").strip():
        return default
    applied, value = _typed_row(category, key, row.value, default)
    return value if applied else default


def _typed(raw: str, like: Any) -> Any:
    if like is None or isinstance(like, str):
        return raw
    text = raw.strip()
    if isinstance(like, bool):
        return text.lower() in TRUE_WORDS
    if isinstance(like, int):
        return int(text)
    if isinstance(like, float):
        return float(text)
    return raw


def _typed_row(category: str, key: str, raw: Optional[str], like: Any) -> Tuple[bool, Any]:
    """``(True, value)`` with ``raw`` typed like ``like``; ``(False, None)`` when it is not of that type (logged
    without the value)."""
    if raw is None:
        return False, None
    try:
        return True, _typed(raw, like)
    except (TypeError, ValueError):
        logger.warning("The setting %s.%s holds a value that is not a %s; it is not applied",
                       category, key, type(like).__name__)
        return False, None


# ---------------------------------------------------------------------------
# The cached read
# ---------------------------------------------------------------------------


def _read_row(category: str, key: str) -> StoredRow:
    from core.models.system_settings import SystemSetting

    with _session_scope() as db:
        row = (db.query(SystemSetting.value, SystemSetting.set_at)
               .filter(SystemSetting.category == category, SystemSetting.key == key)
               .first())
    return _NO_ROW if row is None else StoredRow(value=row.value, set_here=row.set_at is not None)


def read_row(category: str, key: str) -> StoredRow:
    """The setting's row read now, past the cache, for a reader that keeps its own copy (read it off the event
    loop). Raises what the read raises; the caller logs it."""
    return _read_row(category, key)


def _stored(category: str, key: str, *, strict: bool = False) -> Optional[StoredRow]:
    """The setting's row from the cache, else read and cached. None when the read fails, or failed less than
    ``FAILED_READ_SECONDS`` ago (logged once, remembered, not cached); with ``strict``, read, and
    ``SettingReadFailed`` when that read fails."""
    cache_key = (category, key)
    with _cache_lock:
        found = _cache.get(cache_key)
        began = _generation[0]
        failing = _clock() < _failed.get(cache_key, float("-inf"))
    if found is not None:
        return found
    if failing and not strict:
        return None
    try:
        row = _read_row(category, key)
    except Exception as exc:
        _remember_failure(cache_key, began)
        logger.exception("The setting %s.%s could not be read; the environment or the default applies for "
                         "the next %s seconds", category, key, FAILED_READ_SECONDS)
        if strict:
            raise SettingReadFailed(f"{category}.{key}") from exc
        return None
    with _cache_lock:
        if _generation[0] == began:
            _cache[cache_key] = row
            _failed.pop(cache_key, None)
    return row


def _remember_failure(cache_key: Tuple[str, str], began: int) -> None:
    """Remember a failed read for ``FAILED_READ_SECONDS``, unless the cache was forgotten since it began."""
    with _cache_lock:
        if _generation[0] == began:
            _failed[cache_key] = _clock() + FAILED_READ_SECONDS


def _named(cached: Tuple[str, str], category: Optional[str], key: Optional[str]) -> bool:
    return category is None or (cached[0] == category and (key is None or cached[1] == key))


def after_forget(drop: Callable[[], None]) -> None:
    """Have every ``forget`` call ``drop`` as well: a module that holds something it made from these settings
    asks once, when it is imported, and no save needs to know of it. ``drop`` must not raise."""
    _dropped_too.append(drop)


def forget(category: Optional[str] = None, key: Optional[str] = None) -> None:
    """Drop this process's cached rows and remembered failures: every one, a category's, or one setting's. A
    save or a reset calls it, so the next read here sees the change; no read begun before now caches its
    answer or remembers its failure. The settings read once for the work now running (a chat turn, one
    request) are loaded again at their next read, so a setting Auto saves counts in the turn that saved it.
    What ``after_forget`` was given is called last."""
    from core.llm import settings_snapshot

    with _cache_lock:
        _generation[0] += 1
        for store in (_cache, _failed):
            for cached in [k for k in list(store.keys()) if _named(k, category, key)]:
                store.pop(cached, None)
    settings_snapshot.forget()
    for drop in _dropped_too:
        drop()


__all__ = [
    "CACHE_SECONDS", "ENVIRONMENT_ONLY_MESSAGE", "FAILED_READ_SECONDS", "LOCKED_MESSAGE", "REFUSED_STATUS",
    "SOURCE_DEFAULT", "SOURCE_ENVIRONMENT", "SOURCE_HERE", "SettingReadFailed", "StoredRow", "VALUE_CHECKS",
    "WriteRefusal", "after_forget", "environment_value", "forget", "is_locked", "process_value", "read_row", "setting_value",
    "source_of", "source_of_row", "source_of_stored", "value_of_row", "write_refusal",
]
