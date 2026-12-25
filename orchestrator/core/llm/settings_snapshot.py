"""The system settings, read once for one piece of work.

Each lenient settings read (``core.llm.manager.get_system_setting``) is a database session of its
own. Building one model manager makes about seven of them, a chat turn ten or more, and "where model
calls go" builds several managers. Inside ``settings_snapshot()`` the first read loads every
registered setting in one query, and the rest are answered from memory.

It is not a cache with a time limit. A snapshot lives as long as its block (one request, one chat
turn, one manager build) and the next one reads the database again, so a saved setting counts on the
very next request in every worker.

Rules the callers rely on:

* **No snapshot, or a closed one, is exactly a plain read.** Work that outlives the block (a task it
  started copied its context) reads the database as if there had been none.
* Work on the event loop has a thread load its settings first (``load_ahead``), so its first read finds them
  instead of holding the loop for the query.
* A block inside another shares the outer snapshot.
* Work that hands out answers as it goes (a chat turn's frames) must not hold a block open while it
  does: what reads the frames would read from its snapshot. It makes one ``SettingsSnapshot``, does
  each step inside ``reading_from(snapshot)``, and closes the snapshot when it ends.
* ``core.llm.manager.read_system_setting``, the strict read of the guards that fail closed, never
  asks the snapshot: a guard sees the row as it is now, however long the turn has been running.
* A setting saved inside the block is seen by its next read once the writer calls ``forget()``.
* A load that fails raises, and the next read loads again, but ``failed`` stays true for the block:
  what was read may then be part stored settings, part defaults.
* ``settings_snapshot(one_try=True)`` is for a reader that uses all of its settings or none: a block
  of its own in which, once the load has failed, every later read raises at once.
* Only the settings register's categories are loaded. Other rows of the table (a cursor per
  workspace, sign-in states) can be many, and are read one at a time as before.
"""
from __future__ import annotations

import contextvars
import logging
import threading
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Callable, Dict, FrozenSet, Hashable, Iterator, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

Place = Tuple[str, str]  # (category, key)
ReadOne = Callable[[str, str], Optional[str]]


@lru_cache(maxsize=1)
def _registered_categories() -> FrozenSet[str]:
    """The categories the settings register names: what a snapshot loads (fixed in code)."""
    from core.settings_register import REGISTER

    return frozenset(entry.category for entry in REGISTER)


def _load_rows() -> Mapping[Place, Optional[str]]:
    """Every registered category's stored values, in one query and a session of its own."""
    from core.database.database import SessionLocal
    from core.models.system_settings import SystemSetting

    db = SessionLocal()
    try:
        rows = (db.query(SystemSetting.category, SystemSetting.key, SystemSetting.value)
                .filter(SystemSetting.category.in_(sorted(_registered_categories())))
                .order_by(SystemSetting.id.desc())  # should a place have two rows, the first one stands
                .all())
    finally:
        db.close()
    return {(category, key): value for category, key, value in rows}


class SettingsNotRead(RuntimeError):
    """The settings could not be loaded earlier in a ``one_try`` block, and are not asked for again."""


class SettingsSnapshot:
    """One block's settings, loaded at its first read. Threads that copied the block's context share it."""

    def __init__(self, one_try: bool = False) -> None:
        self._one_try = one_try
        self._rows: Optional[Mapping[Place, Optional[str]]] = None
        self._answers: Dict[Hashable, Any] = {}
        self._lock = threading.Lock()
        self.failed = False  # a load in this block did not complete, whatever a later one did
        self.closed = False

    def value(self, category: str, key: str) -> Optional[str]:
        """The stored value, or None when there is no row. Raises what the load raises."""
        with self._lock:
            if self._rows is None:
                self._rows = self._loaded()
            return self._rows.get((category, key))

    def load_ahead(self) -> None:
        """Load the settings before anything reads one: for a thread, since it waits for the database. A read
        that comes meanwhile waits for this load. One that fails is left to the first read, which asks again."""
        with self._lock:
            if self._rows is not None or self.closed:
                return
            try:
                self._rows = self._loaded()
            except Exception:
                logger.warning("The settings could not be loaded ahead of their first read", exc_info=True)

    def _loaded(self) -> Mapping[Place, Optional[str]]:
        if self._one_try and self.failed:
            raise SettingsNotRead("the settings could not be read a moment ago")
        try:
            return _load_rows()
        except Exception:
            self.failed = True
            raise

    def answer(self, name: Hashable, read: Callable[[], Any]) -> Any:
        """``read()``'s answer, asked once. None is not kept: it can also mean the read failed."""
        with self._lock:
            kept = self._answers.get(name)
        if kept is not None:
            return kept
        found = read()
        with self._lock:
            if found is not None and not self.closed:
                self._answers[name] = found
        return found

    def drop(self) -> None:
        """Forget everything read so far: the next read loads again."""
        with self._lock:
            self._forget_all()

    def _forget_all(self) -> None:
        self._rows = None
        self._answers.clear()

    def close(self) -> None:
        """The block ended: readers that still hold this context read the database again. It never waits: what
        a load still running in a thread brings back is read by nobody."""
        self.closed = True
        if self._lock.acquire(blocking=False):
            try:
                self._forget_all()
            finally:
                self._lock.release()


_open: contextvars.ContextVar[Optional[SettingsSnapshot]] = contextvars.ContextVar("settings_snapshot", default=None)


def current() -> Optional[SettingsSnapshot]:
    """The snapshot open in this context, or None."""
    snapshot = _open.get()
    return None if snapshot is None or snapshot.closed else snapshot


@contextmanager
def settings_snapshot(*, one_try: bool = False) -> Iterator[SettingsSnapshot]:
    """Settings read inside the block come from one query. Shares the snapshot that is open already,
    unless ``one_try``: then the block has its own, which asks the database once and no more."""
    outer = current()
    if outer is not None and not one_try:
        yield outer
        return
    snapshot = SettingsSnapshot(one_try)
    token = _open.set(snapshot)
    try:
        yield snapshot
    finally:
        snapshot.close()
        try:
            _open.reset(token)
        except ValueError:
            # An async generator closed from another task cannot reset a token minted in its own
            # context. The snapshot is closed, so whoever still sees it reads the database.
            if _open.get() is snapshot:
                _open.set(None)


@contextmanager
def reading_from(snapshot: SettingsSnapshot) -> Iterator[None]:
    """Settings read inside the block come from ``snapshot``, which its maker closes. An async
    generator may await inside the block but never yield: only the context that entered can leave."""
    token = _open.set(snapshot)
    try:
        yield
    finally:
        _open.reset(token)


def stored_value(category: str, key: str, read_one: ReadOne) -> Optional[str]:
    """The setting's stored value: from the open snapshot, else ``read_one(category, key)``."""
    snapshot = current()
    if snapshot is None or category not in _registered_categories():
        return read_one(category, key)
    return snapshot.value(category, key)


def once(name: Hashable, read: Callable[[], Any]) -> Any:
    """``read()``, asked once per snapshot; with none open, asked every time."""
    snapshot = current()
    return read() if snapshot is None else snapshot.answer(name, read)


def forget() -> None:
    """A setting was saved: the snapshot open in this context, if any, loads again at its next read."""
    snapshot = current()
    if snapshot is not None:
        snapshot.drop()


__all__ = [
    "SettingsNotRead", "SettingsSnapshot", "current", "forget", "once", "reading_from", "settings_snapshot",
    "stored_value",
]
