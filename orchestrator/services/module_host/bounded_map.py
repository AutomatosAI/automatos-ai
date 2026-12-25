"""What the module host works out once per process and keeps: a bounded map, safe across threadpool workers.

Every value in one is worked out from stored package content and nothing else, so a process that lost it (or never
had it) works out the same one again: several workers each keep their own, and none has to tell another. A key names
that content (a file's sha256), or the value carries the document it was read from and the caller compares it.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Generic, Optional, TypeVar

Key = TypeVar("Key")
Value = TypeVar("Value")


class BoundedMap(Generic[Key, Value]):
    """At most ``size`` values by key; when it is full the least recently used goes first."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._items: "OrderedDict[Key, Value]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Key) -> Optional[Value]:
        """The value kept for ``key``, or None."""
        with self._lock:
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
            return found

    def put(self, key: Key, value: Value) -> None:
        """Keep ``value`` for ``key``, in place of the one before it."""
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        """Forget every value."""
        with self._lock:
            self._items.clear()


__all__ = ["BoundedMap"]
