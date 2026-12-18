"""SkillLoader's progressive-disclosure caches, checked against the row they were read from.

Each entry records the Skill row's version (``updated_at``, ``content_hash``) at the
time it was read, and is a hit only while the row the caller now holds has that same
version. Every ORM write to a skill row moves ``updated_at`` (``onupdate=func.now()``),
and a builtin refresh moves ``content_hash``. So a write through any path (the skills
API, the discovery tools, the materializer, a portability import, a git sync, the
builtin seeder or the runtime builtin refresh) shows on the next read in every
process. No writer has to remember to evict, and an eviction in one API worker no
longer leaves the other workers serving the old text.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional, Tuple

RowStamp = Tuple[Any, Any]
CacheKey = Tuple[int, str]


def row_stamp(skill: Any) -> Optional[RowStamp]:
    """The row's version as an entry records it; None for an unsaved row, which is never cached."""
    if getattr(skill, "id", None) is None:
        return None
    # getattr: callers may hand in a stand-in row (a test double) without the version columns.
    return (getattr(skill, "updated_at", None), getattr(skill, "content_hash", None))


class StampedSkillCache:
    """Values keyed by (skill id, part), each kept with the row stamp it was read at.

    ``part`` tells apart several values of one skill (a resource path); Level 1 and
    Level 2 leave it empty. ``max_size`` bounds the cache least-recently-used first;
    None leaves it unbounded.
    """

    def __init__(self, max_size: Optional[int] = None) -> None:
        self._entries: "OrderedDict[CacheKey, Tuple[RowStamp, Any]]" = OrderedDict()
        self._max_size = max_size

    def get(self, skill: Any, part: str = "") -> Optional[Any]:
        """The cached value when it was read from this version of the row, else None."""
        stamp = row_stamp(skill)
        if stamp is None:
            return None
        key = (skill.id, part)
        entry = self._entries.get(key)
        if entry is None or entry[0] != stamp:
            return None
        self._entries.move_to_end(key)
        return entry[1]

    def put(self, skill: Any, value: Any, part: str = "") -> None:
        """Keep value against the row's current version; an unsaved row is not kept."""
        stamp = row_stamp(skill)
        if stamp is None:
            return
        key = (skill.id, part)
        self._entries[key] = (stamp, value)
        self._entries.move_to_end(key)
        if self._max_size is not None and len(self._entries) > self._max_size:
            self._entries.popitem(last=False)

    def evict(self, skill_id: int) -> None:
        """Drop every entry of one skill, to free memory after a write in this process."""
        for key in [key for key in self._entries if key[0] == skill_id]:
            del self._entries[key]

    def clear(self) -> None:
        """Drop every entry."""
        self._entries.clear()

    def __contains__(self, skill_id: object) -> bool:
        return any(key[0] == skill_id for key in self._entries)
