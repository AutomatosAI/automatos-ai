"""A community title and summary a person set, carried over each rebuild of the Knowledge Graph.

A full build, an incremental build and an import each cluster the graph again, and the clustering numbers the
communities afresh, so a label set by hand (``GraphifyService.set_community_label``, which marks the community
``edited``) is matched to the new communities by its members, never by its id: it goes to the new community that
holds the most of its old members, when that is at least half of them. A new community takes at most one carried
label, the one whose old community shares the most members with it. A carried label wins over a title or summary
the build's model wrote, and stays marked ``edited`` so the next rebuild carries it again.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

MIN_SHARE = 0.5  # the share of an old community's members a new community must hold to take its label
LABEL_KEYS = ("title", "summary")
EDITED = "edited"
NOT_FOUND = 404


def _hand_set(previous: Any) -> List[Dict[str, Any]]:
    """The communities of the previous communities file whose label a person set."""
    if not isinstance(previous, list):
        return []
    return [c for c in previous
            if isinstance(c, dict) and c.get(EDITED) and isinstance(c.get("members"), list) and c["members"]]


def _best_match(old: Dict[str, Any], formatted: List[Dict[str, Any]]) -> Optional[Tuple[int, int]]:
    """(members shared, index) of the new community holding the most of ``old``'s members, or None when none holds
    at least ``MIN_SHARE`` of them."""
    members = set(old["members"])
    shared, index = max(((len(members & set(new.get("members") or [])), i) for i, new in enumerate(formatted)),
                        default=(0, -1))
    return (shared, index) if shared and shared >= MIN_SHARE * len(members) else None


def carry_hand_set_labels(previous: Any, formatted: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``formatted`` (the new communities, as ``_format_communities`` lists them) with each label a person set in
    ``previous`` (the old communities file's list) carried to its new community (see the module). Pure: new dicts."""
    matches = [(match, old) for old in _hand_set(previous) if (match := _best_match(old, formatted)) is not None]
    carried: Dict[int, Dict[str, Any]] = {}
    for (_shared, index), old in sorted(matches, key=lambda pair: pair[0][0], reverse=True):
        carried.setdefault(index, {key: old[key] for key in LABEL_KEYS if old.get(key)})
    return [{**new, **carried[i], EDITED: True} if i in carried else new for i, new in enumerate(formatted)]


async def with_hand_set_labels(ws: Any, path: str, formatted: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``formatted`` with the hand-set labels of the communities file ``ws`` holds at ``path`` carried over. With no
    file there, ``formatted`` as it is; a file that is not JSON is logged and carries nothing (a build is how it is
    mended). A store that cannot be read raises, so a rebuild never drops a person's labels unseen."""
    stored = await ws.read_file(path)
    if not stored.get("success"):
        if stored.get("status_code") == NOT_FOUND:
            return formatted
        raise RuntimeError(f"The communities file {path} could not be read: {stored.get('error', 'unknown')}")
    try:
        previous = json.loads(stored.get("content") or "[]")
    except (json.JSONDecodeError, TypeError):
        logger.exception("No hand-set community label carried over: %s is not JSON", path)
        return formatted
    return carry_hand_set_labels(previous, formatted)


__all__ = ["carry_hand_set_labels", "with_hand_set_labels"]
