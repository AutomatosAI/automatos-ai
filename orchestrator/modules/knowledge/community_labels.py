"""The communities' titles and summaries, carried over each rebuild of the Knowledge Graph.

A full build, an incremental build and an import each cluster the graph again, and the clustering numbers the
communities afresh, so a title and summary are matched to the new communities by their members, never by id: they may
go to the new community that holds the most of the old one's members. Of several old communities matched to one new
community, the one that shares the most members with it gives its label.

- A label a person set (``GraphifyService.set_community_label``, which marks the community ``edited``) goes where at
  least half of the old members are. It wins over any the model wrote, and stays marked ``edited`` so the next rebuild
  carries it again.
- A label the model wrote goes only to a new community that has no title and is largely the old one: it holds at least
  three quarters of the old members, and they are at least half of it. Only a full build asks the model for titles, so
  this is what keeps them through the incremental builds and imports after it. The summary was written from the names
  of the members, so it goes as soon as one of them has left the graph: it may be about what was removed.
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any, Dict, List, NamedTuple, Set, Tuple

logger = logging.getLogger(__name__)

TITLE = "title"
SUMMARY = "summary"
LABEL_KEYS = (TITLE, SUMMARY)
EDITED = "edited"
NOT_FOUND = 404


class _Overlap(NamedTuple):
    """How much a new community must share with an old one to take its label."""

    of_old: float  # the share of the old one's members it must hold
    of_new: float  # the share of its own members that must come from the old one


PERSONS = _Overlap(of_old=0.5, of_new=0.0)
MODELS = _Overlap(of_old=0.75, of_new=0.5)


def _with_members(previous: Any) -> List[Dict[str, Any]]:
    """The communities of the previous communities file that list their members."""
    if not isinstance(previous, list):
        return []
    return [c for c in previous if isinstance(c, dict) and isinstance(c.get("members"), list) and c["members"]]


def _without_outdated_summary(old: Dict[str, Any], present: Set[Any]) -> Dict[str, Any]:
    """``old``, without its summary when a member it was written from is not ``present`` in the graph any more."""
    if present.issuperset(old["members"]):
        return old
    return {key: value for key, value in old.items() if key != SUMMARY}


def _placed(old_communities: List[Dict[str, Any]], formatted: List[Dict[str, Any]],
            least: _Overlap) -> Dict[int, Dict[str, str]]:
    """The label each new community takes from ``old_communities``, by the new community's index in ``formatted``."""
    home = {member: i for i, new in enumerate(formatted) for member in new.get("members") or []}
    matches: List[Tuple[int, int, Dict[str, Any]]] = []
    for old in old_communities:
        members = set(old["members"])
        shares = Counter(home[member] for member in members if member in home)
        shared, index = max(((count, i) for i, count in shares.items()), default=(0, -1))
        if not shared:
            continue
        needed = max(least.of_old * len(members), least.of_new * len(formatted[index]["members"]))
        if shared >= needed:
            matches.append((shared, index, old))
    labels: Dict[int, Dict[str, str]] = {}
    for _shared, index, old in sorted(matches, key=lambda match: match[0], reverse=True):
        labels.setdefault(index, {key: old[key] for key in LABEL_KEYS if old.get(key)})
    return labels


def carry_labels(previous: Any, formatted: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``formatted`` (the new communities, as ``_format_communities`` lists them) with the labels of ``previous``
    (the old communities file's list) carried to their new communities (see the module). Pure: new dicts."""
    old = _with_members(previous)
    present = {member for new in formatted for member in new.get("members") or []}
    persons = _placed([c for c in old if c.get(EDITED)], formatted, PERSONS)
    models = _placed([_without_outdated_summary(c, present) for c in old if not c.get(EDITED) and c.get(TITLE)],
                     formatted, MODELS)

    def labelled(index: int, new: Dict[str, Any]) -> Dict[str, Any]:
        if index in persons:
            return {**new, **persons[index], EDITED: True}
        if index in models and not new.get(TITLE):
            return {**new, **models[index]}
        return new

    return [labelled(index, new) for index, new in enumerate(formatted)]


async def with_carried_labels(ws: Any, path: str, formatted: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``formatted`` with the labels of the communities file ``ws`` holds at ``path`` carried over. With no file
    there, ``formatted`` as it is; a file that is not JSON is logged and carries nothing (a build is how it is
    mended). A store that cannot be read raises, so a rebuild never drops the labels unseen."""
    stored = await ws.read_file(path)
    if not stored.get("success"):
        if stored.get("status_code") == NOT_FOUND:
            return formatted
        raise RuntimeError(f"The communities file {path} could not be read: {stored.get('error', 'unknown')}")
    try:
        previous = json.loads(stored.get("content") or "[]")
    except (json.JSONDecodeError, TypeError):
        logger.exception("No community label carried over: %s is not JSON", path)
        return formatted
    return carry_labels(previous, formatted)


__all__ = ["carry_labels", "with_carried_labels"]
