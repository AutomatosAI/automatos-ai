"""Each stored manifest, parsed once per process until it changes (PRD-288 §9.2).

The menu, the module list and a module key's gate read every package on each request, and parsing a
stored manifest again (the bundle format's check, then the host's meaning checks: ``manifest.parse_manifest``)
is the most work those reads do. ``parsed_manifest(module_id, document)`` keeps each module's last parse
in a small bounded map, shared by the threadpool's workers under a lock:

* keyed by the module id, so one module's manifest is never served for another's;
* served only while the stored document equals the one that was parsed, compared in full (a comparison
  of plain JSON values, which costs a small part of a parse). ``parse_manifest`` reads nothing but the
  document, so an equal document parses to the same manifest. The row's ``updated_at`` can't stand in
  for the document: it is the time its transaction began, which two writes can share;
* so a package replaced by this process or by any other is parsed again on the next read of its row,
  whose document differs;
* a document that does not read is not kept: each read refuses it again, and logs it.

The least recently used entry goes first when the map is full (``MANIFEST_CACHE_SIZE``).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping

from services.module_host.bounded_map import BoundedMap
from services.module_host.manifest import Manifest, parse_manifest

# How many modules' parsed manifests one process keeps; the least recently used goes first.
MANIFEST_CACHE_SIZE = 512


@dataclass(frozen=True)
class _Parsed:
    """A stored document, copied when it was parsed, and the manifest it parsed to."""

    document: Any
    manifest: Manifest


_cache: BoundedMap[str, _Parsed] = BoundedMap(MANIFEST_CACHE_SIZE)


def parsed_manifest(module_id: str, document: Mapping[str, Any]) -> Manifest:
    """``document``, the stored manifest of ``module_id``, parsed: from the map while it is unchanged.
    ``ManifestRefused`` when it does not read (never kept)."""
    kept = _cache.get(module_id)
    if kept is not None and kept.document == document:
        return kept.manifest
    manifest = parse_manifest(dict(document))
    _cache.put(module_id, _Parsed(document=copy.deepcopy(dict(document)), manifest=manifest))
    return manifest


def clear_cache() -> None:
    """Forget every parse (tests; a process restart does the same)."""
    _cache.clear()


__all__ = ["MANIFEST_CACHE_SIZE", "clear_cache", "parsed_manifest"]
