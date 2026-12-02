"""Present: whether the install has a module's parts (PRD-288 §9.2, the operator's state).

A module is present when every file its manifest lists is stored and matches its sha256
(``files_complete``), the operator has confirmed every service part runs (``services_confirmed``),
and it has no built-in part, because nothing loads built-in code before Wave 2. A manifest alone,
with no files, is a module the install knows and does not have (D24).

When it is not present, the reason is one sentence for a person that says what is missing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

from core.models.module_host import ModulePackage
from services.module_host.manifest import Manifest, files_complete

FORM_BUILT_IN = "built-in"
FORM_SERVICE = "service"

NOT_HERE = "This install does not have all of this module yet: {missing}."
BUILT_IN_MISSING = "it has built-in code, which this version of Automatos cannot load"
NO_FILES = "its files are not on this install"
SOME_FILES = "{absent} of its {listed} files are not on this install"
FILES_DIFFER = "its files on this install do not match its manifest"
SERVICES_UNCONFIRMED = "the operator has not confirmed that its services are running"


@dataclass(frozen=True)
class Presence:
    """Whether the module is present, and, when it is not, the sentence that says why."""

    value: bool
    reason: Optional[str] = None


def listed_paths(manifest: Manifest) -> Tuple[str, ...]:
    """Every file path the manifest lists, in its order."""
    return tuple(listed.path for part in manifest.parts for listed in part.files)


def has_built_in_part(manifest: Manifest) -> bool:
    """The module has a part compiled into core, which Wave 1 cannot load."""
    return any(part.form == FORM_BUILT_IN for part in manifest.parts)


def has_service_part(manifest: Manifest) -> bool:
    """The module has a program of its own, which the operator must confirm runs."""
    return any(part.form == FORM_SERVICE for part in manifest.parts)


def presence_of(package: ModulePackage, manifest: Manifest) -> Presence:
    """Whether the install has every part of ``manifest``, with ``package``'s stored files."""
    stored: Mapping[str, Any] = package.files or {}
    missing = tuple(gap for gap in (
        BUILT_IN_MISSING if has_built_in_part(manifest) else None,
        None if files_complete(manifest, stored) else _files_gap(manifest, stored),
        SERVICES_UNCONFIRMED if has_service_part(manifest) and not package.services_confirmed else None,
    ) if gap)
    if not missing:
        return Presence(True)
    return Presence(False, NOT_HERE.format(missing="; ".join(missing)))


def _files_gap(manifest: Manifest, stored: Mapping[str, Any]) -> str:
    listed = listed_paths(manifest)
    absent = sum(1 for path in listed if path not in stored)
    if absent == len(listed):
        return NO_FILES
    if absent:
        return SOME_FILES.format(absent=absent, listed=len(listed))
    return FILES_DIFFER


__all__ = [
    "FORM_BUILT_IN", "FORM_SERVICE", "Presence", "has_built_in_part", "has_service_part", "listed_paths",
    "presence_of",
]
