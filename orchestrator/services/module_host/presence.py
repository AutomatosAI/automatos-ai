"""Present: whether the install has a module's parts (PRD-288 §9.2, the operator's state).

A module is present when every file its manifest lists is stored (``all_files_stored``), the operator
has confirmed every service part runs (``services_confirmed``), and it has no built-in part, because
nothing loads built-in code before Wave 2. A manifest alone, with no files, is a module the install
knows and does not have (D24).

Presence reads no file text. Each file is checked against the sha256 its manifest lists when the
package is stored (``manifest.check_files``), and ``all_files_stored`` is set then, so presence reads
that flag and never the texts (``ModulePackage.files`` is deferred).

When it is not present, the reason is one sentence for a person that says what is missing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from core.models.module_host import ModulePackage
from services.module_host.manifest import Manifest

FORM_BUILT_IN = "built-in"
FORM_SERVICE = "service"

NOT_HERE = "This install does not have all of this module yet: {missing}."
BUILT_IN_MISSING = "it has built-in code, which this version of Automatos cannot load"
FILES_MISSING = "not all of its files are on this install"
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
    """Whether the install has every part of ``manifest``, by ``package``'s stored flags (no file text)."""
    missing = tuple(gap for gap in (
        BUILT_IN_MISSING if has_built_in_part(manifest) else None,
        None if package.all_files_stored else FILES_MISSING,
        SERVICES_UNCONFIRMED if has_service_part(manifest) and not package.services_confirmed else None,
    ) if gap)
    if not missing:
        return Presence(True)
    return Presence(False, NOT_HERE.format(missing="; ".join(missing)))


__all__ = [
    "FILES_MISSING", "FORM_BUILT_IN", "FORM_SERVICE", "Presence", "has_built_in_part", "has_service_part",
    "listed_paths", "presence_of",
]
