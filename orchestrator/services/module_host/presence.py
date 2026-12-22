"""Present: whether the install has a module's parts (PRD-288 §9.2, the operator's state).

A module is present when every file its manifest lists is stored (``all_files_stored``), the operator
has confirmed every service part runs (``services_confirmed``), and, when it has a built-in part, this
build has its code (D32): its package is loaded (``built_in.registry.is_loaded``) and every page its
built-in parts name (``built_in_pages``) is one the package registered (``registered_pages``). A described
page (a data screens part's, §11.5) is a file the package stores, so it needs nothing of the build: it is
there when the files are. A manifest alone, with no files, is a module the install knows and does not
have (D24).

Presence reads no file text. Each file is checked against the sha256 its manifest lists when the
package is stored (``manifest.check_files``), and ``all_files_stored`` is set then, so presence reads
that flag and never the texts (``ModulePackage.files`` is deferred).

When it is not present, the reason is one sentence for a person that says what is missing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from core.models.module_host import ModulePackage
from services.module_host.built_in.registry import is_loaded, registered_pages
from services.module_host.manifest import Manifest, Page

FORM_BUILT_IN = "built-in"
FORM_SERVICE = "service"

NOT_HERE = "This install does not have all of this module yet: {missing}."
BUILT_IN_NOT_HERE = "its built-in code is not part of this build of Automatos"
PAGES_NOT_HERE = "this build has its built-in code but not the pages {pages}"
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
    """The module has a part compiled into core, which only a build that loads its package has."""
    return any(part.form == FORM_BUILT_IN for part in manifest.parts)


def built_in_pages(manifest: Manifest) -> Tuple[Page, ...]:
    """The pages the module's built-in parts list, in the manifest's order: those the build must ship (D32). A
    described page is not one of them (§11.5)."""
    return tuple(page for part in manifest.parts if part.form == FORM_BUILT_IN for page in part.pages)


def built_in_gap(manifest: Manifest) -> Optional[str]:
    """What this build lacks of the module's built-in code, or None (D32): its package, or built-in pages it names."""
    if not has_built_in_part(manifest):
        return None
    if not is_loaded(manifest.id):
        return BUILT_IN_NOT_HERE
    registered = registered_pages(manifest.id)
    missing = [page.id for page in built_in_pages(manifest) if page.id not in registered]
    return PAGES_NOT_HERE.format(pages=", ".join(missing)) if missing else None


def has_service_part(manifest: Manifest) -> bool:
    """The module has a program of its own, which the operator must confirm runs."""
    return any(part.form == FORM_SERVICE for part in manifest.parts)


def presence_of(package: ModulePackage, manifest: Manifest) -> Presence:
    """Whether the install has every part of ``manifest``, by ``package``'s stored flags (no file text)."""
    missing = tuple(gap for gap in (
        built_in_gap(manifest),
        None if package.all_files_stored else FILES_MISSING,
        SERVICES_UNCONFIRMED if has_service_part(manifest) and not package.services_confirmed else None,
    ) if gap)
    if not missing:
        return Presence(True)
    return Presence(False, NOT_HERE.format(missing="; ".join(missing)))


__all__ = [
    "BUILT_IN_NOT_HERE", "FILES_MISSING", "FORM_BUILT_IN", "FORM_SERVICE", "PAGES_NOT_HERE", "Presence",
    "built_in_gap", "built_in_pages", "has_built_in_part", "has_service_part", "listed_paths", "presence_of",
]
