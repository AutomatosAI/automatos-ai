"""PRD-288 US-102 (§4.2, §9.1 "Needs") — what a module needs of other modules.

* **Hard needs** (``needs.modules``): a package whose hard need the install does not know is refused, and the
  refusal names both modules (``missing_hard_needs``, ``check_hard_needs``).
* **Optional needs** (``needs.optional``): a part whose ``needs`` names an absent optional module is left out, and
  the module's row lists each part left out with the module it waits for (``left_out_parts``).

Pure: the caller says which module ids the install knows, or which are present.
"""
from __future__ import annotations

from typing import Collection, Optional, Tuple

from services.module_host.errors import ManifestRefused, shown
from services.module_host.manifest import Manifest, Part

HARD_NEED_MISSING = "{module} needs the module {need}, which this install does not know. Add {need} first."


def missing_hard_needs(manifest: Manifest, known_ids: Collection[str]) -> Tuple[str, ...]:
    """The manifest's hard needs that are not in ``known_ids``, in the manifest's order."""
    return tuple(need for need in manifest.hard_needs if need not in known_ids)


def check_hard_needs(manifest: Manifest, known_ids: Collection[str]) -> None:
    """Refuse (``ManifestRefused`` 'needs') a module whose first missing hard need the install does not know,
    naming both modules."""
    missing = missing_hard_needs(manifest, known_ids)
    if missing:
        raise ManifestRefused("needs", HARD_NEED_MISSING.format(module=shown(manifest.id), need=shown(missing[0])))


def _absent_need(part: Part, present_ids: Collection[str]) -> Optional[str]:
    """The first optional module ``part`` waits for that is not present, or None."""
    return next((need for need in part.needs if need not in present_ids), None)


def left_out_parts(manifest: Manifest, present_ids: Collection[str]) -> Tuple[Tuple[Part, str], ...]:
    """Each part left out because an optional module it needs is absent, with the module it waits for."""
    waiting = ((part, _absent_need(part, present_ids)) for part in manifest.parts)
    return tuple((part, need) for part, need in waiting if need is not None)


__all__ = ["check_hard_needs", "left_out_parts", "missing_hard_needs"]
