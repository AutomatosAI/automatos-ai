"""PRD-290 §5.2 — what a stored package brings, read from the install's copy of its files.

``stored_brought(db, package, manifest)`` answers the files of the package's ``marketplace-item`` parts, read
(``brings.read_item``): each from the per-process map, keyed by its path and the sha256 the manifest lists, when this
process read that text before; else only the missing files' texts are read from ``module_packages.files``, one JSON
value each. A module that brings nothing reads no file text, so the module list, the switches and the menu stay as
cheap as they were (PRD-288 §9.2).

A package stored without all its files brings nothing yet (it is not present, so it cannot be switched on). A stored
file that no longer reads (a rule tightened since the package was added) is logged, and the package then brings
nothing: switching it on adds nothing rather than half of it.
"""
from __future__ import annotations

import logging
from typing import Dict, Sequence, Tuple

from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage
from services.module_host.brings import Brought, brought_cache, check_brought, item_files
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import Manifest, PartFile

logger = logging.getLogger(__name__)


def stored_brought(db: Session, package: ModulePackage, manifest: Manifest) -> Tuple[Brought, ...]:
    """What the stored ``package`` brings (module docstring); () when it brings nothing, or nothing yet."""
    listed = item_files(manifest)
    if not listed or not package.all_files_stored:
        return ()
    missing = [item for item in listed if brought_cache.get((item.path, item.sha256)) is None]
    texts = _texts(db, package.module_id, missing)
    try:
        return check_brought(manifest, {item.path: texts.get(item.path, "") for item in listed})
    except ManifestRefused as refused:
        logger.warning("[module-host] what %s brings no longer reads (%s): it brings nothing", package.module_id,
                       refused.message)
        return ()


def _texts(db: Session, module_id: str, missing: Sequence[PartFile]) -> Dict[str, str]:
    """The stored texts of ``missing``, read as one JSON value each in one statement; {} when none is missing."""
    if not missing:
        return {}
    columns = [ModulePackage.files[item.path].astext for item in missing]
    row = db.query(*columns).filter(ModulePackage.module_id == module_id).first()
    if row is None:
        return {}
    return {item.path: text for item, text in zip(missing, row) if isinstance(text, str)}


__all__ = ["stored_brought"]
