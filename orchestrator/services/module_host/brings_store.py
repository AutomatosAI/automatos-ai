"""PRD-290 §5.2 — what a stored package brings, read from the install's copy of its files.

``stored_brought(db, package, manifest)`` answers the files of the package's ``marketplace-item`` parts, read
(``brings.read_item``) and checked together (``brings.checked_together``). Each file is taken once from the
per-process map, keyed by its path and the sha256 the manifest lists, when this process read that text before: the
values found are kept for this read, so a file the map drops meanwhile (another request filling it) is never read
again from nothing. Only the files not found there are read from ``module_packages.files``, one JSON value each. A
module that brings nothing reads no file text, so the module list, the switches and the menu stay as cheap as they
were (PRD-288 §9.2).

A package stored without all its files brings nothing yet (it is not present, so it cannot be switched on). A
stored file that is missing, not text, or no longer reads (a rule tightened since the package was added) is
``ManifestRefused`` naming the file: switching on and replacing a copy refuse, with that sentence, rather than add
nothing or half of it. The Modules screen's row (``brought_or_nothing``) logs it and shows nothing.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage
from services.module_host.brings import REFUSAL_CODE, Brought, brought_cache, checked_together, item_files, read_item
from services.module_host.errors import ManifestRefused, shown
from services.module_host.manifest import Manifest, PartFile

logger = logging.getLogger(__name__)

NOT_STORED = ("The file {path} is not held in this install's copy of the package. Add the package again with all "
              "its files.")


def stored_brought(db: Session, package: ModulePackage, manifest: Manifest) -> Tuple[Brought, ...]:
    """What the stored ``package`` brings (module docstring); () when it brings nothing, or nothing yet.
    ``ManifestRefused`` naming the first stored file that is missing or no longer reads."""
    listed = item_files(manifest)
    if not listed or not package.all_files_stored:
        return ()
    cached: Dict[str, Optional[Brought]] = {item.path: brought_cache.get((item.path, item.sha256)) for item in listed}
    texts = _texts(db, package.module_id, [item for item in listed if cached[item.path] is None])
    absent = next((item.path for item in listed if cached[item.path] is None and item.path not in texts), None)
    if absent is not None:
        raise ManifestRefused(REFUSAL_CODE, NOT_STORED.format(path=shown(absent)))
    return checked_together(tuple(cached[item.path] or read_item(item, texts[item.path]) for item in listed))


def brought_or_nothing(db: Session, package: ModulePackage, manifest: Manifest) -> Tuple[Brought, ...]:
    """``stored_brought`` for a screen that only shows it: a stored file that no longer reads is logged, and
    nothing is shown."""
    try:
        return stored_brought(db, package, manifest)
    except ManifestRefused as refused:
        logger.warning("[module-host] what %s brings no longer reads (%s): none of it is shown", package.module_id,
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


__all__ = ["NOT_STORED", "brought_or_nothing", "stored_brought"]
