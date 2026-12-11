"""An upload's file that no document keeps is removed (``platform_upload_document``).

The upload tool writes the text to ``UPLOAD_DIR`` before it inserts the document's row
(or replaces an earlier upload of the same name). When that insert or replace fails,
its transaction is rolled back and the file would stay on disk with no row naming it.
``removes_an_unkept_upload`` deletes it then; a file a committed row names is left.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _kept(db: Any, file_path: Path) -> bool:
    """Whether a document row names ``file_path``; True when that cannot be read (the file stays)."""
    from core.models import Document

    try:
        return db.query(Document.id).filter(Document.file_path == str(file_path)).first() is not None
    except Exception:  # logged; the file is left rather than removed under a row
        logger.exception("[PlatformExecutor] could not read whether upload %s is kept", file_path.name)
        return True


def removes_an_unkept_upload(db: Any, file_path: Optional[Path]) -> None:
    """Delete the upload at ``file_path`` when it was written and no document row names it
    (read after the failed transaction was rolled back). Never raises."""
    if file_path is None or not file_path.exists() or _kept(db, file_path):
        return
    try:
        file_path.unlink()
    except OSError:
        logger.exception("[PlatformExecutor] could not remove unkept upload %s", file_path.name)
