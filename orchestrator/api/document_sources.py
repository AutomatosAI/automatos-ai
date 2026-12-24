"""Where a document's stored source is read from: the local disk, or a copy fetched from object storage."""
from __future__ import annotations

import logging
import os
import tempfile
from typing import Optional

logger = logging.getLogger(__name__)


def local_source(file_path: str, filename: Optional[str]) -> tuple[str, Optional[str]]:
    """A document's stored source as a local path. An ``s3://`` source is
    downloaded to a temp file, returned second for the caller to delete; a
    source that cannot be fetched comes back as an empty path."""
    if not file_path.startswith("s3://"):
        return file_path, None
    from core.storage import get_s3_client

    bucket, _, key = file_path[len("s3://"):].partition("/")
    suffix = os.path.splitext(filename)[1] if filename else ""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.close()
    try:
        get_s3_client().download_file(bucket, key, tmp.name)
    except Exception:
        logger.exception("Could not fetch %s to reprocess it", file_path)
        os.unlink(tmp.name)
        return "", None
    return tmp.name, tmp.name


__all__ = ["local_source"]
