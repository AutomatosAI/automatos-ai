"""What a failed Shopify bulk sync stores and answers (``api/shopify.py``).

A catalogue or orders sync keeps its state on ``workspace.settings`` and the
status routes and Auto's sync-status tool hand that state back as it is. So a
failure stores a short fixed reason, and the HTTP error it raises carries a
fixed detail. What Shopify or the connector answered, and the text of an
unexpected error, go to the server log only.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict

from fastapi import HTTPException

logger = logging.getLogger(__name__)

BULK_EXPORT_FAILED = "Shopify could not export the store's data."
BULK_EXPORT_HAS_NO_FILE = "Shopify's export did not return a file to download."
SYNC_FAILED = "The sync failed. Try again in a moment."

_UPSTREAM_STATUS = 502
_FIXED_REASONS = frozenset({BULK_EXPORT_FAILED, BULK_EXPORT_HAS_NO_FILE})


def bulk_export_error(workspace_id: Any, reason: str, upstream: Any) -> HTTPException:
    """The 502 for a bulk export that did not complete: ``reason`` is its detail;
    what the connector answered (``upstream``) is logged and never answered."""
    logger.error("Shopify bulk export failed for workspace %s: %s Answer: %r", workspace_id, reason, upstream)
    return HTTPException(status_code=_UPSTREAM_STATUS, detail=reason)


def sync_error_state(exc: BaseException) -> Dict[str, Any]:
    """The ``status: error`` block a failed sync stores: one of the fixed reasons
    above, never the exception's own text."""
    detail = getattr(exc, "detail", None)
    if isinstance(detail, str) and detail in _FIXED_REASONS:
        reason = detail
    else:
        reason = SYNC_FAILED
        if isinstance(exc, HTTPException):
            logger.warning("Shopify sync stopped (HTTP %s): %s", exc.status_code, detail)
    return {"status": "error", "error": reason, "errored_at": time.time()}
