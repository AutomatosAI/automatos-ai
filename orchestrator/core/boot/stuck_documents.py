"""At start, documents left ``processing`` by a worker that was stopped half way are marked failed.

The rule is the one a person's "process again" uses (``document_status.release_stuck_ingest``): a document
noted as started more than ``STUCK_AFTER`` ago is failed, and one with no note of when it started is noted
now, so the next start or the next ask can tell. Only the status changes: no content is touched.
"""
from __future__ import annotations

from datetime import datetime

from sqlalchemy.orm import Session

from core.models.core import Document
from core.utils.exception_telemetry import record_error


def reap_stuck_documents(db: Session, _cutoff: datetime, _now: datetime) -> int:
    """How many documents were marked failed. A surface of ``core.boot.reaper``, whose cutoff is not
    used: an ingestion may rightly take longer than the other surfaces' runs."""
    from core.boot.reaper import OrphanedRunError  # it imports this module
    from modules.rag.ingestion.document_status import release_stuck_ingest

    left = [(row.workspace_id, row.id) for row in db.query(Document).filter(Document.status == "processing").all()]
    failed = [document_id for workspace_id, document_id in left if release_stuck_ingest(db, workspace_id, document_id)]
    if failed:
        record_error(
            subsystem="documents",
            operation="boot_reap",
            error=OrphanedRunError(f"failed {len(failed)} document(s) left processing by a stopped worker"),
            extra={"reaped_ids": failed},
        )
    return len(failed)
