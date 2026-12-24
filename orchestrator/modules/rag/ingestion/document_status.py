"""A document row's status while it is ingested: started, failed, or left behind.

Ingestion notes on the row when it started (``doc_metadata.processing_since``) and takes the note
off when it ends. A row still ``processing`` long after that belongs to a worker that was stopped
half way: ``release_stuck_ingest`` marks it failed, so the document can be processed again. A row
``processing`` with no note was claimed a moment ago, or left before there were notes: which of the
two cannot be told, so it gets its note when it is first asked about and is judged by that.

``start_ingest`` and ``mark_failed`` open a connection of their own: the manager runs them in a thread.
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from modules.rag.ingestion.connection import own_connection
from modules.rag.ingestion.records import DocumentStatus, DocumentType, IngestSource

logger = logging.getLogger(__name__)

# Far longer than any one document takes. Should a slow ingestion be overtaken all the same, both
# finish whole: the last to store its chunks replaces the other's (``chunk_store``).
STUCK_AFTER = timedelta(hours=1)

_START = """
    UPDATE documents
    SET doc_metadata = ((CASE WHEN jsonb_typeof(doc_metadata::jsonb) = 'object'
                              THEN doc_metadata::jsonb ELSE '{}'::jsonb END)
                        || jsonb_build_object('processing_since', %s::text))::json
    WHERE id = %s
    RETURNING workspace_id, team_access, filename
"""
_FAIL = """
    UPDATE documents SET status = %s,
        doc_metadata = ((CASE WHEN jsonb_typeof(doc_metadata::jsonb) = 'object'
                              THEN doc_metadata::jsonb ELSE '{}'::jsonb END) - 'processing_since')::json
    WHERE id = %s AND (NOT %s OR status = 'processing')
"""
_RELEASE = text("""
    UPDATE documents SET status = 'failed',
        doc_metadata = CAST((CASE WHEN jsonb_typeof(CAST(doc_metadata AS jsonb)) = 'object'
                                  THEN CAST(doc_metadata AS jsonb) ELSE CAST('{}' AS jsonb) END)
                            - 'processing_since' AS json)
    WHERE id = :document_id AND workspace_id = CAST(:workspace_id AS uuid) AND status = 'processing'
      AND CAST(doc_metadata->>'processing_since' AS timestamptz) < :cutoff
""")
_NOTE = text("""
    UPDATE documents
    SET doc_metadata = CAST((CASE WHEN jsonb_typeof(CAST(doc_metadata AS jsonb)) = 'object'
                                  THEN CAST(doc_metadata AS jsonb) ELSE CAST('{}' AS jsonb) END)
                            || jsonb_build_object('processing_since', CAST(:now AS text)) AS json)
    WHERE id = :document_id AND workspace_id = CAST(:workspace_id AS uuid) AND status = 'processing'
      AND doc_metadata->>'processing_since' IS NULL
""")


def start_ingest(db_config: Dict[str, Any], document_id: int, file_path: str, file_type: DocumentType,
                 filename: Optional[str] = None) -> IngestSource:
    """Note on the row that ingestion starts now, and return what it needs of the row.

    ``filename`` is the document's name as the caller knows it; left out, the row's own is used."""
    with own_connection(db_config) as conn:
        cursor = conn.cursor()
        cursor.execute(_START, (datetime.now(timezone.utc).isoformat(), document_id))
        row = cursor.fetchone()
        if row is None:
            raise LookupError(f"Document {document_id} is not there to ingest")
        conn.commit()
    workspace_id, team_access, stored_name = row
    return IngestSource(
        document_id=document_id, workspace_id=workspace_id,
        filename=filename or stored_name or os.path.basename(file_path),
        file_path=file_path, file_type=file_type, team_access=tuple(team_access or ()),
    )


def mark_failed(db_config: Dict[str, Any], document_id: int, only_if_processing: bool = False) -> None:
    """Mark the document failed. Logged, never raised: the caller is already raising why it failed.

    ``only_if_processing`` is for an ingestion that was cancelled: its last step may still finish in
    its thread, and a document that did complete stays completed."""
    try:
        with own_connection(db_config) as conn:
            conn.cursor().execute(_FAIL, (DocumentStatus.FAILED.value, document_id, only_if_processing))
            conn.commit()
    except Exception:  # noqa: BLE001 -- logged; the ingestion's own failure is what the caller raises
        logger.exception("Could not mark document %s as failed", document_id)


def release_stuck_ingest(db: Session, workspace_id: Any, document_id: int) -> bool:
    """Mark a document failed when it has been ``processing`` for longer than ``STUCK_AFTER``: the
    worker that held it is gone. False for any other document, its status unchanged; one that is
    ``processing`` with no note of since when is noted now, so a later ask can tell."""
    now = datetime.now(timezone.utc)
    row = {"document_id": document_id, "workspace_id": str(workspace_id)}
    if db.execute(_RELEASE, {**row, "cutoff": now - STUCK_AFTER}).rowcount == 1:
        db.commit()
        logger.warning("Document %s was left processing by a stopped worker; it can be processed again", document_id)
        return True
    if db.execute(_NOTE, {**row, "now": now.isoformat()}).rowcount == 1:
        db.commit()
    return False


__all__ = ["STUCK_AFTER", "mark_failed", "release_stuck_ingest", "start_ingest"]
