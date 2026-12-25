"""A document's new version, put in the place of the one it holds and under the same id.

What refers to a document does so by its id: a citation in an older chat, a pin, a tag, the teams it is
limited to. A new version stored as a document of its own would leave all of them behind.

The new source is stored under a name of its own, and the row points at it only once its text is in the
knowledge base. A version that cannot be processed therefore leaves the document as it was: its text, its
source and, where it has text, its ``completed`` status.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, Optional

from core.workspaces.audit_capture import record_with_cursor
from modules.rag.ingestion.connection import own_connection
from modules.rag.ingestion.records import DocumentType

if TYPE_CHECKING:
    from modules.rag.ingestion.manager import DocumentManager

logger = logging.getLogger(__name__)

_KEY_HASH_CHARS = 12  # of the content hash, in the name a version's source is stored under

# A failed ingestion leaves the old chunks in place (chunk_store), and with them the document is what it was.
_KEEP_OLD_VERSION = """
    UPDATE documents
    SET status = CASE WHEN EXISTS (SELECT 1 FROM document_chunks WHERE document_id = documents.id)
                      THEN 'completed' ELSE 'failed' END
    WHERE id = %s AND status IN ('processing', 'failed')
"""
_RECORDED = ("id", "workspace_id", "filename", "file_type", "file_size", "source_type")  # in the audit log (PRD-313)
_HELD = """
    SELECT id, workspace_id, filename, file_type, file_size, source_type, file_path FROM documents
    WHERE id = %s FOR UPDATE
"""
_HOLDING = """
    SELECT id FROM documents
    WHERE content_hash = %s AND workspace_id = %s AND source_type IS NULL AND status = 'completed'
"""
_POINT_AT_SOURCE = """
    UPDATE documents
    SET filename = %s, file_type = %s, file_size = %s, file_path = %s, content_hash = %s, upload_date = %s
    WHERE id = %s
"""


@dataclass(frozen=True)
class NewVersion:
    """A file on this machine, to become what a document holds."""

    local_path: str
    filename: str
    file_type: DocumentType
    file_size: int
    content_hash: str


async def put_in_place(manager: DocumentManager, document_id: int, version: NewVersion) -> None:
    """Ingest ``version`` under ``document_id``, then point the row at its source and delete the old one.
    Raises when it cannot be processed, with the document as it was."""
    name, source = f"{version.content_hash[:_KEY_HASH_CHARS]}_{version.filename}", None
    try:
        key = await asyncio.to_thread(manager._upload_to_s3, version.local_path, document_id, name)
        source = f"s3://{manager.s3_bucket}/{key}"
        await manager._process_document(document_id, version.local_path, version.file_type, key,
                                        filename=version.filename)
        previous = await asyncio.to_thread(_point_at_source, manager.db_config, document_id, version, source)
    except Exception:
        await asyncio.to_thread(_keep_old_version, manager.db_config, document_id, source)
        raise
    if previous and previous != source:
        await asyncio.to_thread(_delete_source, previous)


def uploads_holding(db_config: Dict[str, Any], workspace_id: str, content_hash: str) -> FrozenSet[int]:
    """The workspace's processed uploads whose source has this hash; never an agent's own output."""
    with own_connection(db_config) as conn:
        cursor = conn.cursor()
        cursor.execute(_HOLDING, (content_hash, workspace_id))
        return frozenset(row[0] for row in cursor.fetchall())


def _point_at_source(db_config: Dict[str, Any], document_id: int, version: NewVersion, source: str) -> Optional[str]:
    """Write the version's source on the row. Returns the source it had before."""
    with own_connection(db_config) as conn:
        cursor = conn.cursor()
        cursor.execute(_HELD, (document_id,))
        row = cursor.fetchone()
        if row is None:
            raise LookupError(f"Document {document_id} was deleted while its new version was processed")
        *kept, previous = row
        before = dict(zip(_RECORDED, kept, strict=True))
        now_held = {"filename": version.filename, "file_type": version.file_type.value, "file_size": version.file_size}
        cursor.execute(_POINT_AT_SOURCE,
                       (*now_held.values(), source, version.content_hash, datetime.now(), document_id))
        record_with_cursor(cursor, "documents", before, {**before, **now_held})
        conn.commit()
    return previous


def _keep_old_version(db_config: Dict[str, Any], document_id: int, source: Optional[str]) -> None:
    """Give a document whose new version failed its status back, and delete that version's ``source``
    unless the document has the same one already. Logged, never raised: the caller is already raising
    why the version failed."""
    try:
        with own_connection(db_config) as conn:
            cursor = conn.cursor()
            cursor.execute(_KEEP_OLD_VERSION, (document_id,))
            cursor.execute(_HELD, (document_id,))
            held = cursor.fetchone()
            conn.commit()
    except Exception:  # noqa: BLE001 -- logged; the version's own failure is what the caller raises
        logger.exception("Could not give document %s its status back", document_id)
        return
    if source and (held is None or held[-1] != source):
        _delete_source(source)


def _delete_source(source: str) -> None:
    """Delete a stored source nothing points at any more. ``remove_source`` logs what it cannot delete."""
    from services.document_removal import remove_source

    remove_source(source)


__all__ = ["NewVersion", "put_in_place", "uploads_holding"]
