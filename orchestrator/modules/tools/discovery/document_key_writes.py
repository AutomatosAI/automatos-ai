"""PRD-299 Wave 2 (US-201): what a server key holding ``documents:write`` changes of its workspace's documents.

The rule is wave 1's, PRD-274's (``services/document_key_access.py``): a key reaches only the documents no
team limits and no person keeps, in its own workspace. Every other document (a team's, a person's, another
workspace's) answers a key exactly as one that does not exist, and is never changed. So, on a server key's
turn:

- ``platform_delete_document`` and ``platform_reprocess_document`` find a document only among those the key
  reads (``handlers_documents._reachable_documents``, the reach of the turn's own list); the confirmation a
  delete asks for names only such a document (``modules/tools/execution/subject_targets.py``);
- ``platform_upload_document`` takes the text sent in the call, its one way to take content: it fetches no
  address and reads no file. The call's arguments are bounded (``services/mcp_server/caller.py``,
  ``MAX_WRITE_ARGUMENTS_CHARS``) under the handler's own byte limit. Its duplicate check answers only with a
  document the key reads, and a name a document the key can't read already holds is refused
  (``UPLOAD_CLASH``), as ``POST /api/documents/upload`` refuses it for a key. The document names the key
  (``sdk:<key id>``) as its uploader in ``created_by`` and no user in ``created_by_user_id``;
- an upload's file name is at most ``FILENAME_MAX`` characters, the documents table's column: a longer one is
  refused before anything is written;
- when a store fails, a key, like every caller, is answered a fixed sentence and the detail goes to the log:
  the upload's failure (``UPLOAD_FAILED``), and the delete's notes on a stored file or vector embeddings it
  could not remove;
- the ingestion an upload or a reprocess starts (chunks, embeddings, and the Knowledge Graph's rebuild it
  schedules) is the workspace's own: it is started under ``as_the_workspaces_own``.

A widget turn and Auto's own calls find, upload and name their uploader as before.

``rebuilt_in_place`` is every caller's reprocess, once ``handlers_documents.reprocess_document`` has found the
document and its source: it rebuilds the document's chunks in place from its stored source, as
``POST /api/documents/{id}/reprocess`` does (#835, ``api.documents._reprocess_from_source``), so the
document keeps its id and its uploader and no second document is made. A document being processed now is
not started again: two rebuilds of one document's chunks at once would clear each other's. The call claims
the document in one conditional statement (``claimed``: its status becomes ``processing`` only where it is
not already), so of two calls at once one rebuilds and the other is answered that it is being processed.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.database.read_release import release_if_read_only
from core.security.surface import as_the_workspaces_own, server_key_principal, server_key_turn

logger = logging.getLogger(__name__)

AUTO_UPLOADER = "auto"  # who an upload names when no key makes it (unchanged)
PROCESSING = "processing"
FAILED = "failed"
BEING_PROCESSED = ("Document {id} is being processed now. Reprocess it once that has finished; "
                   "nothing was started.")
# What a reprocess answers when it cannot rebuild; the detail is in the log.
REPROCESS_FAILED = "Reprocessing failed."
REPROCESS_SOURCE_UNREACHABLE = "S3 file not accessible"
REPROCESS_NO_SOURCE = "The document's source file could not be read, so nothing was reprocessed."
REPROCESSED = "Document '{name}' reprocessed: its chunks and embeddings were made again from its source."
FILENAME_MAX = 255  # documents.filename and documents.original_filename are String(255)
FILENAME_TOO_LONG = f"A document's filename is at most {FILENAME_MAX} characters. Nothing was uploaded."
UPLOAD_FAILED = "The document could not be uploaded."
# The note of when it started is the ingestion's own (modules/rag/ingestion/document_status), written with
# the claim: a document whose worker stops before the ingestion begins is released an hour after it too.
_CLAIM = text("""
    UPDATE documents
    SET status = 'processing',
        doc_metadata = CAST((CASE WHEN jsonb_typeof(CAST(doc_metadata AS jsonb)) = 'object'
                                  THEN CAST(doc_metadata AS jsonb) ELSE CAST('{}' AS jsonb) END)
                            || jsonb_build_object('processing_since', CAST(:now AS text)) AS json)
    WHERE id = :document_id AND workspace_id = CAST(:workspace_id AS uuid)
      AND status IS DISTINCT FROM 'processing'
""")


def uploader() -> str:
    """Who an upload or a replacement names: a server key as ``sdk:<key id>``, else Auto, as before."""
    return server_key_principal() or AUTO_UPLOADER


def _the_keys_context(workspace_id: UUID) -> Any:
    """The server key's turn as its REST routes see their caller (``core.auth.server_key_gate``), so the
    upload is held to PRD-274's own rule, not a copy of it."""
    from core.auth.server_key_gate import SDK_KEY_AUTH_TYPE

    return SimpleNamespace(auth_type=SDK_KEY_AUTH_TYPE, workspace_id=workspace_id,
                           user=SimpleNamespace(id=server_key_principal()))


def key_upload_refusal(db: Session, workspace_id: UUID, filename: str, file_type: str) -> Optional[Dict[str, Any]]:
    """On a server key's turn, the refusal of an upload whose file name is longer than the documents table
    holds, or that would write where a document the key can't read already is
    (``services.document_key_access.clashes_with_unreachable``); None otherwise, and on any other turn."""
    if not server_key_turn():
        return None
    if len(filename) > FILENAME_MAX:
        return {"success": False, "error": FILENAME_TOO_LONG}
    from services.document_key_access import UPLOAD_CLASH, clashes_with_unreachable

    if clashes_with_unreachable(db, _the_keys_context(workspace_id), filename, file_type):
        return {"success": False, "error": UPLOAD_CLASH}
    return None


async def rebuilt_in_place(db: Session, workspace_id: UUID, document: Any) -> Dict[str, Any]:
    """Claim ``document`` and make its chunks and vector embeddings again from its stored source, on the same
    document row; answered that it is being processed when another call holds it."""
    previous_status = document.status
    if not claimed(db, workspace_id, document.id):
        return {"success": False, "error": BEING_PROCESSED.format(id=document.id)}
    return await _rebuilt(db, workspace_id, document, previous_status)


def claimed(db: Session, workspace_id: UUID, document_id: int) -> bool:
    """Whether this call claimed the document for its rebuild: one statement sets its status to ``processing``
    where it is not already, notes when, and commits; False, with nothing changed, when another call holds it.
    The pipeline replaces the status when it finishes. ``POST /api/documents/{id}/reprocess`` and the
    reprocess-all loop (``services.document_reprocess_all``) claim the same way."""
    row = {"document_id": document_id, "workspace_id": str(workspace_id),
           "now": datetime.now(timezone.utc).isoformat()}
    if db.execute(_CLAIM, row).rowcount != 1:
        return False
    db.commit()
    return True


async def _rebuilt(db: Session, workspace_id: UUID, document: Any, previous_status: str) -> Dict[str, Any]:
    """Run the rebuild (the pipeline writes the row's status and chunk count), and answer how it went."""
    from api import documents

    source = (document.id, document.file_path, document.filename)
    release_if_read_only(db)  # no connection is held while the document is read and embedded
    try:
        with as_the_workspaces_own():
            rebuilt = await documents._reprocess_from_source(
                documents.get_document_manager(str(workspace_id)), *source)
    except Exception:
        logger.exception("[PlatformExecutor] Reprocess failed for document %s", source[0])
        document.status = FAILED
        db.commit()
        return {"success": False, "error": REPROCESS_FAILED}
    if not rebuilt:
        document.status = previous_status
        db.commit()
        return {"success": False, "error": REPROCESS_NO_SOURCE}
    db.refresh(document)
    logger.info("[PlatformExecutor] Reprocessed document %s in place", document.id)
    return {
        "success": document.status != FAILED,
        "document_id": document.id,
        "original_document_id": document.id,
        "status": document.status,
        "chunk_count": document.chunk_count or 0,
        "message": REPROCESSED.format(name=document.original_filename or document.filename),
    }


__all__ = ["BEING_PROCESSED", "FILENAME_MAX", "FILENAME_TOO_LONG", "REPROCESS_FAILED", "REPROCESS_NO_SOURCE",
           "REPROCESS_SOURCE_UNREACHABLE", "UPLOAD_FAILED", "claimed", "key_upload_refusal", "rebuilt_in_place",
           "uploader"]
