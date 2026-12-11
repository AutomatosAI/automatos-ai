"""PRD-299 Wave 2 (US-201): what a server key holding ``documents:write`` changes of its workspace's documents.

The rule is wave 1's, PRD-274's (``services/document_key_access.py``): a key reaches only the documents no
team limits and no person keeps, in its own workspace. Every other document (a team's, a person's, another
workspace's) answers a key exactly as one that does not exist, and is never changed. So, on a server key's
turn:

- ``platform_delete_document`` and ``platform_reprocess_document`` find a document only among those the key
  reads (``document_in_reach``); the confirmation a delete asks for names only such a document
  (``modules/tools/execution/subject_targets.py``);
- ``platform_upload_document`` takes the text sent in the call, its one way to take content: it fetches no
  address and reads no file. The call's arguments are bounded (``services/mcp_server/caller.py``,
  ``MAX_WRITE_ARGUMENTS_CHARS``) under the handler's own byte limit. Its duplicate check answers only with a
  document the key reads, and a name a document the key can't read already holds is refused
  (``UPLOAD_CLASH``), as ``POST /api/documents/upload`` refuses it for a key. The document names the key
  (``sdk:<key id>``) as its uploader in ``created_by`` and no user in ``created_by_user_id``;
- an upload's file name is at most ``FILENAME_MAX`` characters, the documents table's column: a longer one is
  refused before anything is written;
- when a store fails, a key is answered a fixed sentence (``what_a_key_is_told``) and the detail goes to the
  log: the upload's failure, and the delete's notes on a stored file or search entries it could not remove;
- the ingestion an upload or a reprocess starts (chunks, embeddings, and the Knowledge Graph's rebuild it
  schedules) is the workspace's own: it is started under ``as_the_workspaces_own``.

A widget turn and Auto's own calls find, upload and name their uploader as before.

``reprocess_document`` is every caller's: it rebuilds the document's chunks in place from its stored source,
as ``POST /api/documents/{id}/reprocess`` does (#835, ``api.documents._reprocess_from_source``), so the
document keeps its id and its uploader and no second document is made. A document being processed now is
not started again: two rebuilds of one document's chunks at once would clear each other's. The call claims
the document in one conditional statement (``claimed``: its status becomes ``processing`` only where it is
not already), so of two calls at once one rebuilds and the other is answered that it is being processed.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.security.surface import as_the_workspaces_own, server_key_principal, server_key_turn

logger = logging.getLogger(__name__)

AUTO_UPLOADER = "auto"  # who an upload names when no key makes it (unchanged)
PROCESSING = "processing"
FAILED = "failed"
NEEDS_AN_ID = "Missing required parameter: document_id"
DOCUMENT_NOT_FOUND = "Document not found"
BEING_PROCESSED = ("Document {id} is being processed now. Reprocess it once that has finished; "
                   "nothing was started.")
NO_SOURCE = "Document {id} has no stored source to rebuild from: upload it again. Nothing was changed."
REPROCESS_FAILED = "Reprocessing document {id} failed; it is marked failed. Try again, or upload it again."
REPROCESSED = "Document '{name}' reprocessed: its chunks and embeddings were made again from its source."
FILENAME_MAX = 255  # documents.filename and documents.original_filename are String(255)
FILENAME_TOO_LONG = f"A document's filename is at most {FILENAME_MAX} characters. Nothing was uploaded."
UPLOAD_FAILED = "The document could not be uploaded just now. Try again later."
FILE_CLEANUP_FAILED = "The stored file could not be removed"
VECTOR_CLEANUP_FAILED = "The document's search entries could not be removed"


def key_narrowed(query: Any) -> Any:
    """``query`` over documents, narrowed on a server key's turn to the documents the key may read; any other
    turn's query as it is."""
    if not server_key_turn():
        return query
    from services.document_key_access import reachable_clause

    return query.filter(reachable_clause())


def document_in_reach(db: Session, workspace_id: UUID, document_id: Any) -> Optional[Any]:
    """The document ``document_id`` names in this workspace, among those the caller may change; None when it
    names none (not an id, not here, or one a server key may not read)."""
    from core.models import Document

    try:
        ident = int(document_id)
    except (TypeError, ValueError):
        return None
    query = db.query(Document).filter(Document.id == ident, Document.workspace_id == workspace_id)
    return key_narrowed(query).first()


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


def what_a_key_is_told(detail: str, fixed: str) -> str:
    """What a failed document call answers: on a server key's turn the fixed sentence ``fixed`` (the caller
    logs the detail); on any other turn ``detail``, as before."""
    return fixed if server_key_turn() else detail


async def reprocess_document(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Re-process a document: its chunks and vector embeddings made again from its stored source, on the
    same document row."""
    document_id = params.get("document_id")
    if not document_id:
        return {"success": False, "error": NEEDS_AN_ID}
    document = document_in_reach(db, workspace_id, document_id)
    if document is None:
        return {"success": False, "error": DOCUMENT_NOT_FOUND}
    if not document.file_path:
        return {"success": False, "error": NO_SOURCE.format(id=document.id)}
    previous_status = document.status
    if not claimed(db, workspace_id, document.id):
        return {"success": False, "error": BEING_PROCESSED.format(id=document.id)}
    return await _rebuilt(db, workspace_id, document, previous_status)


def claimed(db: Session, workspace_id: UUID, document_id: int) -> bool:
    """Whether this call claimed the document for its rebuild: one statement sets its status to ``processing``
    where it is not already, and commits; False, with nothing changed, when another call holds it. The pipeline
    replaces the status when it finishes. ``POST /api/documents/{id}/reprocess`` and the reprocess-all loop
    (``services.document_reprocess_all``) claim the same way."""
    from sqlalchemy import or_, update

    from core.models import Document

    claim = (update(Document)
             .where(Document.id == document_id, Document.workspace_id == workspace_id,
                    or_(Document.status.is_(None), Document.status != PROCESSING))
             .values(status=PROCESSING)
             .execution_options(synchronize_session=False))
    if db.execute(claim).rowcount != 1:
        return False
    db.commit()
    return True


async def _rebuilt(db: Session, workspace_id: UUID, document: Any, previous_status: str) -> Dict[str, Any]:
    """Run the rebuild (the pipeline writes the row's status and chunk count), and answer how it went."""
    from api import documents

    try:
        with as_the_workspaces_own():
            rebuilt = await documents._reprocess_from_source(
                documents.get_document_manager(str(workspace_id)), document.id, document.file_path,
                document.filename)
    except Exception:
        logger.exception("[PlatformExecutor] Reprocess failed for document %s", document.id)
        document.status = FAILED
        db.commit()
        return {"success": False, "error": REPROCESS_FAILED.format(id=document.id)}
    if not rebuilt:
        document.status = previous_status
        db.commit()
        return {"success": False, "error": NO_SOURCE.format(id=document.id)}
    db.refresh(document)
    logger.info("[PlatformExecutor] Reprocessed document %s in place", document.id)
    return {
        "success": document.status != FAILED,
        "document_id": document.id,
        "status": document.status,
        "chunk_count": document.chunk_count or 0,
        "message": REPROCESSED.format(name=document.original_filename or document.filename),
    }


__all__ = ["FILENAME_MAX", "FILENAME_TOO_LONG", "FILE_CLEANUP_FAILED", "UPLOAD_FAILED", "VECTOR_CLEANUP_FAILED",
           "claimed", "document_in_reach", "key_narrowed", "key_upload_refusal", "reprocess_document", "uploader",
           "what_a_key_is_told"]
