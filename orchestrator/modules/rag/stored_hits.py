"""A document vector is a hit only while the text it was made from is still stored.

S3 Vectors keeps a chunk's vector, the first characters of its text and the file name of the day it was
stored. Postgres keeps the documents and their chunks. A rebuild or a delete whose clean-up failed leaves
vectors behind, and one stored from a temporary file carries that file's name.

``hits_still_stored`` wraps ``RAGService._get_candidates``, so every hit is checked before the fusion, the
reranker or the token budget sees it:

- a hit on a document the workspace does not hold is dropped;
- a hit on a chunk its document no longer has is dropped. A document with no chunk rows at all has
  nothing to compare with, so its hits stay;
- a hit that stays carries its document's name.

The local edition searches the chunk rows themselves: nothing to check there.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from typing import Any, Awaitable, Callable, Dict, FrozenSet, List, NamedTuple, Optional

from sqlalchemy import text

from config import config
from modules.rag.owner_leg import candidate_doc_id

logger = logging.getLogger(__name__)

Candidate = Dict[str, Any]
GetCandidates = Callable[..., Awaitable[List[Candidate]]]

LARGEST_DOCUMENT_ID = 2**31 - 1  # documents.id is a Postgres integer

_STORED_SQL = text("""
    SELECT d.id, d.filename,
           EXISTS (SELECT 1 FROM document_chunks dc WHERE dc.document_id = d.id) AS has_chunks,
           ARRAY(SELECT dc.chunk_index FROM document_chunks dc
                 WHERE dc.document_id = d.id AND dc.chunk_index = ANY(CAST(:indexes AS int[]))) AS held
    FROM documents d
    WHERE d.id = ANY(CAST(:ids AS int[])) AND d.workspace_id = CAST(:workspace_id AS uuid)
""")


class StoredDocument(NamedTuple):
    """What Postgres holds of a document: its name, and which of the chunks asked for."""

    filename: Optional[str]
    has_chunks: bool
    held: FrozenSet[int]


def _document_number(candidate: Candidate) -> Optional[int]:
    """The ``documents`` id a hit names, or None when what it names can be no such id."""
    doc_id = candidate_doc_id(candidate)
    if not doc_id or not doc_id.isdecimal():
        return None
    number = int(doc_id)
    return number if number <= LARGEST_DOCUMENT_ID else None


def _chunk_index(candidate: Candidate) -> Optional[int]:
    index = (candidate.get("metadata") or {}).get("chunk_index")
    return index if isinstance(index, int) else None


def stored_documents(workspace_id: str, candidates: List[Candidate]) -> Dict[int, StoredDocument]:
    """``{document id: what is stored of it}`` for the hits' documents that are in the workspace."""
    ids = sorted({number for number in map(_document_number, candidates) if number is not None})
    if not ids:
        return {}
    indexes = sorted({index for index in map(_chunk_index, candidates) if index is not None})
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        params = {"ids": ids, "indexes": indexes, "workspace_id": workspace_id}
        rows = db.execute(_STORED_SQL, params).fetchall()
    finally:
        db.close()
    return {row.id: StoredDocument(row.filename, row.has_chunks, frozenset(row.held or ())) for row in rows}


def _is_stored(candidate: Candidate, documents: Dict[int, StoredDocument]) -> bool:
    number = _document_number(candidate)
    if number is None:  # names no document of ours: nothing to look up
        return True
    document = documents.get(number)
    if document is None:
        return False
    index = _chunk_index(candidate)
    return index is None or not document.has_chunks or index in document.held


def _under_its_name(candidate: Candidate, documents: Dict[int, StoredDocument]) -> Candidate:
    document = documents.get(_document_number(candidate))
    return {**candidate, "source_file": document.filename} if document and document.filename else candidate


def still_stored(candidates: List[Candidate], workspace_id: str) -> List[Candidate]:
    """The hits whose text is still stored, in their order, under their documents' names. When that
    cannot be read the hits stay as they were found."""
    try:
        documents = stored_documents(workspace_id, candidates)
    except Exception:  # noqa: BLE001 -- logged; a search answers with what it found
        logger.exception("The documents behind a search's hits could not be read; the hits stand unchecked")
        return candidates
    kept = [_under_its_name(c, documents) for c in candidates if _is_stored(c, documents)]
    if len(kept) < len(candidates):
        logger.info("%d vector(s) without their text left out of a search", len(candidates) - len(kept))
    return kept


def hits_still_stored(get_candidates: GetCandidates) -> GetCandidates:
    """Decorate ``RAGService._get_candidates``: only hits whose text is still stored go on."""

    @functools.wraps(get_candidates)
    async def search(self: Any, query: str, limit: int = 20, min_similarity: float = 0.5,
                     workspace_id: Optional[str] = None) -> List[Candidate]:
        found = await get_candidates(self, query, limit=limit, min_similarity=min_similarity, workspace_id=workspace_id)
        workspace = workspace_id or getattr(self, "_workspace_id", None)
        if not found or not workspace or not config.S3_VECTORS_ENABLED:
            return found
        return await asyncio.to_thread(still_stored, found, str(workspace))

    return search


__all__ = ["StoredDocument", "hits_still_stored", "still_stored", "stored_documents"]
