"""The whole text of the documents a search matched, for the viewer beside the chat.

A search answers with passages; the viewer opens the whole document. The rows of all matched
documents are read together, and no database connection is held while the originals are
downloaded. Everything here blocks (the database, object storage), so async code calls it on a
worker thread.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from typing import Any, Dict, Iterable, List, Optional

from sqlalchemy import text

logger = logging.getLogger(__name__)

# The tools whose answer is a list of matched documents.
DOCUMENT_SEARCH_TOOLS = frozenset({"search_knowledge", "search_documents", "semantic_search"})

# File types whose original is plain text. Any other type is shown as its extracted passages.
_TEXT_EXTENSIONS = frozenset({
    ".md", ".txt", ".json", ".csv", ".yaml", ".yml",
    ".xml", ".html", ".htm", ".py", ".js", ".ts", ".tsx",
    ".jsx", ".go", ".rs", ".java", ".rb", ".sh", ".toml",
})
_S3_SCHEME = "s3://"
_PARALLEL_DOWNLOADS = 4

_FILES = text("SELECT id, file_path, filename FROM documents WHERE id = ANY(CAST(:ids AS int[]))")
_CHUNKS = text(
    "SELECT document_id, content FROM document_chunks WHERE document_id = ANY(CAST(:ids AS int[])) "
    "ORDER BY document_id, (metadata->>'chunk_index')::int NULLS LAST, id"
)


def with_whole_text(frontend_data: Dict[str, Any]) -> Dict[str, Any]:
    """``frontend_data`` with the whole text on each document that has an id. A document whose
    text cannot be read keeps the matched passages the formatter gave it."""
    documents = frontend_data.get("documents")
    if not documents:
        return frontend_data
    texts = whole_texts(doc.get("document_id") for doc in documents)
    return {**frontend_data, "documents": [_filled(doc, texts) for doc in documents]}


def _filled(doc: Dict[str, Any], texts: Dict[int, str]) -> Dict[str, Any]:
    whole = texts.get(_as_id(doc.get("document_id")))
    if not whole:
        return doc
    return {**doc, "full_content": whole, "content": whole, "has_full_content": True}


def whole_texts(document_ids: Iterable[Any]) -> Dict[int, str]:
    """The whole text of each document that has one: the original file when it is plain text, else
    its stored passages in order. The caller has already dropped the documents its reader may not
    see. A failed read is logged and leaves the document out."""
    ids = sorted({number for number in map(_as_id, document_ids) if number is not None})
    if not ids:
        return {}
    try:
        originals = _downloaded(_text_files(ids))
        missing = [number for number in ids if number not in originals]
        return {**(_joined_chunks(missing) if missing else {}), **originals}
    except Exception:
        logger.exception("[FullContent] The matched documents could not be read in full")
        return {}


def _as_id(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _text_files(ids: List[int]) -> Dict[int, str]:
    """The address of each document's original, for those kept as plain text in object storage."""
    from core.database.database import engine

    with engine.connect() as conn:
        rows = conn.execute(_FILES, {"ids": ids}).fetchall()
    return {
        number: path
        for number, path, filename in rows
        if str(path or "").startswith(_S3_SCHEME)
        and PurePosixPath(str(filename or "")).suffix.lower() in _TEXT_EXTENSIONS
    }


def _downloaded(files: Dict[int, str]) -> Dict[int, str]:
    if not files:
        return {}
    with ThreadPoolExecutor(max_workers=min(len(files), _PARALLEL_DOWNLOADS)) as pool:
        contents = list(pool.map(_download, files.values()))
    return {number: content for number, content in zip(files, contents) if content}


def _download(address: str) -> str:
    """The text file at an ``s3://`` address, or "" when it cannot be read."""
    bucket, _, key = address.removeprefix(_S3_SCHEME).partition("/")
    if not key:
        return ""
    try:
        from core.storage import get_s3_client

        return get_s3_client().get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
    except Exception:
        logger.exception("[FullContent] An original could not be downloaded; its stored passages are used")
        return ""


def _joined_chunks(ids: List[int]) -> Dict[int, str]:
    from core.database.database import engine

    with engine.connect() as conn:
        rows = conn.execute(_CHUNKS, {"ids": ids}).fetchall()
    chunks: Dict[int, List[str]] = {}
    for number, content in rows:
        if content:
            chunks.setdefault(number, []).append(content)
    return {number: "\n\n".join(parts) for number, parts in chunks.items()}
