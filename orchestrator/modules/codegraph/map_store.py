"""Writes one index run over a project's stored code map, in one transaction of its own.

- **All or nothing.** The run's session is opened, committed and closed here, so a caller that is
  cancelled or closes its session cannot cut a write short: the old map stays whole, or the new one
  takes its place. Readers see the old map until the commit.
- **One write per project at a time,** by an advisory lock and not by a lock on the project's row,
  which routes update while a write runs.
- **One embedding size for the install.** ``codegraph_symbols`` holds every workspace's symbols in one
  ``vector(N)`` column. The first write of another size resizes it and clears the vectors that no longer
  fit, which searches with the new model could not use. Symbols, files and links stay. The projects that
  lost vectors are marked ``pending``, and the hashes of their files are cleared, so that their next run
  reads those files again.
"""
from __future__ import annotations

import json
import logging
import time
from array import array
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# The write lock's key space ('code'); the project's id is the key in it.
WRITE_LOCK_NAMESPACE = 0x636F6465
_WRITE_LOCK = text("SELECT pg_advisory_xact_lock(:namespace, :pid)")

# A resize waits this long for readers and other projects' writes. After it the run fails, and the old map stays.
_RESIZE_WAIT = text("SET LOCAL lock_timeout = '60s'")
MAX_VECTOR_SIZE = 10000
MAX_INDEXED_VECTOR_SIZE = 2000  # pgvector indexes no longer vectors
_VECTOR_INDEXES = ("idx_codegraph_symbols_embedding", "codegraph_symbols_embedding_idx",
                   "idx_codegraph_symbols_embedding_hnsw")

_INSERT_FILE = text("""
    INSERT INTO codegraph_files
    (project_id, file_path, file_hash, file_size, lines_of_code, language, workspace_id)
    VALUES (:project_id, :file_path, :file_hash, :file_size, :lines_of_code, :language, :workspace_id)
""")
_INSERT_SYMBOL = text("""
    INSERT INTO codegraph_symbols
    (project_id, symbol_type, name, qualified_name, file_path, line_number,
     signature, docstring, code_snippet, embedding, metadata, workspace_id)
    VALUES (:project_id, :symbol_type, :name, :qualified_name, :file_path,
            :line_number, :signature, :docstring, :code_snippet,
            CAST(:embedding AS vector), :metadata, :workspace_id)
""")
_INSERT_LINK = text("""
    INSERT INTO codegraph_relationships
    (project_id, from_symbol_id, to_symbol_id, relationship_type, metadata, workspace_id)
    VALUES (:project_id, :from_symbol_id, :to_symbol_id, :relationship_type, CAST(:metadata AS jsonb), :workspace_id)
""")


@dataclass(frozen=True)
class MapChange:
    """What one index run found in a repository, ready to be written over the project's stored map."""
    project_id: int
    files: List[Dict[str, Any]]
    symbols: List[Dict[str, Any]]
    vectors: List[array]  # one per symbol, in the same order
    vector_size: int  # the size the embedding column must have for them
    relationships: List[Dict[str, Any]]
    gone_paths: List[str]  # indexed before, no longer in the repository
    total_files: int
    started_at: float
    replace_all: bool  # a full re-index: nothing of the old map stays


def write_map(change: MapChange) -> Tuple[int, int]:
    """Write the run over the project's stored map; the map's symbol and link counts. Blocking: call it in
    a thread. Whatever fails is raised, and leaves the old map as it was."""
    from core.database.database import SessionLocal

    with SessionLocal() as db, db.begin():
        return _replace(db, change)


def embedding_column_size(db: Session) -> Optional[int]:
    """The size of the embedding column's vectors; None when there is no such column, or it names no size."""
    size = db.execute(text("""
        SELECT atttypmod FROM pg_attribute
        WHERE attrelid = 'codegraph_symbols'::regclass AND attname = 'embedding' AND NOT attisdropped
    """)).scalar()
    return size if size and size > 0 else None


def _replace(db: Session, change: MapChange) -> Tuple[int, int]:
    """``write_map``'s work, inside its transaction."""
    project = {"pid": change.project_id}
    # A second run on the project waits here, so it sees, and replaces, the first one's rows.
    db.execute(_WRITE_LOCK, {"namespace": WRITE_LOCK_NAMESPACE, **project})
    if db.execute(text("SELECT id FROM codegraph_projects WHERE id = :pid"), project).scalar() is None:
        raise ValueError("The project was deleted while it was being indexed")
    had_map = db.execute(
        text("SELECT EXISTS (SELECT 1 FROM codegraph_symbols WHERE project_id = :pid)"), project).scalar()
    if change.vectors and len(change.vectors[0]) != change.vector_size:
        raise ValueError(f"The embeddings have {len(change.vectors[0])} dimensions, but the embeddings settings "
                         f"say {change.vector_size}")
    # First, while this transaction holds no row of the table: two resizes could otherwise wait on each other.
    cleared = _fit_embedding_column(db, change.vector_size) if change.vectors else []
    _delete_old_rows(db, change)
    for file_data in change.files:
        db.execute(_INSERT_FILE, file_data)
    _store_symbols(db, change)
    _store_links(db, change, must_succeed=had_map)
    counts = _finish_project(db, change)
    if cleared:
        _mark_for_reindex(db, cleared)
    return counts


def _fit_embedding_column(db: Session, size: int) -> List[int]:
    """Give the embedding column ``size``. The projects whose vectors had another size, and are now cleared."""
    if embedding_column_size(db) == size:
        return []
    size = int(size)  # a checked integer before it goes into DDL (type definitions take no bind parameters)
    if not 1 <= size <= MAX_VECTOR_SIZE:
        raise ValueError(f"Invalid embedding dimension: {size}")
    db.execute(_RESIZE_WAIT)
    db.execute(text("LOCK TABLE codegraph_symbols IN ACCESS EXCLUSIVE MODE"))
    if embedding_column_size(db) == size:
        return []  # another run resized it while this one waited
    vector_type = "vector(" + str(size) + ")"
    # A database built by the migrations has no such column until its first index.
    db.execute(text("ALTER TABLE codegraph_symbols ADD COLUMN IF NOT EXISTS embedding " + vector_type))
    cleared = db.execute(
        text("SELECT DISTINCT project_id FROM codegraph_symbols WHERE vector_dims(embedding) <> :size"),
        {"size": size}).scalars().all()
    for index in _VECTOR_INDEXES:
        db.execute(text("DROP INDEX IF EXISTS " + index))
    db.execute(text(
        "ALTER TABLE codegraph_symbols ALTER COLUMN embedding TYPE " + vector_type
        + " USING CASE WHEN vector_dims(embedding) = " + str(size) + " THEN embedding END"
    ))
    _index_embedding_column(db, size)
    logger.info("The code index's embeddings now have %s dimensions; %s projects must be indexed again",
                size, len(cleared))
    return list(cleared)


def _index_embedding_column(db: Session, size: int) -> None:
    """The column's IVFFlat index, when pgvector allows one of this size; search works without it."""
    if size > MAX_INDEXED_VECTOR_SIZE:
        logger.info("Embeddings of %s dimensions cannot be indexed: code search reads them one by one", size)
        return
    try:
        with db.begin_nested():
            db.execute(text(
                "CREATE INDEX idx_codegraph_symbols_embedding ON codegraph_symbols "
                "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
            ))
    except Exception:  # noqa: BLE001 — search falls back to a sequential scan
        logger.exception("Could not create the code index's vector index")


def _delete_old_rows(db: Session, change: MapChange) -> None:
    """Delete what this run replaces: the whole map, or the rows of the files that changed or went."""
    paths = [f["file_path"] for f in change.files] + change.gone_paths
    scope = {"pid": change.project_id, "every": change.replace_all, "paths": paths}
    db.execute(
        text("""
            DELETE FROM codegraph_relationships WHERE project_id = :pid
            AND (:every OR from_symbol_id IN (SELECT id FROM codegraph_symbols WHERE project_id = :pid AND file_path = ANY(:paths))
              OR to_symbol_id IN (SELECT id FROM codegraph_symbols WHERE project_id = :pid AND file_path = ANY(:paths)))
        """),
        scope
    )
    db.execute(
        text("DELETE FROM codegraph_symbols WHERE project_id = :pid AND (:every OR file_path = ANY(:paths))"), scope)
    db.execute(
        text("DELETE FROM codegraph_files WHERE project_id = :pid AND (:every OR file_path = ANY(:paths))"), scope)


def _store_symbols(db: Session, change: MapChange) -> None:
    """Insert the run's symbols with their embeddings."""
    for symbol, vector in zip(change.symbols, change.vectors, strict=True):
        db.execute(_INSERT_SYMBOL, {
            **symbol,
            "embedding": "[" + ",".join(map(str, vector)) + "]",
            "metadata": json.dumps(symbol["metadata"]),
        })


def _store_links(db: Session, change: MapChange, must_succeed: bool) -> None:
    """Insert the run's links. When the database refuses them, a first index keeps its symbols without
    them; a run over a stored map fails, so that the old map keeps its own links."""
    try:
        with db.begin_nested():
            _insert_links(db, change)
    except Exception:
        logger.exception("Could not store the links of project %s", change.project_id)
        if must_succeed:
            raise


def _insert_links(db: Session, change: MapChange) -> None:
    """Match the run's links to the stored symbols and insert them. Raises what the database raises."""
    by_qualified_name: Dict[str, int] = {}
    by_name: Dict[str, List[int]] = defaultdict(list)
    for row in db.execute(
        text("SELECT id, qualified_name, name FROM codegraph_symbols WHERE project_id = :pid"),
        {"pid": change.project_id},
    ):
        by_qualified_name[row.qualified_name] = row.id
        by_name[row.name].append(row.id)
    links = [link for found in change.relationships if (link := _link(found, by_qualified_name, by_name))]
    if links:
        db.execute(_INSERT_LINK, links)
    logger.info("Stored %s links of the %s found in project %s", len(links), len(change.relationships),
                change.project_id)


def _link(found: Mapping[str, Any], by_qualified_name: Mapping[str, int],
          by_name: Mapping[str, List[int]]) -> Optional[Dict[str, Any]]:
    """The row for a link: to a symbol by its qualified name or, when only one has it, by its simple name;
    else an external reference. None when the symbol it starts from is not stored."""
    from_id = by_qualified_name.get(found["from_symbol"])
    if not from_id:
        return None
    name = found["to_symbol"].split("::")[-1]
    to_id = by_qualified_name.get(found["to_symbol"])
    if not to_id:
        same_name = by_name.get(name, [])
        to_id = same_name[0] if len(same_name) == 1 else None
    kind, metadata = found["relationship_type"], found["metadata"]
    if not to_id:
        metadata = {**(metadata or {}), "status": "unresolved", "reason": "not_in_project",
                    "target_name": name, "original_type": kind}
        kind = "external_reference"
    return {"project_id": found["project_id"], "from_symbol_id": from_id, "to_symbol_id": to_id,
            "relationship_type": kind, "metadata": json.dumps(metadata), "workspace_id": found.get("workspace_id")}


def _finish_project(db: Session, change: MapChange) -> Tuple[int, int]:
    """Write the project's new counts, and return them. It is ``active``, or still ``pending`` when another
    project's resize cleared some of its vectors during this run: the next run reads those files again."""
    project = {"pid": change.project_id}
    symbols = db.execute(
        text("SELECT COUNT(*) FROM codegraph_symbols WHERE project_id = :pid"), project).scalar()
    links = db.execute(
        text("SELECT COUNT(*) FROM codegraph_relationships WHERE project_id = :pid"), project).scalar()
    db.execute(
        text("""
            UPDATE codegraph_projects
            SET status = CASE WHEN EXISTS (
                    SELECT 1 FROM codegraph_files WHERE project_id = :pid AND file_hash IS NULL
                ) THEN 'pending' ELSE 'active' END,
                total_files = :files, total_symbols = :symbols,
                total_relationships = :links, last_indexed = NOW(),
                index_duration_seconds = :duration, updated_at = NOW()
            WHERE id = :pid
        """),
        {**project, "files": change.total_files, "symbols": symbols, "links": links,
         "duration": time.time() - change.started_at}
    )
    return symbols, links


def _mark_for_reindex(db: Session, project_ids: List[int]) -> None:
    """After a resize: those of ``project_ids`` that still have symbols with no vector become ``pending``,
    and the files of those symbols are read again by the project's next run, which skips no file without a hash."""
    projects = {"projects": project_ids}
    db.execute(
        text("""
            UPDATE codegraph_files f SET file_hash = NULL
            WHERE f.project_id = ANY(:projects) AND EXISTS (
                SELECT 1 FROM codegraph_symbols s
                WHERE s.project_id = f.project_id AND s.file_path = f.file_path AND s.embedding IS NULL)
        """),
        projects
    )
    db.execute(
        text("""
            UPDATE codegraph_projects SET status = 'pending', updated_at = NOW()
            WHERE id = ANY(:projects) AND status = 'active' AND EXISTS (
                SELECT 1 FROM codegraph_symbols s
                WHERE s.project_id = codegraph_projects.id AND s.embedding IS NULL)
        """),
        projects
    )
