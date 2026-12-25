"""Writes one index run over a project's stored code map, in one transaction of its own.

- **All or nothing.** The run's session is opened, committed and closed here, so a caller that is
  cancelled or closes its session cannot cut a write short: the old map stays whole, or the new one
  takes its place. Readers see the old map until the commit.
- **What a project is indexed from goes with its map.** A run with another repository, branch or exclude
  patterns than the stored ones stores its own here, so a run that fails leaves the project, its later
  re-indexes and the pushes it follows as they were. A run that brings none writes nothing when another run
  has stored others meanwhile: the map would no longer be of what the project says.
- **One write per project at a time,** by an advisory lock and not by a lock on the project's row,
  which routes update while a write runs.
- **Files that did not change keep their links.** A run that reads only the changed files matches again the
  links from unchanged files into them, by name. A link whose symbol is gone becomes an external reference,
  and one whose symbol is new, or back, becomes a link again.
- **A call on an object is a link only when the object fits.** ``rows.get()`` is not a call of the project's
  one ``get``: the object must be the caller's own (``self``), be named after the symbol's class, file or
  folder (``shop.save()`` and ``Shop.save``), or call a symbol of its own file. Else it is an external reference.
- **One embedding size for the install.** ``codegraph_symbols`` holds every workspace's symbols in one
  ``vector(N)`` column. The first write of another size resizes it and clears the vectors that no longer
  fit, which searches with the new model could not use. Symbols, files and links stay. The projects that
  lost vectors are marked ``pending``, and the hashes of their files are cleared, so that their next run
  reads those files again.
- **No index on the vectors.** A search ranks every vector of its one project. An index would hold every
  project's vectors and give a search the nearest of them all, few or none of them its own. A run drops the
  index that an older version built.
"""
from __future__ import annotations

import json
import logging
import time
from array import array
from collections import defaultdict
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Dict, List, Mapping, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from core.workspaces.audit_capture import changes_to
from modules.codegraph.project_checks import public_source_url

logger = logging.getLogger(__name__)

DEFAULT_BRANCH = "main"  # of a new project whose caller names none, and of one stored without a branch

# The write lock's key space ('code'); the project's id is the key in it.
WRITE_LOCK_NAMESPACE = 0x636F6465
_WRITE_LOCK = text("SELECT pg_advisory_xact_lock(:namespace, :pid)")

# A resize waits this long for readers and other projects' writes. After it the run fails, and the old map stays.
_LOCK_WAIT = text("SET LOCAL lock_timeout = '60s'")
# Dropping the vector index waits only this long: every search that comes meanwhile queues behind it, and holds up
# its server. After it the run goes on, and the next one tries again.
_DROP_LOCK_WAIT = text("SET LOCAL lock_timeout = '2s'")
MAX_VECTOR_SIZE = 10000
# Every name an install's vector index has had.
_DROP_VECTOR_INDEXES = text(
    "DROP INDEX IF EXISTS idx_codegraph_symbols_embedding, codegraph_symbols_embedding_idx, "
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
# The links of unchanged files that a run of the changed ones must match again: into a file that changed or
# went, or to a name that no symbol had and one of the new symbols has.
_LINKS_TO_MATCH_AGAIN = text("""
    SELECT r.id, r.from_symbol_id, r.relationship_type, r.metadata, r.workspace_id, target.qualified_name AS target
    FROM codegraph_relationships r
    JOIN codegraph_symbols source ON source.id = r.from_symbol_id
    LEFT JOIN codegraph_symbols target ON target.id = r.to_symbol_id
    WHERE r.project_id = :pid AND source.file_path <> ALL(CAST(:paths AS text[]))
      AND (target.file_path = ANY(CAST(:paths AS text[]))
           OR (r.to_symbol_id IS NULL AND r.metadata->>'target_name' = ANY(CAST(:names AS text[]))))
""")
# What an external reference's metadata says about its target, beside what the parser found.
_UNRESOLVED_KEYS = frozenset({"status", "reason", "target_name", "original_type"})
# The caller's own object, class or module, in one language or another.
_OWN_RECEIVERS = frozenset({"self", "Self", "cls", "this", "super", "crate"})


@dataclass(frozen=True)
class ProjectSettings:
    """What a project is indexed from: its later re-indexes read the same, and pushes to the branch start one."""
    source_url: Optional[str]
    branch: str
    exclude_patterns: List[str]

    @classmethod
    def of_row(cls, project: Any) -> ProjectSettings:
        """The ones in a ``codegraph_projects`` row."""
        return cls(public_source_url(project.source_url), project.branch or DEFAULT_BRANCH,
                   list(project.exclude_patterns or []))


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
    settings: ProjectSettings  # what the run read
    new_settings: bool = False  # they are the run's own, to be stored with its map; else the project's, as it began


@dataclass(frozen=True)
class _Target:
    """A stored symbol that a link may lead to."""
    id: int
    file_path: str
    class_name: Optional[str]


def write_map(change: MapChange) -> Tuple[int, int]:
    """Write the run over the project's stored map; the map's symbol and link counts. Blocking: call it in
    a thread. Whatever fails is raised, and leaves the old map as it was."""
    from core.database.database import SessionLocal

    try:
        with SessionLocal() as db, db.begin():
            db.execute(_DROP_LOCK_WAIT)
            db.execute(_DROP_VECTOR_INDEXES)
    except SQLAlchemyError:
        logger.exception("The code index keeps its old vector index until the next run")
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
    _check_project(db, change)
    had_map = db.execute(
        text("SELECT EXISTS (SELECT 1 FROM codegraph_symbols WHERE project_id = :pid)"), project).scalar()
    if change.vectors and len(change.vectors[0]) != change.vector_size:
        raise ValueError(f"The embeddings have {len(change.vectors[0])} dimensions, but the embeddings settings "
                         f"say {change.vector_size}")
    # First, while this transaction holds no row of the table: two resizes could otherwise wait on each other.
    cleared = _fit_embedding_column(db, change.vector_size) if change.vectors else []
    kept_links = [] if change.replace_all else _take_links_to_match_again(db, change)
    _delete_old_rows(db, change)
    for file_data in change.files:
        db.execute(_INSERT_FILE, file_data)
    _store_symbols(db, change)
    _store_links(db, change, kept_links, must_succeed=had_map)
    if change.new_settings:
        _store_settings(db, change.project_id, change.settings)
    counts = _finish_project(db, change)
    if cleared:
        _mark_for_reindex(db, cleared)
    return counts


def _check_project(db: Session, change: MapChange) -> None:
    """Raise ``ValueError`` when the project went while the run read its repository, or is now indexed from
    something else than the run read. Call it under the write lock: no other run stores settings then."""
    stored = db.execute(
        text("SELECT source_url, branch, exclude_patterns FROM codegraph_projects WHERE id = :pid"),
        {"pid": change.project_id}).fetchone()
    if stored is None:
        raise ValueError("The project was deleted while it was being indexed")
    if not change.new_settings and ProjectSettings.of_row(stored) != change.settings:
        raise ValueError("Another run changed the project's repository, branch or exclude patterns while this one "
                         "read the old ones. The project keeps the other run's map")


def _fit_embedding_column(db: Session, size: int) -> List[int]:
    """Give the embedding column ``size``. The projects whose vectors had another size, and are now cleared."""
    if embedding_column_size(db) == size:
        return []
    size = int(size)  # a checked integer before it goes into DDL (type definitions take no bind parameters)
    if not 1 <= size <= MAX_VECTOR_SIZE:
        raise ValueError(f"Invalid embedding dimension: {size}")
    db.execute(_LOCK_WAIT)
    db.execute(text("LOCK TABLE codegraph_symbols IN ACCESS EXCLUSIVE MODE"))
    if embedding_column_size(db) == size:
        return []  # another run resized it while this one waited
    vector_type = "vector(" + str(size) + ")"
    # A database built by the migrations has no such column until its first index.
    db.execute(text("ALTER TABLE codegraph_symbols ADD COLUMN IF NOT EXISTS embedding " + vector_type))
    cleared = db.execute(
        text("SELECT DISTINCT project_id FROM codegraph_symbols WHERE vector_dims(embedding) <> :size"),
        {"size": size}).scalars().all()
    db.execute(_DROP_VECTOR_INDEXES)  # still there when the drop before this write failed
    db.execute(text(
        "ALTER TABLE codegraph_symbols ALTER COLUMN embedding TYPE " + vector_type
        + " USING CASE WHEN vector_dims(embedding) = " + str(size) + " THEN embedding END"
    ))
    logger.info("The code index's embeddings now have %s dimensions; %s projects must be indexed again",
                size, len(cleared))
    return list(cleared)


def _replaced_paths(change: MapChange) -> List[str]:
    """The files whose rows this run replaces: the ones it read, and the ones that are gone."""
    return [f["file_path"] for f in change.files] + change.gone_paths


def _take_links_to_match_again(db: Session, change: MapChange) -> List[Dict[str, Any]]:
    """Remove the links of unchanged files that this run's symbols change, and return them as the parser
    found them, for ``_insert_links`` to match with the new symbols. Call it before the old symbols go."""
    rows = db.execute(_LINKS_TO_MATCH_AGAIN, {
        "pid": change.project_id, "paths": _replaced_paths(change),
        "names": sorted({symbol["name"] for symbol in change.symbols}),
    }).all()
    if rows:
        db.execute(text("DELETE FROM codegraph_relationships WHERE project_id = :pid AND id = ANY(:ids)"),
                   {"pid": change.project_id, "ids": [row.id for row in rows]})
    return [_as_found(change.project_id, row) for row in rows]


def _as_found(project_id: int, row: Any) -> Dict[str, Any]:
    """A stored link as the parser found it, with the id of the stored symbol it starts from."""
    stored = row.metadata or {}
    return {
        "project_id": project_id,
        "from_symbol_id": row.from_symbol_id,
        "to_symbol": row.target or stored["target_name"],
        "relationship_type": stored.get("original_type", row.relationship_type),
        "metadata": {key: value for key, value in stored.items() if key not in _UNRESOLVED_KEYS},
        "workspace_id": row.workspace_id,
    }


def _delete_old_rows(db: Session, change: MapChange) -> None:
    """Delete what this run replaces: the whole map, or the rows of the files that changed or went."""
    scope = {"pid": change.project_id, "every": change.replace_all, "paths": _replaced_paths(change)}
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


def _store_links(db: Session, change: MapChange, kept_links: List[Dict[str, Any]], must_succeed: bool) -> None:
    """Insert the run's links, and the ones of unchanged files that it matches again. When the database
    refuses them, a first index keeps its symbols without them; a run over a stored map fails, so that the
    old map keeps its own links."""
    try:
        with db.begin_nested():
            _insert_links(db, change, kept_links)
    except Exception:
        logger.exception("Could not store the links of project %s", change.project_id)
        if must_succeed:
            raise


def _insert_links(db: Session, change: MapChange, kept_links: List[Dict[str, Any]]) -> None:
    """Match the links to the stored symbols and insert them. Raises what the database raises."""
    by_qualified_name: Dict[str, int] = {}
    by_name: Dict[str, List[_Target]] = defaultdict(list)
    for row in db.execute(
        text("SELECT id, qualified_name, name, file_path, metadata->>'parent_class' AS class_name "
             "FROM codegraph_symbols WHERE project_id = :pid"),
        {"pid": change.project_id},
    ):
        by_qualified_name[row.qualified_name] = row.id
        by_name[row.name].append(_Target(row.id, row.file_path, row.class_name))
    to_match = [*change.relationships, *kept_links]
    links = [link for found in to_match if (link := _link(found, by_qualified_name, by_name))]
    if links:
        db.execute(_INSERT_LINK, links)
    logger.info("Stored %s links of the %s found in project %s", len(links), len(to_match),
                change.project_id)


def _link(found: Mapping[str, Any], by_qualified_name: Mapping[str, int],
          by_name: Mapping[str, List[_Target]]) -> Optional[Dict[str, Any]]:
    """The row for a link: to a symbol by its qualified name or, when only one has it, by its simple name
    (``_fits``); else an external reference. None when the symbol it starts from is not stored."""
    from_id = found.get("from_symbol_id") or by_qualified_name.get(found["from_symbol"])
    if not from_id:
        return None
    name = found["to_symbol"].split("::")[-1]
    to_id = by_qualified_name.get(found["to_symbol"])
    if not to_id:
        same_name = by_name.get(name, [])
        to_id = same_name[0].id if len(same_name) == 1 and _fits(found, from_id, same_name[0]) else None
    kind, metadata = found["relationship_type"], found["metadata"]
    if not to_id:
        metadata = {**(metadata or {}), "status": "unresolved", "reason": "not_in_project",
                    "target_name": name, "original_type": kind}
        kind = "external_reference"
    return {"project_id": found["project_id"], "from_symbol_id": from_id, "to_symbol_id": to_id,
            "relationship_type": kind, "metadata": json.dumps(metadata), "workspace_id": found.get("workspace_id")}


def _fits(found: Mapping[str, Any], from_id: int, target: _Target) -> bool:
    """Whether a link found by a simple name can lead to the one symbol with it. A call on an object that is
    not the caller's own needs more than the method's name: every project has its own ``get``."""
    metadata = found["metadata"] or {}
    receiver = metadata.get("receiver")
    if receiver is None or receiver in _OWN_RECEIVERS:
        return True
    if metadata.get("file") == target.file_path and target.id != from_id:  # ``get`` calling ``rows.get()``
        return True
    path = PurePosixPath(target.file_path)
    called = _plain(receiver)
    return bool(called) and called in {_plain(name) for name in (target.class_name or "", path.stem, path.parent.name)}


def _plain(name: str) -> str:
    """A name as every spelling of it reads: ``user_service`` is ``UserService``."""
    return name.replace("_", "").casefold()


def _store_settings(db: Session, project_id: int, settings: ProjectSettings) -> None:
    """Store what the run was indexed from. Call it once the map is written: it locks the project's row."""
    with changes_to(db, "codegraph_projects", id=project_id):
        db.execute(
            text("UPDATE codegraph_projects SET source_url = :url, branch = :branch, "
                 "exclude_patterns = CAST(:excludes AS text[]) WHERE id = :id"),
            {"id": project_id, "url": settings.source_url, "branch": settings.branch,
             "excludes": settings.exclude_patterns}
        )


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
