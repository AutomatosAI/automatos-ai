"""Code search ranks one project's own symbols, exactly, and the code map keeps no vector index.

The table holds every project's symbols. A vector index gives a search the nearest of them all, and the
project's own are picked out of those few: a small project beside a large one got few matches, or none. The
search now reads the project's symbols first and ranks those, so the index has no reader, and a run drops
the one that an older version built. A failure to do so stops no run.

The last test needs pgvector; the others need Postgres, or record the statements.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from modules.codegraph import map_store
from modules.codegraph.codegraph_service import CodeGraphService
from tests.test_code_map_token_and_reindex import (  # noqa: F401 - fixtures used by name
    OLD_VECTOR, REPO, _project, _project_with_vectors, embedding_column, engine, spaces,
)

INDEX_NAMES = ["codegraph_symbols_embedding_idx", "idx_codegraph_symbols_embedding",
               "idx_codegraph_symbols_embedding_hnsw"]


def _change(project_id):
    """A run that found nothing new in the project's repository."""
    return map_store.MapChange(
        project_id=project_id, files=[], symbols=[], vectors=[], vector_size=len(OLD_VECTOR), relationships=[],
        gone_paths=[], total_files=2, started_at=0.0, replace_all=False,
        settings=map_store.ProjectSettings(REPO, "main", []))


def _run_sql(new_session, *statements):
    s = new_session()
    for statement in statements:
        s.execute(text(statement))
    s.commit()
    s.close()


def _indexes(new_session):
    """Those of ``INDEX_NAMES`` that the database has."""
    s = new_session()
    found = s.execute(text("SELECT indexname FROM pg_indexes WHERE tablename = 'codegraph_symbols' "
                           "AND indexname = ANY(:names) ORDER BY indexname"), {"names": INDEX_NAMES}).scalars().all()
    s.close()
    return found


@pytest.fixture
def old_indexes(engine, new_session):  # noqa: F811 - the fixture imported above
    """An index under every name that a vector index has had. On a column every test database has: only the
    names count for the drop."""
    _run_sql(new_session, *(f"CREATE INDEX IF NOT EXISTS {name} ON codegraph_symbols (name)" for name in INDEX_NAMES))
    yield
    s = new_session.sweep()
    s.execute(text("DROP INDEX IF EXISTS " + ", ".join(INDEX_NAMES)))
    s.commit()


def test_a_run_drops_the_vector_index_under_every_name_it_had(new_session, spaces, old_indexes):  # noqa: F811
    pid = _project(new_session, spaces.other)
    assert _indexes(new_session) == INDEX_NAMES
    assert map_store.write_map(_change(pid)) == (2, 1)
    assert _indexes(new_session) == []
    assert map_store.write_map(_change(pid)) == (2, 1)  # and a run that finds none goes on


def test_a_map_is_soon_written_although_its_index_could_not_be_dropped(
        new_session, spaces, old_indexes, caplog):  # noqa: F811
    """Searches queue behind the drop while it waits for the table, so it gives up long before a resize does."""
    pid = _project(new_session, spaces.other)
    reader = new_session()
    reader.execute(text("LOCK TABLE codegraph_symbols IN ACCESS SHARE MODE"))  # a search that takes long
    started = time.monotonic()
    try:
        assert map_store.write_map(_change(pid)) == (2, 1)
    finally:
        reader.close()
    assert time.monotonic() - started < 20
    assert "keeps its old vector index" in caplog.text
    assert _indexes(new_session) == INDEX_NAMES


class _Column:
    """A database whose embedding column has ``size``. It records what else it is asked to run."""

    def __init__(self, size):
        self.size, self.ran = size, []

    def execute(self, statement, params=None):
        sql = " ".join(str(statement).split())
        if "atttypmod" in sql:
            return NS(scalar=lambda: self.size)
        self.ran.append(sql)
        return NS(scalars=lambda: NS(all=lambda: []))


def test_a_new_vector_size_drops_the_index_and_builds_none():
    db = _Column(size=1024)
    map_store._fit_embedding_column(db, 1536)
    drop = next(n for n, sql in enumerate(db.ran) if sql.startswith("DROP INDEX IF EXISTS"))
    resize = next(n for n, sql in enumerate(db.ran) if "ALTER COLUMN embedding TYPE vector(1536)" in sql)
    assert drop < resize and all(name in db.ran[drop] for name in INDEX_NAMES)
    assert not any("CREATE INDEX" in sql for sql in db.ran)


def _search(session, workspace):
    """The names that a search of the workspace's project ``shop`` finds."""
    async def embedded(_query):
        return OLD_VECTOR

    service = CodeGraphService.__new__(CodeGraphService)
    service.db, service.embedding_manager = session, NS(generate_embedding=embedded)
    answer = asyncio.run(service.semantic_search("shop", "the app", workspace_id=workspace))
    return sorted(symbol["name"] for symbol in answer["results"])


def test_a_search_reads_the_projects_own_symbols_before_it_ranks_them():
    asked = []

    class Session:
        def execute(self, statement, params=None):
            asked.append((" ".join(str(statement).split()), params))
            return NS(fetchone=lambda: NS(id=7), fetchall=lambda: [])

        def commit(self):
            pass

    assert _search(Session(), "ws-1") == []
    (project, whose), (search, given) = asked[:2]
    assert "workspace_id = :workspace_id" in project and whose == {"name": "shop", "workspace_id": "ws-1"}
    own, ranked = search.split(") SELECT *")
    assert own.startswith("WITH mine AS MATERIALIZED (") and "WHERE project_id = :project_id" in own
    assert "ORDER BY" not in own and "FROM mine ORDER BY distance LIMIT :limit" in ranked
    assert (given["project_id"], given["limit"]) == (7, 10)


def test_a_small_project_finds_its_matches_beside_a_large_one_that_is_nearer(
        new_session, spaces, embedding_column):  # noqa: F811 - the fixtures imported above
    ours, theirs = (_project_with_vectors(new_session, ws) for ws in (spaces.other, spaces.own))
    _run_sql(
        new_session,
        f"UPDATE codegraph_symbols SET embedding = '[0.3, 0.2, 0.1]' WHERE project_id = {int(ours)}",
        "INSERT INTO codegraph_symbols (project_id, symbol_type, name, qualified_name, file_path, workspace_id, embedding) "
        f"SELECT {int(theirs)}, 'function', 'theirs_' || n, 'big.py::theirs_' || n, 'big.py', "
        f"CAST('{spaces.own}' AS uuid), CAST('{OLD_VECTOR}' AS vector) FROM generate_series(1, 200) AS n",
        f"CREATE INDEX IF NOT EXISTS {INDEX_NAMES[-1]} ON codegraph_symbols USING hnsw (embedding vector_cosine_ops)",
    )
    s = new_session()
    for other_plan in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):  # the planner prefers the vector index
        s.execute(text(f"SET LOCAL {other_plan} = off"))
    assert _search(s, spaces.other) == ["old_app", "old_old"]
    s.close()

    map_store.write_map(_change(ours))
    assert _indexes(new_session) == []
    assert _search(new_session(), spaces.other) == ["old_app", "old_old"]
