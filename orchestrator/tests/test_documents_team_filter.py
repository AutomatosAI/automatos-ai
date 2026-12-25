"""PRD-158 S3 — server-side team filtering on GET /api/documents + per-team counts.

Integration: a >100-doc fixture proves the filter and counts are computed in SQL
(server-side), not the old client-side ≤100 hack.
"""

from __future__ import annotations

import os
import types
import uuid
from pathlib import Path

for _k in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
    os.environ.setdefault(_k, "test")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "5432")

import pytest  # noqa: E402


def _seed(db, ws, n, team_access_sql):
    from sqlalchemy import text

    db.execute(
        text(
            "INSERT INTO documents (filename, workspace_id, team_access, status, upload_date) "
            f"SELECT 'doc'||g, CAST(:ws AS uuid), {team_access_sql}, 'processed', NOW() "
            "FROM generate_series(1, :n) g"
        ),
        {"ws": ws, "n": n},
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_team_filter_and_counts_are_server_side(db_session, seed_workspace):
    from api.documents import list_documents, document_team_counts

    ws = seed_workspace()  # FK parent for documents.workspace_id
    # 120 docs total: 60 support, 40 sales, 20 public — exceeds the 100 page.
    _seed(db_session, ws, 60, "ARRAY['support']")
    _seed(db_session, ws, 40, "ARRAY['sales']")
    _seed(db_session, ws, 20, "'{}'")
    db_session.flush()

    ctx = types.SimpleNamespace(workspace_id=uuid.UUID(ws))

    # Counts are aggregated over ALL 120 docs, not a ≤100 slice.
    counts = document_team_counts(ctx=ctx, db=db_session)
    assert counts["counts"]["support"] == 60
    assert counts["counts"]["sales"] == 40
    assert counts["untagged"] == 20
    assert counts["total"] == 120

    # team=sales filters server-side → 40 sales + 20 public (public always visible).
    sales = list_documents(
        ctx=ctx, skip=0, limit=1000, status=None, file_type=None, search=None, team="sales", db=db_session
    )
    assert len(sales) == 60
    for d in sales:
        assert (not d.team_access) or ("sales" in [t.lower() for t in d.team_access])

    # Normalization: 'Sales' resolves to the same set as 'sales'.
    sales_caps = list_documents(
        ctx=ctx, skip=0, limit=1000, status=None, file_type=None, search=None, team="Sales", db=db_session
    )
    assert len(sales_caps) == 60


@pytest.mark.integration
@pytest.mark.asyncio
async def test_no_team_param_returns_all(db_session, seed_workspace):
    from api.documents import list_documents

    ws = seed_workspace()  # FK parent for documents.workspace_id
    _seed(db_session, ws, 10, "ARRAY['support']")
    _seed(db_session, ws, 5, "ARRAY['sales']")
    db_session.flush()

    ctx = types.SimpleNamespace(workspace_id=uuid.UUID(ws))
    everything = list_documents(
        ctx=ctx, skip=0, limit=1000, status=None, file_type=None, search=None, team=None, db=db_session
    )
    assert len(everything) == 15   # no team restriction → workspace-wide


@pytest.mark.integration
def test_one_documents_answer_names_its_teams(db_session, seed_workspace):
    from sqlalchemy import text

    from api.documents import get_document

    ws = seed_workspace()
    _seed(db_session, ws, 1, "ARRAY['support']")
    _seed(db_session, ws, 1, "'{}'")
    db_session.execute(text(
        "UPDATE documents SET original_filename = filename, file_type = 'markdown' "
        "WHERE workspace_id = CAST(:ws AS uuid)"), {"ws": ws})
    db_session.flush()
    ids = db_session.execute(
        text("SELECT id FROM documents WHERE workspace_id = CAST(:ws AS uuid) ORDER BY id"), {"ws": ws}).scalars().all()

    ctx = types.SimpleNamespace(workspace_id=uuid.UUID(ws))
    answers = [get_document(document_id=ident, ctx=ctx, db=db_session) for ident in ids]
    assert [answer.team_access for answer in answers] == [["support"], []]


def _seed_statuses(db, ws, statuses, team_access_sql="'{}'"):
    """One document per given status (None: never written), each with two chunks."""
    from sqlalchemy import text

    for number, status in enumerate(statuses):
        db.execute(
            text(
                "INSERT INTO documents (filename, workspace_id, team_access, status, chunk_count, upload_date) "
                f"VALUES (:name, CAST(:ws AS uuid), {team_access_sql}, :status, 2, NOW())"
            ),
            {"name": f"status-{number}", "ws": ws, "status": status},
        )
    db.flush()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_scope_counts_what_the_list_holds_not_what_a_page_loads(db_session, seed_workspace):
    """PRD-315 3.3: the total a page shows is counted here, over every document the list holds."""
    from api.documents import document_team_counts

    ws = seed_workspace()
    _seed(db_session, ws, 120, "'{}'")
    _seed_statuses(db_session, ws, ["failed", "failed", "processing"])
    _seed_statuses(db_session, ws, ["failed"], team_access_sql="ARRAY['sales']")
    ctx = types.SimpleNamespace(workspace_id=uuid.UUID(ws))

    everything = document_team_counts(ctx=ctx, db=db_session)["scope"]
    assert everything["total"] == 124
    assert everything["chunks"] == 8
    assert everything["statuses"] == {"processed": 120, "failed": 3, "processing": 1}

    # A team is counted as the list shows it: the public documents and its own.
    support = document_team_counts(ctx=ctx, db=db_session, team="support")["scope"]
    assert support["total"] == 123
    assert support["statuses"]["failed"] == 2


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_list_takes_several_statuses_and_those_never_written(db_session, seed_workspace):
    from api.documents import document_team_counts, list_documents

    ws = seed_workspace()
    _seed_statuses(db_session, ws, ["processed", "completed", "failed", "uploaded", None])
    ctx = types.SimpleNamespace(workspace_id=uuid.UUID(ws))

    def listed(status):
        rows = list_documents(
            ctx=ctx, skip=0, limit=1000, status=status, file_type=None, search=None, team=None, db=db_session
        )
        return sorted(row.filename for row in rows)

    assert listed("failed") == ["status-2"]
    assert listed("processed,completed") == ["status-0", "status-1"]
    assert listed("uploaded, unknown") == ["status-3", "status-4"]
    assert document_team_counts(ctx=ctx, db=db_session)["scope"]["statuses"]["unknown"] == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_queue_counts_a_document_finished_under_either_name(db_session, seed_workspace):
    """A document ends as ``completed`` or ``processed``; the success rate counts both."""
    from sqlalchemy import text

    from api.documents import get_queue_status

    ws = seed_workspace()
    _seed_statuses(db_session, ws, ["processed", "processed", "completed", "failed"])
    db_session.execute(
        text("UPDATE documents SET processed_date = NOW() WHERE workspace_id = CAST(:ws AS uuid)"), {"ws": ws},
    )
    db_session.flush()

    queue = get_queue_status(ctx=types.SimpleNamespace(workspace_id=uuid.UUID(ws)), db=db_session)
    assert queue["success_rate"] == 75.0


def _seed_makers(db, ws, makers):
    """One document per maker, as its ``created_by`` holds it (None: never written)."""
    from sqlalchemy import text

    for number, maker in enumerate(makers):
        db.execute(
            text(
                "INSERT INTO documents (filename, workspace_id, team_access, status, chunk_count, created_by, upload_date) "
                "VALUES (:name, CAST(:ws AS uuid), '{}', 'processed', 2, :maker, NOW())"
            ),
            {"name": f"maker-{number}", "ws": ws, "maker": maker},
        )
    db.flush()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_list_and_its_count_tell_synced_documents_from_the_others(db_session, seed_workspace):
    """PRD-315 4.11: the Library shows every document, or only those kept in Automatos storage."""
    from api.documents import document_team_counts, list_documents

    ws = seed_workspace()
    # The last one only looks like a synced one: the underscores are letters, not wildcards.
    _seed_makers(db_session, ws, ["cloud_sync_DROPBOX", "user_1", None, "cloud_sync_BOX", "cloudXsyncX"])
    ctx = types.SimpleNamespace(workspace_id=uuid.UUID(ws))

    def listed(**scope):
        return sorted(row.filename for row in list_documents(ctx=ctx, skip=0, limit=1000, team=None, db=db_session, **scope))

    assert listed() == ["maker-0", "maker-1", "maker-2", "maker-3", "maker-4"]
    assert listed(synced=False) == ["maker-1", "maker-2", "maker-4"]
    assert listed(synced=True) == ["maker-0", "maker-3"]
    assert document_team_counts(ctx=ctx, db=db_session)["scope"]["total"] == 5
    assert document_team_counts(ctx=ctx, db=db_session, synced=False)["scope"]["total"] == 3
    assert document_team_counts(ctx=ctx, db=db_session, synced=True)["scope"]["total"] == 2


def test_the_sync_writes_the_maker_the_filter_reads():
    """The filter knows a synced document by its maker, so the sync keeps writing it."""
    from api.document_counts import SYNCED_BY_PREFIX

    sync = Path(__file__).resolve().parents[1] / "modules" / "rag" / "services" / "cloud_sync_service.py"
    assert f'created_by=f"{SYNCED_BY_PREFIX}{{app_name}}"' in sync.read_text(encoding="utf-8")
