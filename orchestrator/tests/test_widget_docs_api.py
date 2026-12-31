"""Integration tests for the Widget SDK Docs API (/api/widgets/docs, #1098).

Exercises the mounted widget router against PostgreSQL (db_session / seed_workspace)
to verify:
- GET /api/widgets/docs/categories resolves before /{document_id} (200, not 422)
- POST /api/widgets/docs/search queries real documents + document_chunks columns
- GET /api/widgets/docs/{document_id} reassembles chunk content and maps metadata
- Workspace isolation, API-key team-lock precedence, permission checks, and LIKE escaping
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Iterable, List, Optional

for _k in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
    os.environ.setdefault(_k, "test")
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_PORT", "5432")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
import pytest  # noqa: E402
from sqlalchemy import text  # noqa: E402

from api.widgets.auth import WidgetAuthContext, widget_auth  # noqa: E402
from api.widgets.router import router as widgets_router  # noqa: E402
from core.database.database import get_db  # noqa: E402


def _seed_doc(
    db,
    workspace_id: str,
    *,
    filename: str = "stored.pdf",
    original_filename: Optional[str] = "Guide.pdf",
    chunks: Iterable[tuple[int, str]] = ((0, "alpha chunk"),),
    teams: Optional[List[str]] = None,
    doc_metadata: Optional[dict] = None,
) -> int:
    """Insert a document and its chunks using the real schema."""
    doc_id = db.execute(
        text(
            "INSERT INTO documents "
            "(filename, original_filename, workspace_id, team_access, doc_metadata, status, upload_date) "
            "VALUES (:fn, :orig, CAST(:ws AS uuid), CAST(:teams AS varchar[]), "
            "CAST(:meta AS json), 'processed', NOW()) "
            "RETURNING id"
        ),
        {
            "fn": filename,
            "orig": original_filename,
            "ws": workspace_id,
            "teams": list(teams or []),
            "meta": json.dumps(doc_metadata) if doc_metadata is not None else None,
        },
    ).scalar()
    for idx, content in chunks:
        db.execute(
            text(
                "INSERT INTO document_chunks (document_id, chunk_index, content) "
                "VALUES (:doc_id, :idx, :content)"
            ),
            {"doc_id": doc_id, "idx": idx, "content": content},
        )
    db.flush()
    return int(doc_id)


def _build_client(
    db_session,
    workspace_id: str,
    *,
    team: Optional[str] = None,
    permissions: Optional[List[str]] = None,
) -> TestClient:
    """Build a TestClient mounting the real /api/widgets router against db_session."""
    app = FastAPI()
    app.include_router(widgets_router)
    auth_ctx = WidgetAuthContext(
        workspace_id=uuid.UUID(workspace_id),
        api_key_id=uuid.uuid4(),
        permissions=permissions if permissions is not None else ["documents:read"],
        team=team,
    )
    app.dependency_overrides[widget_auth] = lambda: auth_ctx
    app.dependency_overrides[get_db] = lambda: db_session
    return TestClient(app)


@pytest.mark.integration
def test_categories_resolves_before_document_id_and_aggregates_tags(db_session, seed_workspace):
    ws = seed_workspace()
    other_ws = seed_workspace()
    _seed_doc(db_session, ws, original_filename="A.pdf", teams=["support"])
    _seed_doc(db_session, ws, original_filename="B.pdf", teams=["support", "billing"])
    _seed_doc(db_session, ws, original_filename="C.pdf", teams=[])
    _seed_doc(db_session, other_ws, original_filename="Other.pdf", teams=["external"])

    client = _build_client(db_session, ws)
    resp = client.get("/api/widgets/docs/categories")

    assert resp.status_code == 200
    assert resp.json() == [
        {"tag": "support", "count": 2},
        {"tag": "billing", "count": 1},
    ]


@pytest.mark.integration
def test_detail_reassembles_chunks_in_order_and_maps_real_columns(db_session, seed_workspace):
    ws = seed_workspace()
    doc_id = _seed_doc(
        db_session,
        ws,
        filename="blob_99.md",
        original_filename="Onboarding Handbook.md",
        chunks=((1, "Second part."), (0, "First part.")),
        teams=["support"],
        doc_metadata={"section": "getting-started"},
    )
    fallback_id = _seed_doc(
        db_session,
        ws,
        filename="raw_filename.txt",
        original_filename=None,
        chunks=(),
    )

    client = _build_client(db_session, ws)
    resp = client.get(f"/api/widgets/docs/{doc_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == str(doc_id)
    assert body["title"] == "Onboarding Handbook.md"
    assert body["content"] == "First part.\n\nSecond part."
    assert body["tags"] == ["support"]
    assert body["metadata"] == {"section": "getting-started"}
    assert isinstance(body["created_at"], str) and len(body["created_at"]) > 0

    fallback_resp = client.get(f"/api/widgets/docs/{fallback_id}")
    assert fallback_resp.status_code == 200
    assert fallback_resp.json()["title"] == "raw_filename.txt"
    assert fallback_resp.json()["content"] == ""

    assert client.get(f"/api/widgets/docs/{doc_id + 99999}").status_code == 404
    assert client.get("/api/widgets/docs/not-an-integer").status_code == 422


@pytest.mark.integration
def test_search_matches_title_or_chunks_once_per_document_and_escapes_wildcards(
    db_session, seed_workspace
):
    ws = seed_workspace()
    policy_id = _seed_doc(
        db_session,
        ws,
        original_filename="Refund Policy.pdf",
        chunks=(
            (0, "Overview of store terms."),
            (1, "Refunds are processed within 14 business days."),
            (2, "International refunds also take 14 business days."),
        ),
        teams=["billing"],
    )
    literal_id = _seed_doc(
        db_session,
        ws,
        filename="tls_spec.md",
        original_filename=None,
        chunks=((0, "Requires 100% TLS_1_3 coverage at C:\\certs\\"),),
    )
    _seed_doc(
        db_session,
        ws,
        original_filename="General FAQ.pdf",
        chunks=((0, "Plain text with no percent or underscore token."),),
    )

    client = _build_client(db_session, ws)

    # Chunk match across multiple chunks of the same document returns one item.
    by_chunk = client.post("/api/widgets/docs/search", json={"query": "14 business days", "limit": 10})
    assert by_chunk.status_code == 200
    chunk_data = by_chunk.json()
    assert chunk_data["query"] == "14 business days"
    assert chunk_data["total"] == 1
    assert len(chunk_data["results"]) == 1
    assert chunk_data["results"][0] == {
        "id": str(policy_id),
        "title": "Refund Policy.pdf",
        "snippet": "Refunds are processed within 14 business days.",
        "tags": ["billing"],
    }

    # Title-only match still returns the document and uses its first chunk as snippet.
    by_title = client.post("/api/widgets/docs/search", json={"query": "Refund Policy"})
    assert by_title.status_code == 200
    assert by_title.json()["total"] == 1
    assert by_title.json()["results"][0]["snippet"] == "Overview of store terms."

    # Literal '%', '_', and trailing '\' do not act as wildcards or trigger SQL escape errors.
    pct_resp = client.post("/api/widgets/docs/search", json={"query": "100%"})
    assert pct_resp.status_code == 200
    assert [r["id"] for r in pct_resp.json()["results"]] == [str(literal_id)]

    backslash_resp = client.post("/api/widgets/docs/search", json={"query": "C:\\certs\\"})
    assert backslash_resp.status_code == 200
    assert [r["id"] for r in backslash_resp.json()["results"]] == [str(literal_id)]


@pytest.mark.integration
def test_team_lock_overrides_request_team_and_isolates_workspaces(db_session, seed_workspace):
    ws = seed_workspace()
    other_ws = seed_workspace()
    sales_id = _seed_doc(
        db_session, ws, original_filename="Sales Playbook.pdf",
        chunks=((0, "shared keyword pricing"),), teams=["sales"],
    )
    shared_id = _seed_doc(
        db_session, ws, original_filename="Public Pricing.pdf",
        chunks=((0, "shared keyword pricing"),), teams=[],
    )
    support_id = _seed_doc(
        db_session, ws, original_filename="Support Internal.pdf",
        chunks=((0, "shared keyword pricing"),), teams=["support"],
    )
    other_ws_id = _seed_doc(
        db_session, other_ws, original_filename="Other Tenant.pdf",
        chunks=((0, "shared keyword pricing"),), teams=[],
    )

    locked_client = _build_client(db_session, ws, team=" Sales ")

    # Caller tries to override team="support", but API-key lock ("sales") wins.
    search_resp = locked_client.post(
        "/api/widgets/docs/search",
        json={"query": "pricing", "team": "support"},
    )
    assert search_resp.status_code == 200
    found_ids = {item["id"] for item in search_resp.json()["results"]}
    assert found_ids == {str(sales_id), str(shared_id)}

    assert locked_client.get(f"/api/widgets/docs/{sales_id}?team=support").status_code == 200
    assert locked_client.get(f"/api/widgets/docs/{shared_id}").status_code == 200
    assert locked_client.get(f"/api/widgets/docs/{support_id}?team=support").status_code == 404
    assert locked_client.get(f"/api/widgets/docs/{other_ws_id}").status_code == 404

    categories_resp = locked_client.get("/api/widgets/docs/categories?team=support")
    assert categories_resp.status_code == 200
    assert categories_resp.json() == [{"tag": "sales", "count": 1}]


@pytest.mark.integration
def test_endpoints_require_documents_read_permission(db_session, seed_workspace):
    ws = seed_workspace()
    doc_id = _seed_doc(db_session, ws)
    denied_client = _build_client(db_session, ws, permissions=["chat"])

    assert denied_client.get("/api/widgets/docs/categories").status_code == 403
    assert denied_client.get(f"/api/widgets/docs/{doc_id}").status_code == 403
    assert denied_client.post("/api/widgets/docs/search", json={"query": "alpha"}).status_code == 403
