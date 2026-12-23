"""PRD-273 US-273-07 — Auto soul/settings restore, durable & field memory restore, document
file restoration + RAG re-indexing progress, and HTTP import routes (authz, edition gate, busy).
"""
from __future__ import annotations

import io
import json
import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_database_url, get_db
from core.models.core import Agent, Document
from core.models.workspaces import Workspace
from services.workspace_move import import_files, import_jobs, import_memory, storage
from services.workspace_move.export import write_workspace_file
from services.workspace_move.importer import import_workspace_file
from tests.helpers_prd273_workspace import AUTO_SOUL, DOCUMENT_BYTES, OTHER_BYTES, FakeObjects, seed_user, seed_workspace_contents
from tests.helpers_audit_rows import remove_audit_rows

PASSPHRASE = "a passphrase long enough"


class _FakeDurableStore:
    enabled = True

    def __init__(self) -> None:
        self.items: list[dict] = []

    async def add(self, messages, user_id, metadata=None, workspace_id=None, subject_id=None):
        text_val = "\n".join(m["content"] for m in messages if m.get("content"))
        for existing in self.items:
            if existing["user_id"] == user_id and existing["text"] == text_val:
                return {"success": True, "id": existing["id"], "deduplicated": True}
        item = {
            "id": str(uuid.uuid4()), "text": text_val, "user_id": user_id,
            "workspace_id": workspace_id, "subject_id": subject_id, "metadata": metadata or {},
        }
        self.items.append(item)
        return {"success": True, "id": item["id"]}

    def recall(self, query: str, workspace_id: str) -> list[dict]:
        return [it for it in self.items if it["workspace_id"] == workspace_id and query.lower() in it["text"].lower()]


class _FakeFieldStore:
    def __init__(self) -> None:
        self.injected: list[dict] = []

    async def inject(self, context_id, key, value, agent_id, strength=1.0, provenance=None):
        self.injected.append({
            "context_id": context_id, "key": key, "value": value,
            "agent_id": agent_id, "strength": strength, "provenance": provenance,
        })


def test_auto_soul_settings_memories_and_documents_reindex(db_session, tmp_path, monkeypatch):
    src_ws, tgt_ws = uuid.uuid4(), uuid.uuid4()
    src_user, tgt_user = seed_user(db_session), seed_user(db_session)
    db_session.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'Cloud WS', :owner)"),
                       {"id": str(src_ws), "owner": src_user})
    # Target workspace already has its own model & BYOK key — import MUST preserve both (§8-Q7)!
    target_settings = {
        "orchestrator": {"llm": {"provider": "ollama", "model_id": "llama3:8b"}, "model": "llama3:8b"},
        "byok_overrides": {"ollama": "keep-target-secret"},
    }
    db_session.execute(
        text("INSERT INTO workspaces (id, name, owner_id, settings) VALUES (:id, 'Local VPS', :owner, CAST(:s AS jsonb))"),
        {"id": str(tgt_ws), "owner": tgt_user, "s": json.dumps(target_settings)},
    )
    db_session.flush()

    seeded = seed_workspace_contents(db_session, str(src_ws), tmp_path)
    # Seed target Auto with its own local model_config that MUST stay untouched.
    tgt_auto = Agent(
        name="Auto", agent_type="system", workspace_id=tgt_ws, slug=f"auto-{tgt_ws}", is_system_agent=True,
        custom_persona_prompt="Old default Auto.", use_custom_persona=True,
        model_config={"provider": "ollama", "model_id": "llama3:8b"},
        configuration={"personality_mode": "friendly"},
    )
    db_session.add(tgt_auto)
    db_session.flush()

    # Fake object storage + Qdrant scroll on export.
    store = FakeObjects(dict(seeded.objects))
    monkeypatch.setattr("core.storage.get_s3_client", lambda: store)
    monkeypatch.setattr(storage, "_client", lambda: store)
    monkeypatch.setattr(storage, "configured", lambda: True)
    monkeypatch.setattr("modules.documents.thumbnails.store.generated_dir", lambda w: tmp_path / str(w) / "generated")
    monkeypatch.setattr(config, "QDRANT_URL", "http://qdrant.local:6333")

    async def fake_durable_pages(ws_id: str):
        yield [{
            "id": str(uuid.uuid4()),
            "text": "The founder drinks oat flat whites before standup.",
            "namespace": f"mem:{ws_id}:agent:{seeded.writer_id}",
            "subject_id": f"user:{src_user}",
            "metadata": {"source": "chat"},
        }]

    async def fake_field_pages(ws_id: str):
        yield [{
            "key": "release_cadence", "value": "Tuesdays at 10:00 UTC",
            "strength": 0.9, "agent_id": seeded.writer_id, "field_id": f"workspace:{ws_id}",
        }]

    monkeypatch.setattr("services.workspace_move.memory.durable_pages", fake_durable_pages)
    monkeypatch.setattr("services.workspace_move.memory.field_pages", fake_field_pages)

    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, exported_by=f"user:{src_user}")
    archive = buf.getvalue()

    # Wire fake durable/field stores and deterministic document indexer for import.
    fake_durable = _FakeDurableStore()
    fake_field = _FakeFieldStore()
    monkeypatch.setattr(import_memory, "_new_durable_store", lambda: fake_durable)
    monkeypatch.setattr(import_memory, "_new_field_store", lambda: fake_field)

    indexed_docs: list[tuple[int, bytes]] = []
    progress_events: list[dict] = []

    def fake_ingest(ws_id, doc):
        payload = doc.local_path.read_bytes() if doc.local_path else store.objects[doc.s3_key]
        indexed_docs.append((doc.document_id, payload))
        db_session.execute(
            text("UPDATE documents SET status = 'completed', chunk_count = 3 WHERE id = :id"),
            {"id": doc.document_id},
        )
        return True

    monkeypatch.setattr(import_files, "ingest_restored_document", fake_ingest)

    outcome = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(archive),
        importer_user_id=tgt_user, use_savepoints=True,
        on_reindex_progress=lambda p: progress_events.append(p),
    )
    assert outcome.all_succeeded

    # 1. Auto soul & orchestrator settings arrived; target model & BYOK preserved!
    from api.workspaces import get_orchestrator_settings
    monkeypatch.setattr("api.workspaces.weekly_review_or_none", lambda db, ws: None)
    ctx = RequestContext(workspace_id=tgt_ws, user=UserContext(id="u-tgt", email="t@example.test"), auth_type="local")
    orch_view = get_orchestrator_settings(ctx=ctx, db=db_session)
    assert orch_view["custom_soul"] == AUTO_SOUL
    assert orch_view["communication_style"] == "direct"
    assert orch_view["proactive_level"] == "notify"
    assert orch_view["llm"]["model_id"] == "llama3:8b"
    assert orch_view["llm"]["provider"] == "ollama"

    ws_row = db_session.query(Workspace).filter(Workspace.id == tgt_ws).first()
    assert ws_row.settings["brand_kit"]["primary_color"] == "#1F6FEB"
    assert ws_row.settings["brand_kit"].get("updated_at")
    assert ws_row.settings["byok_overrides"] == {"ollama": "keep-target-secret"}

    # 2. Durable memory recallable by same text under rewritten target namespace & subject.
    hits = fake_durable.recall("oat flat whites", str(tgt_ws))
    assert len(hits) == 1
    assert hits[0]["user_id"].startswith(f"mem:{tgt_ws}:agent:")
    assert hits[0]["subject_id"] == f"user:{tgt_user}"

    # 3. Field memory imported onto target workspace.
    assert len(fake_field.injected) == 1
    assert fake_field.injected[0]["key"] == "release_cadence"
    assert fake_field.injected[0]["provenance"]["workspace_id"] == str(tgt_ws)

    # 4. Documents restored to target S3 prefix and re-indexed with progress events.
    assert len(indexed_docs) == 2
    assert all(payload == DOCUMENT_BYTES for _doc_id, payload in indexed_docs)
    assert outcome.reindex == {"total": 2, "completed": 2, "failed": 0, "status": "done"}
    assert [e["completed"] for e in progress_events] == [0, 1, 2, 2]

    tgt_docs = db_session.query(Document).filter(Document.workspace_id == tgt_ws).all()
    restored = [d for d in tgt_docs if d.status == "completed"]
    assert len(restored) == 2
    assert all(f"workspaces/{tgt_ws}/documents/" in d.file_path for d in restored)

    # 5. Generated Deliverable file restored on target disk (disambiguated by deliverable id prefix).
    gen_files = list((tmp_path / str(tgt_ws) / "generated").glob("*_invoice.pdf"))
    assert len(gen_files) == 1 and gen_files[0].read_bytes() == OTHER_BYTES


# ── HTTP route tests (real committed sessions, cleaned up after each test) ──

@pytest.fixture(scope="module")
def route_engine():
    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def route_maker(route_engine):
    return sessionmaker(bind=route_engine, expire_on_commit=False)


@pytest.fixture
def route_world(route_maker, monkeypatch, tmp_path):
    db = route_maker()
    preexisting_global_agents = {
        r[0] for r in db.execute(text("SELECT id FROM agents WHERE workspace_id IS NULL")).fetchall()
    }
    preexisting_global_skills = {
        r[0] for r in db.execute(text("SELECT id FROM skills WHERE workspace_id IS NULL")).fetchall()
    }
    src_ws, tgt_ws = uuid.uuid4(), uuid.uuid4()
    user_id = seed_user(db)
    db.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'HTTP Src', :owner)"),
               {"id": str(src_ws), "owner": user_id})
    db.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'HTTP Tgt', :owner)"),
               {"id": str(tgt_ws), "owner": user_id})
    db.commit()

    store = FakeObjects({})
    monkeypatch.setattr(import_jobs, "_open_session", route_maker)
    monkeypatch.setattr(storage, "_client", lambda: store)
    monkeypatch.setattr(storage, "configured", lambda: True)
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr("modules.documents.thumbnails.store.generated_dir", lambda w: tmp_path / str(w) / "generated")

    # Export src_ws to bytes (both plain and encrypted).
    plain_buf = io.BytesIO()
    write_workspace_file(db, src_ws, plain_buf, exported_by=f"user:{user_id}")
    enc_buf = io.BytesIO()
    write_workspace_file(db, src_ws, enc_buf, passphrase=PASSPHRASE, exported_by=f"user:{user_id}")

    yield SimpleNamespace(
        src_ws=src_ws, tgt_ws=tgt_ws, user_id=user_id, db=db,
        plain_bytes=plain_buf.getvalue(), enc_bytes=enc_buf.getvalue(),
    )
    db.rollback()
    for ws in (src_ws, tgt_ws):
        remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid)", ws=str(ws))
        for stmt in (
            "DELETE FROM agent_skills WHERE agent_id IN (SELECT id FROM agents WHERE workspace_id = :ws)",
            "DELETE FROM workspace_import_sources WHERE workspace_id = :ws",
            "DELETE FROM workspace_move_jobs WHERE workspace_id = :ws",
            "DELETE FROM agents WHERE workspace_id = :ws",
            "DELETE FROM workspaces WHERE id = :ws",
        ):
            db.execute(text(stmt), {"ws": str(ws)})
    # Remove any install-wide marketplace agents/skills (e.g. brand-designer / platform-management
    # seeded by _ensure_auto_agent) created during this test so later tests never see leaked rows.
    after_global_agents = {
        r[0] for r in db.execute(text("SELECT id FROM agents WHERE workspace_id IS NULL")).fetchall()
    }
    for leaked_id in after_global_agents - preexisting_global_agents:
        db.execute(text("DELETE FROM agent_skills WHERE agent_id = :id"), {"id": leaked_id})
        db.execute(text("DELETE FROM agents WHERE id = :id"), {"id": leaked_id})
    after_global_skills = {
        r[0] for r in db.execute(text("SELECT id FROM skills WHERE workspace_id IS NULL")).fetchall()
    }
    for leaked_skill_id in after_global_skills - preexisting_global_skills:
        db.execute(text("DELETE FROM agent_skills WHERE skill_id = :id"), {"id": leaked_skill_id})
        db.execute(text("DELETE FROM skills WHERE id = :id"), {"id": leaked_skill_id})
    db.execute(text("DELETE FROM users WHERE id = :id"), {"id": user_id})
    db.commit()
    db.close()


def _http_client(world, maker, monkeypatch, *, admin: bool = True) -> TestClient:
    from api.workspace_move import router

    monkeypatch.setattr("core.auth.workspace_admin.may_see_own_workspace_health", lambda db, ctx: admin)
    monkeypatch.setattr("api.workspace_move.resolve_user_pk", lambda db, ctx: world.user_id)
    ctx = RequestContext(
        workspace_id=world.tgt_ws,
        user=UserContext(id="u-owner", email="owner@example.test"),
        auth_type="local",
    )

    def session():
        s = maker()
        try:
            yield s
        finally:
            s.close()

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = session
    return TestClient(app)


def test_import_routes_enforce_admin_and_edition_gate(route_world, route_maker, monkeypatch):
    # Non-admin refused on every route.
    member = _http_client(route_world, route_maker, monkeypatch, admin=False)
    assert member.get("/api/workspace-move/capabilities").status_code == 403
    assert member.post("/api/workspace-move/import/preview",
                       files={"file": ("ws.automatos-workspace", route_world.plain_bytes)}).status_code == 403
    assert member.post("/api/workspace-move/import",
                       files={"file": ("ws.automatos-workspace", route_world.plain_bytes)}).status_code == 403
    assert member.get(f"/api/workspace-move/import/{uuid.uuid4()}").status_code == 403

    # Hosted SaaS refuses import routes and advertises import_enabled=False (§8-Q8).
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    admin_saas = _http_client(route_world, route_maker, monkeypatch, admin=True)
    caps = admin_saas.get("/api/workspace-move/capabilities")
    assert caps.status_code == 200 and caps.json()["import_enabled"] is False
    assert admin_saas.post("/api/workspace-move/import/preview",
                           files={"file": ("ws.automatos-workspace", route_world.plain_bytes)}).status_code == 403
    assert admin_saas.post("/api/workspace-move/import",
                           files={"file": ("ws.automatos-workspace", route_world.plain_bytes)}).status_code == 403


def test_import_routes_preview_start_poll_and_audit(route_world, route_maker, monkeypatch):
    client = _http_client(route_world, route_maker, monkeypatch, admin=True)
    assert client.get("/api/workspace-move/capabilities").json()["import_enabled"] is True

    prev = client.post(
        "/api/workspace-move/import/preview",
        files={"file": ("src.automatos-workspace", route_world.plain_bytes)},
    )
    assert prev.status_code == 200
    assert prev.json()["source"]["workspace_id"] == str(route_world.src_ws)

    # Encrypted archive: missing passphrase -> 422 on start, wrong passphrase -> 400.
    missing_pw = client.post(
        "/api/workspace-move/import",
        files={"file": ("enc.automatos-workspace", route_world.enc_bytes)},
    )
    assert missing_pw.status_code == 422 and missing_pw.json()["detail"]["code"] == "passphrase_required"

    wrong_pw = client.post(
        "/api/workspace-move/import",
        files={"file": ("enc.automatos-workspace", route_world.enc_bytes)},
        data={"passphrase": "not the right passphrase"},
    )
    assert wrong_pw.status_code == 400 and wrong_pw.json()["detail"]["code"] == "wrong_passphrase"

    # Successful start + background execution + status poll + audit row.
    started = client.post(
        "/api/workspace-move/import",
        files={"file": ("enc.automatos-workspace", route_world.enc_bytes)},
        data={"passphrase": PASSPHRASE, "categories": json.dumps(["auto", "agents"])},
    )
    assert started.status_code == 202
    job_id = started.json()["id"]

    polled = client.get(f"/api/workspace-move/import/{job_id}")
    assert polled.status_code == 200
    body = polled.json()
    assert body["status"] == "ready"
    assert body["summary"]["categories"]["auto"]["status"] == "succeeded"

    audit_events = [
        r[0].get("event")
        for r in route_world.db.execute(
            text("SELECT details FROM audit_logs WHERE workspace_id = :ws AND action = 'workspace_move:import' ORDER BY id"),
            {"ws": str(route_world.tgt_ws)},
        ).fetchall()
    ]
    assert audit_events == ["started", "finished"]
