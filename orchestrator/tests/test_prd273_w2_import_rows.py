"""PRD-273 US-273-06 — import rows with re-issued IDs, rewritten FKs, person remapping,
slug collision merge (§8-Q1), idempotency on re-import, and per-category rollback.
"""
from __future__ import annotations

import io
import uuid
from pathlib import Path

from sqlalchemy import text

from config import config
from core.models.core import Agent, Chat, Message, WorkflowTemplate
from services.workspace_move.export import write_workspace_file
from services.workspace_move.importer import import_workspace_file
from services.workspace_move.rules import CATEGORIES
from tests.helpers_prd273_workspace import FakeObjects, seed_user, seed_workspace_contents


def _setup_source_and_target(db, tmp_path: Path, monkeypatch):
    src_ws = uuid.uuid4()
    tgt_ws = uuid.uuid4()
    src_user = seed_user(db)
    tgt_user = seed_user(db)
    db.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'Source Co', :owner)"),
               {"id": str(src_ws), "owner": src_user})
    db.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'Target Co', :owner)"),
               {"id": str(tgt_ws), "owner": tgt_user})
    db.flush()

    seeded = seed_workspace_contents(db, str(src_ws), tmp_path)
    # Give Writer an explicit slug and add an Auto thread on both source and target.
    db.execute(text("UPDATE agents SET slug = 'writer' WHERE id = :id"), {"id": seeded.writer_id})
    src_auto_chat = Chat(user_id=src_user, workspace_id=src_ws, title="Auto", kind="auto")
    db.add(src_auto_chat)
    db.flush()
    db.add(Message(chat_id=src_auto_chat.id, workspace_id=src_ws, role="user",
                   parts=[{"type": "text", "text": "From source Auto thread"}]))
    db.flush()

    store = FakeObjects(seeded.objects)
    monkeypatch.setattr("core.storage.get_s3_client", lambda: store)
    monkeypatch.setattr("services.workspace_move.storage._client", lambda: store)
    monkeypatch.setattr("services.workspace_move.storage.configured", lambda: True)
    monkeypatch.setattr("modules.documents.thumbnails.store.generated_dir", lambda w: tmp_path / str(w) / "generated")
    monkeypatch.setattr(config, "QDRANT_URL", "")

    buf = io.BytesIO()
    write_workspace_file(db, src_ws, buf, categories=CATEGORIES, exported_by=f"user:{src_user}")
    return buf.getvalue(), src_ws, tgt_ws, src_user, tgt_user, seeded


def test_import_reissues_ids_rewrites_fks_remaps_persons_and_merges_slugs(db_session, tmp_path, monkeypatch):
    archive, _src_ws, tgt_ws, _src_user, tgt_user, seeded = _setup_source_and_target(db_session, tmp_path, monkeypatch)

    # Pre-seed a Writer agent with the same slug on target (§8-Q1: file updates target's).
    pre_writer = Agent(
        name="Old Writer", slug="writer", agent_type="custom", workspace_id=tgt_ws,
        custom_persona_prompt="Old prompt.", use_custom_persona=True,
    )
    # Pre-seed an Auto thread on target (§5.2: source Auto thread becomes target's Auto thread).
    pre_auto_chat = Chat(user_id=tgt_user, workspace_id=tgt_ws, title="Target Auto", kind="auto")
    db_session.add_all([pre_writer, pre_auto_chat])
    db_session.flush()
    pre_writer_id = pre_writer.id
    pre_auto_chat_id = pre_auto_chat.id

    outcome = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(archive),
        importer_user_id=tgt_user, use_savepoints=True, run_reindex=False,
    )
    assert outcome.all_succeeded, outcome.categories

    # 1. Seeded Writer updated in place (no duplicate), prompt updated to source's.
    writers = db_session.query(Agent).filter(Agent.workspace_id == tgt_ws, Agent.slug == "writer").all()
    assert len(writers) == 1
    assert writers[0].id == pre_writer_id
    assert writers[0].custom_persona_prompt == "You write."

    # 2. Playbook step's agent_id rewritten from source writer_id to target pre_writer_id.
    playbooks = db_session.query(WorkflowTemplate).filter(WorkflowTemplate.workspace_id == tgt_ws).all()
    assert len(playbooks) == 1
    assert playbooks[0].id != seeded.playbook_id
    assert playbooks[0].steps[0]["agent_id"] == pre_writer_id
    assert playbooks[0].created_by == f"user:{tgt_user}"
    assert "webhook_secret" not in (playbooks[0].schedule_config or {})

    # 3. agent_skills FK rewritten to target writer_id.
    skill_links = db_session.execute(
        text("SELECT count(*) FROM agent_skills WHERE agent_id = :aid"), {"aid": pre_writer_id},
    ).scalar()
    assert skill_links == 2

    # 4. Person columns on chats rewritten to tgt_user; Auto thread merged onto pre_auto_chat.
    chats = db_session.query(Chat).filter(Chat.workspace_id == tgt_ws).all()
    assert all(c.user_id == tgt_user for c in chats)
    auto_chats = [c for c in chats if c.kind == "auto"]
    assert len(auto_chats) == 1 and auto_chats[0].id == pre_auto_chat_id
    auto_msgs = db_session.query(Message).filter(Message.chat_id == pre_auto_chat_id).all()
    assert any("From source Auto thread" in str(m.parts) for m in auto_msgs)

    # 5. Board ticket arrived since CATEGORIES included board.
    board_count = db_session.execute(
        text("SELECT count(*) FROM board_tasks WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    assert board_count == 1


def test_reimporting_same_file_is_idempotent(db_session, tmp_path, monkeypatch):
    archive, _src_ws, tgt_ws, _src_user, tgt_user, _seeded = _setup_source_and_target(db_session, tmp_path, monkeypatch)

    first = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(archive),
        importer_user_id=tgt_user, use_savepoints=True, run_reindex=False,
    )
    assert first.all_succeeded

    def _counts():
        return {
            tbl: db_session.execute(
                text(f'SELECT count(*) FROM "{tbl}" WHERE workspace_id = :ws'), {"ws": str(tgt_ws)},
            ).scalar()
            for tbl in ("agents", "skills", "workflow_recipes", "teams", "chats", "messages",
                        "documents", "deliverables", "board_tasks", "memory_short_term")
        }

    after_first = _counts()
    assert after_first["agents"] >= 2
    assert after_first["messages"] >= 2

    second = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(archive),
        importer_user_id=tgt_user, use_savepoints=True, run_reindex=False,
    )
    assert second.all_succeeded
    after_second = _counts()
    assert after_second == after_first


def test_failing_category_rolls_back_alone(db_session, tmp_path, monkeypatch):
    from services.workspace_move import importer as importer_mod

    archive, _src_ws, tgt_ws, _src_user, tgt_user, seeded = _setup_source_and_target(db_session, tmp_path, monkeypatch)
    real_import_table = importer_mod.import_table_rows
    agents_written = {"count": 0}

    def fail_mid_agents(db, tbl, rows, *, schema, state):
        res = real_import_table(db, tbl, rows, schema=schema, state=state)
        if tbl == "agents":
            agents_written["count"] = res["inserted"]
        if tbl == "agent_skills":
            # Fail AFTER agents were inserted & mapped into state.id_maps, proving BOTH DB + StateSnapshot roll back!
            raise RuntimeError("simulated mid-agents failure")
        return res

    monkeypatch.setattr(importer_mod, "import_table_rows", fail_mid_agents)
    outcome = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(archive),
        importer_user_id=tgt_user, use_savepoints=True, run_reindex=False,
    )
    assert agents_written["count"] >= 1
    assert outcome.all_succeeded is False
    assert outcome.categories["agents"]["status"] == "failed"
    assert outcome.categories["auto"]["status"] == "succeeded"
    assert outcome.categories["knowledge"]["status"] == "succeeded"
    assert outcome.categories["chats"]["status"] == "succeeded"
    assert outcome.categories["board"]["status"] == "succeeded"

    # Agents category rolled back completely (Writer is gone & not in workspace_import_sources), while chats & board landed!
    writer_count = db_session.execute(
        text("SELECT count(*) FROM agents WHERE workspace_id = :ws AND slug = 'writer'"),
        {"ws": str(tgt_ws)},
    ).scalar()
    assert writer_count == 0
    writer_sources = db_session.execute(
        text("SELECT count(*) FROM workspace_import_sources WHERE workspace_id = :ws "
             "AND table_name = 'agents' AND source_row_id = :spk"),
        {"ws": str(tgt_ws), "spk": str(seeded.writer_id)},
    ).scalar()
    assert writer_sources == 0
    assert db_session.execute(text("SELECT count(*) FROM chats WHERE workspace_id = :ws"), {"ws": str(tgt_ws)}).scalar() == 2
    assert db_session.execute(text("SELECT count(*) FROM board_tasks WHERE workspace_id = :ws"), {"ws": str(tgt_ws)}).scalar() == 1
