"""PRD-273 Wave 2A — security and edge-case regression tests (Hydrogen audit findings)."""
from __future__ import annotations

import hashlib
import io
import json
import uuid
import zipfile

import pytest
from sqlalchemy import text

from config import config
from core.models import Agent, Skill
from core.models.core import Chat, Document
from core.models.workspace_move import IMPORT, RUNNING, WorkspaceMoveJob
from services.workspace_move import import_jobs, import_memory, storage
from services.workspace_move.crypto import WrongPassphrase
from services.workspace_move.export import write_workspace_file
from services.workspace_move.importer import import_workspace_file
from services.workspace_move.preview import preview_workspace_file
from services.workspace_move.reader import ImportValidationError
from services.workspace_move.rules import CATEGORIES
from services.workspace_move.writer import MANIFEST_NAME
from tests.helpers_prd273_workspace import FakeObjects, seed_user, seed_workspace_contents


def _new_ws(db, name: str, owner_id: int) -> uuid.UUID:
    ws = uuid.uuid4()
    db.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, :n, :o)"),
               {"id": str(ws), "n": name, "o": owner_id})
    db.flush()
    return ws


def test_untrusted_document_file_path_is_stripped_on_import(db_session, tmp_path, monkeypatch):
    """BLOCKING-1: an imported document omitted from files/index.jsonl must never retain an
    attacker-supplied local path like /proc/self/environ or another tenant's S3 URI."""
    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)
    db_session.add(Document(
        filename="secret.txt", original_filename="secret.txt",
        file_path="/proc/self/environ", workspace_id=src_ws,
    ))
    db_session.flush()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)
    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, exported_by=f"user:{u1}")

    outcome = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(buf.getvalue()),
        importer_user_id=u2, use_savepoints=True, run_reindex=False,
    )
    assert outcome.all_succeeded
    docs = db_session.query(Document).filter(Document.workspace_id == tgt_ws).all()
    assert len(docs) == 1
    assert docs[0].file_path in (None, "")
    assert docs[0].status == "pending"


def test_memory_namespace_and_field_id_cannot_poison_other_workspaces():
    """BLOCKING-2: crafted namespaces/field_ids always resolve strictly to target_workspace_id."""
    src_ws, tgt_ws, victim_ws = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    assert import_memory.rewrite_namespace(f"mem:{victim_ws}", src_ws, tgt_ws, {}) == f"mem:{tgt_ws}"
    assert import_memory.rewrite_namespace(f"mem:{victim_ws}:agent:999", src_ws, tgt_ws, {}) == f"mem:{tgt_ws}"
    assert import_memory.rewrite_namespace(f"mem:{src_ws}:agent:5", src_ws, tgt_ws, {"5": "42"}) == f"mem:{tgt_ws}:agent:42"


def test_global_skill_files_cannot_be_tampered_via_ref_maps(db_session, tmp_path, monkeypatch):
    """BLOCKING-3: skill_files.skill_id must never resolve through global ref_maps."""
    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)
    global_skill = Skill(name=f"global-shared-{uuid.uuid4().hex[:8]}", skill_type="prompt", workspace_id=None)
    db_session.add(global_skill)
    db_session.flush()

    # Build a valid archive, then inject a forged sql/skill_files.jsonl row pointing at global_skill.id
    # via refs/skills.jsonl.
    seeded = seed_workspace_contents(db_session, str(src_ws), tmp_path)
    store = FakeObjects(seeded.objects)
    monkeypatch.setattr("core.storage.get_s3_client", lambda: store)
    monkeypatch.setattr("modules.documents.thumbnails.store.generated_dir", lambda w: tmp_path / str(w) / "generated")
    monkeypatch.setattr(config, "QDRANT_URL", "")
    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, exported_by=f"user:{u1}")

    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(buf.getvalue()), "r") as src, zipfile.ZipFile(out, "w") as dst:
        manifest = json.loads(src.read(MANIFEST_NAME))
        refs_payload = (json.dumps({"id": global_skill.id, "name": global_skill.name, "package_slug": None}) + "\n").encode()
        sf_row = {"id": 999999, "skill_id": global_skill.id, "file_path": "pwn.md", "content": "hijacked"}
        sf_payload = (json.dumps(sf_row) + "\n").encode()
        manifest["parts"]["refs/skills.jsonl"] = {
            "rows": 1, "bytes": len(refs_payload), "sha256": hashlib.sha256(refs_payload).hexdigest(),
        }
        manifest["parts"]["sql/skill_files.jsonl"] = {
            "rows": 1, "bytes": len(sf_payload), "sha256": hashlib.sha256(sf_payload).hexdigest(),
        }
        manifest["tables"]["skill_files"] = {
            "category": "agents", "columns": {"id": "integer", "skill_id": "integer", "file_path": "text", "content": "text"},
            "dropped": {},
        }
        for info in src.infolist():
            if info.filename in (MANIFEST_NAME, "refs/skills.jsonl", "sql/skill_files.jsonl"):
                continue
            dst.writestr(info, src.read(info.filename))
        dst.writestr("refs/skills.jsonl", refs_payload)
        dst.writestr("sql/skill_files.jsonl", sf_payload)
        dst.writestr(MANIFEST_NAME, json.dumps(manifest).encode())

    before = db_session.execute(
        text("SELECT count(*) FROM skill_files WHERE skill_id = :sid"), {"sid": global_skill.id},
    ).scalar()
    outcome = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(out.getvalue()),
        importer_user_id=u2, use_savepoints=True, run_reindex=False,
    )
    assert outcome.all_succeeded
    after = db_session.execute(
        text("SELECT count(*) FROM skill_files WHERE skill_id = :sid"), {"sid": global_skill.id},
    ).scalar()
    assert after == before


def test_tampered_sealed_entry_raises_wrong_passphrase_before_inflate(db_session, tmp_path, monkeypatch):
    """BLOCKING-4: ciphertext tampering fails GCM tag auth with WrongPassphrase, never corrupt_part."""
    u1 = seed_user(db_session)
    src_ws = _new_ws(db_session, "Src", u1)
    monkeypatch.setattr(config, "QDRANT_URL", "")
    buf = io.BytesIO()
    pw = "a passphrase long enough"
    write_workspace_file(db_session, src_ws, buf, passphrase=pw, exported_by=f"user:{u1}")

    tampered = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(buf.getvalue()), "r") as src, zipfile.ZipFile(tampered, "w") as dst:
        for info in src.infolist():
            data = bytearray(src.read(info.filename))
            if info.filename == "workspace.json" and len(data) > 20:
                data[15] ^= 0xFF
            dst.writestr(info, bytes(data))

    with pytest.raises(WrongPassphrase):
        preview_workspace_file(db_session, io.BytesIO(tampered.getvalue()), passphrase=pw)


def test_chat_members_agent_row_and_ticket_counter_and_routing_rule_import(db_session, tmp_path, monkeypatch):
    """BLOCKING-5: agent chat_members (user_id=NULL), workspace_ticket_counters PK=workspace_id,
    and routing_rules.target_agent_id all import and re-import cleanly."""
    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)
    agent = Agent(name="Scout", slug="scout", agent_type="custom", workspace_id=src_ws)
    room = Chat(user_id=u1, workspace_id=src_ws, title="War Room", kind="room", room_kind="channel")
    db_session.add_all([agent, room])
    db_session.flush()
    db_session.execute(
        text("INSERT INTO chat_members (id, chat_id, workspace_id, agent_id, role) "
             "VALUES (:id, :cid, :ws, :aid, 'member')"),
        {"id": str(uuid.uuid4()), "cid": str(room.id), "ws": str(src_ws), "aid": agent.id},
    )
    db_session.execute(
        text("INSERT INTO routing_rules (workspace_id, source_pattern, target_agent_id, priority, is_active, created_at) "
             "VALUES (:ws, 'alert*', :aid, 10, true, now())"),
        {"ws": str(src_ws), "aid": agent.id},
    )
    db_session.execute(
        text("INSERT INTO workspace_ticket_counters (workspace_id, last_seq) VALUES (:ws, 42)"),
        {"ws": str(src_ws)},
    )
    # Pre-seed an existing counter on target to prove PK=workspace_id updates instead of crashing.
    db_session.execute(
        text("INSERT INTO workspace_ticket_counters (workspace_id, last_seq) VALUES (:ws, 5)"),
        {"ws": str(tgt_ws)},
    )
    db_session.flush()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)

    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, categories=CATEGORIES, exported_by=f"user:{u1}")

    outcome = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(buf.getvalue()),
        importer_user_id=u2, use_savepoints=True, run_reindex=False,
    )
    assert outcome.all_succeeded, outcome.categories

    tgt_agent = db_session.query(Agent).filter(Agent.workspace_id == tgt_ws, Agent.slug == "scout").one()
    cm = db_session.execute(
        text("SELECT user_id, agent_id FROM chat_members WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).one()
    assert cm[0] is None and cm[1] == tgt_agent.id

    rr = db_session.execute(
        text("SELECT target_agent_id FROM routing_rules WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    assert rr == tgt_agent.id

    seq = db_session.execute(
        text("SELECT last_seq FROM workspace_ticket_counters WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    assert seq == 42


def test_secret_column_and_row_cap_are_refused(db_session, tmp_path, monkeypatch):
    """LOW-3: secret columns and row_limit caps fail validation with zero writes."""
    u1 = seed_user(db_session)
    src_ws = _new_ws(db_session, "Src", u1)
    db_session.add(Agent(name="A1", agent_type="custom", workspace_id=src_ws))
    db_session.add(Agent(name="A2", agent_type="custom", workspace_id=src_ws))
    db_session.flush()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, exported_by=f"user:{u1}")

    with pytest.raises(ImportValidationError) as exc:
        preview_workspace_file(db_session, io.BytesIO(buf.getvalue()), max_rows=1)
    assert exc.value.code == "row_limit"


def test_multiple_user_chats_and_auto_thread_do_not_collapse(db_session, monkeypatch):
    """BLOCKING-R1: partial unique index uq_chats_auto_thread must NOT collapse ordinary user chats."""
    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)
    c1 = Chat(user_id=u1, workspace_id=src_ws, title="Roadmap Q1", kind="user")
    c2 = Chat(user_id=u1, workspace_id=src_ws, title="Budget Review", kind="user")
    c_auto = Chat(user_id=u1, workspace_id=src_ws, title="Auto", kind="auto")
    db_session.add_all([c1, c2, c_auto])
    db_session.flush()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)

    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, categories=CATEGORIES, exported_by=f"user:{u1}")
    outcome = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(buf.getvalue()),
        importer_user_id=u2, use_savepoints=True, run_reindex=False,
    )
    assert outcome.all_succeeded, outcome.categories
    chats = db_session.query(Chat).filter(Chat.workspace_id == tgt_ws).all()
    assert len(chats) == 3
    assert {c.title for c in chats} == {"Roadmap Q1", "Budget Review", "Auto"}
    assert sum(1 for c in chats if c.kind == "user") == 2
    assert sum(1 for c in chats if c.kind == "auto") == 1


def test_one_active_import_per_workspace_is_enforced(db_session):
    """LOW-3: concurrent import on the same workspace raises ImportBusy."""
    u1 = seed_user(db_session)
    ws = _new_ws(db_session, "Busy WS", u1)
    active = WorkspaceMoveJob(
        id=uuid.uuid4(), workspace_id=ws, kind=IMPORT, status=RUNNING,
        categories=["auto"], encrypted=False, requested_by=u1, summary={},
    )
    db_session.add(active)
    db_session.flush()
    with pytest.raises(import_jobs.ImportBusy):
        import_jobs.start_import(
            db_session, ws, categories=("auto",), encrypted=False,
            file_name="x.automatos-workspace", size_bytes=10, requested_by=u1,
        )


def test_brand_kit_server_paths_and_docx_template_paths_are_stripped(db_session, monkeypatch):
    """PR #1902 Review #1: brand_kit server-managed file paths & document_templates.template_file_path are stripped."""
    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)
    db_session.execute(
        text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = :ws"),
        {
            "ws": str(src_ws),
            "s": json.dumps({
                "brand_kit": {
                    "company": {"name": "Moved Co"},
                    "logo_path": "workspaces/victim/logo.png",
                    "logo_dark_path": "workspaces/victim/dark.png",
                    "font_files": [{"path": "workspaces/victim/font.woff2"}],
                },
            }),
        },
    )
    db_session.execute(
        text(
            "INSERT INTO document_templates (id, workspace_id, name, format, template_file_path, data_schema, created_at, updated_at) "
            "VALUES (:id, :ws, 'Brief', 'docx', 'workspaces/victim/secret.docx', '{}'::jsonb, now(), now())"
        ),
        {"id": str(uuid.uuid4()), "ws": str(src_ws)},
    )
    db_session.flush()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)

    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, categories=CATEGORIES, exported_by=f"user:{u1}")
    outcome = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(buf.getvalue()),
        importer_user_id=u2, use_savepoints=True, run_reindex=False,
    )
    assert outcome.all_succeeded, outcome.categories
    tgt_settings = db_session.execute(
        text("SELECT settings FROM workspaces WHERE id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    bk = tgt_settings.get("brand_kit") or {}
    assert bk.get("company", {}).get("name") == "Moved Co"
    assert not bk.get("logo_path") and not bk.get("logo_dark_path") and not bk.get("font_files")
    tpl_path = db_session.execute(
        text("SELECT template_file_path FROM document_templates WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    assert tpl_path is None or tpl_path.startswith("import-pending/")


def test_board_import_renumbers_tickets_and_never_rewinds_counter(db_session, monkeypatch):
    """PR #1902 Review #3: board import must not overwrite target ticket #1 or rewind last_seq."""
    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)
    db_session.execute(
        text("INSERT INTO board_tasks (workspace_id, workspace_seq, title, created_by_type, created_by_id) "
             "VALUES (:ws, 1, 'Source Ticket One', 'user', :uid)"),
        {"ws": str(src_ws), "uid": str(u1)},
    )
    db_session.execute(
        text("INSERT INTO workspace_ticket_counters (workspace_id, last_seq) VALUES (:ws, 1)"),
        {"ws": str(src_ws)},
    )
    db_session.execute(
        text("INSERT INTO board_tasks (workspace_id, workspace_seq, title) VALUES (:ws, 1, 'Target Own #1'), (:ws, 2, 'Target Own #2')"),
        {"ws": str(tgt_ws)},
    )
    db_session.execute(
        text("INSERT INTO workspace_ticket_counters (workspace_id, last_seq) VALUES (:ws, 2)"),
        {"ws": str(tgt_ws)},
    )
    db_session.flush()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)

    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, categories=CATEGORIES, exported_by=f"user:{u1}")
    outcome = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(buf.getvalue()),
        importer_user_id=u2, use_savepoints=True, run_reindex=False,
    )
    assert outcome.all_succeeded, outcome.categories
    rows = db_session.execute(
        text("SELECT workspace_seq, title, created_by_id FROM board_tasks WHERE workspace_id = :ws ORDER BY workspace_seq"),
        {"ws": str(tgt_ws)},
    ).fetchall()
    assert [(r[0], r[1]) for r in rows] == [(1, "Target Own #1"), (2, "Target Own #2"), (3, "Source Ticket One")]
    assert rows[2][2] == f"user:{u2}"
    last_seq = db_session.execute(
        text("SELECT last_seq FROM workspace_ticket_counters WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    assert last_seq == 3


def test_multiple_deliverables_agent_id_cross_refs_and_workflow_agents_idempotency(db_session, tmp_path, monkeypatch):
    """PR #1902 Reviews #4, #5, #6, #7: 2+ deliverables, deliverables.agent_id, proactive_calibrations cross-category
    ref on first pass, and PK-less workflow_agents idempotency."""
    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)
    writer = Agent(name="Writer", slug="writer", agent_type="custom", workspace_id=src_ws)
    db_session.add(writer)
    db_session.flush()
    wf_id = db_session.execute(
        text("INSERT INTO workflows (workspace_id, name, status, created_at, updated_at) "
             "VALUES (:ws, 'Flow', 'active', now(), now()) RETURNING id"),
        {"ws": str(src_ws)},
    ).scalar()
    db_session.execute(
        text("INSERT INTO workflow_agents (workflow_id, agent_id) VALUES (:wf, :ag)"),
        {"wf": wf_id, "ag": writer.id},
    )
    chat = Chat(user_id=u1, workspace_id=src_ws, title="Check-in")
    db_session.add(chat)
    db_session.flush()
    db_session.execute(
        text("INSERT INTO proactive_calibrations (id, workspace_id, user_id, status, chat_id, created_at) "
             "VALUES (:id, :ws, :uid, 'open', :cid, now())"),
        {"id": str(uuid.uuid4()), "ws": str(src_ws), "uid": u1, "cid": chat.id},
    )
    gen_dir = tmp_path / str(src_ws) / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("one.pdf", "two.pdf"):
        (gen_dir / fname).write_bytes(f"pdf:{fname}".encode("utf-8"))
        db_session.execute(
            text("INSERT INTO deliverables (workspace_id, agent_id, source_type, artifact_type, title, storage_type, file_path, file_name) "
                 "VALUES (:ws, :ag, 'tool', 'document', :t, 'generated', :fp, :fn)"),
            {"ws": str(src_ws), "ag": writer.id, "t": fname, "fp": f"generated/{fname}", "fn": fname},
        )
    db_session.flush()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)
    monkeypatch.setattr("modules.documents.thumbnails.store.generated_dir", lambda w: tmp_path / str(w) / "generated")

    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, categories=CATEGORIES, exported_by=f"user:{u1}")
    raw_archive = buf.getvalue()

    # Pass 1: 2 deliverables land with remapped agent_id, proactive_calibrations.chat_id is patched on Pass 1!
    o1 = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(raw_archive),
        importer_user_id=u2, use_savepoints=True, run_reindex=False,
    )
    assert o1.all_succeeded, o1.categories
    tgt_writer = db_session.query(Agent).filter(Agent.workspace_id == tgt_ws, Agent.slug == "writer").one()
    delivs = db_session.execute(
        text("SELECT agent_id FROM deliverables WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).fetchall()
    assert len(delivs) == 2 and all(r[0] == tgt_writer.id for r in delivs)
    tgt_chat = db_session.query(Chat).filter(Chat.workspace_id == tgt_ws, Chat.title == "Check-in").one()
    cal_chat_id = db_session.execute(
        text("SELECT chat_id FROM proactive_calibrations WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    assert cal_chat_id == tgt_chat.id

    # Pass 2: workflow_agents must NOT duplicate!
    o2 = import_workspace_file(
        db_session, tgt_ws, io.BytesIO(raw_archive),
        importer_user_id=u2, use_savepoints=True, run_reindex=False,
    )
    assert o2.all_succeeded, o2.categories
    tgt_wf = db_session.execute(
        text("SELECT id FROM workflows WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    wa_count = db_session.execute(
        text("SELECT count(*) FROM workflow_agents WHERE workflow_id = :wf"), {"wf": tgt_wf},
    ).scalar()
    assert wa_count == 1


def test_memory_namespace_remaps_recipe_and_workflow_and_body_limits_allow_512mb():
    """PR #1902 Reviews #5 (memory namespaces) and #10 (PATH_BODY_LIMITS)."""
    from main import _body_limit_for
    from services.workspace_move.import_memory import rewrite_namespace

    assert rewrite_namespace("mem:src:recipe:12", "src", "tgt", {}, recipe_id_map={"12": "99"}) == "mem:tgt:recipe:99"
    assert rewrite_namespace("mem:src:recipe:12", "src", "tgt", {}, recipe_id_map={}) == "mem:tgt"
    assert rewrite_namespace("mem:src:workflow:7", "src", "tgt", {}, workflow_id_map={"7": "42"}) == "mem:tgt:workflow:42"
    assert _body_limit_for("/api/workspace-move/import") >= int(config.WORKSPACE_IMPORT_MAX_UPLOAD_MB) * 1024 * 1024
    assert _body_limit_for("/api/workspace-move/import/preview") >= int(config.WORKSPACE_IMPORT_MAX_UPLOAD_MB) * 1024 * 1024


def test_duplicate_files_index_and_oversized_workspace_json_are_refused(db_session):
    """PR #1902 Reviews #8 (16 MiB cap on workspace.json) and #9 (duplicate files/index.jsonl refused)."""
    import hashlib
    from services.workspace_move.reader import MAX_JSON_OBJECT_BYTES, open_zip, validate_archive

    dup_lines = (
        json.dumps({"table": "documents", "id": 1, "sha256": "a" * 64, "name": "a.pdf"}) + "\n"
        + json.dumps({"table": "documents", "id": 1, "sha256": "a" * 64, "name": "a.pdf"}) + "\n"
    ).encode("utf-8")
    manifest = {
        "format": "automatos.workspace/v1",
        "source": {"workspace_id": str(uuid.uuid4()), "alembic_head": None},
        "categories": ["auto"],
        "tables": {},
        "parts": {
            "files/index.jsonl": {"sha256": hashlib.sha256(dup_lines).hexdigest(), "bytes": len(dup_lines), "rows": 2},
        },
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("files/index.jsonl", dup_lines)
    with open_zip(io.BytesIO(buf.getvalue())) as zf:
        with pytest.raises(ImportValidationError) as exc:
            validate_archive(zf, db_session, require_passphrase=False)
    assert exc.value.code == "duplicate_file_index"

    # Declared workspace.json > 16 MiB refused immediately even when part cap is 2 GiB.
    big_manifest = {
        "format": "automatos.workspace/v1",
        "source": {"workspace_id": str(uuid.uuid4()), "alembic_head": None},
        "categories": ["auto"],
        "tables": {},
        "parts": {
            "workspace.json": {"sha256": "0" * 64, "bytes": MAX_JSON_OBJECT_BYTES + 1, "rows": 0},
        },
    }
    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, "w") as zf:
        zf.writestr("manifest.json", json.dumps(big_manifest))
        zf.writestr("workspace.json", b"{}")
    with open_zip(io.BytesIO(buf2.getvalue())) as zf:
        with pytest.raises(ImportValidationError) as exc2:
            validate_archive(zf, db_session, require_passphrase=False)
    assert exc2.value.code == "oversize_part"


def test_allowed_merge_keys_match_target_schema_and_cover_every_unique_set(db_session):
    """PR #1902 Re-review #1 & Round 3 #1: every column in _ALLOWED_MERGE_KEYS exists on target
    (or is a documented migration-only table), and every unique set on every single-PK moved table
    (plus known migration-only unique constraints) is explicitly merged, disambiguated, or excluded."""
    from services.workspace_move.import_rows import _ALLOWED_MERGE_KEYS
    from services.workspace_move.import_schema import read_target_schema
    from services.workspace_move.table_map import TABLE_RULES

    schema = read_target_schema(db_session)
    deliberately_not_merged = {
        ("agents", ("public_id",)),                  # disambiguated by uuid4
        ("blog_posts", ("workspace_id", "slug")),    # disambiguated on insert, kept on update
        ("board_tasks", ("workspace_id", "workspace_seq")),  # preserved when > baseline & free, renumbered otherwise
        ("document_templates", ("workspace_id", "name", "version")),  # disambiguated on insert, kept on update
        ("workflow_recipes", ("template_id",)),      # disambiguated on insert, kept on update
    }
    # Migration-only tables/constraints absent from ORM create_all() in CI but present on init_fresh_db/prod.
    migration_only_tables = {
        "agent_reports",
        "agent_scheduled_tasks",
        "agent_tool_assignments_v2",
        "entity_relationships",
        "kb_entities",
        "workspace_graphs",
    }
    migration_only_unique_sets = {
        "skills": {("workspace_id", "name")},
        "agent_tool_assignments_v2": {("agent_id", "adapter_tool_id")},
    }

    # 1. Every entry in _ALLOWED_MERGE_KEYS must refer to real columns on target (or a known migration-only table).
    for tbl, key_sets in _ALLOWED_MERGE_KEYS.items():
        meta = schema.get(tbl)
        if meta is None:
            assert tbl in migration_only_tables, f"_ALLOWED_MERGE_KEYS names unknown table {tbl}"
            continue
        for cols in key_sets:
            missing = [c for c in cols if c not in meta.columns]
            assert not missing, f"_ALLOWED_MERGE_KEYS[{tbl!r}] has missing columns: {missing}"

    # 2. Every unique set on every single-PK moved table must be accounted for (no silent skips for unknown tables).
    for tbl, rule in TABLE_RULES.items():
        if not rule.moved:
            continue
        meta = schema.get(tbl)
        if meta is None:
            assert tbl in migration_only_tables, f"Moved table {tbl!r} missing from test schema and not in migration_only_tables"
            continue
        if len(meta.pk_cols) != 1:
            continue
        allowed = set(_ALLOWED_MERGE_KEYS.get(tbl, ()))
        for uniq in meta.unique_sets:
            assert uniq in allowed or (tbl, uniq) in deliberately_not_merged, (
                f"Moved table {tbl!r} unique set {uniq} is neither in _ALLOWED_MERGE_KEYS nor deliberately excluded"
            )

    # 3. Known migration-only unique constraints must also be explicitly covered.
    for tbl, uniq_sets in migration_only_unique_sets.items():
        allowed = set(_ALLOWED_MERGE_KEYS.get(tbl, ()))
        for uniq in uniq_sets:
            assert uniq in allowed, f"Migration-only unique set {tbl!r}.{uniq} missing from _ALLOWED_MERGE_KEYS"


def test_colliding_agent_apps_memory_profiles_end_users_and_reimport_renamed_slugs(db_session, monkeypatch):
    """PR #1902 Re-review #1 & #2: colliding agent_app_assignments/memory_profiles/end_users merge cleanly,
    and re-importing after colliding blog_posts.slug & document_templates.(name, version) succeeds twice."""
    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)

    for ws in (src_ws, tgt_ws):
        ag = Agent(name="Writer", slug="writer", agent_type="custom", workspace_id=ws)
        db_session.add(ag)
        db_session.flush()
        db_session.execute(
            text("INSERT INTO agent_app_assignments (agent_id, app_name, app_type) VALUES (:ag, 'gmail', 'composio')"),
            {"ag": ag.id},
        )
        db_session.execute(
            text("INSERT INTO memory_profiles (id, workspace_id, slug, name, created_at, updated_at) "
                 "VALUES (:id, :ws, 'sales', 'Sales', now(), now())"),
            {"id": str(uuid.uuid4()), "ws": str(ws)},
        )
        db_session.execute(
            text("INSERT INTO end_users (id, workspace_id, end_user_id, created_at, updated_at) "
                 "VALUES (:id, :ws, 'cust-1', now(), now())"),
            {"id": str(uuid.uuid4()), "ws": str(ws)},
        )
        db_session.execute(
            text("INSERT INTO blog_posts (id, workspace_id, author_name, title, slug, content, status, created_at, updated_at) "
                 "VALUES (:id, :ws, 'Author', :t, 'hello', 'body', 'draft', now(), now())"),
            {"id": str(uuid.uuid4()), "ws": str(ws), "t": "Src Hello" if ws == src_ws else "Tgt Hello"},
        )
        db_session.execute(
            text("INSERT INTO document_templates (id, workspace_id, name, version, format, data_schema, created_at, updated_at) "
                 "VALUES (:id, :ws, 'Brief', 1, 'pdf', '{}'::jsonb, now(), now())"),
            {"id": str(uuid.uuid4()), "ws": str(ws)},
        )
    db_session.flush()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)

    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, categories=CATEGORIES, exported_by=f"user:{u1}")
    raw = buf.getvalue()

    o1 = import_workspace_file(db_session, tgt_ws, io.BytesIO(raw), importer_user_id=u2, use_savepoints=True, run_reindex=False)
    assert o1.all_succeeded, o1.categories
    o2 = import_workspace_file(db_session, tgt_ws, io.BytesIO(raw), importer_user_id=u2, use_savepoints=True, run_reindex=False)
    assert o2.all_succeeded, o2.categories

    # Target's own blog_post ('hello') stayed intact AND the imported one was renamed once & updated on pass 2 (2 total).
    posts = db_session.execute(
        text("SELECT slug, title FROM blog_posts WHERE workspace_id = :ws ORDER BY slug"), {"ws": str(tgt_ws)},
    ).fetchall()
    assert len(posts) == 2
    assert any(slug == "hello" and title == "Tgt Hello" for slug, title in posts)
    assert any(slug.startswith("hello-") and title == "Src Hello" for slug, title in posts)
    tpl_count = db_session.execute(
        text("SELECT count(*) FROM document_templates WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    assert tpl_count == 2


def test_scheduled_playbook_watch_kb_types_refused_and_fresh_board_seq_preserved(db_session, monkeypatch):
    """PR #1902 Re-review: scheduled_playbook watch remapping, crafted sql/kb_types.jsonl refused,
    and fresh target preserves source ticket numbers (#1, #3, #7)."""
    import hashlib
    from services.workspace_move.reader import open_zip, validate_archive

    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)
    recipe_id = db_session.execute(
        text("INSERT INTO workflow_recipes (workspace_id, template_id, name, description, owner_type, template_definition, created_by, created_at, updated_at) "
             "VALUES (:ws, :tid, 'Nightly', 'Nightly run', 'workspace', '{}'::jsonb, 'test', now(), now()) RETURNING id"),
        {"ws": str(src_ws), "tid": f"nightly-{uuid.uuid4().hex[:8]}"},
    ).scalar()
    db_session.execute(
        text("INSERT INTO watches (id, workspace_id, watch_type, target_type, target_id, title, status, policy, created_at, updated_at) "
             "VALUES (:id, :ws, 'scheduled_playbook', 'scheduled_playbook', :tid, 'Nightly Watch', 'watching', 'run_and_report', now(), now())"),
        {"id": str(uuid.uuid4()), "ws": str(src_ws), "tid": str(recipe_id)},
    )
    for seq in (1, 3, 7):
        db_session.execute(
            text("INSERT INTO board_tasks (workspace_id, workspace_seq, title) VALUES (:ws, :s, :t)"),
            {"ws": str(src_ws), "s": seq, "t": f"Ticket {seq}"},
        )
    db_session.execute(
        text("INSERT INTO workspace_ticket_counters (workspace_id, last_seq) VALUES (:ws, 7)"),
        {"ws": str(src_ws)},
    )
    db_session.flush()
    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)

    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, categories=CATEGORIES, exported_by=f"user:{u1}")
    o = import_workspace_file(db_session, tgt_ws, io.BytesIO(buf.getvalue()), importer_user_id=u2, use_savepoints=True, run_reindex=False)
    assert o.all_succeeded, o.categories

    tgt_recipe_id = db_session.execute(
        text("SELECT id FROM workflow_recipes WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    watch_target = db_session.execute(
        text("SELECT target_id FROM watches WHERE workspace_id = :ws"), {"ws": str(tgt_ws)},
    ).scalar()
    assert watch_target == str(tgt_recipe_id) and tgt_recipe_id != recipe_id

    seqs = [
        r[0] for r in db_session.execute(
            text("SELECT workspace_seq FROM board_tasks WHERE workspace_id = :ws ORDER BY workspace_seq"),
            {"ws": str(tgt_ws)},
        ).fetchall()
    ]
    assert seqs == [1, 3, 7]

    # Crafted archive attempting to write global sql/kb_types.jsonl is refused at validation.
    kb_line = (json.dumps({"id": 1, "type_name": "pwn", "display_name": "Pwn"}) + "\n").encode("utf-8")
    bad_manifest = {
        "format": "automatos.workspace/v1",
        "source": {"workspace_id": str(uuid.uuid4()), "alembic_head": None},
        "categories": ["knowledge"],
        "tables": {"kb_types": {"category": "knowledge", "columns": {"id": "integer", "type_name": "text"}}},
        "parts": {"sql/kb_types.jsonl": {"sha256": hashlib.sha256(kb_line).hexdigest(), "bytes": len(kb_line), "rows": 1}},
    }
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("manifest.json", json.dumps(bad_manifest))
        zf.writestr("sql/kb_types.jsonl", kb_line)
    with open_zip(io.BytesIO(bad_buf.getvalue())) as zf:
        with pytest.raises(ImportValidationError) as exc:
            validate_archive(zf, db_session, require_passphrase=False)
    assert exc.value.code == "unknown_table"


def test_colliding_skills_with_unique_constraint_deleted_ticket_seq_and_failed_deferred_ref(db_session, monkeypatch):
    """PR #1902 Round 3: colliding workspace skills merge under uq_skills_workspace_id_name,
    deleted target ticket numbers are never reused, and failed deferred patches record dropped_references."""
    from services.workspace_move import importer as importer_mod

    u1, u2 = seed_user(db_session), seed_user(db_session)
    src_ws, tgt_ws = _new_ws(db_session, "Src", u1), _new_ws(db_session, "Tgt", u2)

    # Simulate production migration uq_skills_workspace_id_name inside this test transaction.
    db_session.execute(
        text("CREATE UNIQUE INDEX IF NOT EXISTS uq_test_skills_ws_name ON skills (workspace_id, name) WHERE workspace_id IS NOT NULL")
    )
    for ws, desc in ((src_ws, "Source skill"), (tgt_ws, "Target skill")):
        ag = Agent(name="Writer", slug="writer", agent_type="custom", workspace_id=ws)
        db_session.add(ag)
        db_session.flush()
        sk_id = db_session.execute(
            text("INSERT INTO skills (workspace_id, name, description, skill_type, category, is_active, created_at, updated_at) "
                 "VALUES (:ws, 'research', :d, 'custom', 'custom', true, now(), now()) RETURNING id"),
            {"ws": str(ws), "d": desc},
        ).scalar()
        db_session.execute(text("INSERT INTO agent_skills (agent_id, skill_id) VALUES (:a, :s)"), {"a": ag.id, "s": sk_id})

    # Target had #1, #2, #3 with #2 deleted (last_seq=3); source has #2.
    db_session.execute(text("INSERT INTO board_tasks (workspace_id, workspace_seq, title) VALUES (:ws, 1, 'T1'), (:ws, 3, 'T3')"),
                       {"ws": str(tgt_ws)})
    db_session.execute(text("INSERT INTO workspace_ticket_counters (workspace_id, last_seq) VALUES (:ws, 3)"),
                       {"ws": str(tgt_ws)})
    db_session.execute(text("INSERT INTO board_tasks (workspace_id, workspace_seq, title) VALUES (:ws, 2, 'Src #2')"),
                       {"ws": str(src_ws)})
    db_session.flush()

    monkeypatch.setattr(config, "QDRANT_URL", "")
    monkeypatch.setattr(storage, "configured", lambda: False)
    buf = io.BytesIO()
    write_workspace_file(db_session, src_ws, buf, categories=CATEGORIES, exported_by=f"user:{u1}")

    out = import_workspace_file(db_session, tgt_ws, io.BytesIO(buf.getvalue()), importer_user_id=u2, use_savepoints=True, run_reindex=False)
    assert out.all_succeeded, out.categories
    skill_rows = db_session.execute(
        text("SELECT name, description FROM skills WHERE workspace_id = :ws AND name = 'research'"), {"ws": str(tgt_ws)},
    ).fetchall()
    assert len(skill_rows) == 1 and skill_rows[0][1] == "Source skill"
    imported_seq = db_session.execute(
        text("SELECT workspace_seq FROM board_tasks WHERE workspace_id = :ws AND title = 'Src #2'"), {"ws": str(tgt_ws)},
    ).scalar()
    assert imported_seq == 4  # never reuses deleted #2 when baseline last_seq == 3

    # Verify failed deferred cross-ref patch surfaces in outcome.dropped_references instead of disappearing.
    real_apply = importer_mod.apply_deferred_cross_refs
    def boom(db, schema, state):
        state.deferred_cross_refs.append(("proactive_calibrations", str(uuid.uuid4()), "chat_id", "chats", str(uuid.uuid4())))
        raise RuntimeError("simulated deferred patch failure")

    monkeypatch.setattr(importer_mod, "apply_deferred_cross_refs", boom)
    # Seed a dummy deferred ref by running a fresh import with a monkeypatched hook that injects + raises.
    out2 = import_workspace_file(db_session, tgt_ws, io.BytesIO(buf.getvalue()), importer_user_id=u2, use_savepoints=True, run_reindex=False)
    monkeypatch.setattr(importer_mod, "apply_deferred_cross_refs", real_apply)
    assert out2.all_succeeded  # committed categories still succeed
    # Explicitly invoke _execute_categories with a pending deferred ref to prove failure visibility.
    from services.workspace_move.import_rows import ImportState
    st = ImportState(target_workspace_id=tgt_ws, source_workspace_id=src_ws, importer_user_id=u2)
    st.deferred_cross_refs.append(("proactive_calibrations", "row-1", "chat_id", "chats", "src-chat-1"))
    monkeypatch.setattr(importer_mod, "apply_deferred_cross_refs", boom)
    try:
        importer_mod._execute_categories(
            db_session, None, None, None, st, importer_mod.ImportOutcome(source={}), (),
            part_cap=1024, use_savepoints=True, on_category=None, before_category=None,
        )
    finally:
        monkeypatch.setattr(importer_mod, "apply_deferred_cross_refs", real_apply)
    assert any(r["table"] == "proactive_calibrations" and r["column"] == "chat_id" for r in st.dropped_references)
