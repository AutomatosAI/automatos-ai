"""PRD-273 US-273-09 — server-side ``python -m scripts.workspace_move`` CLI tests."""
from __future__ import annotations

import json
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from config import config
from core.database.database import get_database_url
from core.models.core import Agent
from scripts import workspace_move as cli
from services.workspace_move import storage
from tests.helpers_prd273_workspace import AUTO_SOUL, FakeObjects, seed_user, seed_workspace_contents

PASSPHRASE = "a passphrase long enough"


@pytest.fixture(scope="module")
def cli_engine():
    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def cli_maker(cli_engine):
    return sessionmaker(bind=cli_engine, expire_on_commit=False)


def _cleanup_workspace(db, ws_id: uuid.UUID) -> None:
    db.rollback()
    for stmt in (
        "DELETE FROM agent_skills WHERE agent_id IN (SELECT id FROM agents WHERE workspace_id = :ws)",
        "DELETE FROM workspace_enabled_skills WHERE workspace_id = :ws",
        "DELETE FROM messages WHERE workspace_id = :ws",
        "DELETE FROM chats WHERE workspace_id = :ws",
        "DELETE FROM board_tasks WHERE workspace_id = :ws",
        "DELETE FROM deliverables WHERE workspace_id = :ws",
        "DELETE FROM documents WHERE workspace_id = :ws",
        "DELETE FROM memory_short_term WHERE workspace_id = :ws",
        "DELETE FROM teams WHERE workspace_id = :ws",
        "DELETE FROM workflow_recipes WHERE workspace_id = :ws",
        "DELETE FROM skills WHERE workspace_id = :ws",
        "DELETE FROM agents WHERE workspace_id = :ws",
        "DELETE FROM workspace_import_sources WHERE workspace_id = :ws",
        "DELETE FROM workspace_move_jobs WHERE workspace_id = :ws",
        "DELETE FROM workspaces WHERE id = :ws",
    ):
        db.execute(text(stmt), {"ws": str(ws_id)})
    db.commit()


def test_cli_export_preview_and_import_round_trip(cli_maker, tmp_path, monkeypatch, capsys):
    db = cli_maker()
    src_ws, tgt_ws = uuid.uuid4(), uuid.uuid4()
    u1, u2 = seed_user(db), seed_user(db)
    archive_path = tmp_path / "move.automatos-workspace"
    try:
        db.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'Cloud Src', :o)"),
                   {"id": str(src_ws), "o": u1})
        db.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'VPS Tgt', :o)"),
                   {"id": str(tgt_ws), "o": u2})
        db.commit()

        seeded = seed_workspace_contents(db, str(src_ws), tmp_path)
        db.commit()
        store = FakeObjects(dict(seeded.objects))
        monkeypatch.setattr("core.storage.get_s3_client", lambda: store)
        monkeypatch.setattr(storage, "_client", lambda: store)
        monkeypatch.setattr(storage, "configured", lambda: True)
        monkeypatch.setattr("modules.documents.thumbnails.store.generated_dir", lambda w: tmp_path / str(w) / "generated")
        monkeypatch.setattr(config, "QDRANT_URL", "")
        monkeypatch.setattr(config, "AUTH_EDITION", "local")
        monkeypatch.setattr(cli, "_open_session", cli_maker)

        # 1. Export via CLI (encrypted).
        rc = cli.main([
            "export", str(archive_path), "--workspace-id", str(src_ws),
            "--user-id", str(u1), "--passphrase", PASSPHRASE, "--json",
        ])
        assert rc == 0 and archive_path.is_file()
        exp_out = json.loads(capsys.readouterr().out)
        assert exp_out["summary"]["rows"]["agents"] >= 2

        # 2. Preview via CLI.
        rc = cli.main(["preview", str(archive_path), "--passphrase", PASSPHRASE, "--json"])
        assert rc == 0
        prev_out = json.loads(capsys.readouterr().out)
        assert prev_out["source"]["workspace_id"] == str(src_ws)
        assert prev_out["encrypted"] is True

        # 3. Hosted SaaS refuses CLI import.
        monkeypatch.setattr(config, "AUTH_EDITION", "saas")
        rc_saas = cli.main(["import", str(archive_path), "--workspace-id", str(tgt_ws), "--passphrase", PASSPHRASE])
        assert rc_saas == cli.EXIT_REFUSED
        capsys.readouterr()

        # 4. Self-hosted local import succeeds and restores Auto's soul.
        monkeypatch.setattr(config, "AUTH_EDITION", "local")
        rc_imp = cli.main([
            "import", str(archive_path), "--workspace-id", str(tgt_ws),
            "--user-id", str(u2), "--passphrase", PASSPHRASE, "--no-reindex", "--json",
        ])
        assert rc_imp == 0
        imp_out = json.loads(capsys.readouterr().out)
        assert imp_out["categories"]["auto"]["status"] == "succeeded"

        db.expire_all()
        auto = db.query(Agent).filter(Agent.workspace_id == tgt_ws, Agent.is_system_agent.is_(True)).one()
        assert auto.custom_persona_prompt == AUTO_SOUL

        # 5. Audit rows written for both CLI export & CLI import.
        exp_audit = db.execute(
            text("SELECT count(*) FROM audit_logs WHERE workspace_id = :ws AND action = 'workspace_move:export'"),
            {"ws": str(src_ws)},
        ).scalar()
        imp_audit = db.execute(
            text("SELECT count(*) FROM audit_logs WHERE workspace_id = :ws AND action = 'workspace_move:import'"),
            {"ws": str(tgt_ws)},
        ).scalar()
        assert exp_audit >= 1 and imp_audit >= 1

        # 6. Pre-existing file at output path is NOT deleted when pre-open validation fails (HIGH-3).
        sentinel = tmp_path / "existing.automatos-workspace"
        sentinel.write_bytes(b"do-not-delete")
        rc_bad = cli.main(["export", str(sentinel), "--workspace-id", str(uuid.uuid4())])
        assert rc_bad == cli.EXIT_ERROR
        assert sentinel.read_bytes() == b"do-not-delete"

        # 7. Short passphrase refused on CLI export (MEDIUM-8), wrong passphrase refused on preview.
        assert cli.main(["export", str(tmp_path / "short.automatos-workspace"), "--workspace-id", str(src_ws),
                         "--passphrase", "short"]) == cli.EXIT_REFUSED
        assert cli.main(["preview", str(archive_path), "--passphrase", "wrong passphrase here"]) == cli.EXIT_REFUSED
        assert cli.main(["preview", str(tmp_path / "missing.automatos-workspace")]) == cli.EXIT_ERROR

        # 8. --passphrase-stdin works cleanly without exposing passphrase on argv.
        import io
        monkeypatch.setattr("sys.stdin", io.StringIO(PASSPHRASE + "\n"))
        rc_stdin = cli.main(["preview", str(archive_path), "--passphrase-stdin", "--json"])
        assert rc_stdin == cli.EXIT_OK
    finally:
        for ws_clean in (src_ws, tgt_ws):
            db.execute(text("DELETE FROM audit_logs WHERE workspace_id = :ws"), {"ws": str(ws_clean)})
        db.commit()
        _cleanup_workspace(db, src_ws)
        _cleanup_workspace(db, tgt_ws)
        for uid in (u1, u2):
            db.execute(text("DELETE FROM users WHERE id = :id"), {"id": uid})
        db.commit()
        db.close()
