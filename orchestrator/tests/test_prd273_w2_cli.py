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
from tests.helpers_audit_rows import remove_audit_rows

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


def test_cli_export_preview_and_import_round_trip(cli_engine, cli_maker, tmp_path, monkeypatch, capsys):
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

        # 5. Audit rows written for both CLI export & CLI import (explicit --user-id -> actor_type='user').
        exp_audit = db.execute(
            text("SELECT actor_type, user_id FROM audit_logs WHERE workspace_id = :ws AND action = 'workspace_move:export'"),
            {"ws": str(src_ws)},
        ).first()
        imp_audit = db.execute(
            text("SELECT actor_type, user_id FROM audit_logs WHERE workspace_id = :ws AND action = 'workspace_move:import'"),
            {"ws": str(tgt_ws)},
        ).first()
        assert exp_audit == ("user", u1) and imp_audit == ("user", u2)

        # 5b. CLI import WITHOUT --user-id logs actor_type='system', user_id=None, and takes the
        #     real partial-unique-index lock (blocking concurrent web start_import while running).
        from services.workspace_move import import_jobs

        lock_conflict_seen = {"busy": False}
        real_import = cli.import_workspace_file

        def _spy_import(*a, **kw):
            probe_db = cli_maker()
            try:
                with pytest.raises(import_jobs.ImportBusy):
                    import_jobs.start_import(
                        probe_db, tgt_ws, categories=None, encrypted=False,
                        file_name="race.automatos-workspace", size_bytes=10, requested_by=u2,
                    )
                lock_conflict_seen["busy"] = True
            finally:
                probe_db.close()
            return real_import(*a, **kw)

        monkeypatch.setattr(cli, "import_workspace_file", _spy_import)
        rc_sys = cli.main([
            "import", str(archive_path), "--workspace-id", str(tgt_ws),
            "--passphrase", PASSPHRASE, "--no-reindex", "--json",
        ])
        monkeypatch.setattr(cli, "import_workspace_file", real_import)
        captured = capsys.readouterr()
        assert rc_sys == 0 and lock_conflict_seen["busy"] is True
        assert "Warning: --passphrase exposes the secret" in captured.err
        sys_audits = db.execute(
            text(
                "SELECT actor_type, user_id, details FROM audit_logs "
                "WHERE workspace_id = :ws AND action = 'workspace_move:import' ORDER BY id DESC LIMIT 2"
            ),
            {"ws": str(tgt_ws)},
        ).fetchall()
        events = {row[2].get("event"): row for row in sys_audits}
        assert set(events) == {"started", "finished"}
        assert events["started"][0] == "system" and events["started"][1] is None
        assert events["started"][2]["attributed_user_id"] == u2
        assert events["finished"][0] == "system" and events["finished"][2]["status"] == "ready"

        # 5b-2. With expire_on_commit=True (like SessionLocal), a SQL error inside the import
        #       must NOT hide the original error with InFailedSqlTransaction or strand the lock!
        expiring_maker = sessionmaker(bind=cli_engine, expire_on_commit=True)
        monkeypatch.setattr(cli, "_open_session", expiring_maker)

        def _boom_sql(sess, *_a, **_kw):
            sess.execute(text("SELECT 1/0"))

        monkeypatch.setattr(cli, "import_workspace_file", _boom_sql)
        with pytest.raises(Exception) as sql_exc:
            cli.main([
                "import", str(archive_path), "--workspace-id", str(tgt_ws),
                "--passphrase", PASSPHRASE, "--no-reindex",
            ])
        monkeypatch.setattr(cli, "import_workspace_file", real_import)
        monkeypatch.setattr(cli, "_open_session", cli_maker)
        assert "division by zero" in str(sql_exc.value).lower()
        stranded = db.execute(
            text("SELECT count(*) FROM workspace_move_jobs WHERE workspace_id = :ws AND status = 'running'"),
            {"ws": str(tgt_ws)},
        ).scalar()
        assert stranded == 0

        # 5c. Explicit --user-id that is NOT a member of the target workspace is refused.
        rc_nonmember = cli.main([
            "import", str(archive_path), "--workspace-id", str(tgt_ws),
            "--user-id", str(u1), "--passphrase", PASSPHRASE, "--no-reindex",
        ])
        assert rc_nonmember == cli.EXIT_REFUSED
        capsys.readouterr()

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
            remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid)", ws=str(ws_clean))
        db.commit()
        _cleanup_workspace(db, src_ws)
        _cleanup_workspace(db, tgt_ws)
        for uid in (u1, u2):
            db.execute(text("DELETE FROM users WHERE id = :id"), {"id": uid})
        db.commit()
        db.close()
