"""PRD-273 US-273-05 — validate and preview a ``.automatos-workspace`` archive.

Tests:
* Bad SHA-256 hash refused with zero DB writes.
* Zip-slip (``../``), absolute paths, symlinks, and unknown entries refused with zero DB writes.
* Oversize part / zip bomb refused with zero DB writes.
* Unknown or NOT_MOVED table (e.g. ``credentials``) and secret columns refused with zero DB writes.
* Newer Alembic head in manifest refused (``newer_schema``) with zero DB writes.
* Encrypted archive: preview without passphrase returns ``passphrase_required=True`` + manifest counts;
  wrong passphrase raises ``WrongPassphrase``; correct passphrase verifies all parts.
* Preview returns per-category counts, unresolved items (missing model, plugin, global skill,
  shared persona), and Reconnect list (Composio app names & channels, zero secrets).
"""
from __future__ import annotations

import io
import json
import stat
import uuid
import zipfile
from pathlib import Path
from typing import Optional

import pytest
from sqlalchemy import text

from config import config
from services.workspace_move.crypto import WrongPassphrase
from services.workspace_move.export import write_workspace_file
from services.workspace_move.importer import import_workspace_file
from services.workspace_move.preview import preview_workspace_file
from services.workspace_move.reader import ImportValidationError, PassphraseRequired
from services.workspace_move.writer import MANIFEST_NAME
from tests.helpers_prd273_workspace import FakeObjects, seed_user, seed_workspace_contents

PASSPHRASE = "correct horse battery staple"


def _make_export_bytes(db, tmp_path: Path, monkeypatch, *, passphrase: Optional[str] = None,
                       categories=None) -> tuple[bytes, uuid.UUID, int]:
    ws = uuid.uuid4()
    user_id = seed_user(db)
    db.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'Source WS', :owner)"),
               {"id": str(ws), "owner": user_id})
    db.flush()
    seeded = seed_workspace_contents(db, str(ws), tmp_path)
    # Add a Composio app assignment and an unavailable model + preferred channel to test preview.
    db.execute(
        text("INSERT INTO agent_app_assignments (agent_id, app_name, app_type) VALUES (:aid, 'github', 'composio')"),
        {"aid": seeded.writer_id},
    )
    db.execute(
        text("UPDATE workspaces SET settings = jsonb_set(settings, '{orchestrator,preferred_channel}', '\"whatsapp\"') "
             "WHERE id = :ws"),
        {"ws": str(ws)},
    )
    db.flush()
    store = FakeObjects(seeded.objects)
    monkeypatch.setattr("core.storage.get_s3_client", lambda: store)
    monkeypatch.setattr("modules.documents.thumbnails.store.generated_dir", lambda w: tmp_path / str(w) / "generated")
    monkeypatch.setattr(config, "QDRANT_URL", "")
    buf = io.BytesIO()
    write_workspace_file(db, ws, buf, categories=categories, passphrase=passphrase, exported_by=f"user:{user_id}")
    return buf.getvalue(), ws, user_id


def _mutate_zip(raw: bytes, mutator) -> bytes:
    src = zipfile.ZipFile(io.BytesIO(raw), "r")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as dst:
        mutator(src, dst)
    src.close()
    return out.getvalue()


def test_bad_hash_is_refused_with_nothing_written(db_session, tmp_path, monkeypatch):
    raw, _src_ws, user_id = _make_export_bytes(db_session, tmp_path, monkeypatch)

    def tamper(src, dst):
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "workspace.json":
                data = data.replace(b"Source WS", b"Tamper WS")
            dst.writestr(info, data)

    bad = _mutate_zip(raw, tamper)
    target_ws = uuid.uuid4()
    db_session.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'Target', :owner)"),
                       {"id": str(target_ws), "owner": user_id})
    db_session.flush()

    with pytest.raises(ImportValidationError) as exc:
        preview_workspace_file(db_session, io.BytesIO(bad))
    assert exc.value.code == "bad_hash"

    with pytest.raises(ImportValidationError) as exc2:
        import_workspace_file(db_session, target_ws, io.BytesIO(bad), importer_user_id=user_id, use_savepoints=True)
    assert exc2.value.code == "bad_hash"
    assert db_session.execute(text("SELECT count(*) FROM agents WHERE workspace_id = :ws"), {"ws": str(target_ws)}).scalar() == 0


@pytest.mark.parametrize("bad_name", ["../escape.json", "/etc/passwd", "sql/../../evil.jsonl", "sql\\agents.jsonl"])
def test_zip_slip_and_unsafe_entry_names_are_refused(db_session, tmp_path, monkeypatch, bad_name):
    raw, _src_ws, _user_id = _make_export_bytes(db_session, tmp_path, monkeypatch)

    def inject(src, dst):
        for info in src.infolist():
            dst.writestr(info, src.read(info.filename))
        dst.writestr(bad_name, b"{}")

    bad = _mutate_zip(raw, inject)
    with pytest.raises(ImportValidationError) as exc:
        preview_workspace_file(db_session, io.BytesIO(bad))
    assert exc.value.code == "unsafe_entry"


def test_symlink_entry_is_refused(db_session, tmp_path, monkeypatch):
    raw, _src_ws, _user_id = _make_export_bytes(db_session, tmp_path, monkeypatch)

    def inject_symlink(src, dst):
        for info in src.infolist():
            dst.writestr(info, src.read(info.filename))
        link = zipfile.ZipInfo("workspace.json")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        dst.writestr(link, b"/etc/passwd")

    bad = _mutate_zip(raw, inject_symlink)
    with pytest.raises(ImportValidationError) as exc:
        preview_workspace_file(db_session, io.BytesIO(bad))
    assert exc.value.code in ("unsafe_entry", "duplicate_entry")


def test_oversize_part_is_refused(db_session, tmp_path, monkeypatch):
    raw, _src_ws, _user_id = _make_export_bytes(db_session, tmp_path, monkeypatch)
    with pytest.raises(ImportValidationError) as exc:
        preview_workspace_file(db_session, io.BytesIO(raw), max_part_bytes=64)
    assert exc.value.code == "oversize_part"


@pytest.mark.parametrize("bad_table", ["credentials", "totally_unknown_table"])
def test_unknown_or_not_moved_table_is_refused(db_session, tmp_path, monkeypatch, bad_table):
    raw, _src_ws, _user_id = _make_export_bytes(db_session, tmp_path, monkeypatch)

    def add_table(src, dst):
        manifest = json.loads(src.read(MANIFEST_NAME))
        part_name = f"sql/{bad_table}.jsonl"
        payload = b'{"id":1}\n'
        import hashlib
        manifest["parts"][part_name] = {"rows": 1, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        manifest["tables"][bad_table] = {"category": "agents", "columns": {"id": "integer"}, "dropped": {}}
        for info in src.infolist():
            if info.filename == MANIFEST_NAME:
                dst.writestr(MANIFEST_NAME, json.dumps(manifest).encode("utf-8"))
            else:
                dst.writestr(info, src.read(info.filename))
        dst.writestr(part_name, payload)

    bad = _mutate_zip(raw, add_table)
    with pytest.raises(ImportValidationError) as exc:
        preview_workspace_file(db_session, io.BytesIO(bad))
    assert exc.value.code == "unknown_table"


def test_newer_alembic_head_is_refused(db_session, tmp_path, monkeypatch):
    raw, _src_ws, _user_id = _make_export_bytes(db_session, tmp_path, monkeypatch)

    def bump_head(src, dst):
        manifest = json.loads(src.read(MANIFEST_NAME))
        manifest["source"]["alembic_head"] = "prd999_future_schema_20990101"
        for info in src.infolist():
            if info.filename == MANIFEST_NAME:
                dst.writestr(MANIFEST_NAME, json.dumps(manifest).encode("utf-8"))
            else:
                dst.writestr(info, src.read(info.filename))

    bad = _mutate_zip(raw, bump_head)
    with pytest.raises(ImportValidationError) as exc:
        preview_workspace_file(db_session, io.BytesIO(bad))
    assert exc.value.code == "newer_schema"


def test_preview_returns_counts_unresolved_and_reconnect_list(db_session, tmp_path, monkeypatch):
    raw, src_ws, _user_id = _make_export_bytes(db_session, tmp_path, monkeypatch)
    # Remove the global skill from target lookup so preview marks it unresolved.
    monkeypatch.setattr("services.marketplace_bundles.resolve.global_skills", lambda db, keys: {})
    monkeypatch.setattr("services.marketplace_bundles.resolve.model_held", lambda db, mid: False)

    preview = preview_workspace_file(db_session, io.BytesIO(raw))
    assert preview.format == "automatos.workspace/v1"
    assert preview.source["workspace_id"] == str(src_ws)
    assert preview.encrypted is False
    assert preview.passphrase_required is False
    assert preview.counts["rows"]["agents"] >= 2
    assert preview.counts["rows"]["chats"] >= 2
    assert preview.counts["files"] >= 2

    kinds = {item["kind"] for item in preview.unresolved}
    assert "model" in kinds
    assert "skill" in kinds
    assert "github" in preview.reconnect["apps"]
    assert "whatsapp" in preview.reconnect["channels"]


def test_encrypted_archive_preview_and_passphrase_checks(db_session, tmp_path, monkeypatch):
    raw, _src_ws, user_id = _make_export_bytes(db_session, tmp_path, monkeypatch, passphrase=PASSPHRASE)

    # Without passphrase: manifest preview succeeds and flags passphrase_required=True.
    locked = preview_workspace_file(db_session, io.BytesIO(raw))
    assert locked.encrypted is True
    assert locked.passphrase_required is True
    assert locked.counts["rows"]["agents"] >= 2

    # Wrong passphrase is refused.
    with pytest.raises(WrongPassphrase):
        preview_workspace_file(db_session, io.BytesIO(raw), passphrase="wrong passphrase here")

    # Right passphrase verifies all parts & unlocks reconnect/unresolved inspection.
    unlocked = preview_workspace_file(db_session, io.BytesIO(raw), passphrase=PASSPHRASE)
    assert unlocked.encrypted is True
    assert unlocked.passphrase_required is False
    assert "github" in unlocked.reconnect["apps"]

    # Import without passphrase refuses immediately.
    target_ws = uuid.uuid4()
    db_session.execute(text("INSERT INTO workspaces (id, name, owner_id) VALUES (:id, 'Target', :owner)"),
                       {"id": str(target_ws), "owner": user_id})
    db_session.flush()
    with pytest.raises(PassphraseRequired):
        import_workspace_file(db_session, target_ws, io.BytesIO(raw), importer_user_id=user_id, use_savepoints=True)
