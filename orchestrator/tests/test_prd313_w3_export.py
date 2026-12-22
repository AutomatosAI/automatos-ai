"""PRD-313 US-302 — evidence to hand over, on PostgreSQL: the script in an export, run with nothing but Python, says
that a good one agrees and finds each way that one was changed."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from api.governance_audit import router
from config import config
from core.auth.workspace_admin import require_workspace_admin
from core.database.database import engine
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_canonical import CONTENT, part_digest, row_hash
from core.workspaces.audit_signing import known_keys
from scripts import check_audit_log
from services import audit_export
from services.audit_check import snapshot
from services.audit_erasure import erase_person
from services.audit_export import read_manifest
from services.audit_retention import sweep_expired_audit_logs
from services.audit_sealing import seal_new_rows
from tests.helpers_audit_rows import forget_every_seal, refuse_audit_rows
from tests.helpers_prd313 import as_person, committed_world, rows, signed_in_api

EXPORT = "/api/v1/governance/audit/export"


@pytest.fixture(autouse=True)
def key(monkeypatch):
    forget_every_seal()
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "export-" + "k" * 32)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", "")
    yield
    forget_every_seal()


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


@pytest.fixture
def log(db, world):
    """Rows of three days, two in each seal, so that each seal but one straddles two days; and one not sealed yet."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    ids = []
    for hours in (60, 40, 38, 16, 14, 1):
        row = AuditLog(workspace_id=world.workspace, user_id=world.person, action="agent:updated", resource_name="=1+1",
                       details={"n": 1e2, "half": 0.5, "word": "Éloïse \U0001f600"}, created_at=now - timedelta(hours=hours))
        db.add(row)
        db.commit()
        ids.append(row.id)
        if len(ids) % 2 == 0:
            seal_new_rows(db)
    ids.append(AuditService(db).save(world.workspace, None, "agent:deleted").id)
    return ids


def _ask(world, **dates):
    return signed_in_api(as_person(world), router, sign_in=require_workspace_admin).post(EXPORT, json=dates)


@pytest.fixture
def export(world, tmp_path):
    """Asks for an export and unpacks it."""
    def ask(**dates):
        answer = _ask(world, **dates)
        assert answer.status_code == 200, answer.text
        folder = tmp_path / f"export-{len(list(tmp_path.iterdir()))}"
        (folder.with_suffix(".zip")).write_bytes(answer.content)
        zipfile.ZipFile(io.BytesIO(answer.content)).extractall(folder)
        return folder
    return ask


def _run(folder):
    """With no package, no setting and no other module than Python's own."""
    return subprocess.run([sys.executable, "-S", "-E", str(folder / "check_audit_export.py")], capture_output=True,
                          text=True, env={"PYTHONIOENCODING": "utf-8"}, check=False, cwd="/")


def _read(folder, name):
    return [json.loads(line) for line in (folder / name).read_text(encoding="utf-8").splitlines()]


def _write(folder, name, values):
    """And the manifest is made to agree, as somebody who changes an export would."""
    (folder / name).write_text("".join(json.dumps(value) + "\n" for value in values), encoding="utf-8")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["files"][name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    manifest["rows"] = len(_read(folder, "rows.jsonl"))
    (folder / "manifest.json").write_text(json.dumps(manifest))


def test_a_good_export_agrees(world, log, export):
    folder = export()
    done = _run(folder)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "7  rows\n" in done.stdout and "1  rows not sealed yet" in done.stdout and "Everything agrees." in done.stdout
    assert json.loads((folder / "report.json").read_text())["intact"] and _read(folder, "outside.jsonl") == []


def test_a_few_days_carry_only_what_names_nobody_of_the_others(world, log, export):
    now = datetime.now(timezone.utc)
    folder = export(since=(now - timedelta(hours=39)).isoformat(), until=(now - timedelta(hours=13)).isoformat())
    assert [row["id"] for row in _read(folder, "rows.jsonl")] == log[2:5]
    outside = _read(folder, "outside.jsonl")
    assert [row["id"] for row in outside] == [log[5]]  # the last seal lists it too
    assert set(outside[0]) == {"id", "event_id", "workspace_id", "actor_type", "action", "resource_type", "created_at",
                               "actor_digest", "content_digest"}
    done = _run(folder)
    assert done.returncode == 0, done.stdout


def test_an_erasure_and_what_expired_agree(db, world, log, export):
    db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=datetime(2020, 1, 1)))
    db.commit()
    seal_new_rows(db, every_row=True)
    erase_person(db, world.person)
    db.commit()
    sweep_expired_audit_logs(db)
    done = _run(export())
    assert done.returncode == 0, done.stdout
    assert "1  rows that had expired" in done.stdout and "rows whose actor part was erased" in done.stdout


def _edit(folder, name, at, **change):
    values = _read(folder, name)
    values[at].update(change)
    _write(folder, name, values)


def _edit_with_its_digest(folder):
    row = {**_read(folder, "rows.jsonl")[0], "resource_name": "Eve"}
    _edit(folder, "rows.jsonl", 0, resource_name="Eve", content_digest=part_digest(row, CONTENT, row["content_salt"]))


def _drop(folder, name, at):
    values = _read(folder, name)
    _write(folder, name, values[:at] + values[at + 1:])


def _drop_with_its_place(folder):
    _drop(folder, "rows.jsonl", 0)
    seals = _read(folder, "seals.jsonl")
    seals[0]["listed"] = seals[0]["listed"][1:]
    seals[0]["rows"] -= 1
    _write(folder, "seals.jsonl", seals)


def _call_it_outside(folder):
    row = _read(folder, "rows.jsonl")[0]
    _drop(folder, "rows.jsonl", 0)
    _write(folder, "outside.jsonl", [row])


def _add(folder):
    values = _read(folder, "rows.jsonl")
    _write(folder, "rows.jsonl", [*values, {**values[-1], "id": 2_000_000_000}])


def _pretend_it_was_erased(folder):
    _edit(folder, "rows.jsonl", 0, actor_erased=True)


_EMPTY = {"actor_erased": True, "user_id": None, "ip_address": None, "user_agent": None, "actor_salt": None}


def _say_everything_expired(folder, **receipt):
    _write(folder, "rows.jsonl", [])
    (folder / "rows.csv").write_text("id\n")
    _write(folder, "receipts.jsonl", [{"id": "1", "kind": "rows_expired", "signature": "0", **receipt}])


def _say_the_manifest_has(folder, name):
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["files"][name] = "0"
    (folder / "manifest.json").write_text(json.dumps(manifest))


def _change_the_spreadsheet(folder, was, now):
    """One word of it, or its last row."""
    said = (folder / "rows.csv").read_text(encoding="utf-8")
    said = said.replace(was, now, 1) if was else said[:said.rstrip().rindex("\n") + 1]
    (folder / "rows.csv").write_text(said, encoding="utf-8")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["files"]["rows.csv"] = hashlib.sha256((folder / "rows.csv").read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(json.dumps(manifest))


def _shorten_the_chain(folder):
    seals = _read(folder, "seals.jsonl")
    seals[1].update(number=2, previous_hash="0" * 64)
    _write(folder, "seals.jsonl", seals)


@pytest.mark.parametrize("change, said", [
    (lambda f: _edit(f, "rows.jsonl", 0, resource_name="Eve"), "its content part was changed"),
    (lambda f: _edit(f, "rows.jsonl", 0, user_id=1), "its actor part was changed"),
    (lambda f: _edit(f, "rows.jsonl", 0, action="agent:deleted"), "it is not the row that seal 1 lists"),
    (_edit_with_its_digest, "it is not the row that seal 1 lists"),
    (_pretend_it_was_erased, "is marked as erased and is not empty"),
    (lambda f: _drop(f, "rows.jsonl", 0), "it is missing"),
    (_drop_with_its_place, "its list of rows was changed"),
    (_call_it_outside, "was left out"),
    (_add, "a row is in no seal"),
    (lambda f: _drop(f, "seals.jsonl", 1), "it does not follow seal 1"),
    (_shorten_the_chain, "it does not follow seal 1"),
    (lambda f: _edit(f, "rows.jsonl", 0, **_EMPTY), "no erasure left its mark"),
    (lambda f: _say_everything_expired(f, body={"rows": 1, "ids": [[0, 2 ** 31 - 1]]}), "it names more rows, or fewer"),
    (lambda f: _say_everything_expired(f, body={"rows": 9, "ids": [[1, 9]]}, signature=None), "has no signature, and the seals have one"),
    (lambda f: _change_the_spreadsheet(f, "agent:updated", "agent:created"), "rows.csv does not say what rows.jsonl does"),
    (lambda f: _change_the_spreadsheet(f, None, None), "rows.csv does not have the rows"),
    (lambda f: _say_the_manifest_has(f, "/dev/zero"), "does not name the files of an export: ['/dev/zero']"),
    (lambda f: _edit(f, "seals.jsonl", 0, created_at="2020-01-01T00:00:00.000000"), "seal 1: it was changed"),
    (lambda f: (f / "rows.csv").write_text("nothing"), "rows.csv is not the file that was exported"),
    (lambda f: (f / "anchor.json").write_text((f / "anchor.json").read_text().replace('"number": ', '"number": 1')), "anchor.json is not"),
])
def test_an_export_that_was_changed_does_not(world, log, export, change, said):
    folder = export()
    change(folder)
    done = _run(folder)
    assert done.returncode == 1 and said in done.stdout, done.stdout + done.stderr


def test_a_log_that_was_changed_first_is_said_in_its_export(world, log, export):
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL session_replication_role = 'replica'"))
        conn.execute(text("DELETE FROM audit_logs WHERE id = :id"), {"id": log[0]})
    done = _run(export())
    assert done.returncode == 1 and "it is missing" in done.stdout and "own check of the whole log" in done.stdout


def test_what_cannot_be_read_is_not_called_changed(world, log, export):
    folder = export()
    (folder / "rows.jsonl").write_text("[" * 200_000)
    assert _run(folder).returncode == 2
    (folder / "manifest.json").write_text("{}")
    assert _run(folder).returncode == 2


def test_the_script_says_what_it_cannot_tell(world, log, export):
    said = _run(export()).stdout
    assert "Taken on trust" in said.split("1  rows not sealed yet")[0] and "only its key can tell" in said


def test_the_signature_shows_what_the_script_cannot(world, log, export, capsys, monkeypatch):
    """Everything in an export can be made anew without the key, but not the manifest's signature."""
    folder = export()
    whole = folder.with_suffix(".zip")
    assert read_manifest(whole, known_keys()) == ("intact", [])
    assert check_audit_log.main(["--export", str(whole)]) == 0
    _edit(folder, "seals.jsonl", 0, created_at="2020-01-01T00:00:00.000000")
    changed = whole.with_name("changed.zip")
    with zipfile.ZipFile(changed, "w") as file:
        for name in folder.iterdir():
            file.write(name, name.name)
        file.writestr("extra.txt", "more")
    assert read_manifest(changed, known_keys()) == ("altered", ["extra.txt"])
    assert check_audit_log.main(["--export", str(changed)]) == 1
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "another-" + "k" * 32)
    assert read_manifest(whole, known_keys())[0] == "key_unknown"
    assert check_audit_log.main(["--export", str(whole)]) == 2  # that is not the same as changed


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_an_export_with_two_files_of_one_name_is_not_as_exported(world, log, export):
    whole = export().with_suffix(".zip")
    with zipfile.ZipFile(whole, "a") as file:
        file.writestr("rows.csv", file.read("rows.csv"))
    assert read_manifest(whole, known_keys()) == ("intact", ["rows.csv"])


def test_the_spreadsheet_says_who_and_runs_nothing(world, log, export):
    said = list(csv.DictReader(io.StringIO((export() / "rows.csv").read_text(encoding="utf-8-sig"))))
    assert len(said) == 7 and said[0]["resource_name"] == "'=1+1" and said[0]["person"]
    assert json.loads(said[0]["details"])["word"] == "Éloïse \U0001f600"


def test_an_export_is_of_ones_own_log_and_leaves_a_row(db, world, log, export):
    with committed_world() as other:
        AuditService(db).save(other.workspace, other.person, "agent:updated")
        seal_new_rows(db)
        folder = export()
        assert other.workspace not in "".join((folder / name).read_text() for name in ("rows.jsonl", "seals.jsonl", "anchor.json"))
    (row,) = rows(world.workspace, "audit:exported")
    assert (row.user_id, row.details["rows"], row.details["intact"], row.details["since"]) == (world.person, 7, True, None)


def test_an_export_that_cannot_be_recorded_is_not_given(world, log, monkeypatch):
    refuse_audit_rows(monkeypatch)
    answer = _ask(world)
    assert answer.status_code == 503 and "not given" in answer.json()["detail"]


def test_dates_that_make_no_sense_and_too_many_rows_are_refused(world, log, monkeypatch):
    assert _ask(world, since="2026-01-02T00:00:00Z", until="2026-01-01T00:00:00Z").status_code == 422
    assert _ask(world, since="yesterday").status_code == 422
    assert _ask(world, until="9999-12-31T23:59:59-23:00").status_code == 422
    monkeypatch.setattr(audit_export, "MAX_ROWS", 3)
    assert _ask(world).status_code == 413 and "at most 3 rows" in _ask(world).json()["detail"]


def test_the_seals_of_one_day_do_not_bring_the_whole_log(db, world, log, monkeypatch):
    """A row that was given an old date is in the newest seal, and all between are needed to follow the chain."""
    db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=datetime.now() - timedelta(hours=61)))
    db.commit()
    seal_new_rows(db, every_row=True)
    monkeypatch.setattr(audit_export, "MAX_ROWS", 4)
    answer = _ask(world, until=(datetime.now(timezone.utc) - timedelta(hours=59)).isoformat())
    assert answer.status_code == 413 and "other dates" in answer.json()["detail"]


def test_an_empty_range_is_an_export_too(world, export):
    done = _run(export(since="2020-01-01T00:00:00Z", until="2020-01-02T00:00:00Z"))
    assert done.returncode == 0, done.stdout


def test_the_rows_are_read_a_few_at_a_time(world, log, export, monkeypatch):
    monkeypatch.setattr(audit_export, "_AT_ONCE", 2)
    assert _run(export()).returncode == 0
    with snapshot() as db:
        assert row_hash({c.name: getattr(db.get(AuditLog, log[0]), c.name) for c in AuditLog.__table__.columns})
