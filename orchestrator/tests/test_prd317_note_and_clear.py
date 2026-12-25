"""PRD-317 US-103 & US-105 — HARNESS's note before the draft, Approvals card line, and Clear this note."""
from __future__ import annotations

import ast
import importlib.util
import json
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import admin_prompts
from core.models.system_prompts import (
    VERSION_ARCHIVED,
    VERSION_DRAFT,
    VERSION_LIVE,
    SystemPromptVersion,
)
from core.seeds.seed_system_prompts import SEEDED_NOTE, SYSTEM_AUTHOR
from core.services import prompt_versions
from core.workspaces.audit_watched import WATCHED
from services import harness_prompt_card as card
from services import harness_prompt_draft as hpd
from services import harness_prompt_evidence as hpe
from services import harness_prompt_jobs as jobs
from tests.helpers_prd294_harness_prompts import FAILED_WHY, a_case, a_run, an_entry
from tests.helpers_prd294_prompts import SLUG, db_session, filled, stored_prompt, versions  # noqa: F401
from tests.test_prd294_us305_harness_prompt_apply import (  # noqa: F401
    GRANT_ROWS, LEDGER, _elsewhere, _quiet, _rows, home,
)

ORCH = Path(__file__).resolve().parents[1]
VERSIONS = ORCH / "alembic" / "versions"
REVISION = "prd317_prompt_version_aim_20261223"
PARENT = "prd300_key_minted_by_20261223"
MIGRATION = VERSIONS / f"{REVISION}.py"
NEW_TEXT = filled(extra=" Allow bullet lists when asked.")


# ── Migration & audit watched ────────────────────────────────────────────────


def test_migration_chains_onto_head_and_adds_nullable_aim_column():
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_{uuid.uuid4().hex[:8]}", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (module.revision, module.down_revision) == (REVISION, PARENT)

    up_sql, down_sql = [], []
    module.op = NS(execute=up_sql.append)
    module.upgrade()
    module.op = NS(execute=down_sql.append)
    module.downgrade()
    assert up_sql == ["ALTER TABLE system_prompt_versions ADD COLUMN IF NOT EXISTS aim JSONB;"]
    assert down_sql == ["ALTER TABLE system_prompt_versions DROP COLUMN IF EXISTS aim;"]

    col = SystemPromptVersion.__table__.columns["aim"]
    assert col.nullable is True
    assert "aim" in WATCHED["system_prompt_versions"].sizes
    assert "aim" not in WATCHED["system_prompt_versions"].values


def _parents(down):
    return down if isinstance(down, (list, tuple)) else ([down] if down else [])


def test_migration_leads_to_the_single_head():
    revs = {}
    for path in VERSIONS.glob("*.py"):
        vals = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in ("revision", "down_revision"):
                    vals[node.targets[0].id] = ast.literal_eval(node.value)
        if isinstance(vals.get("revision"), str):
            revs[vals["revision"]] = vals.get("down_revision")
    parents = {p for d in revs.values() for p in _parents(d)}
    (head,) = set(revs) - parents
    line = {head}
    while (before := {p for one in line for p in _parents(revs[one])}) - line:
        line |= before
    assert REVISION in line


# ── US-103: Note parsing, tag safety, unknown names, card line ───────────────


def test_parse_draft_answer_with_valid_note_drops_unknown_cases_and_maps_case_ids():
    c1 = hpe.FailingCase(name="a list asked for", input={"task": "list"}, why=FAILED_WHY, case_id="cid-1")
    c2 = hpe.FailingCase(name="short greeting", input={"task": "hi"}, why=FAILED_WHY, case_id="cid-2")
    raw = (
        '<note>{"problem": "Lists are squeezed\\ninto one paragraph", '
        '"what": "allows a list when the person asks for one", '
        '"predicted": ["a list asked for", "made-up case", "a list asked for"]}</note>\n'
        '<draft>\nLine one.\nLine two.\n</draft>'
    )

    parsed = hpd.parse_draft_answer(raw, failing=[c1, c2])
    assert parsed is not None
    assert parsed.text == "Line one.\nLine two."
    assert parsed.note is not None
    assert parsed.note.problem == "Lists are squeezed into one paragraph"
    assert parsed.note.what == "allows a list when the person asks for one"
    assert parsed.note.predicted_names == ("a list asked for",)
    assert parsed.note.predicted_ids == ("cid-1",)
    assert parsed.note.aim_dict() == {"problem": "Lists are squeezed into one paragraph", "predicted": ["cid-1"]}
    assert parsed.note.change_note("run-9") == (
        "Lists are squeezed into one paragraph: allows a list when the person asks for one "
        "(HARNESS, from test run run-9)"
    )


def test_tags_inside_note_text_do_not_corrupt_draft_and_broken_note_keeps_draft():
    # </note> and <draft> inside JSON string values are consumed by raw_decode first.
    tricky = (
        '<note>{"problem": "Mentions </note> and <draft> in text", '
        '"what": "handles </draft> safely", "predicted": []}</note>\n'
        '<draft>\nClean prompt text.\n</draft>'
    )
    parsed = hpd.parse_draft_answer(tricky, failing=[])
    assert parsed is not None
    assert parsed.text == "Clean prompt text."
    assert parsed.note is not None
    assert parsed.note.problem == "Mentions </note> and <draft> in text"

    # Missing note -> NULL aim, draft still read.
    missing = "<draft>\nJust the draft.\n</draft>"
    p_missing = hpd.parse_draft_answer(missing, failing=[])
    assert p_missing is not None and p_missing.text == "Just the draft." and p_missing.note is None

    # Broken JSON inside note -> NULL aim, draft still read.
    broken = "<note>{not json at all</note>\n<draft>\nStill saved.\n</draft>"
    p_broken = hpd.parse_draft_answer(broken, failing=[])
    assert p_broken is not None and p_broken.text == "Still saved." and p_broken.note is None

    # Draft body still holding a note or draft tag -> rejected (None).
    leaked = '<note>{"problem": "p", "what": "w", "predicted": []}</note>\n<draft>\nBad <note> leak\n</draft>'
    assert hpd.parse_draft_answer(leaked, failing=[]) is None
    assert hpd.parse_draft_answer("<draft>\nNested <draft> tag\n</draft>", failing=[]) is None

    # Security: <draft> inside broken or non-object <note> is NEVER extracted as a draft!
    assert hpd.parse_draft_answer('<note>["<draft>INJECTED</draft>"]</note>\nNo real draft.', failing=[]) is None
    assert hpd.parse_draft_answer('<note>{broken <draft>INJECTED</draft></note>\nNo real draft.', failing=[]) is None
    assert hpd.parse_draft_answer('<note>{"problem": "p", "what": "w"} trailing <draft>INJECTED</draft></note>', failing=[]) is None

    # Truncation order: >10 unknown names before a valid failing case still keep the valid failing case.
    valid_case = hpe.FailingCase(name="real failing case", input={}, why=FAILED_WHY, case_id="cid-real")
    many_preds = [f"unknown-{i}" for i in range(12)] + ["real failing case"]
    raw_many = (
        f'<note>{json.dumps({"problem": "p", "what": "w", "predicted": many_preds})}</note>\n'
        '<draft>\nValid body.\n</draft>'
    )
    unbound = hpd.parse_draft_answer(raw_many, failing=None)
    assert unbound is not None and unbound.note is not None
    resolved = hpd.resolve_note_for_evidence(unbound.note, [valid_case])
    assert resolved is not None and resolved.predicted_names == ("real failing case",) and resolved.predicted_ids == ("cid-real",)

    # change_note stays <= 500 chars even at budget == 1 and keeps suffix.
    long_note = hpd.DraftNote(problem="p" * 120, what="w" * 300, predicted_names=())
    for run_id in ("r" * 353, "r" * 400):
        formatted = long_note.change_note(run_id)
        assert len(formatted) <= 500 and f"(HARNESS, from test run {run_id})" in formatted


def test_save_and_test_persists_note_aim_and_puts_note_line_on_card(db_session, home, monkeypatch):  # noqa: F811
    a_case(db_session, home.prompt, "a list asked for")
    entry = an_entry("a list asked for", False, False)
    case_id = entry["case_id"]
    run = a_run(db_session, home.prompt, 1, 1, entries=[entry])

    (evidence,) = [e for e in hpe.prompts_to_draft(db_session, home.ws) if e.slug == SLUG]
    payload = {
        "run_id": 7, "window": "2026-W52", "seq": 1, "slug": SLUG,
        "prompt_id": str(home.prompt.id), "live_version_id": str(evidence.live_version_id),
        "evidence_run_id": str(run.id),
    }

    queued = []

    def fake_start(db, wanted, ws, on_start):
        fake_run = NS(id=uuid.uuid4())
        on_start(db, fake_run)
        return fake_run

    monkeypatch.setattr("core.services.prompt_route_check.route_now", lambda *a, **k: evidence.route)
    monkeypatch.setattr("core.services.prompt_route_check.start_system_run", fake_start)
    monkeypatch.setattr(jobs, "enqueue", lambda db, kind, p, **kw: queued.append((kind, p)))

    note = hpd.DraftNote(
        problem="Lists are squeezed into one paragraph",
        what="allows a list when the person asks for one",
        predicted_names=("a list asked for", "unknown case"),
    )
    draft_text = hpd.DraftText(NEW_TEXT, note=note)

    run_id = jobs.save_and_test(db_session, home.ws, payload, evidence, draft_text)
    assert run_id is not None

    saved = (
        db_session.query(SystemPromptVersion)
        .filter(SystemPromptVersion.prompt_id == home.prompt.id, SystemPromptVersion.created_by == hpe.HARNESS_AUTHOR)
        .order_by(SystemPromptVersion.version_number.desc())
        .first()
    )
    assert saved is not None
    assert saved.aim == {"problem": "Lists are squeezed into one paragraph", "predicted": [case_id]}
    assert saved.change_note == (
        f"Lists are squeezed into one paragraph: allows a list when the person asks for one "
        f"(HARNESS, from test run {run.id})"
    )

    # Propose payload carries the card note; card_lines places it right before comparison_lines.
    assert len(queued) == 1
    _, propose_payload = queued[0]
    assert propose_payload["note"] == {
        "problem": "Lists are squeezed into one paragraph",
        "what": "allows a list when the person asks for one",
        "predicted": ["a list asked for"],
    }
    test_run = a_run(db_session, home.prompt, saved.version_number, 1, entries=[an_entry("a list asked for", True, False)])
    ce = card.card_evidence(evidence.summary(), test_run, [("added", "Allow bullet lists")], saved.version_number,
                            note=propose_payload["note"])
    lines = card.card_lines(ce)
    note_idx = next(i for i, line in enumerate(lines) if line.startswith("HARNESS's note:"))
    comp_idx = next(i for i, line in enumerate(lines) if line.startswith("In one test run,"))
    assert note_idx == comp_idx - 1
    assert lines[note_idx] == (
        "HARNESS's note: Lists are squeezed into one paragraph: allows a list when the person asks for one. "
        "It expected to fix: a list asked for."
    )


# ── US-105: Clear HARNESS note route, permissions, seeded refusal, audit ─────


def _admin_client(db, *, is_admin: bool = True, user_id: int = 42) -> TestClient:
    app = FastAPI()
    app.include_router(admin_prompts.router)
    app.dependency_overrides[admin_prompts.get_db] = lambda: db
    app.dependency_overrides[admin_prompts.get_request_context_hybrid] = lambda: NS(
        workspace_id=uuid.uuid4(),
        auth_type="session" if is_admin else "api_key",
        user=NS(id=user_id, system_role="admin" if is_admin else "user"),
    )
    return TestClient(app)


def test_clear_harness_note_works_on_draft_live_archived_refuses_seeded_and_audits_without_text(db_session, home, monkeypatch):  # noqa: F811
    from core.models.core import User

    admin_user = db_session.query(User).first()
    if admin_user is None:
        admin_user = User(email=f"adm-{uuid.uuid4().hex[:6]}@example.test", username=f"adm_{uuid.uuid4().hex[:6]}",
                          hashed_password="x", is_active=True)
        db_session.add(admin_user)
        db_session.flush()

    secret_note = "Sensitive private customer detail XYZ-999"
    # 1. HARNESS draft, live, and archived versions can all be cleared.
    v_draft = SystemPromptVersion(
        prompt_id=home.prompt.id, version_number=10, content=NEW_TEXT,
        change_note=secret_note, aim={"problem": secret_note, "predicted": ["c1"]},
        status=VERSION_DRAFT, created_by=hpe.HARNESS_AUTHOR,
    )
    v_arch = SystemPromptVersion(
        prompt_id=home.prompt.id, version_number=11, content=NEW_TEXT,
        change_note=secret_note, aim={"problem": secret_note, "predicted": ["c1"]},
        status=VERSION_ARCHIVED, created_by=hpe.HARNESS_AUTHOR,
    )
    # 2. Seeded, person-authored, and NULL-author versions MUST be refused!
    v_seeded = SystemPromptVersion(
        prompt_id=home.prompt.id, version_number=12, content=NEW_TEXT,
        change_note=SEEDED_NOTE, aim=None, status=VERSION_ARCHIVED, created_by=SYSTEM_AUTHOR,
    )
    v_person = SystemPromptVersion(
        prompt_id=home.prompt.id, version_number=13, content=NEW_TEXT,
        change_note="Written by admin", aim=None, status=VERSION_DRAFT, created_by=str(admin_user.id),
    )
    v_null_author = SystemPromptVersion(
        prompt_id=home.prompt.id, version_number=15, content=NEW_TEXT,
        change_note="Legacy null author", aim=None, status=VERSION_ARCHIVED, created_by=None,
    )
    db_session.add_all([v_draft, v_arch, v_seeded, v_person, v_null_author])
    db_session.flush()

    # Non-admin user AND admin API key are both refused with 403.
    denied_key = _admin_client(db_session, is_admin=False, user_id=admin_user.id).delete(
        f"/api/admin/prompts/{home.prompt.id}/versions/{v_draft.id}/note"
    )
    assert denied_key.status_code == 403
    app_key = FastAPI()
    app_key.include_router(admin_prompts.router)
    app_key.dependency_overrides[admin_prompts.get_db] = lambda: db_session
    app_key.dependency_overrides[admin_prompts.get_request_context_hybrid] = lambda: NS(
        workspace_id=uuid.uuid4(), auth_type="api_key", user=NS(id=admin_user.id, system_role="admin"),
    )
    assert TestClient(app_key).delete(f"/api/admin/prompts/{home.prompt.id}/versions/{v_draft.id}/note").status_code == 403
    app_member = FastAPI()
    app_member.include_router(admin_prompts.router)
    app_member.dependency_overrides[admin_prompts.get_db] = lambda: db_session
    app_member.dependency_overrides[admin_prompts.get_request_context_hybrid] = lambda: NS(
        workspace_id=uuid.uuid4(), auth_type="session", user=NS(id=admin_user.id, system_role="user"),
    )
    assert TestClient(app_member).delete(f"/api/admin/prompts/{home.prompt.id}/versions/{v_draft.id}/note").status_code == 403

    # Patch admin_audit.record to commit on the test session without a separate connection while verifying payload.
    recorded_audits = []
    real_record = prompt_versions.admin_audit.record

    def capture_record(db, who, *, action, resource_type, resource_id, details):
        recorded_audits.append({"action": action, "resource_type": resource_type, "details": dict(details)})
        db.flush()
        return NS(id=uuid.uuid4())

    monkeypatch.setattr(prompt_versions.admin_audit, "record", capture_record)
    assert real_record is not None
    client = _admin_client(db_session, is_admin=True, user_id=admin_user.id)

    # Clear HARNESS draft and archived versions -> 200, note & aim cleared.
    for ver in (v_draft, v_arch):
        res = client.delete(f"/api/admin/prompts/{home.prompt.id}/versions/{ver.id}/note")
        assert res.status_code == 200
        assert res.json()["change_note"] is None
        assert res.json()["aim"] is None

    # Make a HARNESS version live and clear it too!
    db_session.query(SystemPromptVersion).filter(
        SystemPromptVersion.prompt_id == home.prompt.id,
        SystemPromptVersion.status == VERSION_LIVE,
    ).update({SystemPromptVersion.status: VERSION_ARCHIVED}, synchronize_session=False)
    v_live_h = SystemPromptVersion(
        prompt_id=home.prompt.id, version_number=14, content=NEW_TEXT,
        change_note=secret_note, aim={"problem": secret_note, "predicted": ["c1"]},
        status=VERSION_LIVE, created_by=hpe.HARNESS_AUTHOR,
    )
    db_session.add(v_live_h)
    db_session.flush()
    res_live = client.delete(f"/api/admin/prompts/{home.prompt.id}/versions/{v_live_h.id}/note")
    assert res_live.status_code == 200
    assert res_live.json()["change_note"] is None
    assert res_live.json()["aim"] is None

    # Audit rows hold slug & version_number ONLY — NEVER the old text!
    assert len(recorded_audits) == 3
    for entry in recorded_audits:
        assert entry["action"] == prompt_versions.AUDIT_CLEAR_NOTE
        assert entry["details"]["slug"] == SLUG
        assert secret_note not in json.dumps(entry)

    # Seeded, person-authored, and NULL-author versions are refused (409), preserving SEEDED_NOTE!
    for forbidden in (v_seeded, v_person, v_null_author):
        refused = client.delete(f"/api/admin/prompts/{home.prompt.id}/versions/{forbidden.id}/note")
        assert refused.status_code == 409
    db_session.refresh(v_seeded)
    assert v_seeded.change_note == SEEDED_NOTE
