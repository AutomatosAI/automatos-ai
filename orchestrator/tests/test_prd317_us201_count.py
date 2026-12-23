"""Tests for PRD-317 US-201: ``python -m evals.prompt_edit_record --count``."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from core.models.system_prompts import (
    CHANGE_MAKE_LIVE,
    CHANGE_RESET,
    RUN_DONE,
    RUN_FAILED,
    VERSION_ARCHIVED,
    VERSION_DRAFT,
    VERSION_LIVE,
    SystemPrompt,
    SystemPromptChange,
    SystemPromptTestRun,
    SystemPromptVersion,
)
from core.seeds.seed_system_prompts import KEPT_RESET_REASON, SEEDED_NOTE, SYSTEM_AUTHOR
from core.services.prompt_contracts.harness import HARNESS_DRAFT_SLUG
from evals import prompt_edit_record as mod
from services.harness_prompt_evidence import HARNESS_AUTHOR

SECRET_PROMPT_TEXT = "SUPER_SECRET_SYSTEM_PROMPT_TEXT_DO_NOT_PRINT"


def _add_prompt(db, slug: str) -> SystemPrompt:
    prompt = SystemPrompt(
        id=uuid.uuid4(),
        slug=slug,
        display_name=slug,
        category="general",
        is_active=True,
    )
    db.add(prompt)
    db.flush()
    return prompt


def _add_version(
    db,
    prompt: SystemPrompt,
    num: int,
    *,
    created_by: str | None,
    created_at: datetime,
    status: str = VERSION_DRAFT,
    change_note: str | None = None,
    content: str = SECRET_PROMPT_TEXT,
) -> SystemPromptVersion:
    ver = SystemPromptVersion(
        id=uuid.uuid4(),
        prompt_id=prompt.id,
        version_number=num,
        content=content,
        change_note=change_note,
        status=status,
        created_by=created_by,
        created_at=created_at,
    )
    db.add(ver)
    db.flush()
    return ver


def _add_run(
    db,
    prompt: SystemPrompt,
    draft_id,
    live_id,
    *,
    service: str = "chatbot",
    provider: str = "openai",
    model: str = "gpt-5",
    started_at: datetime,
    finished_at: datetime | None = None,
    state: str = RUN_DONE,
    results: list | None = None,
) -> SystemPromptTestRun:
    run = SystemPromptTestRun(
        id=uuid.uuid4(),
        prompt_id=prompt.id,
        draft_version_id=draft_id,
        live_version_id=live_id,
        route_service=service,
        route_provider=provider,
        route_model=model,
        started_at=started_at,
        finished_at=finished_at or (started_at + timedelta(minutes=1)),
        state=state,
        results=results if results is not None else [],
    )
    db.add(run)
    db.flush()
    return run


@pytest.fixture()
def isolated_prompt_db():
    """Real PostgreSQL session rolled back after each test."""
    from core.database.database import SessionLocal, engine

    conn = engine.connect()
    txn = conn.begin()
    db = SessionLocal(bind=conn)
    db.query(SystemPromptTestRun).delete()
    db.query(SystemPromptChange).delete()
    db.query(SystemPromptVersion).delete()
    db.query(SystemPrompt).delete()
    db.flush()
    try:
        yield db
    finally:
        db.close()
        txn.rollback()
        conn.close()


def test_empty_database_returns_zeros_and_gate_false(isolated_prompt_db):
    with patch.object(mod, "audit_workspace", return_value=str(uuid.uuid4())), \
         patch.object(mod, "prompt_kind_on", return_value=True), \
         patch.object(mod.config, "HARNESS_SELF_MANAGEMENT_ENABLED", True), \
         patch.object(mod.config, "PROMPT_EVAL_DRIFT_SWEEP_ENABLED", False):
        report = mod.count_prompt_edits(isolated_prompt_db, now=datetime(2026, 12, 23, 12, 0, 0))

    assert report.harness_drafts_in_window == 0
    assert report.repeat_drafts == 0
    assert report.earlier_edits_other_model_only == 0
    assert report.gate_met is False


def test_count_excludes_system_authors_resets_seed_reset_history_old_drafts_and_harness_own(isolated_prompt_db):
    db = isolated_prompt_db
    now = datetime(2026, 12, 23, 12, 0, 0)

    # 1. Only system authors (SYSTEM_AUTHOR, NULL, other "system:*") before HARNESS draft -> NOT repeat.
    p_sys = _add_prompt(db, "system-only")
    _add_version(db, p_sys, 1, created_by=SYSTEM_AUTHOR, created_at=now - timedelta(days=40),
                 status=VERSION_ARCHIVED, change_note=SEEDED_NOTE)
    _add_version(db, p_sys, 2, created_by=None, created_at=now - timedelta(days=30), status=VERSION_ARCHIVED)
    _add_version(db, p_sys, 3, created_by="system:prompt-drift", created_at=now - timedelta(days=20),
                 status=VERSION_LIVE)
    _add_version(db, p_sys, 4, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=5))

    # 2. Human Reset with no prior edit -> Reset itself is NOT an edit.
    p_reset = _add_prompt(db, "reset-only")
    _add_version(db, p_reset, 1, created_by=SYSTEM_AUTHOR, created_at=now - timedelta(days=50),
                 status=VERSION_ARCHIVED, change_note=SEEDED_NOTE)
    _add_version(db, p_reset, 2, created_by="42", created_at=now - timedelta(days=20),
                 status=VERSION_LIVE, change_note="Reset to default")
    db.add(SystemPromptChange(
        prompt_id=p_reset.id, to_version=2, from_version=1,
        action=CHANGE_RESET, reason="Reset to default", made_by=42, made_at=now - timedelta(days=20),
    ))
    _add_version(db, p_reset, 3, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=4))

    # 3. Seed reset wipes pre-seed-reset history (made_by=None, SYSTEM_AUTHOR).
    p_kept = _add_prompt(db, "kept-seed-reset")
    _add_version(db, p_kept, 1, created_by="7", created_at=now - timedelta(days=80), status=VERSION_ARCHIVED)
    _add_version(db, p_kept, 2, created_by=SYSTEM_AUTHOR, created_at=now - timedelta(days=30),
                 status=VERSION_LIVE, change_note=KEPT_RESET_REASON)
    db.add(SystemPromptChange(
        prompt_id=p_kept.id, to_version=2, from_version=1,
        action=CHANGE_RESET, reason=KEPT_RESET_REASON, made_by=None, made_at=now - timedelta(days=30),
    ))
    _add_version(db, p_kept, 3, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=3))

    # 4. HARNESS's own prompt with multiple edits -> ALWAYS excluded.
    p_own = _add_prompt(db, HARNESS_DRAFT_SLUG)
    _add_version(db, p_own, 1, created_by="1", created_at=now - timedelta(days=25), status=VERSION_LIVE)
    _add_version(db, p_own, 2, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=2))

    # 5. HARNESS draft outside the 90-day window -> NOT counted.
    p_old = _add_prompt(db, "outside-window")
    _add_version(db, p_old, 1, created_by="1", created_at=now - timedelta(days=130), status=VERSION_LIVE)
    _add_version(db, p_old, 2, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=100))

    db.flush()

    with patch.object(mod, "audit_workspace", return_value=str(uuid.uuid4())), \
         patch.object(mod, "prompt_kind_on", return_value=True), \
         patch.object(mod.config, "HARNESS_SELF_MANAGEMENT_ENABLED", True), \
         patch.object(mod.config, "PROMPT_EVAL_DRIFT_SWEEP_ENABLED", False):
        report = mod.count_prompt_edits(db, now=now)

    assert report.harness_proposals_on is True
    assert report.weekly_check_enabled is False
    assert report.harness_drafts_in_window == 3
    assert report.repeat_drafts == 0
    assert report.earlier_edits_other_model_only == 0
    assert report.gate_met is False


def test_human_reset_after_human_edit_keeps_earlier_edit_even_with_kept_reset_reason(isolated_prompt_db):
    db = isolated_prompt_db
    now = datetime(2026, 12, 23, 12, 0, 0)

    # Earlier human edit v2, then human Reset v3 (even copying KEPT_RESET_REASON text!), then HARNESS v4.
    # Reset v3 is not an edit, does NOT wipe v2, so HARNESS v4 IS a repeat draft!
    p = _add_prompt(db, "human-reset-preserves-history")
    _add_version(db, p, 1, created_by=SYSTEM_AUTHOR, created_at=now - timedelta(days=60), status=VERSION_ARCHIVED)
    _add_version(db, p, 2, created_by="7", created_at=now - timedelta(days=30), status=VERSION_ARCHIVED)
    _add_version(db, p, 3, created_by="7", created_at=now - timedelta(days=20),
                 status=VERSION_LIVE, change_note=KEPT_RESET_REASON)
    db.add(SystemPromptChange(
        prompt_id=p.id, to_version=3, from_version=2,
        action=CHANGE_RESET, reason=KEPT_RESET_REASON, made_by=7, made_at=now - timedelta(days=20),
    ))
    _add_version(db, p, 4, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=2))
    db.flush()

    # Pass timezone-aware UTC `now` to verify normalization works without TypeError.
    aware_now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
    with patch.object(mod, "audit_workspace", return_value=None):
        report = mod.count_prompt_edits(db, now=aware_now)

    assert report.repeat_drafts == 1
    # Earlier edit v2 was never tested -> NOT counted as other-model-only.
    assert report.earlier_edits_other_model_only == 0


def test_count_repeat_drafts_model_attribution_and_reused_version_numbers(isolated_prompt_db):
    db = isolated_prompt_db
    now = datetime(2026, 12, 23, 12, 0, 0)

    # Prompt A: human edit v2 tested on openai/model-old; self-retest of v2 on openai/model-new
    # triggers HARNESS v3 tested on openai/model-new -> repeat #1, other-model-only #1.
    pa = _add_prompt(db, "prompt-a")
    a1 = _add_version(db, pa, 1, created_by=SYSTEM_AUTHOR, created_at=now - timedelta(days=60), status=VERSION_ARCHIVED)
    a2 = _add_version(db, pa, 2, created_by="9", created_at=now - timedelta(days=40), status=VERSION_LIVE)
    _add_run(db, pa, a2.id, a1.id, provider="openai", model="model-old", started_at=now - timedelta(days=40))
    _add_run(db, pa, a2.id, a2.id, provider="openai", model="model-new", started_at=now - timedelta(days=10))
    a3 = _add_version(db, pa, 3, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=9))
    _add_run(db, pa, a3.id, a2.id, provider="openai", model="model-new", started_at=now - timedelta(days=9))

    # Prompt B: different route_service on same (provider, model) -> SAME model (NOT other-model-only).
    # Also simulate a deleted v3 draft whose version_number 3 was reused by a later draft.
    pb = _add_prompt(db, "prompt-b")
    b1 = _add_version(db, pb, 1, created_by=SYSTEM_AUTHOR, created_at=now - timedelta(days=50), status=VERSION_LIVE)
    b2 = _add_version(db, pb, 2, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=20))
    _add_run(db, pb, b2.id, b1.id, service="chatbot", provider="openai", model="model-new",
             started_at=now - timedelta(days=20))
    b3_deleted = _add_version(db, pb, 3, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=15))
    db.delete(b3_deleted)
    db.flush()
    b3_reused = _add_version(db, pb, 3, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=5))
    _add_run(db, pb, b3_reused.id, b1.id, service="agent_chat", provider="openai", model="model-new",
             started_at=now - timedelta(days=5))

    # Prompt C: same model name on DIFFERENT provider -> OTHER model (#2).
    # Also test that a later self-retest of c3 (after failed initial run) does NOT override drafting-time model.
    pc = _add_prompt(db, "prompt-c")
    c1 = _add_version(db, pc, 1, created_by=SYSTEM_AUTHOR, created_at=now - timedelta(days=50), status=VERSION_ARCHIVED)
    c2 = _add_version(db, pc, 2, created_by="11", created_at=now - timedelta(days=30), status=VERSION_ARCHIVED)
    _add_run(db, pc, c2.id, c1.id, provider="anthropic", model="claude-sonnet", started_at=now - timedelta(days=30))
    # Evidence run on bedrock/claude-sonnet before c3 is drafted.
    _add_run(db, pc, c2.id, c2.id, provider="bedrock", model="claude-sonnet", started_at=now - timedelta(days=4))
    c3 = _add_version(db, pc, 3, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=3), status=VERSION_LIVE)
    # Failed comparison run of c3, plus a later self-retest of live c3 on anthropic/claude-sonnet
    # (must NOT overwrite c3's drafting-time model bedrock/claude-sonnet!).
    _add_run(db, pc, c3.id, c2.id, provider="bedrock", model="claude-sonnet",
             started_at=now - timedelta(days=3), state=RUN_FAILED)
    _add_run(db, pc, c3.id, c3.id, provider="anthropic", model="claude-sonnet", started_at=now - timedelta(days=1))

    # Prompt D: live_version_id=None run on earlier edit is ignored (not a comparison run).
    pd = _add_prompt(db, "prompt-d")
    d1 = _add_version(db, pd, 1, created_by="12", created_at=now - timedelta(days=20), status=VERSION_LIVE)
    _add_run(db, pd, d1.id, None, provider="openai", model="model-old", started_at=now - timedelta(days=20))
    d2 = _add_version(db, pd, 2, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=2))
    _add_run(db, pd, d2.id, d1.id, provider="openai", model="model-new", started_at=now - timedelta(days=2))

    db.flush()

    with patch.object(mod, "audit_workspace", return_value=str(uuid.uuid4())), \
         patch.object(mod, "prompt_kind_on", return_value=True), \
         patch.object(mod.config, "HARNESS_SELF_MANAGEMENT_ENABLED", True), \
         patch.object(mod.config, "PROMPT_EVAL_DRIFT_SWEEP_ENABLED", True):
        report_on = mod.count_prompt_edits(db, now=now)

    assert report_on.harness_proposals_on is True
    assert report_on.weekly_check_enabled is True
    assert report_on.harness_drafts_in_window == 5  # a3, b2, b3_reused, c3, d2
    assert report_on.repeat_drafts == 4             # a3, b3_reused, c3, d2
    assert report_on.earlier_edits_other_model_only == 2  # a3, c3 (b3 same model; d1 live_version_id=None ignored)
    assert report_on.gate_met is True

    # Proposals off -> gate_met must be False even with repeat_drafts >= 3.
    with patch.object(mod, "audit_workspace", return_value=str(uuid.uuid4())), \
         patch.object(mod, "prompt_kind_on", return_value=False), \
         patch.object(mod.config, "HARNESS_SELF_MANAGEMENT_ENABLED", False), \
         patch.object(mod.config, "PROMPT_EVAL_DRIFT_SWEEP_ENABLED", True):
        report_off = mod.count_prompt_edits(db, now=now)

    assert report_off.repeat_drafts == 4
    assert report_off.gate_met is False


def test_cli_prints_no_prompt_text_notes_reasons_or_results(isolated_prompt_db, capsys):
    db = isolated_prompt_db
    now = datetime.utcnow()
    p = _add_prompt(db, "secret-slug-never-printed")
    v1 = _add_version(db, p, 1, created_by="1", created_at=now - timedelta(days=10),
                      status=VERSION_LIVE, content=SECRET_PROMPT_TEXT, change_note="SECRET_CHANGE_NOTE")
    v2 = _add_version(db, p, 2, created_by=HARNESS_AUTHOR, created_at=now - timedelta(days=1),
                      content=SECRET_PROMPT_TEXT, change_note="SECRET_HARNESS_NOTE")
    db.add(SystemPromptChange(
        prompt_id=p.id, to_version=1, from_version=None,
        action=CHANGE_MAKE_LIVE, reason="SECRET_CHANGE_REASON", made_by=1, made_at=now - timedelta(days=10),
    ))
    _add_run(db, p, v2.id, v1.id, started_at=now - timedelta(days=1),
             results=[{"case_id": "c1", "name": "SECRET_CASE_NAME", "draft": {"answer": "SECRET_MODEL_ANSWER"}}])
    db.flush()

    class _SessionCtx:
        def __enter__(self):
            return db

        def __exit__(self, *_args):
            return False

    with patch("core.database.database.SessionLocal", return_value=_SessionCtx()), \
         patch.object(mod, "audit_workspace", return_value=None), \
         patch.object(mod.config, "HARNESS_SELF_MANAGEMENT_ENABLED", False), \
         patch.object(mod.config, "PROMPT_EVAL_DRIFT_SWEEP_ENABLED", False):
        rc_text = mod.main(["--count"])
        out_text = capsys.readouterr().out
        rc_json = mod.main(["--count", "--json"])
        out_json = capsys.readouterr().out

    assert rc_text == 0
    assert rc_json == 0
    for output in (out_text, out_json):
        for secret in (
            SECRET_PROMPT_TEXT,
            "SECRET_CHANGE_NOTE",
            "SECRET_HARNESS_NOTE",
            "SECRET_CHANGE_REASON",
            "SECRET_CASE_NAME",
            "SECRET_MODEL_ANSWER",
            "secret-slug-never-printed",
        ):
            assert secret not in output

    assert "HARNESS prompt proposals: off" in out_text
    assert "Weekly check (PROMPT_EVAL_DRIFT_SWEEP_ENABLED): off" in out_text
    assert "HARNESS drafts of prompts with an earlier edit: 1" in out_text
    parsed = json.loads(out_json)
    assert parsed["repeat_drafts"] == 1
    assert parsed["gate_met"] is False


def test_cli_validation_errors(isolated_prompt_db, capsys):
    assert mod.main([]) == 2
    assert "--count" in capsys.readouterr().err

    with pytest.raises(ValueError, match="positive"):
        mod.count_prompt_edits(isolated_prompt_db, window_days=0)

    with patch("core.database.database.SessionLocal", side_effect=AssertionError("DB must not open")):
        for bad in ("0", "-5", "abc"):
            with pytest.raises(SystemExit) as exc:
                mod.main(["--count", "--days", bad])
            assert exc.value.code == 2
            capsys.readouterr()
