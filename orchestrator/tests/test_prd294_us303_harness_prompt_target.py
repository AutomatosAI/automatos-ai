"""PRD-294 US-303 — a HARNESS change can target a stored prompt.

* **The kind.** ``prompt_change`` is registered once in the change-kind registry
  (services.harness_changes.KINDS), an apply kind whose target type is ``prompt``; the only other kind on a
  prompt is its rollback, ``prompt_rollback`` (US-306).
* **The target.** ``drop_reason`` takes a prompt change's ``target_slug``: a slug the code reads (one with
  a contract) passes; an unknown, blank or missing slug is refused. Every case it refused before is pinned,
  unchanged, in tests/test_prd263_harness_changes_registry.py; an agent's kind still never takes a slug.
* **The ledger.** ``harness_task_ledger.target_slug`` (nullable, as long as ``system_prompts.slug``),
  added by ``prd294_w3_harness_target_slug_20261205``, safe on a ``create_all`` table and safe twice.
* **The drift check.** The prior value is the live version number; once another version is live the
  setting no longer reads it.
* **The post-change check.** A prompt change's row is judged by its slug through
  ``judge_prompt_change``, never as an agent's row. Since US-306 the seam reads the weekly re-runs
  (services.harness_prompt_watch): with none finished, it answers that there is nothing to judge yet.

The registry and post-change pieces need no database; the column, the reader and the drift check run on
Postgres (``db_session``, rolled back).
"""
from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text

from services import harness_changes as hc
from services import harness_post_change as hpc
from services import harness_prompt_change as hpcx
from tests.helpers_prd294_prompts import filled, stored_prompt

SLUG = "agent-identity"
UNKNOWN_SLUG = "no-such-prompt"
LIVE, DRAFT = 1, 2
AUTO = 3
ORCH = Path(__file__).resolve().parents[1]
REVISION = "prd294_w3_harness_target_slug_20261205"
MIGRATION = ORCH / "alembic" / "versions" / f"{REVISION}.py"
COPY_SCHEMA = "prd294_ledger_target_slug"
COLUMNS = ("SELECT column_name, data_type, character_maximum_length, is_nullable FROM information_schema.columns "
           "WHERE table_schema = :schema AND table_name = 'harness_task_ledger' ORDER BY column_name")
APPLIED_AT = datetime(2026, 11, 25, 10, tzinfo=timezone.utc)   # a Wednesday in 2026-W48
NEXT_WEEK = "2026-W49"


def _rx(**changes):
    """A valid prompt-change prescription, with ``changes`` over it (a value of ``...`` drops the key)."""
    base = hpcx.prompt_prescription(7, 1, slug=SLUG, draft_version=DRAFT, live_version=LIVE,
                                    rationale="Two of its cases fail")
    merged = {**base, **changes}
    return {key: value for key, value in merged.items() if value is not ...}


# ── the kind ─────────────────────────────────────────────────────────────────


def test_the_prompt_kind_is_registered_once_as_an_apply_kind_on_a_prompt():
    source = (ORCH / "services" / "harness_changes.py").read_text(encoding="utf-8")
    kind = hc.KINDS[hc.PROMPT_CHANGE]

    assert source.count("ChangeKind(PROMPT_CHANGE,") == 1
    assert hc.APPLY_KINDS.count(hc.PROMPT_CHANGE) == 1 and hc.PROMPT_CHANGE not in hc.REPORT_KINDS
    assert (kind.target_type, kind.inner_actions, kind.risk) == (hc.TARGET_PROMPT, ("prompt_make_live",), 3)
    assert kind.prior_value_reader is hc.read_prompt_live_version
    assert hc.TARGET_TYPES == ("agent", "prompt")
    assert [name for name in hc.KINDS if hc.targets_a_prompt(name)] == [hc.PROMPT_CHANGE, hc.PROMPT_ROLLBACK]
    assert {hc.KINDS[name].target_type for name in hc.KINDS
            if name not in (hc.PROMPT_CHANGE, hc.PROMPT_ROLLBACK)} == {hc.TARGET_AGENT}
    assert hc.targets_a_prompt(None) is False and hc.targets_a_prompt("no_such_kind") is False


def test_the_prescription_names_the_slug_and_no_agent():
    rx = _rx()

    assert rx["prescription_id"] == "rx-7-p001"
    assert (rx["target_type"], rx["target_id"], rx["target_slug"]) == ("prompt", None, SLUG)
    assert rx["target_name"] != SLUG  # the contract's display name
    assert (rx["change_type"], rx["apply_kind"], rx["risk_score"]) == (hc.PROMPT_CHANGE, True, 3)
    assert (rx["current_value"], rx["proposed_value"]) == ({"version": LIVE}, {"version": DRAFT})
    assert rx["predicted_metric"] == "prompt_case_pass_rate"


# ── drop_reason ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("changes, reason", [
    ({}, None),
    ({"target_slug": UNKNOWN_SLUG}, hc.DROP_UNKNOWN_PROMPT),
    ({"target_slug": ...}, hc.DROP_NO_PROMPT),
    ({"target_slug": None}, hc.DROP_NO_PROMPT),
    ({"target_slug": "   "}, hc.DROP_NO_PROMPT),
    ({"target_slug": 7}, hc.DROP_NO_PROMPT),
    ({"target_slug": ..., "target_id": 5}, hc.DROP_NO_PROMPT),
    ({"current_value": {}}, hc.DROP_NO_PRIOR),
    ({"proposed_value": {"version": LIVE}}, hc.DROP_NO_CHANGE),
], ids=["good-slug", "unknown-slug", "missing-slug", "none-slug", "blank-slug", "number-slug", "agent-id-only",
        "no-prior", "no-change"])
def test_drop_reason_takes_a_known_slug_and_refuses_the_rest(changes, reason):
    assert hc.drop_reason(_rx(**changes), AUTO) == reason


@pytest.mark.parametrize("proposed", [{"version": 0}, {"version": True}, {"version": "2"}, {"version": None}, {}])
def test_drop_reason_refuses_a_proposed_value_that_is_not_a_version_number(proposed):
    assert hc.drop_reason(_rx(proposed_value=proposed), AUTO).startswith("invalid proposed value: ")


def test_an_agents_kind_never_takes_a_slug_in_place_of_its_agent():
    rx = {"change_type": hc.HEARTBEAT_TUNE, "target_slug": SLUG, "current_value": {"interval_minutes": 60},
          "proposed_value": {"interval_minutes": 120}}

    assert hc.drop_reason(rx, AUTO) == hc.DROP_NO_TARGET
    assert hc.drop_reason({**rx, "target_id": 5}, AUTO) is None


def test_the_params_and_the_target_follow_the_kind():
    assert hc.prompt_params(SLUG, {"version": DRAFT}) == hc.InnerCall("prompt_make_live",
                                                                      {"slug": SLUG, "version": DRAFT})
    assert hc.target_for(hc.PROMPT_CHANGE, None, SLUG) == SLUG
    assert hc.target_for(hc.HEARTBEAT_TUNE, 5, SLUG) == 5
    for slug, value in (("", {"version": DRAFT}), (None, {"version": DRAFT}), (SLUG, {"version": 0})):
        with pytest.raises(ValueError):
            hc.prompt_params(slug, value)


def test_a_rollback_of_an_agent_never_undoes_a_prompt_change():
    undo = {"kind": hc.PROMPT_CHANGE, "value": {"version": LIVE}, "rx_id": "rx-7-p001"}

    with pytest.raises(ValueError, match="to an agent"):
        hc.rollback_params(5, undo)


# ── the ledger column ────────────────────────────────────────────────────────


def _statements(step: str) -> list:
    """The SQL the revision's ``step`` runs, captured instead of executed."""
    spec = importlib.util.spec_from_file_location(f"{MIGRATION.stem}_under_test", MIGRATION)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    statements: list = []
    migration.op = SimpleNamespace(execute=statements.append)
    getattr(migration, step)()
    return statements


def _run(db, step: str) -> None:
    for statement in _statements(step):
        db.execute(text(statement))


def _columns(db, schema: str) -> list:
    return [tuple(row) for row in db.execute(text(COLUMNS), {"schema": schema})]


def test_the_model_and_the_revision_declare_one_column():
    from core.models.harness import HarnessTaskLedger
    from core.models.system_prompts import SystemPrompt

    column = HarnessTaskLedger.__table__.c.target_slug
    source = MIGRATION.read_text(encoding="utf-8")

    assert column.nullable is True
    assert column.type.length == SystemPrompt.__table__.c.slug.type.length == 120
    assert f'revision = "{REVISION}"' in source
    assert 'down_revision = "prd294_w2_test_cases_20261205"' in source
    up, down = _statements("upgrade"), _statements("downgrade")
    assert up[1] == ("ALTER TABLE IF EXISTS harness_task_ledger ADD COLUMN IF NOT EXISTS target_slug VARCHAR(120)")
    assert down[1] == "ALTER TABLE IF EXISTS harness_task_ledger DROP COLUMN IF EXISTS target_slug"
    assert up[0] == down[0] == "SET LOCAL lock_timeout = '10s'"
    assert up[-1] == down[-1] == "SET LOCAL lock_timeout TO DEFAULT"


def test_the_upgrade_keeps_a_create_all_table_as_it_is_and_is_safe_twice(db_session):
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    before = _columns(db_session, "public")

    _run(db_session, "upgrade")
    _run(db_session, "upgrade")

    assert ("target_slug", "character varying", 120, "YES") in before
    assert _columns(db_session, "public") == before


def test_the_downgrade_drops_the_column_and_the_upgrade_brings_it_back(db_session):
    """On a copy of the ledger in a schema of its own, so the shared table is never reshaped."""
    db_session.execute(text("SET LOCAL lock_timeout = '5s'"))
    db_session.execute(text("CREATE SCHEMA " + COPY_SCHEMA))
    db_session.execute(text(f"CREATE TABLE {COPY_SCHEMA}.harness_task_ledger "
                            "(LIKE public.harness_task_ledger INCLUDING ALL)"))
    db_session.execute(text("SET LOCAL search_path TO " + COPY_SCHEMA + ", public"))
    copied = _columns(db_session, COPY_SCHEMA)

    _run(db_session, "downgrade")
    dropped = _columns(db_session, COPY_SCHEMA)
    _run(db_session, "downgrade")
    _run(db_session, "upgrade")
    _run(db_session, "upgrade")

    assert [row for row in copied if row[0] != "target_slug"] == dropped != copied
    assert _columns(db_session, COPY_SCHEMA) == copied


# ── the prior value and the drift check ──────────────────────────────────────


def _ledger_row(ws: str, **fields):
    """A prompt change's ledger row, in memory (the readers take the row)."""
    from core.models.harness import HarnessTaskLedger

    values = dict(workspace_id=UUID(ws), state="pending", rx_id="rx-7-p001", run_id=7, kind=hc.PROMPT_CHANGE,
                  target_agent_id=None, target_slug=SLUG, prior_value={"version": LIVE},
                  proposed_value={"version": DRAFT})
    return HarnessTaskLedger(**{**values, **fields})


def _set_status(db, prompt, number: int, status: str) -> None:
    """A person's own change of one version's status (the one-live index holds throughout)."""
    db.execute(text("UPDATE system_prompt_versions SET status = :s WHERE prompt_id = :p AND version_number = :n"),
               {"s": status, "p": prompt.id, "n": number})


def test_the_reader_gives_the_live_version_number(db_session, seed_workspace):
    ws = seed_workspace()
    prompt = stored_prompt(db_session, versions=[(filled(), "active"), (filled(extra=" Be brief."), "draft")])

    assert hc.read_prompt_live_version(db_session, ws, SLUG, {}) == {"version": LIVE}
    assert hc.read_prompt_live_version(db_session, ws, UNKNOWN_SLUG, {}) is None
    _set_status(db_session, prompt, LIVE, "archived")
    assert hc.read_prompt_live_version(db_session, ws, SLUG, {}) == {"version": None}


def test_a_prompt_whose_live_version_changed_no_longer_reads_its_prior_value(db_session, seed_workspace):
    from services import harness_grants

    ws = seed_workspace()
    prompt = stored_prompt(db_session, versions=[(filled(), "active"), (filled(extra=" Be brief."), "draft")])
    row = _ledger_row(ws)
    assert harness_grants.unchanged(harness_grants.current_value(db_session, row), row) is True

    _set_status(db_session, prompt, LIVE, "archived")
    _set_status(db_session, prompt, DRAFT, "active")

    assert harness_grants.current_value(db_session, row) == {"version": DRAFT}
    assert harness_grants.unchanged(harness_grants.current_value(db_session, row), row) is False


# ── the post-change check ────────────────────────────────────────────────────


def _applied(ws: str, **fields):
    return _ledger_row(ws, state="applied", applied_at=APPLIED_AT, value_at_apply={"version": LIVE},
                       frozen_ref_start=APPLIED_AT - timedelta(days=28), frozen_ref_end=APPLIED_AT, **fields)


def test_a_prompt_change_is_never_judged_as_an_agents_change():
    ws = "00000000-0000-0000-0000-000000000294"

    assert hc.PROMPT_CHANGE not in hpc.JUDGED_KINDS and hpc.PROMPT_KINDS == (hc.PROMPT_CHANGE,)
    assert hpc._judged_row(_applied(ws)) is False
    assert hpc._judged_row(_applied(ws, target_agent_id=5)) is False
    assert hpc._prompt_row(_applied(ws)) is True
    assert hpc._prompt_row(_applied(ws, target_slug=None)) is False


def _changed_prompt(db):
    """The prompt as the change left it: version LIVE replaced, version DRAFT live."""
    return stored_prompt(db, versions=[(filled(), "archived"), (filled(extra=" Be brief."), "active")])


def test_the_seam_answers_that_there_is_nothing_to_judge_before_a_weekly_re_run_finished(db_session,
                                                                                          seed_workspace):
    from services import harness_prompt_watch

    row = _applied(seed_workspace())
    _changed_prompt(db_session)

    judged = hpc.judge_prompt_change(db_session, row)

    assert judged == hpc.PromptJudged("rx-7-p001", SLUG, APPLIED_AT, judged=False, why=harness_prompt_watch.WAITING)
    assert judged.rollback is None


def test_the_weekly_check_reports_the_prompt_change_and_reads_no_agent_metric(db_session, seed_workspace,
                                                                              monkeypatch):
    def _no_agent_reading(*args, **kwargs):
        raise AssertionError("a prompt change is not judged on an agent's rates")

    monkeypatch.setattr("services.harness_metrics.read_window", _no_agent_reading)
    from services import harness_prompt_watch

    ws = seed_workspace()
    _changed_prompt(db_session)
    db_session.add(_applied(ws))
    db_session.flush()

    result = hpc.check_sync(db_session, ws, NEXT_WEEK, hpc.settings_from_config())

    assert result == hpc.PostChange(
        (f"- The stored prompt {SLUG}, changed by HARNESS 2026-11-25: not judged ({harness_prompt_watch.WAITING}).",),
        ())
