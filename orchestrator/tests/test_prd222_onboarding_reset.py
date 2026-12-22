"""PRD-222 W1·S10 (US-016, decision D9) — the dev onboarding RESET.

Makes onboarding re-runnable in ONE workspace so the operator tests with a
single alias account instead of provisioning/deleting a workspace per attempt.

Two coverage tiers, mirroring the rest of the PRD-222 suite:

* **Pure / FakeDB tests (no Postgres)** — the local gate. The rebuild-don't-mutate
  contract, the resets counter, trial preservation/regrant, and the *scoping +
  survivor* SQL are all proven against fake sessions that record the statements
  the service issues. A ``DELETE`` that is correctly scoped ``WHERE workspace_id
  = :wid`` with ``wid`` = the current workspace is, by construction, unable to
  touch a second workspace's rows (including the platform-key workspace).
* **``@integration`` tests (real Postgres)** — row-level survivor / cross-workspace
  / platform-credential / trial-regrant behavior. These skip cleanly when no DB
  is reachable; ``test.yml`` runs them on each push.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import uuid
from pathlib import Path

import pytest
from fastapi import HTTPException

from config import config
from services import onboarding_state
from services.onboarding_state import (
    ALL_STAGES,
    INITIAL_STAGE,
    InvalidStageTransition,
    advance_onboarding_stage,
    reset_onboarding,
)
from tests.helpers_audit_rows import no_legal_holds


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


class _FakeWorkspace:
    """Minimal stand-in carrying just what ``reset_onboarding`` reads/writes."""

    def __init__(self, onboarding=None, *, ws_id=None, owner_id=7):
        self.onboarding = onboarding
        self.id = ws_id or uuid.uuid4()
        self.owner_id = owner_id


class _Result:
    def __init__(self, rows=None, rowcount=0):
        self._rows = rows or []
        self.rowcount = rowcount

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def scalar(self):
        row = self.fetchone()
        return row[0] if row else None


class _Savepoint:
    def commit(self):  # noqa: D401
        pass

    def rollback(self):
        pass


@pytest.fixture(autouse=True)
def without_holds(monkeypatch):
    no_legal_holds(monkeypatch)


class _FakeDB:
    """Session stand-in for the wipe path.

    Answers the two ``information_schema`` discovery queries with canned rows and
    RECORDS every ``DELETE`` (table + params) so a test can assert exactly which
    tables were touched, with what predicate, and with which ``workspace_id``.
    """

    def __init__(self, scoped_tables):
        self._scoped = [(t,) for t in scoped_tables]
        self.deletes = []            # list[(table, sql, params)]
        self.flushed = False
        self.committed = False
        self.refreshed = False

    def execute(self, statement, params=None):
        sql = str(statement)
        if "referential_constraints" in sql:
            # pre-cascade external-ref discovery — no external refs in the fake
            return _Result(rows=[])
        if "information_schema.columns" in sql:
            return _Result(rows=self._scoped)
        if "DELETE FROM" in sql:
            table = sql.split('DELETE FROM "', 1)[1].split('"', 1)[0]
            self.deletes.append((table, sql, params or {}))
            return _Result(rowcount=1)
        return _Result()

    def begin_nested(self):
        return _Savepoint()

    def add(self, _obj):
        pass

    def flush(self):
        self.flushed = True

    def commit(self):
        self.committed = True

    def refresh(self, _obj):
        self.refreshed = True

    # convenience for assertions
    def deleted_tables(self):
        return {d[0] for d in self.deletes}


# A representative mix: survivors + built artifacts.
_CANNED_SCOPED = [
    "agent_reports",
    "agents",
    "chats",
    "credentials",          # survivor (credential store)
    "documents",
    "messages",
    "missions",
    "orchestration_tasks",
    "user_api_keys",        # survivor (credential store)
    "workspace_graphs",
    "workspace_members",    # survivor (access/identity)
]


# =========================================================================== #
# Pure tests — the rebuild contract, counter, stage coverage, validator lock.
# =========================================================================== #


def test_reset_onboarding_signature_has_three_flags():
    params = inspect.signature(reset_onboarding).parameters
    assert {"reset_trial", "wipe_built", "wipe_credentials"} <= set(params)
    for name in ("reset_trial", "wipe_built", "wipe_credentials"):
        assert params[name].default is False


def test_reset_rebuilds_document_never_mutates_original():
    original = {
        "stage": "boom",
        "stages": {"questions": "t0", "boom": "t1"},
        "segment": {"business": "bakery"},
        "started_at": "t0",
    }
    ws = _FakeWorkspace(onboarding=original)

    report = reset_onboarding(None, ws)

    # A brand-new object was assigned — never the same dict edited in place.
    assert ws.onboarding is not original
    assert original["stage"] == "boom"          # the prior doc is untouched
    assert original["segment"] == {"business": "bakery"}
    # Fresh not_started, cleared funnel + segment.
    assert ws.onboarding["stage"] == INITIAL_STAGE
    assert ws.onboarding["stages"] == {}
    assert ws.onboarding["segment"] == {}
    assert report["stage"] == INITIAL_STAGE


def test_resets_counter_increments_and_stamps_last_reset_at():
    ws = _FakeWorkspace(onboarding={"stage": "questions"})

    r1 = reset_onboarding(None, ws)
    assert r1["resets"] == 1
    assert ws.onboarding["resets"] == 1
    assert ws.onboarding.get("last_reset_at")

    r2 = reset_onboarding(None, ws)
    assert r2["resets"] == 2
    assert ws.onboarding["resets"] == 2
    assert ws.onboarding.get("last_reset_at")


def test_trial_preserved_by_default():
    trial = {"granted_usd": 5.0, "spent_usd": 3.4, "state": "warned"}
    ws = _FakeWorkspace(onboarding={"stage": "powerup", "trial": trial})

    report = reset_onboarding(None, ws)

    assert ws.onboarding["trial"] == trial
    assert ws.onboarding["trial"] is not trial   # deep-copied, not aliased
    assert report["trial"] == trial
    assert report["trial_note"] == "preserved"


@pytest.mark.parametrize("stage", sorted(ALL_STAGES))
def test_reset_from_every_stage_including_terminal(stage):
    """Reset must work from ANY stage — including the terminal completed/skipped
    that ``advance_onboarding_stage`` refuses to leave. That is the whole point
    of a backward writer."""
    ws = _FakeWorkspace(onboarding={"stage": stage})
    report = reset_onboarding(None, ws)
    assert ws.onboarding["stage"] == INITIAL_STAGE
    assert report["stage"] == INITIAL_STAGE


def test_advance_validator_stays_strict_no_backward_or_terminal_escape():
    """Lock the monotonic/terminal validator (US-016 must not loosen it)."""
    # backward move rejected
    ws = _FakeWorkspace(onboarding={"stage": "questions"})
    with pytest.raises(InvalidStageTransition):
        advance_onboarding_stage(None, ws, INITIAL_STAGE)
    # from-terminal move rejected
    ws2 = _FakeWorkspace(onboarding={"stage": "completed"})
    with pytest.raises(InvalidStageTransition):
        advance_onboarding_stage(None, ws2, "questions")
    ws3 = _FakeWorkspace(onboarding={"stage": "skipped"})
    with pytest.raises(InvalidStageTransition):
        advance_onboarding_stage(None, ws3, "questions")


def test_reset_trial_regrants_via_credits_reset(monkeypatch):
    """reset_trial re-grants through ``services.credits.trial.reset_trial``
    (PRD-265: REUSE, not a second grant path) and threads its result into the
    report. The grant itself now returns a credits int, not a USD trial dict —
    ``_regrant_trial`` wraps it as ``{"credits": n}`` for the report."""
    calls = {}

    def _fake_reset(db, workspace_id, *, owner_id):
        calls["args"] = (db, workspace_id, owner_id)
        return 500

    monkeypatch.setattr("services.credits.trial.reset_trial", _fake_reset)
    ws = _FakeWorkspace(onboarding={"stage": "powerup"}, owner_id=42)

    report = reset_onboarding(None, ws, reset_trial=True)

    assert calls["args"][1] == ws.id and calls["args"][2] == 42   # reuse call-site
    assert report["trial"] == {"credits": 500}
    assert report["trial_note"] == "granted"
    assert "trial" not in ws.onboarding   # the legacy onboarding.trial key is never written back


def test_reset_trial_decline_is_a_reported_pause_not_an_error(monkeypatch):
    monkeypatch.setattr(
        "services.credits.trial.reset_trial",
        lambda db, workspace_id, *, owner_id: None,   # kill switch / daily cap reached
    )
    ws = _FakeWorkspace(onboarding={"stage": "boom"})

    report = reset_onboarding(None, ws, reset_trial=True)   # must NOT raise

    assert report["trial"] is None
    assert report["trial_note"] == "paused (trial disabled, or daily cap reached)"


# =========================================================================== #
# FakeDB tests — scoping + survivor SQL (no Postgres).
# =========================================================================== #


def test_wipe_built_spares_survivors_and_scopes_to_workspace():
    ws = _FakeWorkspace(onboarding={"stage": "boom"})
    db = _FakeDB(_CANNED_SCOPED)

    reset_onboarding(db, ws, wipe_built=True)

    deleted = db.deleted_tables()
    # Built artifacts wiped.
    assert {"agents", "missions", "documents", "agent_reports", "workspace_graphs", "orchestration_tasks"} <= deleted
    # Survivors never touched.
    assert "workspace_members" not in deleted   # access/identity
    assert "user_api_keys" not in deleted        # credentials (wipe_credentials owns these)
    assert "credentials" not in deleted
    # The workspace + users rows are NEVER deleted on this path.
    assert "workspaces" not in deleted and "users" not in deleted
    # Every delete is scoped to THIS workspace (cross-workspace isolation).
    assert all(d[2].get("wid") == str(ws.id) for d in db.deletes)
    # The agents delete carries the system/onboarding survivor predicate.
    agents_sql = next(d[1] for d in db.deletes if d[0] == "agents")
    assert "is_system_agent" in agents_sql and "required_role" in agents_sql
    # Discovery was reused (information_schema), and the doc was rebuilt + committed.
    assert db.committed and ws.onboarding["stage"] == INITIAL_STAGE


def test_wipe_built_keeps_the_provenance_record_of_published_files():
    """PRD-264 EUAI-10 (security review L4): an onboarding reset never deletes
    ``content_provenance``. The marked files are already out in the world; wiping their
    rows would make the public check answer "no" for content the workspace published.
    Full erasure still deletes them (test_prd181_gdpr)."""
    ws = _FakeWorkspace(onboarding={"stage": "boom"})
    db = _FakeDB([*_CANNED_SCOPED, "content_provenance"])

    reset_onboarding(db, ws, wipe_built=True)

    deleted = db.deleted_tables()
    assert "content_provenance" not in deleted
    assert {"agents", "documents", "missions"} <= deleted   # the wipe itself still ran


def test_full_purge_still_deletes_the_provenance_record():
    """The survivor list belongs to the reset only: the admin hard delete's scoped
    delete (``_delete_rows`` with its defaults) still discovers and deletes it."""
    from services import workspace_purge

    db = _FakeDB(["content_provenance", "documents"])

    counts = workspace_purge._delete_rows(db, uuid.uuid4())

    assert db.deleted_tables() == {"content_provenance", "documents"}
    assert counts["content_provenance"] == 1


def test_wipe_built_agents_survivor_predicate_is_null_safe():
    """The agents survivor filter MUST be NULL-safe.

    A built agent carries ``required_role IS NULL``. The naive
    ``AND NOT (is_system_agent IS TRUE OR required_role = 'onboarding')`` evaluates
    to ``NOT (FALSE OR NULL)`` = NULL for those rows, and a NULL WHERE-clause
    matches nothing — so ordinary built agents would silently survive
    ``wipe_built`` (Postgres three-valued logic; a FakeDB that returns rowcount=1
    for every DELETE cannot see it, which is why only the @integration test on
    real Postgres caught the regression). Pin the NULL-safe form here so it fails
    loud at the pure-test tier too.
    """
    ws = _FakeWorkspace(onboarding={"stage": "boom"})
    db = _FakeDB(_CANNED_SCOPED)

    reset_onboarding(db, ws, wipe_built=True)

    agents_sql = next(d[1] for d in db.deletes if d[0] == "agents")
    # NULL-safe constructs present …
    assert "is_system_agent IS NOT TRUE" in agents_sql
    assert "required_role IS DISTINCT FROM 'onboarding'" in agents_sql
    # … and the NULL-unsafe OR-under-NOT form is gone.
    assert "NOT (is_system_agent IS TRUE OR" not in agents_sql


def test_wipe_credentials_only_touches_credential_tables_scoped():
    ws = _FakeWorkspace(onboarding={"stage": "boom"})
    other_ws = uuid.uuid4()
    db = _FakeDB(_CANNED_SCOPED)

    reset_onboarding(db, ws, wipe_credentials=True)

    deleted = db.deleted_tables()
    assert deleted == {"user_api_keys", "credentials"}   # ONLY the credential stores
    assert "agents" not in deleted and "workspace_members" not in deleted
    # Scoped to this workspace — a second workspace's rows are out of range.
    assert all(d[2].get("wid") == str(ws.id) for d in db.deletes)
    assert all(d[2].get("wid") != str(other_ws) for d in db.deletes)


def test_wipe_built_reuses_purge_machinery_no_hand_list():
    """reset_onboarding drives services.workspace_purge (dynamic discovery),
    never a duplicated table list."""
    src = inspect.getsource(onboarding_state)
    assert "from services.workspace_purge import purge_built_artifacts" in src
    assert "from services.workspace_purge import purge_workspace_credentials" in src
    # purge_built_artifacts itself must derive its table set from discovery.
    from services import workspace_purge

    pb = inspect.getsource(workspace_purge.purge_built_artifacts)
    assert "_delete_rows" in pb                      # reuses the FK-safe deleter
    pc = inspect.getsource(workspace_purge.purge_workspace_credentials)
    assert "_delete_rows" in pc


# =========================================================================== #
# Endpoint tests — 404 disabled / 403 non-admin / admin success (no app boot).
# =========================================================================== #


def _run(coro):
    return asyncio.run(coro)


class _Ctx:
    def __init__(self, role):
        self.workspace_id = uuid.uuid4()
        self.user = type("U", (), {"system_role": role, "id": "user_x"})()


def test_endpoint_404_when_reset_disabled(monkeypatch):
    from api.workspaces import reset_current_onboarding, OnboardingResetRequest

    monkeypatch.setattr(config, "ONBOARDING_RESET_ENABLED", False)
    with pytest.raises(HTTPException) as exc:
        reset_current_onboarding(OnboardingResetRequest(), _Ctx("admin"), object())
    assert exc.value.status_code == 404   # unadvertised, NOT 403


def test_endpoint_403_for_non_member_when_enabled(monkeypatch):
    from api import workspaces as wsmod
    from api.workspaces import reset_current_onboarding, OnboardingResetRequest

    monkeypatch.setattr(config, "ONBOARDING_RESET_ENABLED", True)
    # A plain user whose workspace role does NOT grant workspace:manage.
    monkeypatch.setattr(wsmod, "workspace_permission_granted", lambda *_a, **_k: False)
    with pytest.raises(HTTPException) as exc:
        reset_current_onboarding(OnboardingResetRequest(), _Ctx("user"), object())
    assert exc.value.status_code == 403


def test_endpoint_workspace_admin_passes_without_platform_role(monkeypatch):
    """The su-lock regression guard: a NORMAL user who administers the current
    workspace (matrix grants workspace:manage) must pass the gate — the original
    platform-role-only check 403'd every workspace owner."""
    from api import workspaces as wsmod

    monkeypatch.setattr(config, "ONBOARDING_RESET_ENABLED", True)
    monkeypatch.setattr(wsmod, "workspace_permission_granted", lambda *_a, **_k: True)
    # Must NOT raise:
    wsmod._require_admin(_Ctx("user"), object())


def test_endpoint_admin_success_returns_report(monkeypatch):
    from api import workspaces as wsmod
    from api.workspaces import reset_current_onboarding, OnboardingResetRequest

    monkeypatch.setattr(config, "ONBOARDING_RESET_ENABLED", True)

    fake_ws = _FakeWorkspace(onboarding={"stage": "boom"})

    class _DB:
        def query(self, _model):
            return self

        def get(self, _id):
            return fake_ws

    canned = {"stage": "not_started", "resets": 3}
    monkeypatch.setattr(
        "services.onboarding_state.reset_onboarding",
        lambda db, ws, **kw: canned,
    )

    out = reset_current_onboarding(
        OnboardingResetRequest(wipe_built=True), _Ctx("super_admin"), _DB()
    )
    assert out == canned


def test_reset_flag_lives_only_in_config_py():
    """ONBOARDING_RESET_ENABLED is read via os.getenv in config.py alone."""
    assert isinstance(config.ONBOARDING_RESET_ENABLED, bool)
    orch_root = Path(__file__).resolve().parent.parent
    # Built dynamically so this guard file does not contain the literal it hunts.
    env_key = "ONBOARDING_" + "RESET_ENABLED"
    needles = (f'getenv("{env_key}', f"getenv('{env_key}")
    offenders = []
    for py in orch_root.rglob("*.py"):
        # Production modules only — config.py owns the read; tests may mention it.
        if "__pycache__" in py.parts or "tests" in py.parts or py.name == "config.py":
            continue
        try:
            text = py.read_text(encoding="utf-8")
        except Exception:
            continue
        if any(n in text for n in needles):
            offenders.append(str(py.relative_to(orch_root)))
    assert not offenders, f"{env_key} read via os.getenv outside config.py: {offenders}"


# =========================================================================== #
# @integration — real Postgres row-level behavior (skips cleanly without a DB).
# =========================================================================== #


@pytest.fixture(scope="module")
def engine():
    from sqlalchemy import create_engine, text

    from core.database.database import get_database_url

    try:
        eng = create_engine(get_database_url(), pool_pre_ping=True)
        with eng.connect() as c:
            c.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"onboarding-reset integration suite needs a reachable Postgres: {exc}")
    yield eng
    eng.dispose()


def _mk_ws(session, ws_id, name, *, owner_id=None, onboarding=None):
    from sqlalchemy import text

    session.execute(
        text(
            "INSERT INTO workspaces (id, name, owner_id, onboarding) "
            "VALUES (CAST(:i AS uuid), :n, :o, CAST(:d AS jsonb))"
        ),
        {"i": ws_id, "n": name, "o": owner_id, "d": json.dumps(onboarding or {"stage": "boom"})},
    )


def _mk_agent(session, ws_id, name, *, is_system, role):
    from sqlalchemy import text

    return session.execute(
        text(
            "INSERT INTO agents (name, agent_type, workspace_id, is_system_agent, required_role) "
            "VALUES (:n, 'custom', CAST(:w AS uuid), :sys, :role) RETURNING id"
        ),
        {"n": name, "w": ws_id, "sys": is_system, "role": role},
    ).fetchone()[0]


def _mk_key(session, ws_id):
    from sqlalchemy import text

    session.execute(
        text(
            "INSERT INTO user_api_keys (workspace_id, provider, encrypted_key) "
            "VALUES (CAST(:w AS uuid), 'openrouter', 'ENC-FAKE')"
        ),
        {"w": ws_id},
    )


@pytest.mark.integration
def test_reset_wipes_built_spares_survivors_and_other_workspace(engine, new_session):
    from sqlalchemy import text

    from core.models.workspaces import Workspace

    ws1, ws2 = str(uuid.uuid4()), str(uuid.uuid4())
    s = new_session()
    _mk_ws(s, ws1, "reset-ws1")
    _mk_ws(s, ws2, "reset-ws2")
    a_reg1 = _mk_agent(s, ws1, "reg1", is_system=False, role=None)
    a_sys1 = _mk_agent(s, ws1, "sys1", is_system=True, role=None)
    a_onb1 = _mk_agent(s, ws1, "onb1", is_system=True, role="onboarding")
    a_reg2 = _mk_agent(s, ws2, "reg2", is_system=False, role=None)
    _mk_key(s, ws1)
    _mk_key(s, ws2)
    s.commit()

    ws1_obj = s.query(Workspace).get(ws1)
    reset_onboarding(s, ws1_obj, wipe_built=True, wipe_credentials=True)

    v = new_session()

    def agent_exists(aid):
        return v.execute(text("SELECT 1 FROM agents WHERE id = :i"), {"i": aid}).fetchone() is not None

    def key_count(ws):
        return v.execute(
            text("SELECT count(*) FROM user_api_keys WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws}
        ).scalar()

    try:
        assert not agent_exists(a_reg1)     # built → wiped
        assert agent_exists(a_sys1)         # system agent → survives
        assert agent_exists(a_onb1)         # onboarding agent → survives
        assert agent_exists(a_reg2)         # OTHER workspace → untouched
        assert v.execute(
            text("SELECT 1 FROM workspaces WHERE id = CAST(:i AS uuid)"), {"i": ws1}
        ).fetchone() is not None            # workspace row survives
        assert key_count(ws1) == 0          # this workspace's credentials wiped
        assert key_count(ws2) == 1          # other workspace's credentials survive
        ob = v.execute(
            text("SELECT onboarding FROM workspaces WHERE id = CAST(:i AS uuid)"), {"i": ws1}
        ).fetchone()[0]
        assert ob["stage"] == INITIAL_STAGE and ob["resets"] == 1
    finally:
        sw = new_session.sweep()
        for w in (ws1, ws2):
            sw.execute(text("DELETE FROM user_api_keys WHERE workspace_id = CAST(:w AS uuid)"), {"w": w})
            sw.execute(text("DELETE FROM agents WHERE workspace_id = CAST(:w AS uuid)"), {"w": w})
            sw.execute(text("DELETE FROM workspaces WHERE id = CAST(:i AS uuid)"), {"i": w})
        sw.commit()


@pytest.mark.integration
def test_wipe_credentials_spares_platform_key_workspace(engine, new_session, monkeypatch):
    from sqlalchemy import text

    from core.models.workspaces import Workspace

    plat, ws1 = str(uuid.uuid4()), str(uuid.uuid4())
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", plat)

    s = new_session()
    _mk_ws(s, plat, "platform-key-ws")
    _mk_ws(s, ws1, "reset-ws")
    _mk_key(s, plat)
    _mk_key(s, ws1)
    s.commit()

    ws1_obj = s.query(Workspace).get(ws1)
    reset_onboarding(s, ws1_obj, wipe_credentials=True)

    v = new_session()

    def key_count(ws):
        return v.execute(
            text("SELECT count(*) FROM user_api_keys WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws}
        ).scalar()

    try:
        assert key_count(ws1) == 0          # reset workspace's credentials gone
        assert key_count(plat) == 1         # PLATFORM_KEY_WORKSPACE_ID survives
    finally:
        sw = new_session.sweep()
        for w in (plat, ws1):
            sw.execute(text("DELETE FROM user_api_keys WHERE workspace_id = CAST(:w AS uuid)"), {"w": w})
            sw.execute(text("DELETE FROM workspaces WHERE id = CAST(:i AS uuid)"), {"i": w})
        sw.commit()


@pytest.mark.integration
def test_reset_trial_regrants_fresh_active_trial(engine, new_session, monkeypatch):
    """PRD-265: the trial is credits in the ledger now, not a USD dict in the
    onboarding JSONB doc. A workspace that already granted and fully spent its
    trial gets topped back up to ``TRIAL_CREDITS`` in the ``credit_balances``
    row on reset — read through the ledger, not ``onboarding["trial"]``."""
    from sqlalchemy import text

    from core.models.workspaces import Workspace
    from services.credits.ledger import BUCKET_TRIAL, KIND_DEBIT, Entry, read_balance, record
    from services.credits.trial import grant_trial

    monkeypatch.setattr(config, "TRIAL_ENABLED", True)
    monkeypatch.setattr(config, "TRIAL_CREDITS", 500)
    monkeypatch.setattr(config, "TRIAL_GLOBAL_DAILY_CREDITS", 1_000_000)  # cap never blocks the test

    s = new_session()
    uniq = uuid.uuid4().hex
    uid = s.execute(
        text("INSERT INTO users (username, email) VALUES (:u, :e) RETURNING id"),
        {"u": f"reset-{uniq}", "e": f"reset-{uniq}@example.test"},
    ).fetchone()[0]
    ws1 = str(uuid.uuid4())
    _mk_ws(s, ws1, "reset-trial-ws", owner_id=uid, onboarding={"stage": "boom"})
    s.commit()

    # Grant the one-time trial, then spend it all — the state a workspace that
    # has exhausted its trial is in before a reset.
    assert grant_trial(s, ws1, owner_id=uid) == 500
    s.commit()
    record(s, ws1, Entry(
        kind=KIND_DEBIT, source_type="ask", source_ref=f"spend-{uniq}",
        credits=-500, bucket=BUCKET_TRIAL, actor="test", reason="spend it all",
    ))
    s.commit()
    assert read_balance(s, ws1).trial == 0

    ws1_obj = s.query(Workspace).get(ws1)
    report = reset_onboarding(s, ws1_obj, reset_trial=True)

    v = new_session()
    try:
        assert read_balance(v, ws1).trial == config.TRIAL_CREDITS
        assert report["trial"] == {"credits": config.TRIAL_CREDITS}
        assert report["trial_note"] == "granted"
    finally:
        sw = new_session.sweep()
        sw.execute(text("DELETE FROM credit_ledger WHERE workspace_id = CAST(:i AS uuid)"), {"i": ws1})
        sw.execute(text("DELETE FROM credit_balances WHERE workspace_id = CAST(:i AS uuid)"), {"i": ws1})
        sw.execute(text("DELETE FROM workspaces WHERE id = CAST(:i AS uuid)"), {"i": ws1})
        sw.execute(text("DELETE FROM users WHERE id = :u"), {"u": uid})
        sw.commit()
