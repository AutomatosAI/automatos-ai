"""PRD-285 §5.9, US-202: what the seeds do under an install lock, for two cases the seeds missed.

**An allowed model whose name a workspace's row holds.** A workspace (on any edition since Wave 4) may
have added a model before the lock under a name that ``ENTERPRISE_ALLOWED_MODELS`` now allows. Wave 3
made the install take that row, because the table held one row per provider and model name. Since Wave 4
(§5.12) the table holds a name once per server, so the seed adds the install's row beside the
workspace's, locked or not, and leaves the workspace's row as it was. Under the lock the catalogue
sync then keeps the install's row active (with no ``workspace_models`` row: PRD-287 US-404), and sets the
workspace's row inactive (it has no install either: the row is the model added, PRD-287 US-306); every call,
the workspace's included, uses the install's row.

**The stored settings of the callers Wave 2 gave a provider setting.** ``memory.distill_*`` and
``content_creation.blog_cover_*`` are refused when written under a lock. ``seed_system_settings`` reconciles
a value stored before the lock, under any lock, with the audit row: distilling runs on the lock's provider
and system model; a Bedrock lock's cover runs on Bedrock with the caller's default model; under a lock on
your own model server (no images) both cover settings become empty. An unlocked install's rows are not
touched. A missing row is seeded empty (PRD-293 US-413), locked or not: the caller's own default.

In-memory SQLite over the real ORM tables.
"""
from __future__ import annotations

import json

import pytest
from sqlalchemy.orm import sessionmaker

from config import config
from core.llm import own_server_models as own
from core.llm.model_policy_install import InstallModelPolicy, current_install_policy
from core.llm.own_server_catalog import sync_own_server_catalog
from core.llm.own_server_lock import sync_locked_own_server_catalog
from core.models.core import Agent, LLMModel, UserApiKey, WorkspaceModel
from core.models.system_settings import SystemSetting
from core.models.workspaces import Workspace
from core.seeds.install_policy_seed import AUDIT_ACTION, locked_default_for
from core.seeds.seed_system_settings import seed_system_settings
from core.workspaces.audit import AuditLog
from tests.helpers_prd285_w1_own_server import add_workspace, add_workspace_model, sqlite_engine

OWN = "own_server"
CHAT = "gpt-oss-20b"
SECOND = "qwen3-32b"
EMBEDDER = "nomic-embed-text"
WINDOW = 32_768
WORKSPACE_WINDOW = 65_536
ADDRESS = "http://models.internal.example:8000/v1"
LISTED = json.dumps([{"model_id": name, "context_window": WINDOW} for name in (CHAT, SECOND)])
NOVA = "amazon.nova-lite-v1:0"
STORED = {
    ("memory", "distill_provider"): "openrouter",
    ("memory", "distill_model"): "claude-haiku-5-5",
    ("content_creation", "blog_cover_provider"): "openrouter",
    ("content_creation", "blog_cover_model"): "some/image-model",
}


@pytest.fixture
def db():
    engine = sqlite_engine()
    for table in (Workspace.__table__, LLMModel.__table__, WorkspaceModel.__table__, UserApiKey.__table__,
                  Agent.__table__, SystemSetting.__table__, AuditLog.__table__):
        table.create(bind=engine, checkfirst=True)
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()


def _lock(monkeypatch, provider: str) -> None:
    """An install lock on ``provider`` (empty: unlocked), with the install's own server's settings."""
    model, second, embedder = {OWN: (CHAT, SECOND, EMBEDDER), "bedrock": (NOVA, NOVA, "amazon.titan-embed-text-v2:0"),
                               "": ("", "", "")}[provider]
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", ",".join(dict.fromkeys(m for m in (model, second) if m)))
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", second)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", embedder)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_MODELS", LISTED)
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 768)
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", 24_000)


# ── an allowed model whose name a workspace's row holds ─────────────────────


def _rows_named(db, model_id):
    return db.query(LLMModel).filter(LLMModel.serving_provider == OWN, LLMModel.model_id == model_id).all()


def _by_owner(db, model_id):
    db.expire_all()
    return {row.workspace_id: row for row in _rows_named(db, model_id)}


def test_under_the_own_server_lock_the_installs_row_runs_and_the_workspaces_is_retired(db, monkeypatch):
    _lock(monkeypatch, OWN)
    workspace_id = add_workspace(db, own_server=True)
    held = add_workspace_model(db, workspace_id, CHAT, window=WORKSPACE_WINDOW)

    counts = sync_own_server_catalog(db, config.OWN_MODEL_MODELS)
    sync_locked_own_server_catalog(db, current_install_policy())

    rows = _by_owner(db, CHAT)
    assert set(rows) == {workspace_id, None}  # never a takeover: the workspace's row keeps its id and size
    assert (rows[None].status, rows[None].context_window, rows[None].is_default) == ("active", WINDOW, True)
    assert (rows[workspace_id].id, rows[workspace_id].status, rows[workspace_id].context_window) == (
        held.id, "inactive", WORKSPACE_WINDOW)
    assert counts["upserted"] == 2 and counts["skipped"] == 0
    installs = {i.model_id: (i.is_active, i.approval_status)
                for i in db.query(WorkspaceModel).filter(WorkspaceModel.workspace_id == workspace_id)}
    assert rows[None].id not in installs and held.id not in installs  # no row for either (PRD-287 US-404, US-306)
    # Under the lock a workspace's own key picks none of its rows: its calls use the install's row.
    assert own.own_server_row(db, CHAT, workspace_id).id == rows[None].id


def test_without_the_lock_the_installs_row_is_seeded_beside_the_workspaces(db, monkeypatch):
    _lock(monkeypatch, "")
    workspace_id = add_workspace(db, own_server=True)
    held = add_workspace_model(db, workspace_id, CHAT, window=WORKSPACE_WINDOW)

    counts = sync_own_server_catalog(db, config.OWN_MODEL_MODELS)

    rows = _by_owner(db, CHAT)
    assert (rows[workspace_id].id, rows[workspace_id].status, rows[workspace_id].context_window) == (
        held.id, "active", WORKSPACE_WINDOW)
    assert (rows[None].status, rows[None].context_window) == ("active", WINDOW)
    assert counts["upserted"] == 2 and counts["skipped"] == 0


# ── the stored settings of the callers Wave 2 gave a provider setting ───────


def _store(db, values: dict) -> None:
    for (category, key), value in values.items():
        db.add(SystemSetting(category=category, key=key, value=value, default_value="", created_by="test"))
    db.commit()


def _values(db) -> dict:
    return {(c, k): db.query(SystemSetting).filter_by(category=c, key=k).one().value for c, k in STORED}


def _seed(db, monkeypatch) -> None:
    monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", str(add_workspace(db)))
    monkeypatch.setattr("core.llm.manager.get_system_setting", lambda c, k, d=None: (
        getattr(db.query(SystemSetting).filter_by(category=c, key=k).first(), "value", None) or d))
    seed_system_settings(db)


def _audited(db) -> dict:
    audit = db.query(AuditLog).filter(AuditLog.action == AUDIT_ACTION).one()
    return {(item["category"], item["key"]): (item["previous"], item["new"]) for item in audit.details["reconciled"]}


@pytest.mark.parametrize("provider,expected", [
    ("bedrock", {("memory", "distill_provider"): "bedrock", ("memory", "distill_model"): NOVA,
                 ("content_creation", "blog_cover_provider"): "bedrock",
                 ("content_creation", "blog_cover_model"): ""}),
    (OWN, {("memory", "distill_provider"): OWN, ("memory", "distill_model"): SECOND,
           ("content_creation", "blog_cover_provider"): "", ("content_creation", "blog_cover_model"): ""}),
])
def test_stored_caller_settings_the_lock_refuses_are_reconciled_with_the_audit_row(db, monkeypatch, provider,
                                                                                   expected):
    _store(db, STORED)
    _lock(monkeypatch, provider)

    _seed(db, monkeypatch)

    assert _values(db) == expected
    audited = _audited(db)
    for setting, new in expected.items():
        assert audited[setting] == (STORED[setting], new)


def test_a_caller_setting_the_lock_allows_is_kept(db, monkeypatch):
    _store(db, {("memory", "distill_provider"): "bedrock", ("memory", "distill_model"): NOVA,
                ("content_creation", "blog_cover_provider"): "bedrock", ("content_creation", "blog_cover_model"): ""})
    _lock(monkeypatch, "bedrock")

    _seed(db, monkeypatch)

    assert _values(db) == {("memory", "distill_provider"): "bedrock", ("memory", "distill_model"): NOVA,
                           ("content_creation", "blog_cover_provider"): "bedrock",
                           ("content_creation", "blog_cover_model"): ""}
    assert db.query(AuditLog).filter(AuditLog.action == AUDIT_ACTION).count() == 0


def test_an_unlocked_installs_caller_settings_are_not_touched(db, monkeypatch):
    _store(db, STORED)
    _lock(monkeypatch, "")

    _seed(db, monkeypatch)

    assert _values(db) == STORED
    assert db.query(AuditLog).filter(AuditLog.action == AUDIT_ACTION).count() == 0


def test_a_missing_caller_setting_is_seeded_empty_under_the_lock(db, monkeypatch):
    """Empty is the caller's own default, as with no row, and every lock allows it: nothing to reconcile."""
    _lock(monkeypatch, OWN)

    _seed(db, monkeypatch)

    assert _values(db) == {place: "" for place in STORED}
    assert db.query(AuditLog).filter(AuditLog.action == AUDIT_ACTION).count() == 0


def test_distilling_takes_the_default_model_when_the_lock_names_no_system_model():
    policy = InstallModelPolicy(provider=OWN, allowed_models=(CHAT, SECOND), default_model=CHAT, system_model="",
                                embedding_model=EMBEDDER)
    assert locked_default_for("memory", "distill_model", "", policy) == CHAT
    assert locked_default_for("memory", "distill_provider", "", policy) == OWN
