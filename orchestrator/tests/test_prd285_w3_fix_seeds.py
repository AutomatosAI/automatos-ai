"""PRD-285 §5.9, US-202: what the seeds do under an install lock, for two cases the seeds missed.

**An allowed model whose name a workspace's row holds.** The table holds one row per provider and model
name. A workspace on an unguarded edition may have added a model before the lock under a name that
``ENTERPRISE_ALLOWED_MODELS`` now allows: the seed skipped the entry, the lock's catalogue sync retired
the workspace's row, and the model was allowed and could never run. Under a lock on the install's own
model server the install takes the name: the row becomes the install's (no workspace), with the fields
of the install's list, active, and a warning names the model. Without the lock the seed skips and logs
as before.

**The stored settings of the callers Wave 2 gave a provider setting.** ``memory.distill_*`` and
``content_creation.blog_cover_*`` are refused when written under a lock, but they are not seeded, so the
seed's reconcile never visited a value stored before the lock. ``seed_system_settings`` now reconciles
them too, under any lock, with the audit row: distilling runs on the lock's provider and system model; a
Bedrock lock's cover runs on Bedrock with the caller's default model; under a lock on your own model
server (no images) both cover settings become empty. An unlocked install's rows are not touched.

In-memory SQLite over the real ORM tables.
"""
from __future__ import annotations

import json
import logging

import pytest
from sqlalchemy.orm import sessionmaker

from config import config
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


def test_under_the_own_server_lock_the_install_takes_the_name(db, monkeypatch, caplog):
    _lock(monkeypatch, OWN)
    workspace_id = add_workspace(db)
    held = add_workspace_model(db, workspace_id, CHAT, window=WORKSPACE_WINDOW)
    caplog.set_level(logging.WARNING, logger="core.llm.own_server_catalog")

    counts = sync_own_server_catalog(db, config.OWN_MODEL_MODELS)
    sync_locked_own_server_catalog(db, current_install_policy())

    (row,) = _rows_named(db, CHAT)
    assert row.id == held.id   # the same row, now the install's: never a second row for the name
    assert (row.workspace_id, row.status, row.context_window, row.is_default) == (None, "active", WINDOW, True)
    assert counts["upserted"] == 2 and counts["skipped"] == 0
    assert any(CHAT in r.getMessage() and "install takes the name" in r.getMessage() for r in caplog.records)


def test_without_the_lock_the_seed_skips_the_name_as_before(db, monkeypatch, caplog):
    _lock(monkeypatch, "")
    workspace_id = add_workspace(db)
    held = add_workspace_model(db, workspace_id, CHAT, window=WORKSPACE_WINDOW)
    caplog.set_level(logging.WARNING, logger="core.llm.own_server_catalog")

    counts = sync_own_server_catalog(db, config.OWN_MODEL_MODELS)

    (row,) = _rows_named(db, CHAT)
    assert row.id == held.id
    assert (row.workspace_id, row.context_window) == (workspace_id, WORKSPACE_WINDOW)
    assert counts["upserted"] == 1 and counts["skipped"] == 1
    assert any(CHAT in r.getMessage() and "skipped" in r.getMessage() for r in caplog.records)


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


def test_a_missing_caller_setting_is_not_created(db, monkeypatch):
    _lock(monkeypatch, OWN)

    _seed(db, monkeypatch)

    assert db.query(SystemSetting).filter(SystemSetting.category.in_(["memory", "content_creation"]),
                                          SystemSetting.key.in_([k for _c, k in STORED])).count() == 0


def test_distilling_takes_the_default_model_when_the_lock_names_no_system_model():
    policy = InstallModelPolicy(provider=OWN, allowed_models=(CHAT, SECOND), default_model=CHAT, system_model="",
                                embedding_model=EMBEDDER)
    assert locked_default_for("memory", "distill_model", "", policy) == CHAT
    assert locked_default_for("memory", "distill_provider", "", policy) == OWN
