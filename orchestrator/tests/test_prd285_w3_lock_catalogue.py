"""PRD-285 US-301 (§5.9): the catalogue and the stored settings under a lock on the install's own server.

At boot, after ``OWN_MODEL_MODELS`` is seeded (``own_server_catalog.sync_own_server_catalog``),
``own_server_lock.sync_locked_own_server_catalog`` holds the catalogue to the lock, as
``bedrock_catalog.sync_locked_bedrock_catalog`` does for a Bedrock lock:

- only the install's rows the lock allows stay active, the default one marked; every other row, on
  any provider, is set inactive (never deleted);
- every active workspace has the allowed models installed and approved (PRD-223's recorded approval,
  the path PRD-284 uses for Bedrock), its other installs set inactive; a workspace's quarantine stays;
- the orchestrator seat then takes an allowed model through ``check_model_for_agent``.

``seed_system_settings`` reconciles stored settings the lock refuses to the lock's route, with an
audit row, as for Bedrock: the embedding size becomes the declared ``OWN_MODEL_EMBEDDING_DIMENSION``.
The leader stage runs both catalogue syncs. In-memory SQLite over the real ORM tables.
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager

import pytest
from sqlalchemy.orm import sessionmaker

from config import config
from core.llm.model_policy import check_model_for_agent
from core.llm.model_policy_install import current_install_policy
from core.llm.own_server_catalog import sync_own_server_catalog
from core.llm.own_server_lock import sync_locked_own_server_catalog
from core.models.core import Agent, LLMModel, UserApiKey, WorkspaceModel
from core.models.system_settings import SystemSetting
from core.models.workspaces import Workspace
from core.seeds.install_policy_seed import AUDIT_ACTION
from core.seeds.seed_system_settings import seed_system_settings
from core.workspaces.audit import AuditLog
from tests.helpers_prd285_w1_own_server import add_workspace, sqlite_engine

OWN = "own_server"
CHAT = "gpt-oss-20b"
SECOND = "qwen3-32b"
EXTRA = "mistral-small"
EMBEDDER = "nomic-embed-text"
WINDOW = 32_768
ADDRESS = "http://models.internal.example:8000/v1"
LISTED = json.dumps([{"model_id": name, "context_window": WINDOW} for name in (CHAT, SECOND, EXTRA)])
ZERO = {"allowed": 0, "deactivated_models": 0, "workspace_installed": 0, "workspace_deactivated": 0, "approved": 0}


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


@pytest.fixture
def own_lock(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", f"{CHAT},{SECOND}")
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", CHAT)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", SECOND)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", EMBEDDER)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_MODELS", LISTED)
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 768)
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", 24_000)
    return monkeypatch


def _outside_model(db, provider="openai", model_id="gpt-4o"):
    row = LLMModel(provider=provider, serving_provider=provider, model_id=model_id, display_name=model_id,
                   context_window=128_000, max_output_tokens=4_096, status="active")
    db.add(row)
    db.commit()
    return row


def _install(db, workspace_id, row, **fields):
    install = WorkspaceModel(workspace_id=workspace_id, model_id=row.id, is_active=True, **fields)
    db.add(install)
    db.commit()
    return install


def _install_row(db, model_id):
    return db.query(LLMModel).filter(LLMModel.serving_provider == OWN, LLMModel.model_id == model_id,
                                     LLMModel.workspace_id.is_(None)).one()


def _installs(db, workspace_id):
    rows = db.query(WorkspaceModel, LLMModel).join(LLMModel, WorkspaceModel.model_id == LLMModel.id) \
        .filter(WorkspaceModel.workspace_id == workspace_id).all()
    return {model.model_id: (install.is_active, install.approval_status) for install, model in rows}


def _seed_then_lock(db):
    sync_own_server_catalog(db, config.OWN_MODEL_MODELS)
    return sync_locked_own_server_catalog(db, current_install_policy())


# ── the catalogue ───────────────────────────────────────────────────────────


def test_only_the_allowed_install_rows_stay_active(db, own_lock):
    first, second = add_workspace(db, name="First"), add_workspace(db, name="Second")
    outside = _outside_model(db)
    _install(db, first, outside)

    counts = _seed_then_lock(db)

    active = {(m.serving_provider, m.model_id, m.is_default) for m in
              db.query(LLMModel).filter(LLMModel.status == "active").all()}
    assert active == {(OWN, CHAT, True), (OWN, SECOND, False)}
    assert db.get(LLMModel, outside.id).status == "inactive"
    assert _install_row(db, EXTRA).status == "inactive"
    for workspace_id in (first, second):
        installs = _installs(db, workspace_id)
        assert installs[CHAT] == (True, "approved") and installs[SECOND] == (True, "approved")
        assert installs.get(EXTRA, (False, None))[0] is False
    assert _installs(db, first)["gpt-4o"][0] is False
    assert counts["allowed"] == 2 and counts["deactivated_models"] == 2 and counts["approved"] == 4


def test_a_workspaces_quarantine_is_kept(db, own_lock):
    workspace_id = add_workspace(db)
    sync_own_server_catalog(db, config.OWN_MODEL_MODELS)
    db.query(WorkspaceModel).filter(WorkspaceModel.workspace_id == workspace_id,
                                    WorkspaceModel.model_id == _install_row(db, SECOND).id) \
        .update({"approval_status": "quarantined"})
    db.commit()

    sync_locked_own_server_catalog(db, current_install_policy())

    assert _installs(db, workspace_id)[SECOND] == (True, "quarantined")
    assert _installs(db, workspace_id)[CHAT] == (True, "approved")


def test_a_second_run_changes_nothing(db, own_lock):
    add_workspace(db)
    _seed_then_lock(db)
    again = sync_locked_own_server_catalog(db, current_install_policy())
    assert again == {**ZERO, "allowed": 2}


def test_an_allowed_model_with_no_row_is_left_out(db, own_lock, caplog):
    caplog.set_level(logging.WARNING, logger="core.llm.own_server_lock")
    own_lock.setattr(config, "OWN_MODEL_MODELS", json.dumps([{"model_id": CHAT, "context_window": WINDOW}]))
    add_workspace(db)
    counts = _seed_then_lock(db)
    assert counts["allowed"] == 1
    assert SECOND in caplog.text


@pytest.mark.parametrize("provider", ["", "bedrock"])
def test_the_sync_is_a_no_op_under_any_other_lock(db, own_lock, provider):
    own_lock.setattr(config, "ENTERPRISE_LLM_PROVIDER", provider)
    own_lock.setattr(config, "ENTERPRISE_ALLOWED_MODELS", "amazon.nova-lite-v1:0" if provider else "")
    outside = _outside_model(db)
    assert sync_locked_own_server_catalog(db, current_install_policy()) == ZERO
    assert db.get(LLMModel, outside.id).status == "active"


def test_the_leader_stage_runs_both_catalogue_syncs(own_lock):
    from core.llm import bedrock_catalog, own_server_lock
    from core.seeds import leader_stage

    calls = []
    session = object()

    @contextmanager
    def _session():
        yield session

    own_lock.setattr("core.database.database.get_db_session", _session)
    own_lock.setattr(bedrock_catalog, "sync_locked_bedrock_catalog",
                     lambda db, policy, **kw: calls.append(("bedrock", db, policy.provider)))
    own_lock.setattr(own_server_lock, "sync_locked_own_server_catalog",
                     lambda db, policy, **kw: calls.append(("own_server", db, policy.provider)))

    leader_stage._seed_bedrock_catalog()

    assert calls == [("bedrock", session, OWN), ("own_server", session, OWN)]


# ── the orchestrator seat ───────────────────────────────────────────────────


def test_the_orchestrator_seat_takes_an_allowed_model(db, own_lock):
    workspace_id = add_workspace(db)
    _seed_then_lock(db)
    own_lock.setattr("core.llm.manager.get_system_setting", lambda *a, **k: "[]")  # no platform quarantine

    assert check_model_for_agent(db, workspace_id, CHAT, orchestrator_seat=True, provider=OWN) == (True, "allowed")
    assert check_model_for_agent(db, workspace_id, SECOND, orchestrator_seat=True, provider=OWN) == (True, "allowed")
    refused, reason = check_model_for_agent(db, workspace_id, EXTRA, orchestrator_seat=True, provider=OWN)
    assert refused is False and "install model policy" in reason


# ── stored settings ─────────────────────────────────────────────────────────


def _setting(db, category, key):
    return db.query(SystemSetting).filter_by(category=category, key=key).first()


def test_a_fresh_locked_install_seeds_the_locks_route(db, own_lock):
    own_lock.setattr(config, "DEFAULT_WORKSPACE_ID", str(add_workspace(db)))

    seed_system_settings(db)

    assert {(cat, key): _setting(db, cat, key).value for cat, key in [
        ("orchestrator_llm", "provider"), ("orchestrator_llm", "model"), ("system_llm", "provider"),
        ("system_llm", "model"), ("decision_engine", "provider"), ("decision_engine", "model"),
        ("embeddings", "provider"), ("embeddings", "model"), ("embeddings", "dimensions"),
        ("recipe", "empty_completion_fallback_model")]} == {
        ("orchestrator_llm", "provider"): OWN, ("orchestrator_llm", "model"): CHAT,
        ("system_llm", "provider"): OWN, ("system_llm", "model"): SECOND,
        ("decision_engine", "provider"): OWN, ("decision_engine", "model"): SECOND,
        ("embeddings", "provider"): OWN, ("embeddings", "model"): EMBEDDER, ("embeddings", "dimensions"): "768",
        ("recipe", "empty_completion_fallback_model"): "",
    }


def test_stored_settings_the_lock_refuses_are_reconciled_with_an_audit_row(db, own_lock):
    workspace_id = add_workspace(db)
    own_lock.setattr(config, "DEFAULT_WORKSPACE_ID", str(workspace_id))
    own_lock.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    seed_system_settings(db)
    inheriting = Agent(name="Auto", slug="auto-ws1", agent_type="orchestrator", workspace_id=workspace_id,
                       is_system_agent=True, model_config={
                           "provider": "anthropic", "model_id": "claude-haiku-5-5", "source": "platform_default",
                           "platform_route": {"provider": "anthropic", "model_id": "claude-haiku-5-5"}})
    db.add(inheriting)
    db.commit()
    previous_provider = _setting(db, "orchestrator_llm", "provider").value

    own_lock.setattr(config, "ENTERPRISE_LLM_PROVIDER", OWN)
    own_lock.setattr("core.llm.manager.get_system_setting", lambda c, k, d=None: (
        getattr(_setting(db, c, k), "value", None) or d))
    seed_system_settings(db)

    assert (_setting(db, "orchestrator_llm", "provider").value, _setting(db, "orchestrator_llm", "model").value) \
        == (OWN, CHAT)
    assert (_setting(db, "embeddings", "provider").value, _setting(db, "embeddings", "dimensions").value) \
        == (OWN, "768")
    audit = db.query(AuditLog).filter(AuditLog.action == AUDIT_ACTION).one()
    reconciled = {(item["category"], item["key"]): item for item in audit.details["reconciled"]}
    assert reconciled[("orchestrator_llm", "provider")] == {
        "category": "orchestrator_llm", "key": "provider", "previous": previous_provider, "new": OWN}
    assert audit.details["provider"] == OWN
    db.refresh(inheriting)
    assert (inheriting.model_config["provider"], inheriting.model_config["model_id"]) == (OWN, CHAT)

    # A choice the lock allows is kept on the next boot, with no second audit row.
    _setting(db, "orchestrator_llm", "model").value = SECOND
    db.commit()
    seed_system_settings(db)
    assert _setting(db, "orchestrator_llm", "model").value == SECOND
    assert _setting(db, "embeddings", "dimensions").value == "768"
    assert db.query(AuditLog).filter(AuditLog.action == AUDIT_ACTION).count() == 1
