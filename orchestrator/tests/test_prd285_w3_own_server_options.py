"""PRD-285 Wave 3 (US-303): System Settings offers your own model server for a tier and for the
decision engine, on any install.

``own_server`` is in the provider options of the tier settings (``core/seeds/llm_tier_settings.py``)
and of the decision engine (``core/seeds/seed_system_settings.py``), the way PRD-284 added
``bedrock``. An install seeded before keeps its rows: the seed rewrites a row's
``validation_rules`` when they differ from the seeded ones, and leaves its value alone.
"""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from config import config
from core.models.core import Agent, LLMModel, WorkspaceModel
from core.models.system_settings import SystemSetting
from core.models.workspaces import Workspace
from core.seeds.llm_tier_settings import tier_route_settings
from core.seeds.seed_system_settings import seed_system_settings
from core.workspaces.audit import AuditLog

OWN_SERVER = "own_server"
# The option lists as PRD-284 left them, before own_server.
OLD_TIER_OPTIONS = ["openrouter", "openai", "anthropic", "google", "azure", "bedrock", "huggingface"]
OLD_DECISION_OPTIONS = ["openrouter", "typesafe", "llm", "bedrock"]


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type, _compiler, **_kw):
    return "JSON"


@compiles(PG_UUID, "sqlite")
def _compile_uuid_sqlite(_type, _compiler, **_kw):
    return "CHAR(36)"


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "before_cursor_execute", retval=True)
    def _strip_pg_casts(conn, cursor, statement, parameters, context, executemany):
        return statement.replace("::jsonb", "").replace("::json", ""), parameters

    for table in (Workspace.__table__, LLMModel.__table__, WorkspaceModel.__table__,
                  SystemSetting.__table__, AuditLog.__table__, Agent.__table__):
        table.create(bind=engine, checkfirst=True)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def unlocked(monkeypatch):
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")


def _row(db, category: str, key: str) -> SystemSetting:
    return db.query(SystemSetting).filter(SystemSetting.category == category, SystemSetting.key == key).one()


@pytest.mark.parametrize("category", ["orchestrator_llm", "system_llm"])
def test_the_tier_provider_options_offer_your_own_model_server(category):
    defaults = {"provider": "openrouter", "model": "some/model"}
    provider = next(s for s in tier_route_settings(category, defaults) if s["key"] == "provider")
    assert OWN_SERVER in provider["validation_rules"]["options"]
    assert "bedrock" in provider["validation_rules"]["options"]


def test_a_fresh_seed_offers_your_own_model_server_for_each_tier_and_the_decision_engine(db_session, unlocked):
    seed_system_settings(db_session)

    for category in ("orchestrator_llm", "system_llm", "decision_engine"):
        assert OWN_SERVER in _row(db_session, category, "provider").validation_rules["options"], category


def test_a_seed_over_rows_with_the_old_lists_gives_the_new_lists_and_keeps_the_values(db_session, unlocked):
    seed_system_settings(db_session)
    old = {"orchestrator_llm": OLD_TIER_OPTIONS, "system_llm": OLD_TIER_OPTIONS, "decision_engine": OLD_DECISION_OPTIONS}
    for category, options in old.items():
        row = _row(db_session, category, "provider")
        row.validation_rules = {"options": list(options)}
        row.value = "openrouter"
    db_session.commit()

    seed_system_settings(db_session)

    for category, options in old.items():
        row = _row(db_session, category, "provider")
        db_session.refresh(row)
        assert set(options) < set(row.validation_rules["options"]), category
        assert OWN_SERVER in row.validation_rules["options"], category
        assert row.value == "openrouter", category
