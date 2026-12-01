"""PRD-284 Wave 3 (US-301) — enterprise exposure identity and workspace defaults.

Proves that:
* ``EditionCapabilities.exposure_profile`` distinguishes ``plan`` (saas),
  ``local`` (local), and ``enterprise`` (enterprise).
* ``exposure_for_enterprise_edition`` returns honest enterprise identity
  (``plan="enterprise"``, ``display_name="Enterprise edition"``, null pricing,
  unrestricted nav, and deepest marketplace depth).
* ``GET /api/workspaces/current`` branches on ``editions.current().exposure_profile``
  so an enterprise install never reports ``"local"`` / ``"Local edition"``.
* ``seed_default_workspace`` seeds ``"Default workspace"`` (never
  ``"Local Workspace"``).
"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from fastapi import HTTPException
import pytest

from api.workspaces import _exposure_for_workspace, get_current_workspace, save_byok_preferences
from config import config
from core import editions
from core.seeds.seed_default_workspace import (
    DEFAULT_WORKSPACE_NAME,
    ensure_default_workspace,
)
from services.plan_tiers import (
    ENTERPRISE_EDITION_DISPLAY_NAME,
    ENTERPRISE_EDITION_PLAN,
    LOCAL_EDITION_PLAN,
    _tiers,
    exposure_for_enterprise_edition,
    exposure_for_plan,
)


def test_edition_capabilities_exposure_profile_values():
    assert editions.capabilities_for("local").exposure_profile == editions.EXPOSURE_LOCAL
    assert editions.capabilities_for("saas").exposure_profile == editions.EXPOSURE_PLAN
    assert editions.capabilities_for("enterprise").exposure_profile == editions.EXPOSURE_ENTERPRISE


def test_exposure_for_enterprise_edition_is_unrestricted_with_null_pricing():
    exp = exposure_for_enterprise_edition()
    deepest = max(int(t.get("marketplace_depth", 1) or 1) for t in _tiers().values() if isinstance(t, dict))

    assert exp["plan"] == ENTERPRISE_EDITION_PLAN == "enterprise"
    assert exp["display_name"] == ENTERPRISE_EDITION_DISPLAY_NAME == "Enterprise edition"
    assert exp["display_price_usd"] is None
    assert exp["price_label"] is None
    assert exp["nav"] == {"analytics": True, "team": True}
    assert exp["marketplace_depth"] == deepest
    assert exp["marketplace_depth"] >= exposure_for_plan("business")["marketplace_depth"]


def test_exposure_for_enterprise_edition_never_leaks_pricing_or_restricted_nav():
    custom_tiers = {
        "basic": {"display_name": "Own keys", "marketplace_depth": 2, "families": {"nl2sql": False, "team": False}},
        "business": {"display_name": "Business", "marketplace_depth": 4, "families": {"nl2sql": True, "team": True}},
        "enterprise": {
            "display_name": "Enterprise",
            "display_price_usd": 999,
            "marketplace_depth": 1,
            "families": {"nl2sql": False, "team": False},
        },
    }
    exp = exposure_for_enterprise_edition(tiers=custom_tiers)

    assert exp["plan"] == "enterprise"
    assert exp["display_name"] == "Enterprise edition"
    assert exp["display_price_usd"] is None
    assert exp["price_label"] is None
    assert exp["nav"] == {"analytics": True, "team": True}
    assert exp["marketplace_depth"] == 4


def test_exposure_for_workspace_branches_by_edition_capability(monkeypatch):
    ws = SimpleNamespace(plan=None)

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    ent = _exposure_for_workspace(ws)
    assert ent["plan"] == "enterprise"
    assert ent["display_name"] == "Enterprise edition"
    assert ent["display_price_usd"] is None
    assert ent["price_label"] is None
    assert ent["nav"] == {"analytics": True, "team": True}

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    loc = _exposure_for_workspace(ws)
    assert loc["plan"] == LOCAL_EDITION_PLAN
    assert loc["display_name"] == "Local edition"

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    saas_default = _exposure_for_workspace(ws)
    assert saas_default["plan"] == "basic"
    saas_biz = _exposure_for_workspace(SimpleNamespace(plan="business"))
    assert saas_biz["plan"] == "business"
    assert saas_biz["display_name"] == "Business"


def test_get_current_workspace_returns_enterprise_exposure(monkeypatch):
    workspace_id = uuid4()
    workspace = SimpleNamespace(
        id=workspace_id,
        name=DEFAULT_WORKSPACE_NAME,
        slug="default",
        plan=None,
        plan_limits={},
        webhook_key="wh_test_key",
        settings={},
        onboarding={"stage": "completed", "stages": {}, "segment": {}},
    )

    class _FakeQuery:
        def get(self, wid):
            return workspace if wid == workspace_id else None

    class _FakeDB:
        def query(self, _model):
            return _FakeQuery()

        def commit(self):
            return None

    ctx = SimpleNamespace(
        workspace_id=workspace_id,
        auth_type="session",
        user=SimpleNamespace(system_role="super_admin"),
    )

    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    monkeypatch.setattr("api.workspaces.ai_providers_or_none", lambda _db, _wid: None)
    monkeypatch.setattr("modules.voice.live_settings.voice_live_state", lambda _ws: {"available": True, "enabled": False})

    payload = get_current_workspace(ctx=ctx, db=_FakeDB())

    assert payload["name"] == "Default workspace"
    assert payload["exposure"]["plan"] == "enterprise"
    assert payload["exposure"]["display_name"] == "Enterprise edition"
    assert payload["exposure"]["display_price_usd"] is None
    assert payload["exposure"]["price_label"] is None
    assert payload["exposure"]["nav"] == {"analytics": True, "team": True}


def test_ensure_default_workspace_uses_honest_enterprise_default_name():
    assert DEFAULT_WORKSPACE_NAME == "Default workspace"

    recorded = {}

    class _FakeDB:
        def execute(self, _stmt, params):
            recorded.update(params)
            return SimpleNamespace(rowcount=1)

    wid = uuid4()
    assert ensure_default_workspace(_FakeDB(), wid) == "created"
    assert recorded["id"] == str(wid)
    assert recorded["name"] == "Default workspace"


@pytest.mark.parametrize("edition_name,expected_profile", [
    ("local", "local"),
    ("saas", "plan"),
    ("enterprise", "enterprise"),
])
def test_current_capabilities_reflect_exposure_profile(monkeypatch, edition_name, expected_profile):
    monkeypatch.setattr(config, "AUTH_EDITION", edition_name)
    assert editions.current().exposure_profile == expected_profile


def test_save_byok_preferences_enforces_install_lock_and_allows_disabling(monkeypatch):
    workspace_id = uuid4()
    workspace = SimpleNamespace(
        id=workspace_id,
        settings={"byok_overrides": {"openrouter": True}},
    )
    committed = {"count": 0}

    class _FakeQuery:
        def get(self, wid):
            return workspace if wid == workspace_id else None

    class _FakeDB:
        def query(self, _model):
            return _FakeQuery()

        def commit(self):
            committed["count"] += 1

    ctx = SimpleNamespace(workspace_id=workspace_id)
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "api.workspaces._active_install_model_policy",
        lambda: SimpleNamespace(locked=True, provider="bedrock"),
    )

    with pytest.raises(HTTPException) as exc_other:
        save_byok_preferences(payload={"byok_overrides": {"openrouter": True}}, ctx=ctx, db=_FakeDB())
    assert exc_other.value.status_code == 422

    with pytest.raises(HTTPException) as exc_bedrock:
        save_byok_preferences(payload={"byok_overrides": {"bedrock": True}}, ctx=ctx, db=_FakeDB())
    assert exc_bedrock.value.status_code == 422
    assert committed["count"] == 0

    # Disabling a stale override remains permitted under an active install lock.
    result = save_byok_preferences(payload={"byok_overrides": {"openrouter": False}}, ctx=ctx, db=_FakeDB())
    assert result == {"status": "saved", "byok_overrides": {"openrouter": False}}
    assert committed["count"] == 1


def test_save_byok_preferences_permits_enabling_when_unlocked(monkeypatch):
    workspace_id = uuid4()
    workspace = SimpleNamespace(id=workspace_id, settings={})

    class _FakeQuery:
        def get(self, wid):
            return workspace if wid == workspace_id else None

    class _FakeDB:
        def query(self, _model):
            return _FakeQuery()

        def commit(self):
            return None

    ctx = SimpleNamespace(workspace_id=workspace_id)
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda *_a, **_k: None)
    monkeypatch.setattr("api.workspaces._active_install_model_policy", lambda: None)

    result = save_byok_preferences(payload={"byok_overrides": {"openrouter": True}}, ctx=ctx, db=_FakeDB())
    assert result == {"status": "saved", "byok_overrides": {"openrouter": True}}
