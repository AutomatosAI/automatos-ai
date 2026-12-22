"""PRD-289 Wave 1 (US-108): ``GET /api/workspaces/current`` says whether rooms are on.

The web app reads that payload at start-up. It shows its Rooms menu item and the ``/rooms`` page only
when ``rooms`` is true, because every ``/api/rooms`` route answers 404 while ``ROOMS_ENABLED`` is off
(``api/rooms_common.rooms_enabled``). The field is ``config.ROOMS_ENABLED`` as it is, in every edition.
"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from api.workspaces import get_current_workspace
from config import config


def _payload(monkeypatch: pytest.MonkeyPatch, edition: str) -> dict:
    workspace_id = uuid4()
    workspace = SimpleNamespace(
        id=workspace_id,
        name="Rooms test",
        slug="rooms-test",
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
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    monkeypatch.setattr("api.workspaces.ai_providers_or_none", lambda _db, _wid: None)
    monkeypatch.setattr("modules.voice.live_settings.voice_live_state", lambda _ws: {"available": True, "enabled": False})
    return get_current_workspace(ctx=ctx, db=_FakeDB())


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
def test_rooms_is_false_while_the_switch_is_off(monkeypatch, edition):
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)

    assert _payload(monkeypatch, edition)["rooms"] is False


@pytest.mark.parametrize("edition", ["local", "saas", "enterprise"])
def test_rooms_is_true_while_the_switch_is_on(monkeypatch, edition):
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)

    assert _payload(monkeypatch, edition)["rooms"] is True
