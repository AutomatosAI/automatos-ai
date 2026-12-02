"""The BYOK gate under an install-wide model lock fires (PRD-284 US-302, PRD-285 §5.9).

``_active_install_model_policy`` used to return the policy only when it had a ``locked`` attribute,
which ``InstallModelPolicy`` does not have: ``current_install_policy()`` returns a policy only under
a lock, and None otherwise. So ``PUT /api/workspaces/current/byok-preferences`` never refused
switching on a workspace's "use my own key" override. These tests set the lock in ``config``, as an
install does, and do not stand in for the policy lookup: switching an override on is refused under
a Bedrock lock and under a lock on the install's own model server, with the sentence the route
already had; switching one off is never refused; an unlocked install is unchanged.
"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from api.workspaces import save_byok_preferences
from config import config

LOCKS = {
    "bedrock": ("amazon.nova-lite-v1:0", "amazon.titan-embed-text-v2:0"),
    "own_server": ("llama-3.3-70b-instruct", "nomic-embed-text"),
}


class _FakeQuery:
    def __init__(self, workspace):
        self._workspace = workspace

    def get(self, workspace_id):
        return self._workspace if workspace_id == self._workspace.id else None


class _FakeDB:
    def __init__(self, workspace):
        self._workspace = workspace
        self.commits = 0

    def query(self, _model):
        return _FakeQuery(self._workspace)

    def commit(self):
        self.commits += 1


def _lock(monkeypatch, provider: str) -> None:
    model, embedding = LOCKS[provider] if provider else ("", "")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", model)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", embedding)


def _save(overrides: dict, stored: dict):
    workspace = SimpleNamespace(id=uuid4(), settings={"byok_overrides": dict(stored)})
    db = _FakeDB(workspace)
    ctx = SimpleNamespace(workspace_id=workspace.id)
    return save_byok_preferences(payload={"byok_overrides": overrides}, ctx=ctx, db=db), db, workspace


@pytest.fixture(autouse=True)
def _no_orm_flag(monkeypatch):
    monkeypatch.setattr("sqlalchemy.orm.attributes.flag_modified", lambda *_a, **_k: None)


@pytest.mark.parametrize("provider", ["bedrock", "own_server"])
@pytest.mark.parametrize("override", ["openrouter", "bedrock", "own_server"])
def test_switching_an_override_on_is_refused_under_either_lock(monkeypatch, provider, override):
    _lock(monkeypatch, provider)
    workspace = SimpleNamespace(id=uuid4(), settings={"byok_overrides": {}})
    db = _FakeDB(workspace)

    with pytest.raises(HTTPException) as refused:
        save_byok_preferences(payload={"byok_overrides": {override: True}},
                              ctx=SimpleNamespace(workspace_id=workspace.id), db=db)

    assert refused.value.status_code == 422
    assert refused.value.detail == (
        f"BYOK override for provider '{override}' cannot be enabled while this install's "
        f"model policy is locked to '{provider}'."
    )
    assert db.commits == 0
    assert workspace.settings == {"byok_overrides": {}}


@pytest.mark.parametrize("provider", ["bedrock", "own_server"])
def test_a_stale_override_can_be_switched_off_under_either_lock(monkeypatch, provider):
    _lock(monkeypatch, provider)
    stored = {"openrouter": True, provider: True}

    result, db, _workspace = _save({provider: False}, stored)

    assert result == {"status": "saved", "byok_overrides": {"openrouter": True, provider: False}}
    assert db.commits == 1

    result, db, _workspace = _save({"openrouter": False, provider: False}, stored)
    assert result == {"status": "saved", "byok_overrides": {"openrouter": False, provider: False}}


def test_an_unlocked_install_switches_overrides_on_as_before(monkeypatch):
    _lock(monkeypatch, "")

    result, db, _workspace = _save({"openrouter": True, "own_server": True}, {})

    assert result == {"status": "saved", "byok_overrides": {"openrouter": True, "own_server": True}}
    assert db.commits == 1
