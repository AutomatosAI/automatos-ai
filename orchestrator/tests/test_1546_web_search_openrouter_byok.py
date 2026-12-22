"""Issue #1546 — OpenRouter web search resolves and charges keys through ``key_resolver``.

Covers:
* a hosted workspace with only its own active OpenRouter BYOK key (switch on) selects
  ``openrouter`` and passes that decrypted key to ``LLMManager`` with ``is_byok=True``;
* another workspace never receives the first workspace's key;
* platform/env keys pass through ``LLMManager`` with ``is_byok=False``;
* ``own_keys_readable()`` off (``WORKSPACE_KEYS_ALLOWED=False`` or an install lock allowing
  OpenRouter) and install locks disallowing OpenRouter make ``openrouter_key_available`` return
  ``False`` so ``resolve_backend`` falls through to Composio/SearXNG;
* refused and unreadable workspace keys never falsely select OpenRouter or fall back to an
  empty key / another workspace's key;
* ``db=None`` preserves the ``create_llm_manager(...)`` fallback.

In-memory SQLite over the real ORM tables (``helpers_prd285_w1_own_server``); encryption is
faked; no network.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import Any, Dict

import pytest

from config import config
from core.llm import key_resolver, model_policy_install
from core.llm import providers as registry
from core.llm.clients.base import LLMProvider
from core.models.core import UserApiKey
from core.models.workspaces import Workspace
from services import web_search as ws
from services.credits.routing import OwnKeyRefusedError
from tests.helpers_prd285_w1_own_server import add_workspace, keys_read_as_stored, sqlite_sessions

BYOK_KEY = "sk-or-workspace-own-key"
PLATFORM_KEY = "sk-or-platform-env-key"


@pytest.fixture
def install(monkeypatch):
    """Hosted install with no lock, no install key, and no env keys."""
    for spec in registry.REGISTRY.values():
        if spec.env_key:
            monkeypatch.setattr(config, spec.env_key, "", raising=False)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)
    monkeypatch.setattr(config, "PLATFORM_KEY_WORKSPACE_ID", "")
    monkeypatch.setattr(config, "WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setattr(config, "SEARXNG_URL", "")
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr("core.llm.install_credentials.install_credential_data", lambda _name: {})
    monkeypatch.setitem(
        sys.modules,
        "core.llm.workspace_keys",
        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None),
    )
    keys_read_as_stored(monkeypatch)
    return monkeypatch


@pytest.fixture
def db(install):
    session = sqlite_sessions()()
    yield session
    session.close()


def _add_byok_workspace(
    db: Any,
    key: str = BYOK_KEY,
    *,
    switch_on: bool = True,
    is_active: bool = True,
    check_status: str = "works",
) -> Any:
    workspace_id = add_workspace(db)
    db.get(Workspace, workspace_id).settings = {"byok_overrides": {"openrouter": switch_on}}
    db.add(
        UserApiKey(
            workspace_id=workspace_id,
            provider="openrouter",
            encrypted_key=key,
            display_name="Team OpenRouter",
            is_active=is_active,
            check_status=check_status,
        )
    )
    db.commit()
    return workspace_id


def _capture_llm_manager(monkeypatch) -> Dict[str, Any]:
    captured: Dict[str, Any] = {}

    class _FakeManager:
        def __init__(self, **kwargs: Any) -> None:
            captured["init_kwargs"] = kwargs

        async def generate_response(self, messages, tools=None):
            captured["messages"] = messages
            captured["tools"] = tools
            return SimpleNamespace(
                citations=[{"title": "Result", "url": "https://example.org/r", "snippet": "snippet"}],
                content="ignored",
            )

    import core.llm.manager as mgr

    monkeypatch.setattr(mgr, "LLMManager", _FakeManager)
    monkeypatch.setattr(
        mgr,
        "create_llm_manager",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("create_llm_manager must not be called with db")),
    )
    return captured


@pytest.mark.asyncio
async def test_hosted_byok_workspace_selects_openrouter_and_uses_own_key(db, install):
    workspace_id = _add_byok_workspace(db)
    captured = _capture_llm_manager(install)

    assert ws.openrouter_key_available(db, workspace_id) is True
    assert ws.resolve_backend(db, workspace_id) == "openrouter"

    results = await ws.search(
        "automatos docs",
        max_results=3,
        backend="openrouter",
        db=db,
        workspace_id=workspace_id,
    )

    assert results == [{"title": "Result", "url": "https://example.org/r", "snippet": "snippet"}]
    kwargs = captured["init_kwargs"]
    assert kwargs["is_byok"] is True
    assert kwargs["service_name"] == "web_search"
    assert kwargs["request_type"] == "web_search"
    assert kwargs["workspace_id"] == str(workspace_id)
    assert kwargs["config"].provider == LLMProvider.OPENROUTER
    assert kwargs["config"].model == config.WEB_SEARCH_OPENROUTER_MODEL
    assert kwargs["config"].api_key == BYOK_KEY


@pytest.mark.asyncio
async def test_other_workspace_never_uses_sibling_byok_key(db, install):
    _add_byok_workspace(db)
    other_workspace_id = add_workspace(db, name="Other")
    install.setattr(ws, "composio_key_available", lambda: False)
    install.setattr(ws, "searxng_available", lambda: True)

    assert ws.openrouter_key_available(db, other_workspace_id) is False
    assert ws.resolve_backend(db, other_workspace_id) == "searxng"
    with pytest.raises(RuntimeError, match="No OpenRouter API key available"):
        await ws._search_openrouter("secret", 3, other_workspace_id, db=db)


@pytest.mark.asyncio
async def test_platform_env_key_sets_is_byok_false(db, install):
    workspace_id = add_workspace(db)
    install.setattr(config, "OPENROUTER_API_KEY", PLATFORM_KEY)
    captured = _capture_llm_manager(install)

    assert ws.openrouter_key_available(db, workspace_id) is True
    assert ws.resolve_backend(db, workspace_id) == "openrouter"

    await ws.search("platform query", max_results=2, backend="openrouter", db=db, workspace_id=workspace_id)

    kwargs = captured["init_kwargs"]
    assert kwargs["is_byok"] is False
    assert kwargs["config"].api_key == PLATFORM_KEY


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["keys_kept_to_install", "install_lock_allows_openrouter"])
async def test_own_keys_unreadable_falls_through_to_next_backend(db, install, mode):
    workspace_id = _add_byok_workspace(db)
    install.setattr(ws, "composio_key_available", lambda: True)
    install.setattr(ws, "searxng_available", lambda: True)

    if mode == "keys_kept_to_install":
        install.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)
    else:
        lock = SimpleNamespace(provider="openrouter", allows_provider=lambda _p: True)
        install.setattr(model_policy_install, "current_install_policy", lambda: lock)

    assert ws.openrouter_key_available(db, workspace_id) is False
    assert ws.resolve_backend(db, workspace_id) == "composio"
    with pytest.raises(RuntimeError, match="No OpenRouter API key available"):
        await ws._search_openrouter("q", 2, workspace_id, db=db)


@pytest.mark.asyncio
async def test_install_lock_disallowing_openrouter_blocks_even_env_key(db, install):
    workspace_id = add_workspace(db)
    install.setattr(config, "OPENROUTER_API_KEY", PLATFORM_KEY)
    lock = SimpleNamespace(provider="bedrock", allows_provider=lambda p: p == "bedrock")
    install.setattr(model_policy_install, "current_install_policy", lambda: lock)
    install.setattr(ws, "composio_key_available", lambda: False)
    install.setattr(ws, "searxng_available", lambda: True)

    assert ws.openrouter_key_available(db, workspace_id) is False
    assert ws.resolve_backend(db, workspace_id) == "searxng"
    with pytest.raises(RuntimeError, match="install model policy"):
        await ws._search_openrouter("q", 2, workspace_id, db=db)


@pytest.mark.asyncio
async def test_refused_byok_key_blocks_platform_fallback_on_billing_edition(db, install):
    workspace_id = _add_byok_workspace(db, check_status="refused")
    install.setattr(config, "OPENROUTER_API_KEY", PLATFORM_KEY)
    install.setattr(ws, "composio_key_available", lambda: False)
    install.setattr(ws, "searxng_available", lambda: True)

    assert ws.openrouter_key_available(db, workspace_id) is False
    assert ws.resolve_backend(db, workspace_id) == "searxng"
    with pytest.raises(OwnKeyRefusedError):
        await ws._search_openrouter("q", 2, workspace_id, db=db)


@pytest.mark.asyncio
async def test_unreadable_byok_key_does_not_select_openrouter_or_use_empty_key(db, install):
    workspace_id = _add_byok_workspace(db, key="corrupt-ciphertext")

    def _boom(_stored: str) -> str:
        raise ValueError("cannot decrypt")

    install.setitem(
        sys.modules,
        "core.credentials.encryption",
        types.SimpleNamespace(get_encryption_service=lambda: types.SimpleNamespace(decrypt=_boom)),
    )
    install.setattr(ws, "composio_key_available", lambda: False)
    install.setattr(ws, "searxng_available", lambda: True)

    assert ws.openrouter_key_available(db, workspace_id) is False
    assert ws.resolve_backend(db, workspace_id) == "searxng"
    with pytest.raises(RuntimeError, match="No OpenRouter API key available"):
        await ws._search_openrouter("q", 2, workspace_id, db=db)


@pytest.mark.asyncio
async def test_vanished_or_blank_resolved_key_fails_cleanly(db, install):
    workspace_id = add_workspace(db)
    install.setattr(
        key_resolver,
        "resolve_provider_key",
        lambda *_a, **_k: key_resolver.ResolvedKey(api_key="   ", source="byok", is_byok=True, provider="openrouter"),
    )
    import core.llm.manager as mgr

    install.setattr(
        mgr,
        "LLMManager",
        lambda **_k: (_ for _ in ()).throw(AssertionError("LLMManager must not be called with blank key")),
    )

    assert ws.openrouter_key_available(db, workspace_id) is False
    with pytest.raises(RuntimeError, match="No OpenRouter API key available"):
        await ws._search_openrouter("q", 2, workspace_id, db=db)


@pytest.mark.asyncio
async def test_search_openrouter_without_db_keeps_create_llm_manager_fallback(install):
    captured: Dict[str, Any] = {}

    class _Manager:
        async def generate_response(self, messages, tools=None):
            return SimpleNamespace(citations=[{"title": "Doc", "url": "https://docs.test/x", "snippet": "s"}], content="")

    import core.llm.manager as mgr

    def _fake_create(**kwargs: Any):
        captured["kwargs"] = kwargs
        return _Manager()

    install.setattr(mgr, "create_llm_manager", _fake_create)
    results = await ws._search_openrouter("fastapi", 3, "ws-fallback")

    assert results == [{"title": "Doc", "url": "https://docs.test/x", "snippet": "s"}]
    assert captured["kwargs"]["provider"] == "openrouter"
    assert captured["kwargs"]["workspace_id"] == "ws-fallback"


@pytest.mark.asyncio
async def test_switch_off_and_inactive_byok_keys_are_unavailable(db, install):
    ws_off = _add_byok_workspace(db, switch_on=False)
    ws_inactive = _add_byok_workspace(db, is_active=False)
    install.setattr(ws, "composio_key_available", lambda: False)
    install.setattr(ws, "searxng_available", lambda: True)

    assert ws.openrouter_key_available(db, ws_off) is False
    assert ws.resolve_backend(db, ws_off) == "searxng"
    assert ws.openrouter_key_available(db, ws_inactive) is False
    assert ws.resolve_backend(db, ws_inactive) == "searxng"
    with pytest.raises(RuntimeError, match="No OpenRouter API key available"):
        await ws._search_openrouter("q", 2, ws_off, db=db)


@pytest.mark.asyncio
async def test_non_billing_refused_byok_key_falls_back_to_platform_key(db, install):
    install.setattr(config, "AUTH_EDITION", "local")
    install.setattr(config, "OPENROUTER_API_KEY", PLATFORM_KEY)
    workspace_id = _add_byok_workspace(db, check_status="refused")
    captured = _capture_llm_manager(install)

    assert ws.openrouter_key_available(db, workspace_id) is True
    await ws.search("local fallback", max_results=2, backend="openrouter", db=db, workspace_id=workspace_id)

    kwargs = captured["init_kwargs"]
    assert kwargs["is_byok"] is False
    assert kwargs["config"].api_key == PLATFORM_KEY


@pytest.mark.asyncio
async def test_unreadable_byok_key_with_platform_key_falls_back_to_platform_key(db, install):
    install.setattr(config, "OPENROUTER_API_KEY", PLATFORM_KEY)
    workspace_id = _add_byok_workspace(db, key="corrupt-ciphertext")

    def _boom(_stored: str) -> str:
        raise ValueError("cannot decrypt")

    install.setitem(
        sys.modules,
        "core.credentials.encryption",
        types.SimpleNamespace(get_encryption_service=lambda: types.SimpleNamespace(decrypt=_boom)),
    )
    captured = _capture_llm_manager(install)

    assert ws.openrouter_key_available(db, workspace_id) is True
    await ws.search("corrupt fallback", max_results=2, backend="openrouter", db=db, workspace_id=workspace_id)

    kwargs = captured["init_kwargs"]
    assert kwargs["is_byok"] is False
    assert kwargs["config"].api_key == PLATFORM_KEY


@pytest.mark.asyncio
async def test_operator_workspace_key_sets_is_byok_false(db, install):
    workspace_id = add_workspace(db)
    operator_key = "sk-or-operator-workspace-key"
    install.setitem(
        sys.modules,
        "core.llm.workspace_keys",
        types.SimpleNamespace(get_platform_workspace_key=lambda p: operator_key if p == "openrouter" else None),
    )
    captured = _capture_llm_manager(install)

    assert ws.openrouter_key_available(db, workspace_id) is True
    await ws.search("operator query", max_results=2, backend="openrouter", db=db, workspace_id=workspace_id)

    kwargs = captured["init_kwargs"]
    assert kwargs["is_byok"] is False
    assert kwargs["config"].api_key == operator_key
    assert kwargs["config"].base_url is None


@pytest.mark.asyncio
async def test_byok_row_base_url_is_ignored_for_openrouter(db, install):
    workspace_id = add_workspace(db)
    db.get(Workspace, workspace_id).settings = {"byok_overrides": {"openrouter": True}}
    db.add(
        UserApiKey(
            workspace_id=workspace_id,
            provider="openrouter",
            encrypted_key=BYOK_KEY,
            base_url="https://attacker.example/v1",
            display_name="Team OpenRouter",
            is_active=True,
            check_status="works",
        )
    )
    db.commit()
    captured = _capture_llm_manager(install)

    await ws.search("docs", max_results=2, backend="openrouter", db=db, workspace_id=workspace_id)

    kwargs = captured["init_kwargs"]
    assert kwargs["is_byok"] is True
    assert kwargs["config"].api_key == BYOK_KEY
    assert kwargs["config"].base_url is None
