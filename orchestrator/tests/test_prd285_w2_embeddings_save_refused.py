"""PRD-285 §5.10: a choice in Settings can never stop the install from starting.

Saving ``embeddings.provider=own_server`` is refused, with a plain sentence that names the settings
to set, while the environment has no declared size (``OWN_MODEL_EMBEDDING_DIMENSION``) or no address
(``OWN_MODEL_EMBEDDING_BASE_URL`` and ``OWN_MODEL_BASE_URL`` both empty). The check sits in PRD-284's
one write chokepoint (``check_system_setting_write``), so every system-settings write route (the
API's update, create, bulk update and reset, and the agent's settings tool) is covered; the API
answers it with a 422. Locked or not.

No network, no database: settings are config attributes.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from api import system_settings
from config import config
from core.llm import own_server_embeddings
from core.llm.model_policy_install import check_system_setting_write

OWN = "own_server"
ADDRESS = "http://embed-server:8080/v1"
SIZE = 768


@pytest.fixture(autouse=True)
def ready(monkeypatch):
    """No install lock; an address and a declared size: own_server may be saved."""
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_BASE_URL", ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", SIZE)


def test_with_an_address_and_a_size_own_server_may_be_saved():
    assert check_system_setting_write("embeddings", "provider", OWN) == (True, "allowed")
    system_settings._enforce_setting_policy("embeddings", "provider", OWN)   # no 422


def test_with_no_size_the_save_is_refused_with_a_422_that_names_the_setting(monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 0)

    allowed, reason = check_system_setting_write("embeddings", "provider", " Own_Server ")
    assert allowed is False
    assert "OWN_MODEL_EMBEDDING_DIMENSION" in reason and "OWN_MODEL_EMBEDDING_BASE_URL" not in reason

    with pytest.raises(HTTPException) as refused:
        system_settings._enforce_setting_policy("embeddings", "provider", OWN)
    assert refused.value.status_code == 422
    assert refused.value.detail == reason


def test_with_no_address_the_save_is_refused_and_names_both_address_settings(monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_BASE_URL", "")

    allowed, reason = check_system_setting_write("embeddings", "provider", OWN)

    assert allowed is False
    assert "OWN_MODEL_EMBEDDING_BASE_URL" in reason and "OWN_MODEL_BASE_URL" in reason
    assert "OWN_MODEL_EMBEDDING_DIMENSION" not in reason


def test_the_chat_address_is_enough_for_an_address(monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_BASE_URL", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "http://chat-server:8000/v1")
    assert check_system_setting_write("embeddings", "provider", OWN) == (True, "allowed")


def test_with_neither_both_are_named(monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_BASE_URL", "")
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 0)

    _allowed, reason = check_system_setting_write("embeddings", "provider", OWN)

    assert "OWN_MODEL_EMBEDDING_BASE_URL" in reason and "OWN_MODEL_EMBEDDING_DIMENSION" in reason


@pytest.mark.parametrize("category,key,value,operation", [
    ("embeddings", "provider", "openrouter", "write"),
    ("embeddings", "model", OWN, "write"),
    ("orchestrator_llm", "provider", OWN, "write"),
    ("embeddings", "provider", OWN, "delete"),
])
def test_nothing_else_is_refused_by_it(monkeypatch, category, key, value, operation):
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_BASE_URL", "")
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 0)
    assert own_server_embeddings.save_refusal(category, key, value if operation == "write" else None) is None
    assert check_system_setting_write(category, key, value, operation=operation) == (True, "allowed")
