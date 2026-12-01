"""PRD-285 US-104 (§5.5 rule 4): a model must leave a turn room to read.

``own_server_models.size_refusal`` judged only that the most a model may write is less than its
window. A 16K model writing 4,096 passed, and left 11,469 tokens (after the margin) for a prompt, its
tools and the conversation. Now the room it leaves to read (window - most it may write -
``CONTEXT_FIT_MARGIN`` of the window) must be at least ``OWN_MODEL_MIN_INPUT_TOKENS`` (by default
``config.OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT``, 24,000: what a turn was measured to need, plus a fifth),
and the sentence gives both numbers. Adding, changing and seeding all ask it. The numbers here are
read from that default, so a change to it needs no change here.
"""
from __future__ import annotations

import json
import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.llm_marketplace as mp
import api.own_server_models as osm
from config import OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT, config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.llm import own_server_models as own
from core.llm.fit_settings import FitSettingRefused
from core.llm.own_server_catalog import sync_own_server_catalog
from core.models.core import LLMModel
from tests.helpers_prd285_w1_own_server import (
    OWN,
    add_workspace,
    add_workspace_model,
    forget_every_check,
    keys_read_as_stored,
    permitted_context,
    sqlite_sessions,
)

MODELS = "/api/marketplace/llm/own-server/models"
MODEL = "gpt-oss-20b"
SHARE = 0.05
SMALLEST = OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT
NEEDED = f"{SMALLEST:,}"
# A model at the edge: twice the smallest turn read, writing what leaves exactly the smallest turn.
EDGE_WINDOW = 2 * SMALLEST
EDGE_OUTPUT = EDGE_WINDOW - int(EDGE_WINDOW * SHARE) - SMALLEST


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", SHARE)
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", SMALLEST)


# ── the rule ───────────────────────────────────────────────────────────────


def test_a_model_that_leaves_enough_room_is_accepted():
    assert own.size_refusal(32_768, 4_096) is None     # leaves 27,034
    assert own.size_refusal(131_072, 4_096) is None
    assert own.size_refusal(EDGE_WINDOW, EDGE_OUTPUT) is None  # leaves exactly the smallest turn


def test_a_model_that_leaves_too_little_room_is_refused_with_both_numbers():
    refusal = own.size_refusal(16_384, 4_096)          # 16,384 - 4,096 - 819 = 11,469
    assert refusal is not None
    assert "11,469" in refusal and NEEDED in refusal
    assert own.size_refusal(EDGE_WINDOW, EDGE_OUTPUT + 1) is not None  # one token short


def test_output_equal_to_the_window_is_still_refused_with_both_sentences():
    refusal = own.size_refusal(32_768, 32_768)
    assert refusal is not None
    assert "must be less than its context window" in refusal
    assert "leaves 0 tokens" in refusal and NEEDED in refusal


def test_the_smallest_size_is_a_setting(monkeypatch):
    assert own.size_refusal(16_384, 4_096) is not None
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", 8_000)
    assert own.size_refusal(16_384, 4_096) is None


@pytest.mark.parametrize("name, value", [
    ("OWN_MODEL_MIN_INPUT_TOKENS", 0), ("OWN_MODEL_MIN_INPUT_TOKENS", -5),
    ("CONTEXT_FIT_MARGIN", 0.5), ("CONTEXT_FIT_MARGIN", -0.1),
])
def test_an_out_of_range_setting_is_refused_when_read(monkeypatch, name, value):
    monkeypatch.setattr(config, name, value)
    with pytest.raises(FitSettingRefused, match=name):
        own.size_refusal(32_768, 4_096)


# ── adding, changing and seeding ask it ────────────────────────────────────


@pytest.fixture
def sessions(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    for module in (mp, osm):
        monkeypatch.setattr(module, "_get_available_providers", lambda _db, _ws: {OWN})
    return sqlite_sessions()


@pytest.fixture
def db(sessions):
    session = sessions()
    yield session
    session.close()


def _client(sessions, workspace_id) -> TestClient:
    app = FastAPI()
    app.include_router(osm.router)

    def _db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(workspace_id)
    return TestClient(app)


def _own_rows(db):
    db.expire_all()
    return db.query(LLMModel).filter(LLMModel.serving_provider == OWN).all()


def test_adding_a_model_that_leaves_too_little_room_is_refused_with_both_numbers(sessions, db):
    workspace = add_workspace(db, own_server=True)
    answer = _client(sessions, workspace).post(MODELS, json={"model_id": MODEL, "context_window": 16_384})
    assert answer.status_code == 422, answer.text
    assert answer.json()["detail"] == own.size_refusal(16_384, 4_096)   # the default output: a quarter, 4,096
    assert "11,469" in answer.json()["detail"] and NEEDED in answer.json()["detail"]
    assert _own_rows(db) == []


def test_changing_a_model_to_too_little_room_is_refused_and_nothing_changes(sessions, db):
    workspace = add_workspace(db, own_server=True)
    row = add_workspace_model(db, workspace, MODEL, window=32_768)
    one_short = 32_768 - int(32_768 * SHARE) - SMALLEST + 1             # leaves one token less than a turn needs
    answer = _client(sessions, workspace).patch(f"{MODELS}/{row.id}", json={"max_output_tokens": one_short})
    assert answer.status_code == 422, answer.text
    assert NEEDED in answer.json()["detail"]
    assert f"{SMALLEST - 1:,}" in answer.json()["detail"]
    assert _own_rows(db)[0].max_output_tokens == 4_096


def test_the_installs_list_skips_a_model_that_leaves_too_little_room(db, caplog):
    raw = json.dumps([{"model_id": "small-one", "context_window": 16_384},
                      {"model_id": "big-one", "context_window": 65_536}])
    with caplog.at_level(logging.WARNING, logger="core.llm.own_server_catalog"):
        counts = sync_own_server_catalog(db, raw)
    assert {row.model_id for row in _own_rows(db)} == {"big-one"}
    assert counts["skipped"] == 1
    assert "11,469" in caplog.text and NEEDED in caplog.text
