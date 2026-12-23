"""PRD-285 US-203 (§5.11, D-11): ``GET /api/models/where-calls-go``.

One read-only list: the install's own model server (set or not, and its scheme, host and port),
then each model call that chooses its own provider, in a fixed order, with the provider and model
it uses now (read through the caller's own resolver), whether that is your own model server, the
setting a person changes, and whether it runs. Pinned here:

- the shape and the order;
- each caller's provider follows its own setting, and ``on_own_server`` is true only for
  ``own_server``;
- no key, no address path and no workspace key in the answer;
- the route is in the route manifest, has the same permission as ``/api/models/policy``, and no
  ``/api/models/{model_id}`` route is left to take its path.

The settings and keys are faked (``helpers_prd285_w2_call_map``); the route runs through a test
client under ``permitted_context``.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import models_endpoints
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import PERMISSION_MARKER_ATTR
from core.database.database import get_db
from core.llm import call_map
from core.settings_register import entry_for
from tests.helpers_prd285_w1_own_server import permitted_context, sqlite_sessions
from tests.helpers_prd285_w2_call_map import an_install

PATH = "/api/models/where-calls-go"
ORDER = ["orchestrator", "system", "memory_distilling", "decision_engine", "spoken_model", "blog_cover_image",
         "embeddings", "rerank"]
ENTRY_KEYS = {"key", "label", "provider", "provider_label", "model", "on_own_server", "set_by", "setting", "state"}
OWN = "own_server"
MODEL = "gpt-oss-20b"
EMBEDDER = "nomic-embed-text"
ADDRESS = "http://10.0.0.5:8000/v1"
INSTALL_KEY = "install-" + "example"
COHERE_KEY = "cohere-" + "example"
SONNET = "claude-sonnet-5-5"

EVERY_CALLER_SET = {
    ("orchestrator_llm", "provider"): OWN, ("orchestrator_llm", "model"): MODEL,
    ("system_llm", "provider"): "anthropic", ("system_llm", "model"): SONNET,
    ("memory", "distill_provider"): OWN, ("memory", "distill_model"): MODEL,
    ("decision_engine", "provider"): OWN, ("decision_engine", "model"): MODEL,
    ("decision_engine", "classifier_mode"): "shadow",
    ("content_creation", "blog_cover_provider"): "nvidia", ("content_creation", "blog_cover_model"): "some/image",
    ("embeddings", "provider"): OWN, ("embeddings", "model"): EMBEDDER,
}


def _client(workspace_id) -> TestClient:
    app = FastAPI()
    app.include_router(models_endpoints.router)
    sessions = sqlite_sessions()

    def _db():
        db = sessions()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_request_context_hybrid] = lambda: permitted_context(workspace_id)
    return TestClient(app)


@pytest.fixture
def every_caller_set(monkeypatch):
    an_install(monkeypatch, EVERY_CALLER_SET, keyed={"anthropic", "openrouter"})
    monkeypatch.setattr(config, "SPOKEN_MODE_PROVIDER", OWN)
    monkeypatch.setattr(config, "SPOKEN_MODE_MODEL", MODEL)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", INSTALL_KEY)
    monkeypatch.setattr(config, "COHERE_API_KEY", COHERE_KEY)


def _by_key(answer):
    return {entry["key"]: entry for entry in answer["callers"]}


# ── the route ───────────────────────────────────────────────────────────────


def test_the_route_answers_the_shape_in_order(every_caller_set):
    response = _client("ws-1").get(PATH)

    assert response.status_code == 200
    answer = response.json()
    assert set(answer) == {"own_server", "callers"}
    assert answer["own_server"] == {"configured": True, "host": "http://10.0.0.5:8000"}
    assert [entry["key"] for entry in answer["callers"]] == ORDER
    assert all(set(entry) == ENTRY_KEYS for entry in answer["callers"])
    assert all(entry["state"] in {"on", "off", "not_set"} for entry in answer["callers"])
    assert all(entry["label"] and entry["set_by"] for entry in answer["callers"])


def test_each_caller_names_the_setting_that_moves_it_and_the_register_holds_it(every_caller_set):
    """PRD-315 1.4: the page links each line to the card that changes it, by the setting's place in the
    settings register. Only the spoken model has none: the server's configuration alone sets it."""
    answer = _client("ws-1").get(PATH).json()
    named = {key: entry["setting"] for key, entry in _by_key(answer).items()}

    assert named["orchestrator"] == {"category": "orchestrator_llm", "key": "model"}
    assert named["system"] == {"category": "system_llm", "key": "model"}
    assert named["embeddings"] == {"category": "embeddings", "key": "model"}
    assert named["rerank"] == {"category": "embeddings", "key": "rerank_model"}
    assert [key for key, setting in named.items() if setting is None] == ["spoken_model"]
    for setting in filter(None, named.values()):
        entry = entry_for(setting["category"], setting["key"])
        assert entry is not None and entry.section == "models"


def test_no_key_no_address_path_and_no_credential_in_the_answer(every_caller_set, monkeypatch):
    # A workspace's own keys are never read for the list: only the install's settings are.
    monkeypatch.setattr("core.llm.key_resolver.own_key_row", lambda *a, **k: pytest.fail("a workspace key was read"))
    monkeypatch.setattr("core.llm.key_resolver.byok_endpoint", lambda *a, **k: pytest.fail("a workspace key was read"))
    response = _client("ws-1").get(PATH)
    assert response.status_code == 200
    text = response.text

    for secret in (INSTALL_KEY, COHERE_KEY, "anthropic-example", "openrouter-example", ":8000/v1"):
        assert secret not in text


def test_the_route_has_the_same_gate_as_the_policy_route():
    def gates(path):
        (route,) = [r for r in models_endpoints.router.routes if r.path == path]
        return sorted(getattr(d.call, PERMISSION_MARKER_ATTR) for d in route.dependant.dependencies
                      if hasattr(d.call, PERMISSION_MARKER_ATTR))

    assert gates(PATH) == gates("/api/models/policy") == ["agents:read"]


def test_no_model_id_route_takes_the_path():
    paths = [route.path for route in models_endpoints.router.routes]
    assert PATH in paths and "/api/models/{model_id}" not in paths  # PRD-287 US-306 deleted it


def test_the_route_is_in_the_route_manifest():
    manifest = json.loads((Path(__file__).resolve().parents[1] / "reports" / "route-manifest.json").read_text())
    assert {"method": "GET", "path": PATH} in manifest["routes"]
    assert manifest["route_count"] == len(manifest["routes"])


def test_a_failed_read_is_a_plain_500(monkeypatch):
    def broken(**_):
        raise RuntimeError("settings store down: secret-detail")

    monkeypatch.setattr(call_map, "where_calls_go", broken)
    response = _client("ws-1").get(PATH)
    assert response.status_code == 500
    assert response.json() == {"detail": models_endpoints.WHERE_CALLS_GO_UNREADABLE}


# ── each caller follows its own setting ─────────────────────────────────────


def test_each_caller_follows_its_setting(every_caller_set):
    callers = _by_key(call_map.where_calls_go())

    got = {key: (entry["provider"], entry["model"], entry["state"]) for key, entry in callers.items()}
    assert got == {
        "orchestrator": (OWN, MODEL, "on"),
        "system": ("anthropic", SONNET, "on"),
        "memory_distilling": (OWN, MODEL, "on"),
        "decision_engine": (OWN, MODEL, "on"),
        "spoken_model": (OWN, MODEL, "on"),
        "blog_cover_image": ("nvidia", "some/image", "on"),
        "embeddings": (OWN, EMBEDDER, "on"),
        "rerank": ("cohere", "rerank-v3.5", "on"),
    }
    assert callers["orchestrator"]["provider_label"] == "Your own model server"
    assert callers["system"]["provider_label"] == "Anthropic"


def test_on_own_server_is_true_only_for_own_server(every_caller_set):
    callers = call_map.where_calls_go()["callers"]
    assert all(entry["on_own_server"] == (entry["provider"] == OWN) for entry in callers)
    assert {entry["key"] for entry in callers if entry["on_own_server"]} == {
        "orchestrator", "memory_distilling", "decision_engine", "spoken_model", "embeddings"}


def test_the_blog_cover_on_own_server_is_shown_off(monkeypatch):
    an_install(monkeypatch, {("content_creation", "blog_cover_provider"): OWN})
    entry = _by_key(call_map.where_calls_go())["blog_cover_image"]
    assert (entry["provider"], entry["on_own_server"], entry["state"]) == (OWN, True, "off")


def test_the_decision_engine_on_the_system_llm_shows_the_tiers_provider(monkeypatch):
    an_install(monkeypatch, {("decision_engine", "provider"): "llm", ("decision_engine", "tool_rerank_mode"): "live",
                             ("system_llm", "provider"): OWN, ("system_llm", "model"): MODEL})
    entry = _by_key(call_map.where_calls_go())["decision_engine"]
    assert (entry["provider"], entry["model"], entry["on_own_server"], entry["state"]) == (OWN, MODEL, True, "on")


def test_a_tier_with_no_key_shows_where_it_is_moved(monkeypatch):
    # The orchestrator tier on Anthropic with no Anthropic key runs on OpenRouter (vendor_fit's
    # keyless_via_openrouter): the list says so, as the call would go.
    an_install(monkeypatch, {("orchestrator_llm", "provider"): "anthropic", ("orchestrator_llm", "model"): SONNET},
               keyed={"openrouter"})
    entry = _by_key(call_map.where_calls_go())["orchestrator"]
    assert (entry["provider"], entry["state"]) == ("openrouter", "on")


def test_the_spoken_model_switched_off_is_shown_off(monkeypatch):
    an_install(monkeypatch, {})
    monkeypatch.setattr(config, "SPOKEN_MODE_MODEL", "")
    entry = _by_key(call_map.where_calls_go())["spoken_model"]
    assert (entry["provider"], entry["state"]) == (None, "off")


def test_embeddings_switched_off_are_shown_off(monkeypatch):
    an_install(monkeypatch, {("embeddings", "provider"): "disabled"})
    assert _by_key(call_map.where_calls_go())["embeddings"]["state"] == "off"


def test_the_installs_server_never_a_workspaces(monkeypatch):
    an_install(monkeypatch, {})
    assert call_map.own_server_summary() == {"configured": False, "host": None}
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "https://models.internal.example:8443/openai/v1")
    assert call_map.own_server_summary() == {
        "configured": True, "host": "https://models.internal.example:8443"}


def test_the_host_is_always_in_the_answer(monkeypatch):
    # The route answers only a caller who may read the install's settings, so the list never
    # leaves the host out (test_prd285_w2_install_host_shown_to_whom.py covers who gets through).
    an_install(monkeypatch, {})
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    assert call_map.where_calls_go()["own_server"] == {"configured": True, "host": "http://10.0.0.5:8000"}


# ── a caller that cannot be read, or that the model lock refuses ────────────


def test_one_caller_that_cannot_be_read_does_not_hide_the_other_seven(every_caller_set, monkeypatch, caplog):
    def broken():
        raise RuntimeError("settings store down: secret-detail")

    callers = tuple(dataclasses.replace(c, read=broken) if c.key == "system" else c for c in call_map.CALLERS)
    monkeypatch.setattr(call_map, "CALLERS", callers)
    caplog.set_level(logging.ERROR, logger=call_map.__name__)

    response = _client("ws-1").get(PATH)

    assert response.status_code == 200
    by_key = _by_key(response.json())
    assert [entry["key"] for entry in response.json()["callers"]] == ORDER
    assert {k: by_key["system"][k] for k in ("provider", "provider_label", "model", "state", "on_own_server")} == {
        "provider": None, "provider_label": None, "model": None, "state": "unreadable", "on_own_server": False}
    assert all(entry["state"] == "on" for key, entry in by_key.items() if key != "system")
    assert "secret-detail" not in response.text
    assert any(r.exc_info for r in caplog.records if r.name == call_map.__name__)


def test_a_caller_the_install_lock_refuses_reads_as_refused(monkeypatch):
    from core.llm.model_policy_install import DisallowedModelError

    an_install(monkeypatch, {("orchestrator_llm", "provider"): "anthropic", ("orchestrator_llm", "model"): SONNET})

    def locked(**_):
        raise DisallowedModelError("this install's model lock does not allow that model")

    monkeypatch.setattr("core.llm.manager.create_llm_manager", locked)
    assert call_map.manager_route("orchestrator").state == "refused"
    assert _by_key(call_map.where_calls_go())["orchestrator"]["state"] == "refused"


def test_a_manager_built_to_read_a_route_is_overhead_never_customer_work(monkeypatch):
    # PRD-265 D-3: every construction site names a purpose; one built only to read where a call
    # would go spends nothing, so it is never gated or charged as customer work.
    from services.credits.classification import OVERHEAD, call_class

    an_install(monkeypatch, {})
    purposes = []

    def recorded(**kwargs):
        purposes.append(kwargs.get("request_type"))
        raise ValueError("nothing set")

    monkeypatch.setattr("core.llm.manager.create_llm_manager", recorded)
    call_map.manager_route("orchestrator")

    assert purposes == [call_map.ROUTE_READ_PURPOSE]
    assert call_class(call_map.ROUTE_READ_PURPOSE) == OVERHEAD


def test_a_tier_with_nothing_set_still_reads_not_set(monkeypatch):
    an_install(monkeypatch, {})

    def unset(**_):
        raise ValueError("no provider set")

    monkeypatch.setattr("core.llm.manager.create_llm_manager", unset)
    assert call_map.manager_route("orchestrator").state == "not_set"
