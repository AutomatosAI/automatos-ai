"""PRD-285 Wave 1: six gaps closed around your own model server.

1. **Vision follows the row.** The attachment resolver decided by the model's name; for a call to your
   own server the row for that server's model now says whether it reads images, both ways.
2. **Switching an agent's model with a provider** reads the route row the workspace may give an agent
   (``route_for_workspace``): on your own server, the row for the server that serves the workspace.
   A switch by name alone is left as it was.
3. **The chat's recovery guard** (a tool-loop call failed; compact, retry once) passed the tools where
   the model's name goes and no session, so it sized every retry as an unknown 128K model. It is
   sized as the turn's first call now, and its fit is noted for the reply.
4. **A seeded model that fails the size check** leaves no active row (pinned).
5. **A size setting out of range** (``CONTEXT_FIT_MARGIN``, ``OWN_MODEL_MIN_INPUT_TOKENS``) refuses the
   start, before the seeds; each is still refused where it is read.
6. **"Too large" gives the size the guard used**: the manager's route (its workspace's server) names
   the row, not the usage scope.

The catalogue is an in-memory SQLite database (``helpers_prd285_w1_own_server``); a model server is an
httpx mock transport behind the real SDK. No network.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
from pathlib import Path
from types import SimpleNamespace as NS
from uuid import uuid4

import httpx
import openai
import pytest
from fastapi import HTTPException

import core.database.database as database
from config import OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT, config
from core import context_guard as cg
from core.llm import own_server_models as own
from core.llm.clients import openai_compatible_client as oc
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.fit_settings import FitSettingRefused, verify_fit_settings
from core.llm.manager import LLMManager
from core.llm.own_server_catalog import sync_own_server_catalog
from core.llm.own_server_vision import vision_on_own_server
from core.llm.model_size import route_of
from core.llm.providers import NO_KEY_PLACEHOLDER
from core.llm.request_fit import TOOLS_LEFT_OUT_NOTICE
from core.models.core import LLMModel, WorkspaceModel
from modules.attachments.resolver import AttachmentResolver, VisionNotSupportedError
from modules.attachments.store import MediaType
from tests.helpers_prd285_w1_own_server import (
    INSTALL_ADDRESS,
    SAVED,
    add_agent,
    add_install_model,
    add_priced_model,
    add_workspace,
    add_workspace_model,
    forget_every_check,
    keys_read_as_stored,
    sqlite_sessions,
)

ORCHESTRATOR = Path(__file__).resolve().parents[1]
MODEL = "qwen3-32b"
SMALL = 32_767


@pytest.fixture
def sessions(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT)
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", INSTALL_ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", None)
    monkeypatch.setattr(config, "LLM_FAILOVER_MODEL", "")
    keys_read_as_stored(monkeypatch)
    forget_every_check(monkeypatch)
    monkeypatch.setattr(cg, "_context_windows", type(cg._context_windows)())
    factory = sqlite_sessions()
    monkeypatch.setattr(own, "_open_session", factory)
    monkeypatch.setattr(database, "SessionLocal", factory)
    return factory


@pytest.fixture
def db(sessions):
    session = sessions()
    yield session
    session.close()


def _manager(model=MODEL, provider=LLMProvider.OWN_SERVER, **fields) -> LLMManager:
    workspace_id = fields.pop("workspace_id", None)
    return LLMManager(config=LLMConfig(provider=provider, model=model, api_key=NO_KEY_PLACEHOLDER, max_tokens=4_096,
                                       **fields), workspace_id=workspace_id)


def _row(db, model_id):
    return db.query(LLMModel).filter(LLMModel.model_id == model_id).one()


# ── 1. vision follows the row for the call's route ─────────────────────────


class _OneImage:
    """An attachment store holding one image."""

    def __init__(self):
        self.ref = NS(attachment_id=uuid4(), workspace_id=uuid4(), media_type=MediaType.IMAGE, mime="image/png",
                      filename="photo.png", size_bytes=10, s3_key="k")

    async def get(self, attachment_id, workspace_id):
        return self.ref

    async def open(self, attachment_id, workspace_id):
        return b"not read"


def _resolve(db, model_id, manager):
    store = _OneImage()
    resolver = AttachmentResolver(store=store, db_session=db)

    async def _image(_ref, _workspace):
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}

    resolver._resolve_image = _image
    return asyncio.run(resolver.resolve(attachment_ids=[store.ref.attachment_id], workspace_id=uuid4(),
                                        model_id=model_id, llm_manager=manager))


def test_a_model_on_your_own_server_whose_row_reads_images_is_sent_them(db):
    add_install_model(db, MODEL, window=SMALL)
    _row(db, MODEL).supports_vision = True
    db.commit()

    parts, failures = _resolve(db, MODEL, _manager())  # by its name alone it would be refused

    assert [part["type"] for part in parts] == ["image_url"] and failures == []


def test_a_model_on_your_own_server_whose_row_reads_no_images_is_refused_them(db):
    add_install_model(db, "llava-13b", window=SMALL)  # supports_vision False; by its name it reads images

    with pytest.raises(VisionNotSupportedError):
        _resolve(db, "llava-13b", _manager("llava-13b"))


def test_another_providers_vision_is_decided_by_name_as_before(db):
    add_priced_model(db, "llava-13b", provider="openrouter")  # its row says nothing about vision
    manager = _manager("llava-13b", provider=LLMProvider.OPENROUTER)

    assert vision_on_own_server(db, route_of(manager)) is None
    parts, _failures = _resolve(db, "llava-13b", manager)
    assert [part["type"] for part in parts] == ["image_url"]


def test_a_model_not_on_your_servers_list_is_sent_no_images(db):
    with pytest.raises(VisionNotSupportedError):
        _resolve(db, "llava-13b", _manager("llava-13b"))


# ── 2. switching an agent's model, with a provider ─────────────────────────


def _switch(db, workspace, agent, body):
    from api.agent_endpoints import switch_agent_model

    return switch_agent_model(agent.id, body, NS(workspace_id=workspace), db)


def test_a_switch_with_your_own_server_reads_the_row_for_the_workspaces_server(db):
    workspace = add_workspace(db, own_server=True)
    add_workspace_model(db, workspace, MODEL, window=16_384)
    agent = add_agent(db, workspace, "Analyst", "gpt-oss-20b")

    answer = _switch(db, workspace, agent, {"model_id": MODEL, "provider": "own_server"})

    assert (answer["model_config"]["provider"], answer["model_config"]["model_id"]) == ("own_server", MODEL)
    assert answer["model_details"]["context_window"] == 16_384
    db.expire_all()
    assert db.get(type(agent), agent.id).model_config["provider"] == "own_server"


def test_a_switch_to_a_model_another_workspaces_server_holds_is_refused(db):
    owner = add_workspace(db, own_server=True)
    add_workspace_model(db, owner, MODEL)
    caller = add_workspace(db, name="Caller")  # served by the install's server, which has no such row
    agent = add_agent(db, caller, "Analyst", "gpt-oss-20b")

    with pytest.raises(HTTPException) as refused:
        _switch(db, caller, agent, {"model_id": MODEL, "provider": "own_server"})

    assert refused.value.status_code == 400
    assert refused.value.detail == own.not_added_sentence(MODEL, False)


def test_a_switch_with_another_provider_stores_its_route(db):
    workspace = add_workspace(db)
    add_priced_model(db, "google/gemini-2.5-flash", provider="openrouter")
    agent = add_agent(db, workspace, "Analyst", "gpt-oss-20b", provider="openrouter")

    answer = _switch(db, workspace, agent, {"model_id": "google/gemini-2.5-flash", "provider": "openrouter"})

    assert answer["model_config"]["provider"] == "openrouter"
    assert answer["model_details"]["model_id"] == "google/gemini-2.5-flash"


def test_a_switch_by_name_alone_still_asks_the_registry(db):
    workspace = add_workspace(db)
    agent = add_agent(db, workspace, "Analyst", "gpt-oss-20b")
    with pytest.raises(HTTPException) as refused:
        _switch(db, workspace, agent, {"model_id": "no-such-model"})
    assert refused.value.status_code == 400 and refused.value.detail == "Invalid model_id: no-such-model"


# ── 3. the chat's recovery guard is sized as the turn's call ───────────────


def _long_conversation():
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": "hello " * 2_500} for i in range(12)]


def test_the_recovery_guard_sizes_the_retry_by_the_models_own_window(db, monkeypatch):
    from consumers.chatbot.tools_left_out import guard_the_retry

    add_install_model(db, MODEL, window=SMALL)

    async def _summary(_self, _text, _manager):
        return "earlier turns, summarised"

    monkeypatch.setattr(cg.ContextGuard, "_summarize", _summary)
    messages = _long_conversation()
    assert cg._thresholds_for_model(SMALL)[0] * SMALL < cg.count_message_tokens(messages) < 108_800

    compacted, was_compacted, _tools = asyncio.run(guard_the_retry(
        messages, None, NS(llm_manager=_manager(), agent_id=7), workspace_id=None, db=db))

    assert was_compacted  # sized as a 128K model (the old call) it was never compacted
    assert cg.count_message_tokens(compacted) < cg.count_message_tokens(messages)


def test_tools_the_retry_leaves_out_are_said_under_the_reply(db):
    from consumers.chatbot.service import StreamingChatService
    from consumers.chatbot.tools_left_out import guard_the_retry

    add_install_model(db, MODEL, window=SMALL)
    service = StreamingChatService.__new__(StreamingChatService)
    service.db, service.workspace_id = db, None
    runtime = NS(llm_manager=_manager(), agent_id=7)
    chat = [{"role": "user", "content": "What is on the board today?"}]
    big = [{"type": "function", "function": {"name": "lookup", "description": "look " * 30_000,
                                             "parameters": {"type": "object", "properties": {}}}}]

    async def turn():
        await service._guard_context(list(chat), runtime, None)  # the turn's first call: no tools
        _messages, _compacted, kept = await guard_the_retry(chat, big, runtime, workspace_id=None, db=db)
        final_round = NS(content="Done.", tool_calls=None, finish_reason="stop", usage=None, model=MODEL)
        return kept, StreamingChatService._answer_additions(None, final_round)

    kept, additions = asyncio.run(turn())

    tokens = cg.count_tool_tokens(big)
    assert kept is None
    assert additions[-1] == "\n\n" + TOOLS_LEFT_OUT_NOTICE.format(tools=tokens, model=MODEL, window=SMALL)


def test_the_tool_loop_retries_through_the_sized_guard():
    import consumers.chatbot.service as chat_service

    source = inspect.getsource(chat_service)
    assert "await guard_the_retry(" in source
    assert "check_and_compact(\n                        messages, tools," not in source


# ── 4. a seeded model that fails the size check leaves no active row ──────


def _active_install_rows(db):
    db.expire_all()
    return {row.model_id for row in own.rows_for_server(db, None).all()}


def test_a_seeded_model_too_small_to_read_is_never_active(db):
    workspace = add_workspace(db)

    counts = sync_own_server_catalog(db, json.dumps([{"model_id": MODEL, "context_window": 16_384}]))

    assert counts["upserted"] == 0 and counts["skipped"] == 1
    assert _active_install_rows(db) == set() and own.row_for_call(db, MODEL, None) is None
    assert db.query(WorkspaceModel).filter_by(workspace_id=workspace).count() == 0


def test_a_seeded_model_whose_new_size_fails_the_check_is_set_inactive(db):
    add_workspace(db)
    sync_own_server_catalog(db, json.dumps([{"model_id": MODEL, "context_window": 32_768}]))
    assert _active_install_rows(db) == {MODEL}

    counts = sync_own_server_catalog(db, json.dumps([{"model_id": MODEL, "context_window": 16_384}]))

    assert counts["deactivated_models"] == 1
    assert _active_install_rows(db) == set() and own.row_for_call(db, MODEL, None) is None
    assert _row(db, MODEL).status == own.INACTIVE and _row(db, MODEL).context_window == 32_768


# ── 5. a size setting out of range refuses the start ───────────────────────


@pytest.mark.parametrize("name, value", [
    ("CONTEXT_FIT_MARGIN", 0.9), ("CONTEXT_FIT_MARGIN", -0.01),
    ("OWN_MODEL_MIN_INPUT_TOKENS", 0), ("OWN_MODEL_MIN_INPUT_TOKENS", -1), ("OWN_MODEL_MIN_INPUT_TOKENS", True),
])
def test_a_size_setting_out_of_range_refuses_the_start(monkeypatch, name, value):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", OWN_MODEL_MIN_INPUT_TOKENS_DEFAULT)
    monkeypatch.setattr(config, name, value)
    with pytest.raises(FitSettingRefused, match=name):
        verify_fit_settings()


def test_settings_in_range_start(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.25)
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", 1)
    assert verify_fit_settings() is None


def _lifespan_calls() -> list:
    tree = ast.parse((ORCHESTRATOR / "main.py").read_text(encoding="utf-8"))
    lifespan = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "lifespan")
    calls = sorted((node for node in ast.walk(lifespan) if isinstance(node, ast.Call)),
                   key=lambda node: (node.lineno, node.col_offset))
    return [getattr(node.func, "attr", None) or getattr(node.func, "id", None) for node in calls]


def test_the_start_checks_the_size_settings_before_the_seeds_and_outside_any_stage():
    calls = _lifespan_calls()
    order = [calls.index(name) for name in ("validate_security", "verify_fit_settings", "_boot_core", "_start_serving")]
    assert order == sorted(order), calls


# ── 6. "too large" gives the size of the row the guard sized the call by ──


def _too_large_server(monkeypatch):
    body = {"object": "error", "message": "This model's maximum context length is 16384 tokens. However, you "
            "requested 20000 tokens.", "type": "BadRequestError", "param": None, "code": 400}

    def build(**kwargs):
        transport = httpx.MockTransport(lambda _request: httpx.Response(400, json=body))
        return openai.OpenAI(**kwargs, http_client=httpx.Client(transport=transport), max_retries=0)

    monkeypatch.setattr(oc, "OpenAI", build)
    monkeypatch.setattr(LLMManager, "_track_usage", lambda self, *_a, **_k: None)
    monkeypatch.setattr("services.credits.gate.before_platform_call", lambda **_kw: None)


def test_too_large_on_a_workspaces_server_gives_the_size_the_guard_used(db, monkeypatch):
    workspace = add_workspace(db, own_server=True)
    add_workspace_model(db, workspace, MODEL, window=16_384)
    _too_large_server(monkeypatch)
    manager = LLMManager(config=LLMConfig(provider=LLMProvider.OWN_SERVER, model=MODEL, api_key="workspace-example",
                                          base_url=SAVED, endpoint_from_key=True), workspace_id=workspace)
    guard_window = cg._guard_sizes(MODEL, db, manager)[0]

    with pytest.raises(ValueError) as failed:  # no usage scope: the manager's own workspace names the server
        asyncio.run(manager.generate_response([{"role": "user", "content": "hi"}]))

    assert guard_window == 16_384
    assert f"Its size here is {guard_window:,} tokens" in str(failed.value)
