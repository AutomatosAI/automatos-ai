"""PRD-285 US-201 — embeddings on your own model server: the address, the key, and nothing else.

With ``EMBEDDING_PROVIDER=own_server`` the embedding manager builds the OpenAI embeddings client at an
install address. What is pinned here:

- an embedding call goes to ``OWN_MODEL_EMBEDDING_BASE_URL``, and to the chat address
  (``OWN_MODEL_BASE_URL``) when that is empty;
- each address has its own key: embeddings sent to an address other than the chat address never
  carry ``OWN_MODEL_API_KEY`` (they carry ``OWN_MODEL_EMBEDDING_API_KEY``, or the placeholder);
  sent to the chat address, they carry it; ``OPENAI_API_KEY`` is never sent to your server;
- with no address anywhere, no client is built and the error names your own model server and both
  settings (the SDK's own default address is never used);
- a workspace's saved ``own_server`` address (Settings → Model keys) is never used for embeddings;
- the usage is booked as ``own_server`` (free), and a vector of another length than the declared
  size is refused.

The real OpenAI SDK with an httpx mock transport stands in for every address, so the URL and the
bearer each call carries are seen (as the Wave 1 client tests do). No network; the settings and the
key tiers are faked, and one test reads a workspace's saved server from a SQLite database.
"""
from __future__ import annotations

import asyncio
import sys
import types

import httpx
import openai
import pytest

import core.database.database as database
import core.llm.embedding_manager as em
import core.llm.key_resolver as kr
import core.llm.manager as llm_manager
from config import config
from core.llm.clients import openai_embedding as oe
from core.llm.clients.base import EmbeddingConfig, EmbeddingProvider, EmbeddingUnavailableError
from core.llm.providers import NO_KEY_PLACEHOLDER
from tests.helpers_prd285_w1_own_server import add_workspace, keys_read_as_stored, sqlite_sessions

OWN = "own_server"
MODEL = "nomic-embed-text"
SIZE = 768
CHAT_ADDRESS = "http://chat-server:8000/v1"
EMBEDDING_ADDRESS = "http://embed-server:8080/v1"
WORKSPACE_ADDRESS = "http://10.0.0.5:8000/v1"
CHAT_KEY = "chat-" + "only-example"
EMBEDDING_KEY = "embed-" + "only-example"
OPENAI_KEY = "openai-" + "never-sent-example"
WORKSPACE_KEY = "workspace-" + "own-example"


@pytest.fixture(autouse=True)
def install(monkeypatch):
    """``EMBEDDING_PROVIDER=own_server`` with a model and a declared size, no address, no key; the
    stored settings empty; no key anywhere in the platform tiers; the install's OpenAI key set (it must
    never reach your server)."""
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))
    monkeypatch.setattr(em, "get_credential_field", lambda *_a, **_k: None)
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda category, key, default=None: default)
    for name, value in {"EMBEDDING_PROVIDER": OWN, "EMBEDDING_MODEL": MODEL, "OWN_MODEL_BASE_URL": "",
                        "OWN_MODEL_API_KEY": None, "OWN_MODEL_EMBEDDING_BASE_URL": "",
                        "OWN_MODEL_EMBEDDING_API_KEY": "", "OWN_MODEL_EMBEDDING_DIMENSION": SIZE,
                        "OPENAI_API_KEY": OPENAI_KEY}.items():
        monkeypatch.setattr(config, name, value)


def _addresses(monkeypatch, *, chat="", chat_key=None, embedding="", embedding_key=""):
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", chat)
    monkeypatch.setattr(config, "OWN_MODEL_API_KEY", chat_key)
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_BASE_URL", embedding)
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_API_KEY", embedding_key)


def _server(monkeypatch, length: int = SIZE) -> list:
    """The real SDK with an httpx mock transport for every address: records (url, bearer)."""
    seen = []

    def handle(request):
        seen.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(200, json={
            "object": "list", "model": MODEL, "usage": {"prompt_tokens": 2, "total_tokens": 2},
            "data": [{"object": "embedding", "index": 0, "embedding": [0.25] * length}]})

    def build(**kwargs):
        return openai.AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr(oe, "AsyncOpenAI", build)
    return seen


def _booked(monkeypatch) -> list:
    """The usage rows the client books: (provider, model)."""
    booked = []
    monkeypatch.setattr(oe, "record_embedding_usage",
                        lambda provider, model, *_a, **_k: booked.append((provider, model)))
    return booked


def _embed(text: str = "a chunk to embed") -> list:
    return asyncio.run(em.EmbeddingManager().generate_embedding(text))


# ── where the call goes ─────────────────────────────────────────────────────


def test_an_embedding_call_goes_to_the_embedding_address(monkeypatch):
    _addresses(monkeypatch, chat=CHAT_ADDRESS, chat_key=CHAT_KEY, embedding=EMBEDDING_ADDRESS)
    seen = _server(monkeypatch)
    _booked(monkeypatch)

    vector = _embed()

    assert len(vector) == SIZE
    assert [url for url, _bearer in seen] == [f"{EMBEDDING_ADDRESS}/embeddings"]


def test_with_no_embedding_address_the_call_goes_to_the_chat_address(monkeypatch):
    _addresses(monkeypatch, chat=CHAT_ADDRESS, chat_key=CHAT_KEY)
    seen = _server(monkeypatch)
    _booked(monkeypatch)

    _embed()

    assert seen == [(f"{CHAT_ADDRESS}/embeddings", f"Bearer {CHAT_KEY}")]


def test_the_stored_provider_own_server_goes_to_the_install_address_too(monkeypatch):
    """Chosen in Settings → System Settings → Embeddings (the stored row), not by the environment."""
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", None)
    rows = {"provider": OWN, "model": MODEL}
    monkeypatch.setattr(llm_manager, "get_system_setting",
                        lambda category, key, default=None: rows.get(key, default) if category == "embeddings"
                        else default)
    _addresses(monkeypatch, embedding=EMBEDDING_ADDRESS)
    seen = _server(monkeypatch)
    _booked(monkeypatch)

    _embed()

    assert [url for url, _bearer in seen] == [f"{EMBEDDING_ADDRESS}/embeddings"]


# ── each address has its own key ───────────────────────────────────────────


@pytest.mark.parametrize("embedding_key, bearer", [("", NO_KEY_PLACEHOLDER), (EMBEDDING_KEY, EMBEDDING_KEY)])
def test_embeddings_sent_to_another_address_never_carry_the_chat_key(monkeypatch, embedding_key, bearer):
    _addresses(monkeypatch, chat=CHAT_ADDRESS, chat_key=CHAT_KEY, embedding=EMBEDDING_ADDRESS,
               embedding_key=embedding_key)
    seen = _server(monkeypatch)
    _booked(monkeypatch)

    _embed()

    (url, sent), = seen
    assert url.startswith(EMBEDDING_ADDRESS) and sent == f"Bearer {bearer}"
    assert CHAT_KEY not in sent and OPENAI_KEY not in sent


def test_embeddings_sent_to_the_chat_address_carry_the_chat_key(monkeypatch):
    """The embedding address written as the chat address (spaces at the ends aside) is the chat address."""
    _addresses(monkeypatch, chat=CHAT_ADDRESS, chat_key=CHAT_KEY, embedding=f"  {CHAT_ADDRESS} ",
               embedding_key=EMBEDDING_KEY)
    seen = _server(monkeypatch)
    _booked(monkeypatch)

    _embed()

    assert seen == [(f"{CHAT_ADDRESS}/embeddings", f"Bearer {CHAT_KEY}")]


def test_an_address_written_differently_is_another_address(monkeypatch):
    """Compared as written: a trailing slash makes another address, so the chat key stays home."""
    _addresses(monkeypatch, chat=CHAT_ADDRESS, chat_key=CHAT_KEY, embedding=f"{CHAT_ADDRESS}/")
    seen = _server(monkeypatch)
    _booked(monkeypatch)

    _embed()

    (_url, sent), = seen
    assert sent == f"Bearer {NO_KEY_PLACEHOLDER}"


def test_a_chat_address_with_no_key_sends_the_placeholder_never_the_openai_key(monkeypatch):
    _addresses(monkeypatch, chat=CHAT_ADDRESS)
    seen = _server(monkeypatch)
    _booked(monkeypatch)

    _embed()

    assert seen == [(f"{CHAT_ADDRESS}/embeddings", f"Bearer {NO_KEY_PLACEHOLDER}")]


# ── no address anywhere ─────────────────────────────────────────────────────


def test_with_no_address_anywhere_no_client_is_built_and_the_error_names_your_own_server(monkeypatch):
    monkeypatch.setattr(oe, "AsyncOpenAI", lambda **_kw: pytest.fail("a client was built"))
    manager = em.EmbeddingManager()

    manager._ensure_provider()

    assert manager.provider.client is None and manager.provider.is_degraded
    with pytest.raises(EmbeddingUnavailableError) as refused:
        asyncio.run(manager.generate_embedding("a chunk"))
    message = str(refused.value)
    assert "your own model server" in message
    assert "OWN_MODEL_EMBEDDING_BASE_URL" in message and "OWN_MODEL_BASE_URL" in message


def test_the_client_itself_refuses_to_build_without_an_address(monkeypatch):
    """Never the SDK's own default address, even when the client is built directly."""
    monkeypatch.setattr(oe, "AsyncOpenAI", lambda **_kw: pytest.fail("a client was built"))

    with pytest.raises(ValueError, match="your own model server"):
        oe.OpenAIEmbeddingProvider(EmbeddingConfig(provider=EmbeddingProvider.OWN_SERVER, model=MODEL,
                                                   dimension=SIZE, api_key=CHAT_KEY, base_url=""))


# ── a workspace's saved address is never used ──────────────────────────────


def test_a_workspaces_saved_own_server_address_is_never_used_for_embeddings(monkeypatch):
    """A workspace has saved its own server (Settings → Model keys), and every key tier would answer with
    a workspace key: embeddings still go to the install's address with the install's key."""
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    keys_read_as_stored(monkeypatch)
    sessions = sqlite_sessions()
    monkeypatch.setattr(database, "SessionLocal", sessions)
    db = sessions()
    workspace_id = add_workspace(db, own_server=True, address=WORKSPACE_ADDRESS)
    db.close()
    assert kr.byok_endpoint(OWN, workspace_id) == WORKSPACE_ADDRESS, "the workspace's saved server is live"
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: WORKSPACE_KEY))
    monkeypatch.setattr(em, "get_credential_field", lambda *_a, **_k: WORKSPACE_KEY)
    _addresses(monkeypatch, chat=CHAT_ADDRESS, chat_key=CHAT_KEY, embedding=EMBEDDING_ADDRESS,
               embedding_key=EMBEDDING_KEY)
    seen = _server(monkeypatch)
    _booked(monkeypatch)

    _embed()

    assert seen == [(f"{EMBEDDING_ADDRESS}/embeddings", f"Bearer {EMBEDDING_KEY}")]
    assert not any(WORKSPACE_ADDRESS in url or WORKSPACE_KEY in (bearer or "") for url, bearer in seen)


# ── what is booked, and the declared size ──────────────────────────────────


def test_the_usage_is_booked_as_your_own_server(monkeypatch):
    _addresses(monkeypatch, chat=CHAT_ADDRESS)
    _server(monkeypatch)
    booked = _booked(monkeypatch)

    _embed()

    assert booked == [(OWN, MODEL)]


def test_a_vector_of_another_length_than_the_declared_size_is_refused(monkeypatch):
    _addresses(monkeypatch, chat=CHAT_ADDRESS)
    _server(monkeypatch, length=SIZE * 2)
    _booked(monkeypatch)

    with pytest.raises(ValueError) as refused:
        _embed()

    message = str(refused.value)
    assert f"{SIZE * 2} dimensions" in message and f"OWN_MODEL_EMBEDDING_DIMENSION is {SIZE}" in message


def test_the_dimension_reported_is_the_declared_one_whatever_the_name(monkeypatch):
    """A name on your own server is the server's own: 'text-embedding-3-large' there says nothing of its size."""
    _addresses(monkeypatch, chat=CHAT_ADDRESS)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "text-embedding-3-large")
    _server(monkeypatch)
    manager = em.EmbeddingManager()

    manager._ensure_provider()

    assert manager.get_dimension() == SIZE
    assert manager.space_key() == f"{OWN}:text-embedding-3-large:{SIZE}"
