"""#1174 — Azure OpenAI (Microsoft Foundry) embeddings over v1 with Entra Workload Identity.

Covers API key auth, AKS Workload Identity (``foundry_token_provider()``), endpoint normalization
via ``azure_v1.v1_base_url``, ``endpoint_from_key=True`` guard, ``dimensions`` handling, batch
fallback, ``EmbeddingManager`` resolution, and ``models_embeddings`` options.
Pure offline unit tests using httpx.MockTransport and fakes; zero Azure network calls.
"""
from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

import core.azure_identity as az_id
import core.llm.embedding_manager as em
import core.llm.embedding_sizes as embedding_sizes
import core.llm.manager as llm_manager
import core.llm.providers as providers
from config import config
from core.llm.clients import azure_embedding as ae
from core.llm.clients.base import EmbeddingConfig, EmbeddingProvider, EmbeddingUnavailableError, UnusableEmbeddingProvider
from core.settings_register.models_embeddings import EMBEDDING_ENTRIES

FOUNDRY_ENDPOINT = "https://foundry-atm-dev.cognitiveservices.azure.com"
V1_EMBEDDINGS_URL = f"{FOUNDRY_ENDPOINT}/openai/v1/embeddings"
DUMMY_API_KEY = "test-azure-key"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    az_id.reset_azure_token_cache()
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", None)
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", None)
    monkeypatch.setattr(config, "AZURE_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setattr(config, "OPENAI_API_KEY", "sk-openai-must-never-be-used")
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", None)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", None)
    monkeypatch.setattr(config, "VECTOR_STORE_DIMENSIONS", 2048)
    monkeypatch.setitem(
        sys.modules,
        "core.llm.workspace_keys",
        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None),
    )
    monkeypatch.setattr(em, "get_credential_field", lambda *_a, **_k: None)
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda category, key, default=None: default)
    yield
    az_id.reset_azure_token_cache()


def _configure_wi(monkeypatch, tmp_path: Path, *, enabled: bool = True) -> None:
    token_file = tmp_path / "azure-identity-token"
    token_file.write_text("eyJ.fake.jwt", encoding="utf-8")
    monkeypatch.setattr(config, "AZURE_USE_WORKLOAD_IDENTITY", enabled)
    monkeypatch.setattr(config, "AZURE_TENANT_ID", "00000000-0000-0000-0000-000000000001")
    monkeypatch.setattr(config, "AZURE_CLIENT_ID", "00000000-0000-0000-0000-000000000002")
    monkeypatch.setattr(config, "AZURE_FEDERATED_TOKEN_FILE", str(token_file))
    monkeypatch.setattr(config, "AZURE_AUTHORITY_HOST", "https://login.microsoftonline.com")


def _install_mock_transport(monkeypatch, handler):
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("core.llm.byok_endpoint.pinned_kwargs", lambda from_key, timeout: {"http_client": http_client})
    return http_client


def _embedding_response(model: str, vectors: list[list[float]], tokens: int = 7) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "object": "list",
            "model": model,
            "data": [{"object": "embedding", "index": i, "embedding": vec} for i, vec in enumerate(vectors)],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        },
    )


def test_api_key_auth_single_sync_batch_and_dimensions(monkeypatch):
    requests_seen = []
    usage_seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests_seen.append((str(request.url), request.headers.get("authorization"), body))
        inp = body["input"]
        vectors = [[0.1, 0.2, 0.3]] if isinstance(inp, str) else [[float(i), 0.5] for i in range(len(inp))]
        return _embedding_response(body["model"], vectors)

    _install_mock_transport(monkeypatch, handler)
    monkeypatch.setattr(ae, "record_embedding_usage", lambda p, m, r, t, s: usage_seen.append((p, m, len(t))))

    provider = ae.AzureEmbeddingProvider(
        EmbeddingConfig(
            provider=EmbeddingProvider.AZURE,
            model="text-embedding-3-large",
            dimension=1024,
            api_key=DUMMY_API_KEY,
            base_url=f"{FOUNDRY_ENDPOINT}/openai/deployments/old/embeddings?api-version=2024-02-15-preview",
        )
    )
    assert provider.base_url == f"{FOUNDRY_ENDPOINT}/openai/v1/"
    assert provider.get_dimension() == 1024

    vec_async = asyncio.run(provider.generate_embedding("hello async"))
    vec_sync = provider.generate_embedding_sync("hello sync")
    vec_batch = asyncio.run(provider.generate_embeddings_batch(["one", "two"]))

    assert vec_async == [0.1, 0.2, 0.3]
    assert vec_sync == [0.1, 0.2, 0.3]
    assert vec_batch == [[0.0, 0.5], [1.0, 0.5]]
    assert len(requests_seen) == 3
    for url, auth, body in requests_seen:
        assert url == V1_EMBEDDINGS_URL
        assert auth == f"Bearer {DUMMY_API_KEY}"
        assert body["model"] == "text-embedding-3-large"
        assert body["dimensions"] == 1024
    assert requests_seen[2][2]["input"] == ["one", "two"]
    assert usage_seen == [
        ("azure", "text-embedding-3-large", 1),
        ("azure", "text-embedding-3-large", 1),
        ("azure", "text-embedding-3-large", 2),
    ]


@pytest.mark.parametrize(
    "model,configured_dim,expected_sent,expected_get_dim",
    [
        ("text-embedding-ada-002", 1536, None, 1536),
        ("text-embedding-3-small", 2048, None, 1536),
        ("text-embedding-3-small", 512, 512, 512),
        ("text-embedding-3-large", 2048, 2048, 2048),
        ("custom-embed-deploy", 1024, 1024, 1024),
    ],
)
def test_dimensions_sent_only_when_supported(monkeypatch, model, configured_dim, expected_sent, expected_get_dim):
    captured_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured_bodies.append(body)
        return _embedding_response(model, [[0.25, 0.75]])

    _install_mock_transport(monkeypatch, handler)
    provider = ae.AzureEmbeddingProvider(
        EmbeddingConfig(provider=EmbeddingProvider.AZURE, model=model, dimension=configured_dim,
                        api_key=DUMMY_API_KEY, base_url=FOUNDRY_ENDPOINT)
    )
    assert provider.get_dimension() == expected_get_dim
    provider.generate_embedding_sync("dimension check")
    assert captured_bodies[0].get("dimensions") == expected_sent


def test_batch_falls_back_to_parallel_single_calls(monkeypatch):
    seen_inputs = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        inp = body["input"]
        seen_inputs.append(inp)
        if isinstance(inp, list):
            return httpx.Response(400, json={"error": {"message": "batch rejected"}})
        return _embedding_response(body["model"], [[float(len(inp))]])

    _install_mock_transport(monkeypatch, handler)
    provider = ae.AzureEmbeddingProvider(
        EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="embed-deploy", dimension=256,
                        api_key=DUMMY_API_KEY, base_url=FOUNDRY_ENDPOINT)
    )
    vectors = asyncio.run(provider.generate_embeddings_batch(["a", "bb", "ccc"], max_concurrent=2))
    assert vectors == [[1.0], [2.0], [3.0]]
    assert seen_inputs[0] == ["a", "bb", "ccc"]
    assert sorted(seen_inputs[1:]) == ["a", "bb", "ccc"]


def test_workload_identity_sends_entra_bearer_token_with_no_api_key(monkeypatch, tmp_path):
    _configure_wi(monkeypatch, tmp_path, enabled=True)
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", FOUNDRY_ENDPOINT)
    monkeypatch.setattr(
        az_id.httpx,
        "post",
        lambda *a, **kw: httpx.Response(200, json={"access_token": "entra-embed-token", "expires_in": 3600}),
    )
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization")))
        return _embedding_response("embed-prod", [[0.5, 0.5]])

    _install_mock_transport(monkeypatch, handler)
    provider = ae.AzureEmbeddingProvider(
        EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="embed-prod", dimension=1536)
    )
    assert asyncio.run(provider.generate_embedding("wi embed")) == [0.5, 0.5]
    assert seen == [(V1_EMBEDDINGS_URL, "Bearer entra-embed-token")]


def test_endpoint_from_key_and_non_install_host_never_use_install_workload_identity(monkeypatch, tmp_path):
    _configure_wi(monkeypatch, tmp_path, enabled=True)
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", FOUNDRY_ENDPOINT)
    token_calls = []
    monkeypatch.setattr(
        az_id, "foundry_token_provider", lambda: token_calls.append("called") or (lambda: "should-never-run")
    )

    with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
        ae.AzureEmbeddingProvider(
            EmbeddingConfig(
                provider=EmbeddingProvider.AZURE,
                model="embed-prod",
                api_key="",
                base_url=FOUNDRY_ENDPOINT,
                endpoint_from_key=True,
                workload_identity=True,
            )
        )

    with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
        ae.AzureEmbeddingProvider(
            EmbeddingConfig(
                provider=EmbeddingProvider.AZURE,
                model="embed-prod",
                api_key="",
                base_url="https://other-workspace.openai.azure.com",
                workload_identity=True,
            )
        )
    assert token_calls == []


def test_pinned_kwargs_respected_for_endpoint_from_key(monkeypatch):
    seen_pinned = []
    monkeypatch.setattr(
        "core.llm.byok_endpoint.pinned_kwargs",
        lambda from_key, timeout: seen_pinned.append((from_key, timeout)) or {},
    )
    monkeypatch.setattr(ae, "OpenAI", lambda **kwargs: SimpleNamespace(kwargs=kwargs))

    ae.AzureEmbeddingProvider(
        EmbeddingConfig(
            provider=EmbeddingProvider.AZURE,
            model="embed-prod",
            api_key=DUMMY_API_KEY,
            base_url="https://byok.openai.azure.com",
            endpoint_from_key=True,
        )
    )
    assert len(seen_pinned) == 1
    assert seen_pinned[0][0] is True


def test_missing_endpoint_or_credentials_fail_cleanly_without_openai_fallback_or_secret_leak(monkeypatch):
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", DUMMY_API_KEY)
    with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT") as missing_ep:
        ae.AzureEmbeddingProvider(EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="embed-prod"))
    assert DUMMY_API_KEY not in str(missing_ep.value)

    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", None)
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", FOUNDRY_ENDPOINT)
    with pytest.raises(ValueError, match="AZURE_OPENAI_API_KEY.*AZURE_USE_WORKLOAD_IDENTITY"):
        ae.AzureEmbeddingProvider(EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="embed-prod"))

    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", DUMMY_API_KEY)
    with pytest.raises(ValueError, match="EMBEDDING_MODEL"):
        ae.AzureEmbeddingProvider(EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="   "))


def test_embedding_manager_resolves_azure_api_key_wi_and_missing_creds(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "azure")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "foundry-embed")
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", FOUNDRY_ENDPOINT)
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", DUMMY_API_KEY)
    monkeypatch.setattr(ae, "OpenAI", lambda **kwargs: SimpleNamespace(kwargs=kwargs))

    mgr = em.EmbeddingManager()
    mgr._ensure_provider()
    assert isinstance(mgr.provider, ae.AzureEmbeddingProvider)
    assert mgr.get_provider_info()["provider"] == "azure"
    assert mgr.provider.client.kwargs["base_url"] == f"{FOUNDRY_ENDPOINT}/openai/v1/"
    assert mgr.provider.client.kwargs["api_key"] == DUMMY_API_KEY

    # Workload Identity path with no static API key
    _configure_wi(monkeypatch, tmp_path, enabled=True)
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", None)
    wi_mgr = em.EmbeddingManager()
    wi_mgr._ensure_provider()
    assert isinstance(wi_mgr.provider, ae.AzureEmbeddingProvider)
    assert wi_mgr.provider.config.workload_identity is True
    assert callable(wi_mgr.provider.client.kwargs["api_key"])

    # No API key and WI off -> UnusableEmbeddingProvider (never silent fallback)
    monkeypatch.setattr(config, "AZURE_USE_WORKLOAD_IDENTITY", False)
    bad_mgr = em.EmbeddingManager()
    bad_mgr._ensure_provider()
    assert isinstance(bad_mgr.provider, UnusableEmbeddingProvider)
    with pytest.raises(EmbeddingUnavailableError, match="azure"):
        asyncio.run(bad_mgr.generate_embedding("x"))


def test_models_embeddings_options_include_azure():
    (provider_entry,) = [e for e in EMBEDDING_ENTRIES if (e.category, e.key) == ("embeddings", "provider")]
    assert "azure" in provider_entry.seed["validation_rules"]["options"]


def test_azure_embedding_real_openai_sdk_timeout_error_class():
    assert ae.APITimeoutError is openai.APITimeoutError


def test_endpoint_from_key_never_leaks_install_api_key_or_accepts_whitespace_key(monkeypatch):
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", DUMMY_API_KEY)
    monkeypatch.setattr(config, "AZURE_OPENAI_ENDPOINT", FOUNDRY_ENDPOINT)
    monkeypatch.setattr(ae, "OpenAI", lambda **kwargs: (_ for _ in ()).throw(AssertionError("client must not init")))

    for bad_key in ("", "   ", None):
        with pytest.raises(ValueError, match="AZURE_OPENAI_API_KEY"):
            ae.AzureEmbeddingProvider(
                EmbeddingConfig(
                    provider=EmbeddingProvider.AZURE,
                    model="embed-prod",
                    api_key=bad_key,
                    base_url="https://byok.openai.azure.com",
                    endpoint_from_key=True,
                )
            )

    # Whitespace-only install key with no WI also fails cleanly.
    monkeypatch.setattr(config, "AZURE_OPENAI_API_KEY", "   ")
    with pytest.raises(ValueError, match="AZURE_OPENAI_API_KEY"):
        ae.AzureEmbeddingProvider(EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="embed-prod"))


@pytest.mark.parametrize(
    "bad_url,expected_msg,forbidden",
    [
        ("http://[::1", ae.INVALID_ENDPOINT, "[::1"),
        ("https://user:supersecret@foundry.openai.azure.com", ae.CREDENTIAL_IN_ENDPOINT, "supersecret"),
        ("https://token@foundry.openai.azure.com/openai/v1", ae.CREDENTIAL_IN_ENDPOINT, "token@"),
    ],
)
def test_malformed_or_userinfo_endpoint_rejected_without_leaking_url(bad_url, expected_msg, forbidden):
    with pytest.raises(ValueError, match=expected_msg) as excinfo:
        ae.AzureEmbeddingProvider(
            EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="embed-prod", api_key=DUMMY_API_KEY, base_url=bad_url)
        )
    assert forbidden not in str(excinfo.value)


def test_response_data_empty_and_index_bounds_duplicate_and_reordering():
    with pytest.raises(ValueError, match="no data"):
        ae._ordered_embeddings(SimpleNamespace(data=[]), ["hello"], True)

    # Out-of-order batch vectors are placed back in caller order.
    reordered = ae._ordered_embeddings(
        SimpleNamespace(data=[SimpleNamespace(index=2, embedding=[2.0]), SimpleNamespace(index=0, embedding=[0.0]),
                              SimpleNamespace(index=1, embedding=[1.0])]),
        ["a", "b", "c"],
        False,
    )
    assert reordered == [[0.0], [1.0], [2.0]]

    for bad_data in (
        [SimpleNamespace(index=-1, embedding=[0.0]), SimpleNamespace(index=1, embedding=[1.0])],
        [SimpleNamespace(index=2, embedding=[0.0]), SimpleNamespace(index=1, embedding=[1.0])],
        [SimpleNamespace(index=True, embedding=[0.0]), SimpleNamespace(index=0, embedding=[1.0])],
        [SimpleNamespace(index=0, embedding=[0.0]), SimpleNamespace(index=0, embedding=[1.0])],
    ):
        with pytest.raises(ValueError, match="invalid|duplicate"):
            ae._ordered_embeddings(SimpleNamespace(data=bad_data), ["a", "b"], False)

    with pytest.raises(ValueError, match="fewer"):
        ae._ordered_embeddings(SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.0])]), ["a", "b"], False)


@pytest.mark.parametrize("status_code,exc_cls", [
    (401, openai.AuthenticationError),
    (429, openai.RateLimitError),
])
def test_batch_does_not_fallback_on_auth_or_rate_limit_errors(monkeypatch, status_code, exc_cls):
    monkeypatch.setattr(config, "EMBEDDING_MAX_RETRIES", 0)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["input"])
        return httpx.Response(status_code, json={"error": {"message": f"http {status_code}"}})

    _install_mock_transport(monkeypatch, handler)
    provider = ae.AzureEmbeddingProvider(
        EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="embed-deploy", dimension=256,
                        api_key=DUMMY_API_KEY, base_url=FOUNDRY_ENDPOINT)
    )
    with pytest.raises(exc_cls):
        asyncio.run(provider.generate_embeddings_batch(["a", "b", "c"]))
    assert len(calls) == 1, "must not amplify auth/rate-limit errors into individual calls"


def test_batch_does_not_fallback_on_timeout_and_clamps_max_concurrent(monkeypatch):
    timeout_calls = []

    def timeout_create(**kwargs):
        timeout_calls.append(kwargs["input"])
        raise openai.APITimeoutError(request=httpx.Request("POST", V1_EMBEDDINGS_URL))

    provider = ae.AzureEmbeddingProvider.__new__(ae.AzureEmbeddingProvider)
    provider.config = EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="embed-deploy", dimension=256)
    provider.client = SimpleNamespace(embeddings=SimpleNamespace(create=timeout_create))
    with pytest.raises(openai.APITimeoutError):
        asyncio.run(provider.generate_embeddings_batch(["a", "b"]))
    assert timeout_calls == [["a", "b"]]

    # Batch 400 with max_concurrent=0 clamps to 1 and completes without deadlock.
    def handler(request: httpx.Request) -> httpx.Response:
        inp = json.loads(request.content)["input"]
        if isinstance(inp, list):
            return httpx.Response(400, json={"error": {"message": "batch unsupported"}})
        return _embedding_response("embed-deploy", [[float(len(inp))]])

    _install_mock_transport(monkeypatch, handler)
    real_provider = ae.AzureEmbeddingProvider(
        EmbeddingConfig(provider=EmbeddingProvider.AZURE, model="embed-deploy", dimension=256,
                        api_key=DUMMY_API_KEY, base_url=FOUNDRY_ENDPOINT)
    )
    assert asyncio.run(real_provider.generate_embeddings_batch(["a", "bb"], max_concurrent=0)) == [[1.0], [2.0]]


def test_embedding_sizes_recognizes_azure_standard_deployments_and_provider_flag():
    assert embedding_sizes.model_dimension("azure", "text-embedding-3-large") == 3072
    assert embedding_sizes.model_dimension("azure", "text-embedding-3-small") == 1536
    assert embedding_sizes.model_dimension("azure", "custom-foundry-deploy") is None
    assert providers.get_spec("azure").embeddings is True


def test_embedding_manager_aclose_closes_sync_client():
    closed = []
    mgr = em.EmbeddingManager()
    mgr.provider = SimpleNamespace(client=SimpleNamespace(close=lambda: closed.append(True)))
    asyncio.run(mgr.aclose())
    assert closed == [True]
