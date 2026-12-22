"""PRD-287 Wave 2 (US-201, US-202): OpenAI, Google, DeepSeek and Grok / xAI refresh from their own lists.

* Each provider's own models list is read with the key that pays for the workspace's calls, sent the way
  that provider's key check sends it (a bearer token; Google's ``x-goog-api-key`` header), never in the URL.
  Google's list is read page by page.
* Every chat model listed becomes a route served by that provider. Ids that are not chat models (images,
  audio, realtime, speech, transcription, embeddings, moderation, video) and fine-tunes (``ft:``, D25) are
  left out; Google keeps only what answers ``generateContent``.
* A model with an OpenRouter entry takes its size, price, abilities and facts. One without has no price and
  no abilities (not known), and its size is the provider's stated one, else empty.
* R9: a list read with a workspace's own key adds missing routes and updates facts, and never changes the
  state of a route the catalogue holds. Only the install's key retires an unlisted route (an alias the list
  names is kept) and sets a listed one active again.
* R10: a refusal, an error, an unreachable list, a malformed answer, or a read past its caps (bytes, pages,
  models, time) changes nothing, records a failed job and never carries the key; an empty list retires
  nothing. No key, or an install lock, calls nobody.

Real Postgres where a row is written (``llm_models``; the cache and sync-job tables as temp tables, as
test_829 makes them). Every list is answered by an ``httpx.MockTransport``; the key resolver is stubbed.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import text

from core.services import keyed_model_lists as lists
from core.services.keyed_model_lists import ListedModel, ModelListError
from core.services.provider_catalog_sync import SYNCABLE_PROVIDERS, ProviderCatalogSync

KEY = "sk-test-1"  # made up
DEEPSEEK_BASE = "https://api.deepseek.test"

OPENAI_LIST = {"object": "list", "data": [
    {"id": "gpt-287-a", "object": "model", "created": 1, "owned_by": "openai"},
    {"id": "gpt-287-b", "object": "model", "created": 1, "owned_by": "openai"},
    {"id": "gpt-287-image-1"}, {"id": "gpt-287-realtime"}, {"id": "gpt-287-audio"},
    {"id": "gpt-287-transcribe"}, {"id": "gpt-287-tts"}, {"id": "text-embedding-287"},
    {"id": "omni-moderation-287"}, {"id": "whisper-287"}, {"id": "dall-e-287"}, {"id": "sora-287"},
    {"id": "davinci-287"}, {"id": "gpt-287-instruct"}, {"id": "ft:gpt-287-a:org::abc"},
    {"object": "model"},  # no id: skipped
]}
GOOGLE_PAGE_1 = {"models": [
    {"name": "models/gemini-287-pro", "displayName": "Gemini 287 Pro", "inputTokenLimit": 1_048_576,
     "outputTokenLimit": 65_536, "supportedGenerationMethods": ["generateContent", "countTokens"]},
    {"name": "models/text-embedding-287", "supportedGenerationMethods": ["embedContent"]},
], "nextPageToken": "page-2"}
GOOGLE_PAGE_2 = {"models": [
    {"name": "models/gemini-287-flash", "displayName": "Gemini 287 Flash",
     "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-287-flash-image", "supportedGenerationMethods": ["generateContent"]},
    {"name": "models/gemini-287-flash-tts", "supportedGenerationMethods": ["generateContent"]},
    {"name": "tunedModels/gemini-287-mine", "supportedGenerationMethods": ["generateContent"]},
]}
DEEPSEEK_LIST = {"object": "list", "data": [{"id": "deepseek-287-chat", "owned_by": "deepseek"},
                                            {"id": "deepseek-287-reasoner", "owned_by": "deepseek"}]}
XAI_LIST = {"models": [
    {"id": "grok-287", "aliases": ["grok-287-latest"], "input_modalities": ["text"], "output_modalities": ["text"]},
    {"id": "grok-287-image", "aliases": []},
]}


def _google(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=GOOGLE_PAGE_2 if request.url.params.get("pageToken") == "page-2"
                          else GOOGLE_PAGE_1)


# slug → (handler, the list's address, the header that carries the key, the chat ids it lands)
CASES = {
    "openai": (lambda r: httpx.Response(200, json=OPENAI_LIST), "https://api.openai.com/v1/models",
               ("authorization", f"Bearer {KEY}"), ["gpt-287-a", "gpt-287-b"]),
    "google": (_google, "https://generativelanguage.googleapis.com/v1beta/models",
               ("x-goog-api-key", KEY), ["gemini-287-pro", "gemini-287-flash"]),
    "deepseek": (lambda r: httpx.Response(200, json=DEEPSEEK_LIST), f"{DEEPSEEK_BASE}/models",
                 ("authorization", f"Bearer {KEY}"), ["deepseek-287-chat", "deepseek-287-reasoner"]),
    "grok": (lambda r: httpx.Response(200, json=XAI_LIST), "https://api.x.ai/v1/language-models",
             ("authorization", f"Bearer {KEY}"), ["grok-287"]),
}


# ── fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def unlocked(monkeypatch):
    """No install lock, and DeepSeek's address the registry reads from config, both fixed for the test."""
    from config import config
    from core.llm import model_policy_install

    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr(config, "DEEPSEEK_BASE_URL", DEEPSEEK_BASE)


def _answering(monkeypatch, handler) -> list:
    """Every list read talks to ``handler`` instead of the network; the requests are recorded."""
    seen = []

    def _recorded(request):
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(lists, "_client", lambda: httpx.Client(transport=httpx.MockTransport(_recorded)))
    return seen


def _key(monkeypatch, own: bool) -> list:
    """The key resolver answers with a workspace's own key (``own``) or the install's; calls recorded."""
    from core.llm import key_resolver

    asked = []

    def _resolve(db, provider, workspace_id=None, agent_name="", **_kwargs):
        asked.append((provider, workspace_id))
        return key_resolver.ResolvedKey(api_key=KEY, source="byok" if own else "env", is_byok=own,
                                        provider=provider)

    monkeypatch.setattr(key_resolver, "resolve_provider_key", _resolve)
    return asked


@pytest.fixture
def catalog(db_session):
    """The real llm_models; the cache and sync-job tables as temp tables (test_829's fixture)."""
    from sqlalchemy.schema import CreateTable

    from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob

    for model in (OpenRouterModelCache, OpenRouterSyncJob):
        ddl = str(CreateTable(model.__table__).compile(dialect=db_session.bind.dialect))
        db_session.execute(text(ddl.replace("CREATE TABLE", "CREATE TEMP TABLE", 1)))
    return db_session


def _twin(db, model_id: str, name: str, prompt: float = 0.000002, completion: float = 0.000008) -> None:
    from core.models.openrouter_cache import OpenRouterModelCache

    db.add(OpenRouterModelCache(
        model_id=model_id, display_name=name, provider=model_id.split("/")[0], description="OpenRouter's words",
        prompt_cost=prompt, completion_cost=completion, context_length=400_000, max_completion_tokens=128_000,
        supports_tools=True, supports_vision=True, supports_streaming=True, category="premium", tags=["tools"],
        input_modalities=["text", "image"], supports_json_mode=True, supports_reasoning=True, status="active",
    ))
    db.flush()


def _route(db, slug: str, model_id: str, status: str = "active") -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, description, context_window, "
        "max_output_tokens, input_cost_per_1k_tokens, output_cost_per_1k_tokens, status) "
        "VALUES (:p, :p, :m, 'Old name', 'Seeded by hand', 8192, 4096, 0.01, 0.03, :s)"),
        {"p": slug, "m": model_id, "s": status})


def _row(db, slug: str, model_id: str):
    return db.execute(text(
        "SELECT display_name, description, context_window, max_output_tokens, input_cost_per_1k_tokens, "
        "output_cost_per_1k_tokens, supports_functions, supports_vision, sourcing, status, input_modalities, "
        "supports_json_mode, supports_reasoning FROM llm_models "
        "WHERE serving_provider = :p AND model_id = :m AND workspace_id IS NULL"),
        {"p": slug, "m": model_id}).mappings().first()


def _ids(db, slug: str) -> list:
    return sorted(r[0] for r in db.execute(text(
        "SELECT model_id FROM llm_models WHERE serving_provider = :p AND model_id LIKE :made_up"),
        {"p": slug, "made_up": "%287%"}))


def _job(db, slug: str):
    return db.execute(text("SELECT status FROM openrouter_sync_jobs WHERE job_type = :t ORDER BY id DESC LIMIT 1"),
                      {"t": f"{slug}_sync"}).mappings().first()


# ── every provider's own list lands, chat models only ───────────────────────


@pytest.mark.parametrize("slug", list(CASES))
def test_each_list_is_read_with_the_key_and_its_chat_models_land(catalog, monkeypatch, slug):
    handler, address, (header, value), chat_ids = CASES[slug]
    requests = _answering(monkeypatch, handler)
    asked = _key(monkeypatch, own=True)
    ws = uuid4()

    result = ProviderCatalogSync(catalog).sync(slug, workspace_id=ws)

    assert asked == [(slug, ws)]
    assert requests and all(str(r.url).split("?")[0] == address for r in requests)
    assert all(r.headers[header] == value and KEY not in str(r.url) for r in requests)
    assert (result["status"], result["models_synced"]) == ("completed", len(chat_ids))
    assert _ids(catalog, slug) == sorted(chat_ids)
    assert all(_row(catalog, slug, m)["status"] == "active" and _row(catalog, slug, m)["sourcing"] == "direct"
               for m in chat_ids)
    assert _job(catalog, slug)["status"] == "completed"


def test_googles_list_is_read_page_by_page(catalog, monkeypatch):
    requests = _answering(monkeypatch, _google)
    _key(monkeypatch, own=True)

    ProviderCatalogSync(catalog).sync("google", workspace_id=uuid4())

    assert len(requests) == 2
    assert [r.url.params.get("pageToken") for r in requests] == [None, "page-2"]
    assert all(r.url.params.get("pageSize") == str(lists.GOOGLE_PAGE_SIZE) for r in requests)


@pytest.mark.parametrize("model_id, chat", [
    ("gpt-287-a", True), ("deepseek-287-chat", True), ("grok-287", True), ("gemini-287-pro", True),
    ("gpt-287-image-1", False), ("gpt-287-realtime", False), ("gpt-287-audio", False),
    ("gpt-287-transcribe", False), ("gpt-287-tts", False), ("text-embedding-287", False),
    ("omni-moderation-287", False), ("whisper-287", False), ("dall-e-287", False), ("sora-287", False),
    ("veo-287", False), ("gemini-287-live", False), ("ft:gpt-287-a:org::abc", False),
])
def test_which_ids_are_chat_models(model_id, chat):
    assert lists.is_chat_id(model_id) is chat


# ── facts: borrowed from OpenRouter, else stated, else empty ────────────────


def test_a_model_with_an_openrouter_entry_takes_its_facts_and_one_without_has_none(catalog, monkeypatch):
    _twin(catalog, "openai/gpt-287-a", "OpenAI: GPT 287 A")
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=True)

    ProviderCatalogSync(catalog).sync("openai", workspace_id=uuid4())

    borrowed = _row(catalog, "openai", "gpt-287-a")
    assert borrowed["display_name"] == "GPT 287 A" and borrowed["description"] == "OpenRouter's words"
    assert (borrowed["context_window"], borrowed["max_output_tokens"]) == (400_000, 128_000)
    assert borrowed["input_cost_per_1k_tokens"] == pytest.approx(0.002)
    assert borrowed["output_cost_per_1k_tokens"] == pytest.approx(0.008)
    assert borrowed["supports_functions"] is True and borrowed["supports_vision"] is True
    assert (borrowed["input_modalities"], borrowed["supports_json_mode"], borrowed["supports_reasoning"]) == (
        ["text", "image"], True, True)

    bare = _row(catalog, "openai", "gpt-287-b")  # size and price not published; abilities not known
    assert (bare["display_name"], bare["context_window"], bare["max_output_tokens"]) == ("gpt-287-b", 0, 0)
    assert bare["input_cost_per_1k_tokens"] is None and bare["output_cost_per_1k_tokens"] is None
    assert bare["supports_functions"] is None and bare["supports_vision"] is None
    assert (bare["input_modalities"], bare["supports_json_mode"], bare["supports_reasoning"]) == (None, None, None)


def test_with_no_openrouter_entry_the_providers_stated_size_is_kept(catalog, monkeypatch):
    _answering(monkeypatch, _google)
    _key(monkeypatch, own=True)

    ProviderCatalogSync(catalog).sync("google", workspace_id=uuid4())

    stated = _row(catalog, "google", "gemini-287-pro")
    assert (stated["display_name"], stated["context_window"], stated["max_output_tokens"]) == (
        "Gemini 287 Pro", 1_048_576, 65_536)
    assert stated["input_cost_per_1k_tokens"] is None  # a price comes only from OpenRouter
    unstated = _row(catalog, "google", "gemini-287-flash")
    assert (unstated["context_window"], unstated["max_output_tokens"]) == (0, 0)


def test_an_alias_names_the_openrouter_ids_tried_after_the_id_itself():
    from core.services.keyed_catalog_sync import twin_candidates

    model = ListedModel("grok-287", aliases=("grok-287-latest",))
    assert twin_candidates("grok", model) == ["x-ai/grok-287", "x-ai/grok-287-latest"]
    assert twin_candidates("google", ListedModel("gemini-287-pro")) == ["google/gemini-287-pro"]


# ── R9: a workspace's key adds; only the install's key retires ──────────────


def test_a_workspaces_own_key_adds_and_never_changes_a_routes_state(catalog, monkeypatch):
    _route(catalog, "openai", "gpt-287-a", status="deprecated")  # the install retired it
    _route(catalog, "openai", "gpt-287-gone")                   # not in this key's list
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=True)

    result = ProviderCatalogSync(catalog).sync("openai", workspace_id=uuid4())

    retired = _row(catalog, "openai", "gpt-287-a")
    assert retired["status"] == "deprecated" and retired["display_name"] == "gpt-287-a"  # facts refreshed
    assert retired["input_cost_per_1k_tokens"] == pytest.approx(0.01)  # no OpenRouter entry: price kept
    assert _row(catalog, "openai", "gpt-287-gone")["status"] == "active"
    assert _row(catalog, "openai", "gpt-287-b")["status"] == "active"
    assert result["deprecated"] == 0


def test_the_installs_key_retires_the_unlisted_and_sets_a_listed_route_active(catalog, monkeypatch):
    _route(catalog, "openai", "gpt-287-a", status="deprecated")
    _route(catalog, "openai", "gpt-287-gone")
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=False)

    result = ProviderCatalogSync(catalog).sync("openai")

    assert _row(catalog, "openai", "gpt-287-a")["status"] == "active"
    assert _row(catalog, "openai", "gpt-287-gone")["status"] == "deprecated"
    assert result["deprecated"] >= 1


def test_the_installs_key_keeps_an_alias_the_list_names(catalog, monkeypatch):
    _route(catalog, "grok", "grok-287-latest")
    _route(catalog, "grok", "grok-287-old")
    _answering(monkeypatch, CASES["grok"][0])
    _key(monkeypatch, own=False)

    ProviderCatalogSync(catalog).sync("grok")

    assert _row(catalog, "grok", "grok-287-latest")["status"] == "active"
    assert _row(catalog, "grok", "grok-287-old")["status"] == "deprecated"


@pytest.mark.parametrize("answer", [{"data": []}, {"data": [{"id": "gpt-287-image-1"}, {"id": "ft:gpt-287:x"}]}])
def test_an_empty_list_or_one_with_no_chat_model_retires_nothing(catalog, monkeypatch, answer):
    _route(catalog, "openai", "gpt-287-gone")
    _answering(monkeypatch, lambda r: httpx.Response(200, json=answer))
    _key(monkeypatch, own=False)

    result = ProviderCatalogSync(catalog).sync("openai")

    assert (result["models_synced"], result["deprecated"]) == (0, 0)
    assert _row(catalog, "openai", "gpt-287-gone")["status"] == "active"


# ── where the edition bills, no model without a price to store is added ──────


def billing(monkeypatch, bills: bool) -> None:
    """The running edition, as it is, with ``billing`` set for the test (``editions.current``)."""
    from dataclasses import replace

    from core import editions

    edition = replace(editions.current(), billing=bills)
    monkeypatch.setattr(editions, "current", lambda: edition)


def _unpriced_route(db, slug: str, model_id: str, status: str) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status) VALUES (:p, :p, :m, 'Old name', 0, 0, :s)"), {"p": slug, "m": model_id, "s": status})


def test_where_the_edition_bills_an_unpriced_model_adds_no_row_and_a_priced_one_does(catalog, monkeypatch, caplog):
    import logging

    billing(monkeypatch, True)
    _twin(catalog, "openai/gpt-287-a", "OpenAI: GPT 287 A")  # priced by its twin; gpt-287-b has none
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=True)

    with caplog.at_level(logging.INFO, logger="core.services.keyed_catalog_sync"):
        result = ProviderCatalogSync(catalog).sync("openai", workspace_id=uuid4())

    assert (result["models_synced"], result["left_out_unpriced"]) == (1, 1)
    assert _row(catalog, "openai", "gpt-287-a")["input_cost_per_1k_tokens"] == pytest.approx(0.002)
    assert _row(catalog, "openai", "gpt-287-b") is None
    assert any("1 left out for want of a price" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("status", ["active", "deprecated", "inactive"])
def test_where_the_edition_bills_an_existing_unpriced_row_is_neither_activated_nor_retired(
        catalog, monkeypatch, status):
    billing(monkeypatch, True)
    _twin(catalog, "openai/gpt-287-a", "OpenAI: GPT 287 A")
    _unpriced_route(catalog, "openai", "gpt-287-b", status)
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=False)  # the install's key: it would set a listed route active

    result = ProviderCatalogSync(catalog).sync("openai")

    row = _row(catalog, "openai", "gpt-287-b")
    assert row["status"] == status  # its state is kept, the listed id protects it from retirement
    assert row["display_name"] == "gpt-287-b"  # its facts are refreshed
    assert result["left_out_unpriced"] == 1


def test_where_the_edition_bills_an_existing_priced_row_is_set_active_as_before(catalog, monkeypatch):
    billing(monkeypatch, True)
    _route(catalog, "openai", "gpt-287-b", status="deprecated")  # priced by hand; no twin for it
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=False)

    ProviderCatalogSync(catalog).sync("openai")

    row = _row(catalog, "openai", "gpt-287-b")
    assert row["status"] == "active" and row["input_cost_per_1k_tokens"] == pytest.approx(0.01)


def test_where_the_edition_bills_a_list_with_nothing_priced_retires_nothing(catalog, monkeypatch):
    billing(monkeypatch, True)
    _route(catalog, "openai", "gpt-287-gone")
    _answering(monkeypatch, CASES["openai"][0])  # neither listed model has a twin
    _key(monkeypatch, own=False)

    result = ProviderCatalogSync(catalog).sync("openai")

    assert (result["models_synced"], result["left_out_unpriced"], result["deprecated"]) == (0, 2, 0)
    assert _row(catalog, "openai", "gpt-287-gone")["status"] == "active"


def test_where_the_edition_does_not_bill_an_unpriced_model_is_added_with_no_price(catalog, monkeypatch):
    billing(monkeypatch, False)
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=True)

    result = ProviderCatalogSync(catalog).sync("openai", workspace_id=uuid4())

    assert (result["models_synced"], result["left_out_unpriced"]) == (2, 0)
    assert _row(catalog, "openai", "gpt-287-b")["input_cost_per_1k_tokens"] is None


def test_the_installs_key_never_retires_a_workspaces_row(catalog, monkeypatch, seed_workspace):
    billing(monkeypatch, False)
    workspace = seed_workspace()
    _route(catalog, "openai", "gpt-287-gone")
    catalog.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, workspace_id) VALUES ('openai', 'openai', 'gpt-287-gone', 'Its own', 0, 0, "
        "'active', CAST(:w AS uuid))"), {"w": workspace})
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=False)

    ProviderCatalogSync(catalog).sync("openai")

    assert _row(catalog, "openai", "gpt-287-gone")["status"] == "deprecated"
    owned = catalog.execute(text("SELECT status FROM llm_models WHERE serving_provider = 'openai' "
                                 "AND model_id = 'gpt-287-gone' AND workspace_id = CAST(:w AS uuid)"),
                            {"w": workspace}).scalar_one()
    assert owned == "active"


# ── a twin with no usable price is no price ─────────────────────────────────

NO_USABLE_PRICE = [(0, 0), (-0.000001, 0.000008)]  # OpenRouter's cache keeps 0 for a price it could not read


@pytest.mark.parametrize("prompt, completion", NO_USABLE_PRICE)
def test_where_the_edition_bills_a_twin_with_no_usable_price_adds_no_row(catalog, monkeypatch, prompt, completion):
    billing(monkeypatch, True)
    _twin(catalog, "openai/gpt-287-a", "OpenAI: GPT 287 A", prompt, completion)
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=True)

    result = ProviderCatalogSync(catalog).sync("openai", workspace_id=uuid4())

    assert (result["models_synced"], result["left_out_unpriced"]) == (0, 2)
    assert _row(catalog, "openai", "gpt-287-a") is None


@pytest.mark.parametrize("bills", [True, False])
@pytest.mark.parametrize("prompt, completion", NO_USABLE_PRICE)
def test_a_twin_with_no_usable_price_never_replaces_a_stored_price(catalog, monkeypatch, bills, prompt, completion):
    billing(monkeypatch, bills)
    _route(catalog, "openai", "gpt-287-a", status="deprecated")  # 0.01 / 0.03, set by hand
    _twin(catalog, "openai/gpt-287-a", "OpenAI: GPT 287 A", prompt, completion)
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=False)

    ProviderCatalogSync(catalog).sync("openai")

    row = _row(catalog, "openai", "gpt-287-a")
    assert (row["input_cost_per_1k_tokens"], row["output_cost_per_1k_tokens"]) == pytest.approx((0.01, 0.03))
    assert row["status"] == "active" and row["context_window"] == 400_000  # its state and facts as before


def test_where_the_edition_does_not_bill_a_twin_with_no_usable_price_leaves_the_price_empty(catalog, monkeypatch):
    billing(monkeypatch, False)
    _twin(catalog, "openai/gpt-287-a", "OpenAI: GPT 287 A", 0, 0)
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=True)

    ProviderCatalogSync(catalog).sync("openai", workspace_id=uuid4())

    row = _row(catalog, "openai", "gpt-287-a")
    assert (row["input_cost_per_1k_tokens"], row["output_cost_per_1k_tokens"]) == (None, None)  # empty, not 0
    assert row["context_window"] == 400_000  # the twin's other facts still land


# ── R10: a failed read changes nothing and never carries the key ────────────


class _Recorded:
    """A session that records the job rows and refuses any catalogue query."""

    def __init__(self):
        self.added = []

    def add(self, obj):
        self.added.append(obj)

    def commit(self):
        pass

    def rollback(self):
        pass

    def query(self, *_a):
        raise AssertionError("a failed sync must not touch the catalogue")

    def execute(self, *_a, **_k):
        raise AssertionError("a failed sync must not write the catalogue")


def _failed_sync(slug: str = "openai") -> tuple:
    db = _Recorded()
    with pytest.raises(Exception) as failed:
        ProviderCatalogSync(db).sync(slug, workspace_id=uuid4())
    return failed.value, db


@pytest.mark.parametrize("status, said", [(401, "OpenAI refused the API key (HTTP 401)"),
                                          (403, "OpenAI refused the API key (HTTP 403)"),
                                          (500, "OpenAI's models list answered HTTP 500")])
def test_a_refusal_or_an_error_is_worded_without_the_key(monkeypatch, status, said):
    _answering(monkeypatch, lambda r: httpx.Response(status, json={"error": {"message": f"bad key {KEY}"}}))
    _key(monkeypatch, own=True)

    error, db = _failed_sync()

    assert isinstance(error, ModelListError) and said in str(error) and KEY not in str(error)
    job = db.added[-1]
    assert (job.job_type, job.status) == ("openai_sync", "failed") and KEY not in str(job.error_details)


def test_an_unreachable_list_is_worded(monkeypatch):
    def unreachable(request):
        raise httpx.ConnectError("name resolution failed", request=request)

    _answering(monkeypatch, unreachable)
    _key(monkeypatch, own=True)

    error, _db = _failed_sync()
    assert "Could not reach OpenAI's models list (ConnectError)" in str(error)


@pytest.mark.parametrize("body", [b"not json", b"[]", b'{"data": "not a list"}'])
def test_a_malformed_answer_changes_nothing(monkeypatch, body):
    _answering(monkeypatch, lambda r: httpx.Response(200, content=body))
    _key(monkeypatch, own=False)

    error, db = _failed_sync()
    assert "not in the form expected" in str(error) and db.added[-1].status == "failed"


def test_an_answer_past_its_byte_cap_is_not_read_on(monkeypatch):
    monkeypatch.setattr(lists, "LIST_MAX_BYTES", 64)
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=False)

    error, _db = _failed_sync()
    assert "larger than 64 bytes" in str(error)


def test_a_list_past_its_model_cap_changes_nothing(monkeypatch):
    monkeypatch.setattr(lists, "LIST_MAX_MODELS", 3)
    _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=False)

    error, _db = _failed_sync()
    assert "more than 3 models" in str(error)


def test_a_list_that_keeps_paging_stops_at_its_page_cap(monkeypatch):
    monkeypatch.setattr(lists, "LIST_MAX_PAGES", 3)
    requests = _answering(monkeypatch, lambda r: httpx.Response(200, json=GOOGLE_PAGE_1))  # always a next page
    _key(monkeypatch, own=False)

    error, _db = _failed_sync("google")
    assert "kept paging past 3 pages" in str(error) and len(requests) == 3


def test_a_list_past_its_deadline_changes_nothing(monkeypatch):
    ticks = iter([0.0])  # the deadline is set at 0; every later look at the clock is past it
    monkeypatch.setattr(lists, "_clock", lambda: next(ticks, lists.LIST_DEADLINE_SECONDS + 1.0))
    requests = _answering(monkeypatch, CASES["openai"][0])
    _key(monkeypatch, own=False)

    error, _db = _failed_sync()
    assert "took longer than" in str(error) and requests == []


def test_no_key_says_so_and_calls_nobody(monkeypatch):
    from core.llm import key_resolver

    monkeypatch.setattr(key_resolver, "resolve_provider_key", lambda *a, **k: None)
    requests = _answering(monkeypatch, CASES["deepseek"][0])

    error, db = _failed_sync("deepseek")

    assert "No DeepSeek API key is available to this workspace" in str(error)
    assert requests == [] and db.added[-1].status == "failed"


def test_under_an_install_lock_on_another_provider_the_list_is_not_read(monkeypatch):
    from core.llm import model_policy_install
    from core.llm.model_policy_install import InstallModelPolicy

    lock = InstallModelPolicy(provider="bedrock", allowed_models=("m",), default_model="m", system_model="m",
                              embedding_model="e")
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: lock)
    requests = _answering(monkeypatch, CASES["openai"][0])
    db = _Recorded()

    result = ProviderCatalogSync(db).sync("openai", workspace_id=uuid4())

    assert result["status"] == "skipped" and requests == [] and db.added == []


# ── the four are syncable, through the same door ────────────────────────────


def test_the_four_lists_are_syncable():
    assert {"openai", "google", "deepseek", "grok"} <= set(SYNCABLE_PROVIDERS)
    assert SYNCABLE_PROVIDERS[0] == "openrouter"  # first: the others borrow from its cache


@pytest.mark.parametrize("named, slug", [("openai", "openai"), ("xai", "grok"), ("x-ai", "grok"),
                                         ("google", "google"), ("deepseek", "deepseek")])
def test_the_dispatch_sends_each_name_to_its_keyed_list(monkeypatch, named, slug):
    from core.services import keyed_catalog_sync

    seen = []
    monkeypatch.setattr(keyed_catalog_sync, "run_keyed_sync",
                        lambda catalog, provider, workspace_id=None: seen.append((provider, workspace_id)) or {})
    ProviderCatalogSync(NS()).sync(named, workspace_id="ws-1")
    assert seen == [(slug, "ws-1")]


def test_the_sync_route_takes_a_keyed_list_and_says_when_it_ran(catalog, monkeypatch):
    from api.llm_marketplace import sync_provider, sync_status

    _answering(monkeypatch, CASES["deepseek"][0])
    _key(monkeypatch, own=True)
    assert sync_status(db=catalog)["last_synced"]["deepseek"] is None

    result = sync_provider("deepseek", ctx=NS(workspace_id=uuid4()), db=catalog)

    assert result["status"] == "completed" and "deepseek" in sync_status(db=catalog)["syncable"]
    assert sync_status(db=catalog)["last_synced"]["deepseek"] is not None
