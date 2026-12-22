"""PRD-287 Wave 2 (US-203, D27): Bedrock refreshes from its own list, read with the install's own credentials.

* The list is what the install's account can call for chat in its region: its system-defined inference
  profiles of text models, then its on-demand text models. Embeddings, image, legacy and reranker models,
  application profiles and models served only through a profile are left out.
* The read is bounded (pages, entries, a deadline) and validated; a refusal, missing credentials, a timeout,
  a cap reached or an answer not in the form expected fails with a plain reason, carrying nothing AWS said.
* The client takes no key: the pod's role, or the environment's credentials only while they count for chat;
  otherwise refused. A workspace's Bedrock key is never read for the list.
* Facts: the built-in table's where it matches the id; else Bedrock's name and nothing else, never the
  table's defaults.
* R9 and R10: listed install routes are set active, the install's unlisted Bedrock routes retired, a
  workspace's never touched; a failure or an empty list changes nothing. Under any lock: nothing.

Bedrock is answered by a fake client (``FakeBedrock``), page by page: no network, no AWS. Real Postgres
where a row is written (``llm_models``; the sync-job table as a temp table, as test_829 makes it).
"""
from __future__ import annotations

import logging
from types import SimpleNamespace as NS
from typing import Any, Dict, Optional, Sequence
from uuid import uuid4

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError, NoCredentialsError, ReadTimeoutError
from sqlalchemy import text

from core.llm import bedrock_catalog, model_policy_install
from core.llm.clients import bedrock_client
from core.llm.model_policy_install import InstallModelPolicy
from core.services import bedrock_list_sync
from core.services import bedrock_model_list as model_list
from core.services.bedrock_model_list import BedrockListError
from core.services.provider_catalog_sync import ProviderCatalogSync
from tests.test_prd287_w2_lists_read_with_a_key import billing

REGION = "eu-west-1"
NOVA = "amazon.nova-pro-v1:0"  # on demand, in the table
SONNET = "anthropic.claude-sonnet-4-5-20250929-v1:0"  # only through a profile; the table matches its prefix
UNKNOWN = "mistral.m287-test-v1:0"  # on demand, not in the table
EMBED = "amazon.titan-embed-text-v2:0"


def _model(model_id: str, name: str, outputs: Sequence[str] = ("TEXT",), types: Sequence[str] = ("ON_DEMAND",),
           status: str = "ACTIVE") -> Dict[str, Any]:
    """One ``FoundationModelSummary`` as the SDK returns it."""
    return {"modelArn": f"arn:aws:bedrock:{REGION}::foundation-model/{model_id}", "modelId": model_id,
            "modelName": name, "providerName": "Test", "inputModalities": ["TEXT"],
            "outputModalities": list(outputs), "responseStreamingSupported": True,
            "inferenceTypesSupported": list(types), "modelLifecycle": {"status": status}}


def _profile(profile_id: str, name: str, model_id: str, kind: str = "SYSTEM_DEFINED") -> Dict[str, Any]:
    """One ``InferenceProfileSummary``: the same model in two regions of its geography."""
    return {"inferenceProfileId": profile_id, "inferenceProfileName": name, "status": "ACTIVE", "type": kind,
            "inferenceProfileArn": f"arn:aws:bedrock:{REGION}::inference-profile/{profile_id}",
            "models": [{"modelArn": f"arn:aws:bedrock:{region}::foundation-model/{model_id}"}
                       for region in (REGION, "eu-central-1")]}


MODELS = (
    _model(NOVA, "Nova Pro"),
    _model(SONNET, "Claude Sonnet 4.5", types=("INFERENCE_PROFILE",)),
    _model(EMBED, "Titan Text Embeddings V2", outputs=("EMBEDDING",)),
    _model("stability.sd287-test-v1:0", "Image 287", outputs=("IMAGE",)),
    _model("meta.l287-old-v1:0", "Old 287", status="LEGACY"),
    _model("cohere.rerank-v3-5:0", "Rerank 3.5"),
    _model(f"{NOVA}:300k", "Nova Pro 300k", types=("PROVISIONED",)),
    _model(UNKNOWN, "M287 Test"),
)
PROFILES = (
    _profile(f"eu.{NOVA}", "EU Nova Pro", NOVA),
    _profile("eu.amazon.titan-embed-287", "EU Titan Embeddings", EMBED),
    _profile(f"eu.{SONNET}", "EU Claude Sonnet 4.5", SONNET),
    _profile("eu.meta.l287-old-v1:0", "EU Old 287", "meta.l287-old-v1:0"),
    _profile("eu.anthropic.not-listed-287", "EU Not listed", "anthropic.not-listed-287"),
    _profile("app-287", "An application profile", NOVA, kind="APPLICATION"),
)
LISTED = [f"eu.{NOVA}", f"eu.{SONNET}", NOVA, UNKNOWN]


class FakeBedrock:
    """Bedrock's control plane, answering from lists; the profiles in pages of ``page_size``."""

    def __init__(self, models: Sequence[Dict[str, Any]] = MODELS, profiles: Sequence[Dict[str, Any]] = PROFILES,
                 page_size: int = 1000, failure: Optional[Exception] = None, models_answer: Any = None,
                 profiles_answer: Any = None) -> None:
        self.models, self.profiles, self.page_size = list(models), list(profiles), page_size
        self.failure, self.models_answer, self.profiles_answer = failure, models_answer, profiles_answer
        self.calls: list = []

    def list_foundation_models(self, **params: Any) -> Any:
        self.calls.append(("ListFoundationModels", params))
        if self.failure is not None:
            raise self.failure
        return self.models_answer if self.models_answer is not None else {"modelSummaries": self.models}

    def list_inference_profiles(self, **params: Any) -> Any:
        self.calls.append(("ListInferenceProfiles", params))
        if self.profiles_answer is not None:
            return self.profiles_answer
        start = int(params.get("nextToken") or 0)
        end = start + self.page_size
        answer: Dict[str, Any] = {"inferenceProfileSummaries": self.profiles[start:end]}
        return {**answer, "nextToken": str(end)} if end < len(self.profiles) else answer


def answering(monkeypatch, client: FakeBedrock) -> list:
    """Bedrock's list is read from ``client``, and the install may read it; the regions asked are recorded."""
    regions: list = []

    def _client(region: str) -> FakeBedrock:
        regions.append(region)
        return client

    monkeypatch.setattr(model_list, "_client", _client)
    monkeypatch.setattr(bedrock_client, "install_reads_list", lambda: True)
    return regions


def _ids(listed) -> list:
    return [model.model_id for model in listed]


# ── the list ────────────────────────────────────────────────────────────────


def test_the_list_is_the_chat_profiles_then_the_on_demand_text_models(monkeypatch):
    regions = answering(monkeypatch, FakeBedrock())

    listed = model_list.read_bedrock_list(REGION)

    assert _ids(listed) == LISTED
    assert [model.display_name for model in listed] == ["EU Nova Pro", "EU Claude Sonnet 4.5", "Nova Pro", "M287 Test"]
    assert regions == [REGION]


def test_each_operation_asks_for_what_the_install_can_call_for_chat(monkeypatch):
    client = FakeBedrock()
    answering(monkeypatch, client)

    model_list.read_bedrock_list(REGION)

    assert client.calls == [("ListFoundationModels", {"byOutputModality": "TEXT"}),
                            ("ListInferenceProfiles", {"typeEquals": "SYSTEM_DEFINED", "maxResults": 1000})]


def test_the_profiles_are_read_page_by_page(monkeypatch):
    client = FakeBedrock(page_size=2)
    answering(monkeypatch, client)

    assert _ids(model_list.read_bedrock_list(REGION)) == LISTED
    tokens = [params.get("nextToken") for name, params in client.calls if name == "ListInferenceProfiles"]
    assert tokens == [None, "2", "4"]


def test_an_entry_without_a_usable_id_is_skipped(monkeypatch):
    junk = ["not an entry", {"modelId": 287}, {**_model(NOVA, "x"), "modelId": "no-dot"}, {}]
    answering(monkeypatch, FakeBedrock(models=[*junk, *MODELS]))

    assert _ids(model_list.read_bedrock_list(REGION)) == LISTED


@pytest.mark.parametrize("client", [
    FakeBedrock(models_answer=["not", "an", "object"]),
    FakeBedrock(models_answer={"modelSummaries": {"not": "a list"}}),
    FakeBedrock(profiles_answer={"inferenceProfileSummaries": "not a list"}),
    FakeBedrock(profiles_answer={"inferenceProfileSummaries": [], "nextToken": 287}),
    FakeBedrock(profiles_answer={"inferenceProfileSummaries": [], "nextToken": "t" * 2049}),
])
def test_an_answer_not_in_the_form_expected_fails(monkeypatch, client):
    answering(monkeypatch, client)

    with pytest.raises(BedrockListError, match="not in the form expected"):
        model_list.read_bedrock_list(REGION)


def test_more_profile_pages_than_the_cap_fail(monkeypatch):
    monkeypatch.setattr(model_list, "LIST_MAX_PAGES", 2)
    answering(monkeypatch, FakeBedrock(page_size=1))

    with pytest.raises(BedrockListError, match="pages"):
        model_list.read_bedrock_list(REGION)


def test_more_entries_than_the_cap_fail(monkeypatch):
    monkeypatch.setattr(model_list, "LIST_MAX_ENTRIES", len(MODELS) + 1)
    answering(monkeypatch, FakeBedrock())

    with pytest.raises(BedrockListError, match="more than"):
        model_list.read_bedrock_list(REGION)


def test_a_read_past_its_deadline_fails(monkeypatch):
    ticks = iter([0.0, model_list.LIST_DEADLINE_SECONDS + 1])
    monkeypatch.setattr(model_list, "_clock", lambda: next(ticks))
    answering(monkeypatch, FakeBedrock())

    with pytest.raises(BedrockListError, match="too long"):
        model_list.read_bedrock_list(REGION)


ARN_TEXT = "User: arn:aws:sts::123456789012:assumed-role/r287/s287 is not authorized"


def _refused(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": ARN_TEXT}}, "ListFoundationModels")


@pytest.mark.parametrize("failure, plain", [
    (_refused("AccessDeniedException"), model_list.ACCESS_DENIED),
    (_refused("ThrottlingException"), model_list.THROTTLED),
    (_refused("ValidationException"), model_list.REFUSED.format(code="ValidationException")),
    (NoCredentialsError(), model_list.NO_CREDENTIALS),
    (ReadTimeoutError(endpoint_url="https://bedrock.test"), model_list.TOO_SLOW),
    (EndpointConnectionError(endpoint_url="https://bedrock.test"), model_list.UNREACHABLE),
])
def test_a_failure_is_worded_plainly_with_nothing_aws_said(monkeypatch, failure, plain):
    answering(monkeypatch, FakeBedrock(failure=failure))

    with pytest.raises(BedrockListError) as raised:
        model_list.read_bedrock_list(REGION)

    assert str(raised.value) == plain
    assert "arn:" not in str(raised.value) and "123456789012" not in str(raised.value)
    assert raised.value.__cause__ is None and raised.value.__suppress_context__


def test_access_denied_names_the_two_permissions_the_role_needs():
    assert "bedrock:ListFoundationModels" in model_list.ACCESS_DENIED
    assert "bedrock:ListInferenceProfiles" in model_list.ACCESS_DENIED


# ── the client: the install's own credentials only ──────────────────────────


def _install(monkeypatch, role: bool, environment: bool) -> list:
    """The install's two switches; boto3's client constructor recorded, never run."""
    from config import config

    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", role)
    monkeypatch.setattr(config, "BEDROCK_USES_ENVIRONMENT_CREDENTIALS", environment)
    built: list = []
    monkeypatch.setattr(bedrock_client, "boto3", NS(client=lambda *args, **kwargs: built.append((args, kwargs))))
    return built


def test_the_list_client_is_refused_when_the_install_may_use_no_credentials(monkeypatch):
    built = _install(monkeypatch, role=False, environment=False)

    assert bedrock_client.install_reads_list() is False
    with pytest.raises(ValueError, match="install's own AWS credentials"):
        bedrock_client.list_client(REGION)
    assert built == []


@pytest.mark.parametrize("role, environment", [(True, False), (False, True)])
def test_the_list_client_is_bounded_and_carries_no_key(monkeypatch, role, environment):
    built = _install(monkeypatch, role=role, environment=environment)

    bedrock_client.list_client(REGION)

    (args, kwargs), = built
    assert args == ("bedrock",) and set(kwargs) == {"config"}  # the default chain: no key is passed
    config = kwargs["config"]
    assert (config.region_name, config.connect_timeout, config.read_timeout) == (
        REGION, bedrock_client.LIST_CONNECT_TIMEOUT_SECONDS, bedrock_client.LIST_READ_TIMEOUT_SECONDS)
    assert config.retries == {"total_max_attempts": bedrock_client.LIST_TOTAL_ATTEMPTS, "mode": "standard"}


# ── on Postgres (CI) ────────────────────────────────────────────────────────


@pytest.fixture
def catalog(db_session, monkeypatch):
    """The real llm_models, the sync-job table as a temp table; no lock; the install in ``eu-west-1``; an
    edition that does not bill unless the test says so."""
    from sqlalchemy.schema import CreateTable

    from config import config
    from core.models.openrouter_cache import OpenRouterSyncJob

    ddl = str(CreateTable(OpenRouterSyncJob.__table__).compile(dialect=db_session.bind.dialect))
    db_session.execute(text(ddl.replace("CREATE TABLE", "CREATE TEMP TABLE", 1)))
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr(config, "AWS_REGION", REGION)
    billing(monkeypatch, False)
    return db_session


def _route(db, model_id: str, status: str, workspace_id: Optional[str] = None,
           price: Optional[float] = None) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, workspace_id, input_cost_per_1k_tokens, output_cost_per_1k_tokens) "
        "VALUES ('aws_bedrock', 'bedrock', :m, 'Old name', 1000, 100, :s, CAST(:w AS uuid), :c, :c)"),
        {"m": model_id, "s": status, "w": workspace_id, "c": price})


def _row(db, model_id: str, workspace_id: Optional[str] = None) -> Dict[str, Any]:
    return dict(db.execute(text(
        "SELECT status, display_name, context_window, max_output_tokens, input_cost_per_1k_tokens, "
        "output_cost_per_1k_tokens, supports_functions, supports_vision, sourcing FROM llm_models "
        "WHERE serving_provider = 'bedrock' AND model_id = :m AND workspace_id IS NOT DISTINCT FROM "
        "CAST(:w AS uuid)"), {"m": model_id, "w": workspace_id}).mappings().one())


def test_bedrock_is_syncable_and_says_when_it_ran(catalog, monkeypatch):
    from api.llm_marketplace import sync_status

    answering(monkeypatch, FakeBedrock())
    assert "bedrock" in sync_status(db=catalog)["syncable"]
    assert sync_status(db=catalog)["last_synced"]["bedrock"] is None
    ProviderCatalogSync(catalog).sync("bedrock")
    assert sync_status(db=catalog)["last_synced"]["bedrock"] is not None


def test_an_install_with_no_lock_gets_bedrocks_own_list_for_its_region(catalog, monkeypatch):
    regions = answering(monkeypatch, FakeBedrock())

    result = ProviderCatalogSync(catalog).sync("bedrock")

    assert (result["status"], result["models_synced"], result["region"]) == ("completed", len(LISTED), REGION)
    assert regions == [REGION]
    assert all(_row(catalog, model_id)["status"] == "active" for model_id in LISTED)
    assert catalog.execute(text("SELECT status FROM openrouter_sync_jobs WHERE job_type = 'bedrock_sync' "
                                "ORDER BY id DESC LIMIT 1")).scalar() == "completed"


@pytest.mark.parametrize("model_id", [f"eu.{NOVA}", f"eu.{SONNET}", NOVA])
def test_an_id_the_table_matches_gets_the_tables_facts(catalog, monkeypatch, model_id):
    answering(monkeypatch, FakeBedrock())

    ProviderCatalogSync(catalog).sync("bedrock")

    row, meta = _row(catalog, model_id), bedrock_catalog.table_metadata(model_id)
    assert (row["display_name"], row["context_window"], row["input_cost_per_1k_tokens"], row["sourcing"]) == (
        meta.display_name, meta.context_window, meta.input_cost_per_1k_tokens, "direct")


def test_an_id_the_table_does_not_match_gets_bedrocks_name_and_nothing_guessed(catalog, monkeypatch):
    answering(monkeypatch, FakeBedrock())
    assert bedrock_catalog.table_metadata(UNKNOWN) is None

    ProviderCatalogSync(catalog).sync("bedrock")

    row = _row(catalog, UNKNOWN)
    assert row["display_name"] == "M287 Test"
    assert (row["context_window"], row["max_output_tokens"]) == (0, 0)
    assert (row["input_cost_per_1k_tokens"], row["output_cost_per_1k_tokens"]) == (None, None)
    assert (row["supports_functions"], row["supports_vision"]) == (None, None)
    assert row["context_window"] != bedrock_catalog.DEFAULT_BEDROCK_CONTEXT_WINDOW  # never the table's defaults


def test_the_install_list_retires_its_unlisted_routes_and_never_a_workspaces(catalog, monkeypatch, seed_workspace):
    workspace = seed_workspace()
    _route(catalog, "bedrock.r287-gone-v1:0", "active")
    _route(catalog, "bedrock.r287-gone-v1:0", "active", workspace_id=workspace)
    _route(catalog, UNKNOWN, "inactive")  # listed: the install's list sets it active
    answering(monkeypatch, FakeBedrock())

    result = ProviderCatalogSync(catalog).sync("bedrock")

    assert result["deprecated"] >= 1
    assert _row(catalog, "bedrock.r287-gone-v1:0")["status"] == "deprecated"
    assert _row(catalog, "bedrock.r287-gone-v1:0", workspace)["status"] == "active"
    assert _row(catalog, UNKNOWN)["status"] == "active"


def test_an_empty_list_changes_no_rows_state(catalog, monkeypatch):
    _route(catalog, "bedrock.r287-kept-v1:0", "active")
    answering(monkeypatch, FakeBedrock(models=(), profiles=()))

    result = ProviderCatalogSync(catalog).sync("bedrock")

    assert (result["status"], result["models_synced"], result["deprecated"]) == ("completed", 0, 0)
    assert _row(catalog, "bedrock.r287-kept-v1:0")["status"] == "active"


def test_a_workspaces_save_reads_with_the_install_credentials_never_its_key(catalog, monkeypatch):
    from core.llm import key_resolver

    def _never(*_args, **_kwargs):
        raise AssertionError("a key was resolved for Bedrock's list")

    monkeypatch.setattr(key_resolver, "resolve_provider_key", _never)
    regions = answering(monkeypatch, FakeBedrock())

    result = ProviderCatalogSync(catalog).sync("bedrock", workspace_id=uuid4())

    assert result["status"] == "completed" and regions == [REGION]


# ── where the edition bills, no id without a price to store is added ────────


def test_where_the_edition_bills_an_unpriced_id_adds_no_row_and_priced_ones_do(catalog, monkeypatch, caplog):
    billing(monkeypatch, True)
    answering(monkeypatch, FakeBedrock())

    with caplog.at_level(logging.INFO, logger=bedrock_list_sync.__name__):
        result = ProviderCatalogSync(catalog).sync("bedrock")

    assert (result["models_synced"], result["left_out_unpriced"]) == (len(LISTED) - 1, 1)
    assert all(_row(catalog, model_id)["status"] == "active" for model_id in LISTED if model_id != UNKNOWN)
    assert catalog.execute(text("SELECT count(*) FROM llm_models WHERE serving_provider = 'bedrock' "
                                "AND model_id = :m"), {"m": UNKNOWN}).scalar_one() == 0
    assert any("1 left out for want of a price" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("status", ["active", "inactive", "deprecated"])
def test_where_the_edition_bills_an_existing_unpriced_row_is_neither_activated_nor_retired(
        catalog, monkeypatch, status):
    billing(monkeypatch, True)
    _route(catalog, UNKNOWN, status)
    answering(monkeypatch, FakeBedrock())

    ProviderCatalogSync(catalog).sync("bedrock")

    row = _row(catalog, UNKNOWN)
    assert row["status"] == status and row["display_name"] == "M287 Test"  # state kept, facts refreshed


def test_where_the_edition_bills_an_existing_priced_row_is_set_active_as_before(catalog, monkeypatch):
    billing(monkeypatch, True)
    _route(catalog, UNKNOWN, "inactive", price=0.004)
    answering(monkeypatch, FakeBedrock())

    ProviderCatalogSync(catalog).sync("bedrock")

    row = _row(catalog, UNKNOWN)
    assert row["status"] == "active" and row["input_cost_per_1k_tokens"] == pytest.approx(0.004)


def test_where_the_edition_does_not_bill_an_unpriced_id_is_added_with_no_price(catalog, monkeypatch):
    answering(monkeypatch, FakeBedrock())  # the fixture's edition does not bill

    result = ProviderCatalogSync(catalog).sync("bedrock")

    assert (result["models_synced"], result["left_out_unpriced"]) == (len(LISTED), 0)
    assert _row(catalog, UNKNOWN)["input_cost_per_1k_tokens"] is None


# ── nothing changes: a lock, no install credentials, a failure ──────────────


class _Untouched:
    """A session that refuses every read and write."""

    def __getattr__(self, name):
        raise AssertionError(f"the catalogue was touched ({name})")


@pytest.mark.parametrize("locked_to", ["bedrock", "own_server"])
def test_under_any_install_lock_the_list_is_not_read(monkeypatch, locked_to):
    lock = InstallModelPolicy(provider=locked_to, allowed_models=("m",), default_model="m", system_model="m",
                              embedding_model="e")
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: lock)
    client = FakeBedrock()
    answering(monkeypatch, client)

    result = ProviderCatalogSync(_Untouched()).sync("bedrock")

    assert (result["status"], result["models_synced"]) == ("skipped", 0)
    assert client.calls == []


def test_an_install_that_may_use_no_credentials_skips_the_list(monkeypatch):
    """The rule as written (``install_reads_list`` not replaced): both switches off, a workspace's Save."""
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    _install(monkeypatch, role=False, environment=False)
    client = FakeBedrock()
    monkeypatch.setattr(model_list, "_client", lambda region: client)

    result = ProviderCatalogSync(_Untouched()).sync("bedrock", workspace_id=uuid4())

    assert (result["status"], result["reason"]) == ("skipped", bedrock_list_sync.SKIPPED_NO_INSTALL_CREDENTIALS)
    assert client.calls == []


class _Recorded:
    """A session that records the job rows and refuses any catalogue read or write."""

    def __init__(self):
        self.added = []

    def add(self, obj):
        self.added.append(obj)

    def commit(self):
        pass

    def rollback(self):
        pass


@pytest.mark.parametrize("client", [
    FakeBedrock(failure=_refused("AccessDeniedException")),
    FakeBedrock(models_answer="not an object"),
    FakeBedrock(page_size=1),  # past the page cap, set below
])
def test_a_failure_changes_no_row_and_records_a_plain_failed_job(monkeypatch, caplog, client):
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    monkeypatch.setattr(model_list, "LIST_MAX_PAGES", 2)
    answering(monkeypatch, client)
    db = _Recorded()

    with caplog.at_level(logging.ERROR, logger=bedrock_list_sync.__name__), pytest.raises(BedrockListError):
        ProviderCatalogSync(db).sync("bedrock")

    job = db.added[-1]
    assert (job.job_type, job.status) == ("bedrock_sync", "failed")
    assert "arn:" not in job.error_details["error"] and "Bedrock" in job.error_details["error"]
    assert any(record.exc_info for record in caplog.records)


# ── the daily refresh takes Bedrock where the install can call it ───────────


@pytest.mark.parametrize("source, api_key, can", [
    ("workload_identity", "", True),   # the pod's own role: no key, and the install can call Bedrock
    ("env", "", False),                # an empty key is no key
    ("env", "AKIA-test", True),
])
def test_the_install_can_refresh_bedrock_on_its_own_role(monkeypatch, source, api_key, can):
    from core.llm import key_resolver
    from core.services import catalog_refresh

    monkeypatch.setattr(key_resolver, "resolve_provider_key", lambda db, provider, **_k: key_resolver.ResolvedKey(
        api_key=api_key, source=source, is_byok=False, provider=provider))
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: NS(close=lambda: None))

    assert catalog_refresh.install_can_refresh("bedrock") is can



# ── which ids the table matches for the list ───────────────────────────────


def _entry_of(meta):
    """The table entry ``meta`` was named from (a profile renames only the display name)."""
    from dataclasses import replace

    return next(key for key, entry in bedrock_catalog.BEDROCK_CATALOG.items()
                if replace(meta, display_name=entry.display_name) == entry)


@pytest.mark.parametrize("model_id, key", [
    (NOVA, NOVA),                                                          # the key itself
    (SONNET, "anthropic.claude-sonnet-4-5"),                               # a date, a version, a revision
    (f"eu.{SONNET}", "anthropic.claude-sonnet-4-5"),                       # after the profile prefix
    ("anthropic.claude-sonnet-4-20250514-v1:0", "anthropic.claude-sonnet-4"),
    ("anthropic.claude-opus-5-v2", "anthropic.claude-opus-5"),             # a version only
    ("ANTHROPIC.CLAUDE-OPUS-5", "anthropic.claude-opus-5"),
])
def test_the_list_matches_a_key_or_the_key_with_a_date_version_or_revision(model_id, key):
    assert _entry_of(bedrock_catalog.table_metadata(model_id)) == key


@pytest.mark.parametrize("model_id", [
    "anthropic.claude-opus-4-7-20991231-v1:0",   # a newer model: opus-4 is only its prefix
    "anthropic.claude-sonnet-4-9",
    "anthropic.claude-opus-5-5-mini-v1:0",
    "amazon.nova-pro-v1:0:300k",                 # a provisioned variant
    "anthropic.claude-opus-5-2099",              # not a date
])
def test_the_list_never_matches_a_key_that_is_only_a_prefix(model_id):
    assert bedrock_catalog.table_metadata(model_id) is None


def test_a_call_still_resolves_a_prefix_as_before():
    newer = "anthropic.claude-opus-4-7-20991231-v1:0"

    assert bedrock_catalog.resolve_bedrock_model_metadata(newer) == bedrock_catalog.BEDROCK_CATALOG[
        "anthropic.claude-opus-4"]
    assert bedrock_catalog.bedrock_model_rates(newer) is not None
