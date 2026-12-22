# LLM Provider Management

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [.gitignore](.gitignore)
- [docs/ANALYTICS-COST-TRACKING.md](docs/ANALYTICS-COST-TRACKING.md)
- [docs/PRDS/126-BUSINESS-KNOWLEDGE-GRAPH.md](docs/PRDS/126-BUSINESS-KNOWLEDGE-GRAPH.md)
- [docs/testing/CUSTOMER-NIGHTS-PLAN.md](docs/testing/CUSTOMER-NIGHTS-PLAN.md)
- [frontend/components/settings/sections/models/models-section.tsx](frontend/components/settings/sections/models/models-section.tsx)
- [frontend/components/settings/sections/credential-store/credential-store-section.tsx](frontend/components/settings/sections/credential-store/credential-store-section.tsx)
- [frontend/components/settings/shell/use-system-settings.ts](frontend/components/settings/shell/use-system-settings.ts)
- [frontend/lib/api/credentials.ts](frontend/lib/api/credentials.ts)
- [graphify-out/snapshots/bucket-1-pre-drop.sql](graphify-out/snapshots/bucket-1-pre-drop.sql)
- [orchestrator/.env.example](orchestrator/.env.example)
- [orchestrator/alembic/versions/prd135_drop_bucket_1.py](orchestrator/alembic/versions/prd135_drop_bucket_1.py)
- [orchestrator/api/credentials.py](orchestrator/api/credentials.py)
- [orchestrator/api/system_settings.py](orchestrator/api/system_settings.py)
- [orchestrator/api/user_api_keys.py](orchestrator/api/user_api_keys.py)
- [orchestrator/core/composio/models.py](orchestrator/core/composio/models.py)
- [orchestrator/core/credentials/integration_bridges/__init__.py](orchestrator/core/credentials/integration_bridges/__init__.py)
- [orchestrator/core/credentials/integration_bridges/base.py](orchestrator/core/credentials/integration_bridges/base.py)
- [orchestrator/core/credentials/integration_bridges/shopify.py](orchestrator/core/credentials/integration_bridges/shopify.py)
- [orchestrator/core/credentials/service.py](orchestrator/core/credentials/service.py)
- [orchestrator/core/image_read.py](orchestrator/core/image_read.py)
- [orchestrator/core/llm/clients/anthropic_client.py](orchestrator/core/llm/clients/anthropic_client.py)
- [orchestrator/core/llm/clients/azure_client.py](orchestrator/core/llm/clients/azure_client.py)
- [orchestrator/core/llm/clients/base.py](orchestrator/core/llm/clients/base.py)
- [orchestrator/core/llm/clients/bedrock_client.py](orchestrator/core/llm/clients/bedrock_client.py)
- [orchestrator/core/llm/clients/bedrock_converse.py](orchestrator/core/llm/clients/bedrock_converse.py)
- [orchestrator/core/llm/clients/google_client.py](orchestrator/core/llm/clients/google_client.py)
- [orchestrator/core/llm/clients/grok_client.py](orchestrator/core/llm/clients/grok_client.py)
- [orchestrator/core/llm/clients/huggingface_embedding.py](orchestrator/core/llm/clients/huggingface_embedding.py)
- [orchestrator/core/llm/clients/image_blocks.py](orchestrator/core/llm/clients/image_blocks.py)
- [orchestrator/core/llm/clients/openai_client.py](orchestrator/core/llm/clients/openai_client.py)
- [orchestrator/core/llm/clients/openai_compatible_client.py](orchestrator/core/llm/clients/openai_compatible_client.py)
- [orchestrator/core/llm/manager.py](orchestrator/core/llm/manager.py)
- [orchestrator/core/llm/prompt_cache.py](orchestrator/core/llm/prompt_cache.py)
- [orchestrator/core/llm/turn_cost.py](orchestrator/core/llm/turn_cost.py)
- [orchestrator/core/models/credentials.py](orchestrator/core/models/credentials.py)
- [orchestrator/core/models/system_settings.py](orchestrator/core/models/system_settings.py)
- [orchestrator/core/monitoring/automatos_alerts.py](orchestrator/core/monitoring/automatos_alerts.py)
- [orchestrator/core/monitoring/automatos_logs_api.py](orchestrator/core/monitoring/automatos_logs_api.py)
- [orchestrator/core/seeds/seed_system_settings.py](orchestrator/core/seeds/seed_system_settings.py)
- [orchestrator/core/services/audit_service.py](orchestrator/core/services/audit_service.py)
- [orchestrator/core/services/plugin_cache.py](orchestrator/core/services/plugin_cache.py)
- [orchestrator/modules/attachments/resolver.py](orchestrator/modules/attachments/resolver.py)
- [orchestrator/modules/attachments/validation.py](orchestrator/modules/attachments/validation.py)
- [orchestrator/modules/intake/plan_generator.py](orchestrator/modules/intake/plan_generator.py)
- [orchestrator/tests/test_1057_credential_stats_and_health_reach_their_handlers.py](orchestrator/tests/test_1057_credential_stats_and_health_reach_their_handlers.py)
- [orchestrator/tests/test_1169_google_genai_sdk.py](orchestrator/tests/test_1169_google_genai_sdk.py)
- [orchestrator/tests/test_1170_bedrock_converse.py](orchestrator/tests/test_1170_bedrock_converse.py)
- [orchestrator/tests/test_1180_gemini_images.py](orchestrator/tests/test_1180_gemini_images.py)
- [orchestrator/tests/test_anthropic_image_blocks.py](orchestrator/tests/test_anthropic_image_blocks.py)
- [orchestrator/tests/test_openrouter_prompt_cache.py](orchestrator/tests/test_openrouter_prompt_cache.py)
- [orchestrator/tests/test_p2w2_credentials_null_workspace.py](orchestrator/tests/test_p2w2_credentials_null_workspace.py)
- [orchestrator/tests/test_photo_attachments_go_inline.py](orchestrator/tests/test_photo_attachments_go_inline.py)

</details>



## Purpose and Scope

This page describes how Automatos AI configures LLM service tiers, resolves provider and model settings, manages user-supplied API keys, and exposes model routes through the model catalogue that the model popup reads. The available source excerpts document `SERVICE_CATEGORY_MAP`, settings lookup and credential resolution entry points, BYOK API schemas, and marketplace route metadata. They do not show the `LLMManager` class body or the embeddings and rerank manager implementations, so this page does not infer those implementations. [orchestrator/core/llm/manager.py:40-180](), [orchestrator/core/seeds/seed_system_settings.py:35-71](), [orchestrator/api/user_api_keys.py:31-77]()

Sources: `orchestrator/core/llm/manager.py`, `orchestrator/core/seeds/seed_system_settings.py`, `orchestrator/api/user_api_keys.py`

---

## LLMManager Initialization & Service Tiers

`manager.py` describes the main LLM manager as the component responsible for provider selection and configuration, including per-service configuration through system settings. The supplied excerpt identifies settings-resolution functions and provider classes imported by the module, but does not include the manager class definition or its initialization method. [orchestrator/core/llm/manager.py:1-36]()

### Canonical Service Tiers

`SERVICE_CATEGORY_MAP` maps service names to three configuration categories: `orchestrator_llm`, `system_llm`, and `embeddings`. The Auto tier is used for `orchestrator` and `heartbeat`; the System tier includes services such as `chatbot`, `codegraph`, `rag`, `planner`, and `verifier`; and the Embeddings tier is assigned to `embeddings`. The mapping also includes `decision_adapter` in the System tier. [orchestrator/core/llm/manager.py:40-67]()

The settings seed describes `orchestrator_llm` as Auto, `system_llm` as System, and `embeddings` as the vectorization model plus chunking and reranking configuration. It generates the shared per-tier setting shape from helper blocks in `llm_tier_settings.py`. [orchestrator/core/seeds/seed_system_settings.py:35-55](), [orchestrator/core/seeds/seed_system_settings.py:58-71]()

| Tier category | Mapped services or purpose | Configuration source |
|---|---|---|
| `orchestrator_llm` | `orchestrator`, `heartbeat` | System settings |
| `system_llm` | Internal services including `chatbot`, `rag`, `nl2sql`, `planner`, and `verifier` | System settings |
| `embeddings` | `embeddings` service; seed documentation includes vectorization, chunking, and reranking settings | System settings |

Sources: `orchestrator/core/llm/manager.py`, `orchestrator/core/seeds/seed_system_settings.py`

### Settings Lookup and Provider/Model Selection

`read_system_setting(category, key)` queries `SystemSetting` by category and key, returns the stored value or `None`, and closes its database session in a `finally` block. Unlike the lenient wrapper, it allows read failures to propagate. `get_system_setting` wraps that read and returns the default when the setting is absent or a read fails. [orchestrator/core/llm/manager.py:70-120]()

`get_provider_and_model_from_settings(service_name)` resolves the service’s tier using `SERVICE_CATEGORY_MAP`, then reads `provider` (falling back to `llm_provider`) and `model` (falling back to `llm_model`). It raises `ValueError` if either provider or model is unset rather than choosing a hard-coded provider/model pair. [orchestrator/core/llm/manager.py:123-153]()

**Settings resolution: natural-language work to code entities**

```mermaid
flowchart LR
    subgraph "Natural Language Space"
        AgentReasoning["Agent reasoning request"]
        InternalWork["Internal service call"]
        Vectorization["Embedding or vectorization request"]
    end

    subgraph "Code Entity Space"
        ServiceMap["SERVICE_CATEGORY_MAP"]
        ProviderModel["get_provider_and_model_from_settings"]
        SettingRead["get_system_setting"]
        StrictRead["read_system_setting"]
        SettingRow["SystemSetting"]
        AutoTier["orchestrator_llm"]
        SystemTier["system_llm"]
        EmbeddingsTier["embeddings"]
    end

    AgentReasoning --> ServiceMap
    InternalWork --> ServiceMap
    Vectorization --> ServiceMap
    ServiceMap --> AutoTier
    ServiceMap --> SystemTier
    ServiceMap --> EmbeddingsTier
    AutoTier --> ProviderModel
    SystemTier --> ProviderModel
    EmbeddingsTier --> ProviderModel
    ProviderModel --> SettingRead
    SettingRead --> StrictRead
    StrictRead --> SettingRow
```

Sources: `orchestrator/core/llm/manager.py`

### Provider Classes

`manager.py` imports provider implementations for OpenAI, Anthropic, Google, Azure, Hugging Face, Bedrock, Grok, and OpenAI-compatible providers. The excerpt shows the imports and the registry helpers `get_spec`, `env_api_key`, and `ADAPTER_OPENAI_COMPATIBLE`; it does not show the manager’s provider-instantiation logic. [orchestrator/core/llm/manager.py:19-32]()

For the OpenAI provider, `_initialize_client` uses `self.config.api_key` or `config.OPENAI_API_KEY`. If neither is available, it logs a warning and leaves `self.client` as `None`, deferring failure until a generation request. With a key present, it constructs the SDK client and passes optional base URL and organization settings. [orchestrator/core/llm/clients/openai_client.py:36-63]()

Sources: `orchestrator/core/llm/manager.py`, `orchestrator/core/llm/clients/openai_client.py`

---

## Embeddings & Rerank Managers

The settings seed places embeddings configuration in the `embeddings` category and describes that category as containing vectorization model, chunking, and reranking settings. The service map assigns the `embeddings` service to that category. [orchestrator/core/seeds/seed_system_settings.py:58-71](), [orchestrator/core/llm/manager.py:65-67]()

The `EmbeddingConfig` dataclass defines configuration for embedding providers, including `provider`, `model`, `dimension`, `api_key`, `base_url`, and `cache_dir`. The `dimension` field defaults to `_get_system_dimension()`, which reads the embedding dimension from system settings under the `embeddings` category and `dimensions` key, falling back to 2048 if the database is unavailable. [orchestrator/core/llm/clients/base.py:156-164](), [orchestrator/core/llm/clients/base.py:22-41]()

The supplied excerpts do not include the implementation of an `EmbeddingManager`, a rerank manager, or their provider-selection functions. Consequently, provider-specific embedding and reranking behavior cannot be established from the available code content. The following diagram shows only the documented settings-tier relationship, not runtime manager calls. [orchestrator/core/seeds/seed_system_settings.py:35-55](), [orchestrator/core/seeds/seed_system_settings.py:58-71]()

**Embeddings and reranking configuration boundary**

```mermaid
flowchart LR
    subgraph "Natural Language Space"
        Vectorization["Vectorization work"]
        Chunking["Document chunking configuration"]
        Reranking["Reranking configuration"]
    end

    subgraph "Code Entity Space"
        EmbeddingsService["SERVICE_CATEGORY_MAP embeddings"]
        EmbeddingsCategory["embeddings settings category"]
        SeedBuilder["_llm_tier_settings"]
        TierRoute["tier_route_settings"]
        EmbeddingConfig["EmbeddingConfig"]
        GetSystemDimension["_get_system_dimension"]
        SystemSetting["SystemSetting"]
    end

    Vectorization --> EmbeddingsService
    Chunking --> EmbeddingsCategory
    Reranking --> EmbeddingsCategory
    EmbeddingsService --> EmbeddingsCategory
    EmbeddingsCategory --> SeedBuilder
    SeedBuilder --> TierRoute
    EmbeddingsCategory --> GetSystemDimension
    GetSystemDimension --> SystemSetting
    EmbeddingConfig --> GetSystemDimension
```

Sources: `orchestrator/core/llm/manager.py`, `orchestrator/core/seeds/seed_system_settings.py`, `orchestrator/core/llm/clients/base.py`

---

## 3-Tier API Key Resolution & Validation

The manager module’s `get_credential_data(provider, environment, service_name)` is documented as a prioritized credential resolver. The excerpt lists six strategies: an explicit system-setting credential-name mapping, standard environment/provider credential names, variants without the `_api` suffix, provider-name variations, credential-type lookup, and environment variables. A 300-second `TTLCache` decorates the function. The provided excerpt ends before the function body, so it does not establish the precise control flow or precedence beyond the documented list. [orchestrator/core/llm/manager.py:156-180]()

For user BYOK, `api/user_api_keys.py` defines a `/api/keys` router and schemas for creating, listing, validating, and returning user API keys. `ApiKeyOut` exposes a masked key rather than the raw secret, and the module imports the platform encryption service and provider registry. [orchestrator/api/user_api_keys.py:17-37](), [orchestrator/api/user_api_keys.py:42-87]()

The visible credential-resolution description and BYOK API definitions do not establish that BYOK is the first tier in the manager’s runtime resolver. They document separate mechanisms; their exact runtime precedence cannot be confirmed from the supplied excerpts. The table therefore distinguishes the documented mechanisms instead of asserting a complete ordering.

| Mechanism | What the supplied code establishes |
|---|---|
| User BYOK | `/api/keys` exposes user-key schemas; the module imports `get_encryption_service` and the provider registry. |
| Credential store | `get_credential_data` documents credential-name, naming-pattern, provider-name, and credential-type lookup strategies. |
| Environment | The resolver’s documented strategy list includes environment-variable fallback. `OpenAIProvider` specifically falls back from `self.config.api_key` to `config.OPENAI_API_KEY`. |

Sources: `orchestrator/api/user_api_keys.py`, `orchestrator/core/llm/manager.py`, `orchestrator/core/llm/clients/openai_client.py`

### BYOK Key Validation

`ApiKeyCreate` accepts a provider, raw API key, optional display name, optional base URL, and optional Anthropic workspace ID. The module defines validation result schemas and provider-specific key-check helpers. For example, `_check_openai` calls the OpenAI models list; `_check_anthropic` calls the Anthropic models list and can include workspace headers; `_check_google` uses a client constructed from the supplied key; and `_check_openai_compatible` obtains provider routing information from the registry. [orchestrator/api/user_api_keys.py:42-64](), [orchestrator/api/user_api_keys.py:152-183]()

The supplied excerpt does not include the save endpoint’s complete implementation, so it does not establish exactly when each helper is invoked or how a validation result changes the persisted key’s active status. [orchestrator/api/user_api_keys.py:152-183]()

### Key state and who pays

Each saved key records when a person saved it and who (`user_api_keys.set_at`, `set_by`; PRD-293 US-210); `GET /api/keys` and the save's answer give `set_at` and that person's name as `set_by_name`, never the key. A key saved with no person behind the request records neither, and a key saved before this was recorded answers both as `null`.

Each saved key has a state, `works`, `refused` or `not_checked`, with when it was checked (`user_api_keys.check_status`, `checked_at`). Save, **Test**, the daily key check and a call the provider refuses for the key itself write it. A workspace's own key counts only while that provider's "use my key" switch is on. Where the edition bills, a refused key stops that workspace's calls to the provider, with a sentence that names the key and says to replace it or switch it off to run on credits; where it does not bill, the install's key takes over (`orchestrator/core/llm/refused_key.py`).

One function answers, for a workspace and a provider, whether it can be called, who pays and, when it cannot, why: `workspace_provider_access` in `orchestrator/services/provider_access.py`. Who pays is one of `own_key` ("Your key"), `credits` ("Paid with credits", the install's key where the edition bills), `install_key` ("Install's key", where it does not bill), `free` and `own_server` ("Your server"). The model popup, the model saves and Auto all read it, and it agrees with the key the call uses. With `WORKSPACE_KEYS_ALLOWED` off, the install keeps model keys to itself: the key routes refuse a workspace's own key and the resolver skips it.

### Why a control is locked

`GET /api/models/policy` says, before any save, what the operator's model policy locks (PRD-293 US-216, `orchestrator/core/llm/model_policy_locks.py`). Locked or not, the answer carries `workspace_keys_allowed` (false: the install keeps model keys to itself) and `controls`, one `{locked, reason}` per control: `provider`, `model`, `embeddings`, `install_keys`, `workspace_keys` and `use_own_key`. A reason is a sentence that names the operator and the rule, never a person. Under an install lock every control is locked; with keys kept to the install, `workspace_keys` and `use_own_key` are, and their reason is that one, because the server refuses for it first. The facts change nothing the server refuses; `orchestrator/tests/test_prd293_us216_lock_reasons.py` holds each control to the check that refuses its write.

Sources: `orchestrator/api/user_api_keys.py`, `orchestrator/api/models_endpoints.py`, `orchestrator/core/llm/model_policy_locks.py`

---

## Provider Auto-Detection & OpenAI-Compatible Generic Adapter

The provider registry is used by the BYOK API. The BYOK module derives `SUPPORTED_PROVIDERS` from `provider_registry.byok_slugs()` and checks provider specifications to identify OpenAI-compatible providers that use a models-list validation mode. The manager module imports `get_spec`, `env_api_key`, and `ADAPTER_OPENAI_COMPATIBLE`. [orchestrator/api/user_api_keys.py:23-36](), [orchestrator/api/user_api_keys.py:123-131](), [orchestrator/core/llm/manager.py:28-32]()

The provided excerpts do not show the generic adapter’s request execution path, so the diagram focuses on the registry and route metadata rather than claiming a particular call sequence.

**Provider registry and route metadata**

```mermaid
sequenceDiagram
    participant User as "Workspace user"
    participant Keys as "api/user_api_keys.py"
    participant Registry as "core/llm/providers.py provider_registry"

    User->>Keys: "Submit provider and API key"
    Keys->>Registry: "byok_slugs()"
    Keys->>Registry: "get_spec(provider)"
    Registry-->>Keys: "ProviderSpec"
```

Sources: `orchestrator/api/user_api_keys.py`, `orchestrator/core/llm/manager.py`

---

## The Model Catalogue & Route Management

A model is a route: one `llm_models` row per serving provider and model id, so the same model served by NVIDIA and by OpenRouter is two routes with two prices. The catalogue (`GET /api/marketplace/llm/catalog`, `orchestrator/api/llm_marketplace.py` and `orchestrator/services/model_catalog_read.py`) lists every route a workspace may choose and says, for each, whether this workspace can call it, who pays, and why it cannot be chosen for the purpose asked. The model popup reads it wherever a model is chosen (an agent, Auto, the install's defaults), with the providers this workspace can call first.

Nothing is added to a workspace before it is used. Choosing a model saves its route on the agent (`PUT /api/agents/{id}/model-config`) or on Auto (`PUT /api/workspaces/current/orchestrator`); each save refuses a model under the install lock, a model the workspace quarantined (`workspace_models.approval_status`), a model outside the owner's limit while the limit is on (off by default; `/api/models/limit/*`), and a change to a model the workspace cannot call, with the reason. A save that keeps the model the agent already holds is never refused for want of a key. A model a workspace adds itself, on its own model server or as a named Azure deployment, is its own `llm_models` row (`workspace_id` set), listed and called for that workspace alone.

Each provider's list is refreshed from the provider: when a key that works is saved, once a day for every provider the install can call (job `models.catalog_refresh`), and by a system admin with **Update list** in Settings → Models (`POST /api/marketplace/llm/sync/{provider}`). Keys and models are managed in **Settings → Models**.

Sources: `orchestrator/api/llm_marketplace.py`, `orchestrator/services/model_catalog_read.py`, `orchestrator/services/model_choice.py`, `orchestrator/api/agent_model_config.py`

---

## Configuration UI

The install's database-backed settings (in place of `.env` values) are read and written through `frontend/lib/api/system-settings.ts`: rows by category, each with where its value comes from (`source`: default, set here, or the environment) and whether only the environment can change it (`locked`); `bulkUpdateSettings` for a save (each row saved here is marked `set_here`), `resetSetting` for one row and `resetSettingsToDefaults` for one category. There is no single System Settings screen: each category belongs to a Settings section, and each section draws its own cards "For the whole install" for the install's operator. [frontend/lib/api/system-settings.ts](), [frontend/components/settings/shell/use-system-settings.ts]()

- **Models** draws the operator's cards after the workspace's: the three tiers (the platform default for Auto `orchestrator_llm`, the system model `system_llm`, and `embeddings`), reranking (one switch and the Cohere key), the install's provider keys, the model lists and the install's Azure deployments (`frontend/components/settings/sections/models/install-cards.tsx`).
- **Voice** has the operator's card with the install's voice settings (`frontend/components/settings/sections/voice/`).
- **Socials** has the operator's card with the install's Socials switch and the category's reset (`frontend/components/settings/sections/socials/`).
- **Limits** has the workspace's own spending limit, which owners and admins set (`frontend/components/settings/sections/limits/budget/`), and the operator's card with the install's daily spend limit and request limits (`frontend/components/settings/sections/limits/`).
- The Platform sections: **Logging** (`sections/logging/`), **Prompts** (`sections/prompts/`), **Blocked actions** (the Composio deny list, `sections/blocked-actions/`) and **Icons** (`sections/icons/`), all under `frontend/components/settings/`.
- A section's live keys that a person rarely changes (for example Socials' post action list) are in the folded **Advanced** card the page draws under that section (`frontend/components/settings/shell/advanced/`).

Which section holds what, and the routes each calls, are in [Settings panels](../frontend-architecture/settings-panels.md).

On the two chat tiers the model is one closed model field that opens the model popup, so a model that is not in the catalogue cannot be saved; a pick writes the tier's `provider` and `model` rows together. The Embeddings card keeps its own provider and model rows. A row the environment holds is drawn locked with that reason. [frontend/components/settings/sections/models/tier-card.tsx]()

The seed script ensures that when system settings are updated or created, existing user values are preserved, while `default_value`, `description`, `validation`, and `required`/`sensitive` flags are updated. New settings are created with their `default_value` as the initial value. [orchestrator/core/seeds/seed_system_settings.py:5-16]()

Sources: `frontend/lib/api/system-settings.ts`, `frontend/components/settings/sections/models/install-cards.tsx`, `orchestrator/core/seeds/seed_system_settings.py`

---