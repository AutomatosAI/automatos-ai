# Marketplace API Reference

> **Models are not a Marketplace item (PRD-287).** The Marketplace has no LLMs tab, for members or signed-out
> visitors, and a model is never added to a workspace. A model is chosen in the model popup wherever a model is
> chosen, and keys and models live in **Settings → Models**; an old `/marketplace?tab=llms` link opens that tab.
> The model catalogue's routes are listed below under "Model catalogue".

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [frontend/components/marketplace/marketplace-agents-tab.tsx](frontend/components/marketplace/marketplace-agents-tab.tsx)
- [frontend/components/marketplace/marketplace-homepage.tsx](frontend/components/marketplace/marketplace-homepage.tsx)
- [frontend/components/marketplace/marketplace-plugin-detail-modal.tsx](frontend/components/marketplace/marketplace-plugin-detail-modal.tsx)
- [frontend/components/marketplace/marketplace-plugins-tab.tsx](frontend/components/marketplace/marketplace-plugins-tab.tsx)
- [frontend/components/marketplace/marketplace-skills-tab.tsx](frontend/components/marketplace/marketplace-skills-tab.tsx)
- [frontend/components/models/use-model-catalog.ts](frontend/components/models/use-model-catalog.ts)
- [orchestrator/api/llm_marketplace.py](orchestrator/api/llm_marketplace.py)
- [orchestrator/api/marketplace_plugins.py](orchestrator/api/marketplace_plugins.py)
- [orchestrator/core/database/migrations/042_openrouter_models_cache.sql](orchestrator/core/database/migrations/042_openrouter_models_cache.sql)
- [orchestrator/scripts/seed_llm_marketplace.py](orchestrator/scripts/seed_llm_marketplace.py)

</details>



This document provides a technical reference for the Marketplace API endpoints, enabling discovery, installation, and management of community-contributed agents, recipes, tools and plugins, and for the model catalogue that the model popup reads.

---

## Purpose and Scope

The Marketplace API serves as the bridge between global community assets and private workspace instances. It handles:
- **Discovery**: Filtering and searching across multiple entity types (Agents, Recipes, Plugins, Skills). [orchestrator/api/marketplace_plugins.py:169-180]()
- **Installation (Cloning)**: The process of deep-copying a marketplace template into a workspace-private instance. [orchestrator/api/marketplace.py]()
- **Plugin Management**: Browsing and enabling specialized agent capabilities via manifest-driven plugins. [orchestrator/api/marketplace_plugins.py:1-10]()
- **The model catalogue**: the models of every chat provider in the registry (OpenAI, Anthropic, OpenRouter and the rest), read by the model popup wherever a model is chosen. A model is chosen, never installed. [orchestrator/api/llm_marketplace.py]()

---

## Marketplace Architecture

The system utilizes an `owner_type` discriminator pattern for items. Global templates are marked as `marketplace`, while private instances are tied to a specific `workspace_id`. [frontend/components/marketplace/marketplace-homepage.tsx:36-51]()

### Code Entity Mapping

| System Concept | Backend Entity | Frontend Entity |
| :--- | :--- | :--- |
| **Model catalogue** | `orchestrator/api/llm_marketplace.py` | `ModelPopup` (`components/models/`) |
| **Plugin Registry** | `orchestrator/api/marketplace_plugins.py` | `MarketplacePluginsTab` |
| **Model Model** | `core.models.core.LLMModel` | `ModelRow` (`components/models/`) |
| **Plugin Summary** | `PluginSummaryOut` | `PluginSummary` |
| **Skill Registry** | `core.models.core.Skill` | `MarketplaceSkillsTab` |

**Sources:** [orchestrator/api/llm_marketplace.py](), [orchestrator/api/marketplace_plugins.py:34-40](), [frontend/components/models/model-popup.tsx](), [frontend/components/marketplace/marketplace-plugins-tab.tsx:52-73]()

### The Model Catalogue and the OpenRouter Cache

`LLMModel` holds one row per route (serving provider and model). The OpenRouter refresh keeps `OpenRouterModelCache` and fills `LLMModel` from it; a save that names an OpenRouter model with no row yet gets one from the cache (`_get_or_create_from_cache`). Choosing a model saves its route on the agent: no row is written for the workspace.

```mermaid
sequenceDiagram
    participant UI as Model popup
    participant API as Catalogue API
    participant LM as LLMModel (DB)
    participant Save as Agent model-config save
    participant ORC as OpenRouterModelCache

    UI->>API: GET /api/marketplace/llm/catalog
    API->>LM: Query the routes this workspace may list
    API-->>UI: LLMModelOut list, callable providers first

    UI->>Save: PUT /api/agents/{id}/model-config
    Save->>LM: route_for_workspace(model_id, provider)
    Note over Save: An OpenRouter id with no row yet
    Save->>ORC: _get_or_create_from_cache
    Save-->>UI: Saved, or refused with the reason
```
**Sources:** [orchestrator/api/llm_marketplace.py](), [orchestrator/api/agent_model_config.py](), [frontend/components/models/use-model-catalog.ts]()

---

## API Endpoint Reference

### Model catalogue
`GET /api/marketplace/llm/catalog`
Lists the models this workspace may choose, filtered and paged on the server; each says whether this workspace can call it, who pays and why it cannot be chosen for the purpose asked, and `provider_groups` lists every chat provider as this workspace can call it. With no `sort_by`, the providers this workspace can call come first, then each provider's suggested model, then the display name, then the row id. [orchestrator/api/llm_marketplace.py](), [orchestrator/services/model_catalog_read.py]()

`GET /api/marketplace/llm/sync/status`, `POST /api/marketplace/llm/sync/{provider}`
When each provider's list was last refreshed, and a refresh of one provider's list (a system admin). [orchestrator/api/llm_marketplace.py]()

`/api/marketplace/llm/own-server/models`, `/api/marketplace/llm/azure/deployments`
A workspace's models on its own model server and its named Azure deployments (owners and admins); each is the workspace's own catalogue row. [orchestrator/api/own_server_models.py](), [orchestrator/api/azure_deployments.py]()

`/api/models/azure/deployments`
Deployments on the install's own Azure (a system admin); each is a catalogue row with no workspace, which every workspace of the install can choose. [orchestrator/api/install_azure_deployments.py]()

`PUT /api/agents/{id}/model-config`, `PUT /api/workspaces/current/orchestrator`
The two model saves, for an agent and for Auto. Each refuses a change to a model the workspace cannot choose (no key, no credits, the install lock, a quarantine, the owner's limit), with the reason; a save that keeps the model already held is not refused for want of a key. [orchestrator/api/agent_model_config.py](), [orchestrator/api/orchestrator_model_check.py]()

`/api/models/limit/...`, `GET /api/models/agents/cannot-run`, `POST /api/models/agents/move`
The owner's limit, the agents that cannot run and the move to the default or to a fix; described in [Marketplace Backend & API](marketplace-backend-api.md). [orchestrator/api/model_limit.py](), [orchestrator/api/agent_model_moves.py]()

- **Provider Detection**: Each model's `key_available` and `callable` are the callable rule (`callable_providers` in `orchestrator/services/provider_access.py`, PRD-287 R1): the workspace's own key while its "use my key" switch is on, else one of the install's keys, which on the hosted edition count only while the workspace's credits can pay. Where the edition bills, an own key the provider refused closes that provider until the key is replaced or switched off. It follows the key resolver the calls use.

### Marketplace Plugins
`GET /api/marketplace/plugins`
Lists approved and active plugins. [orchestrator/api/marketplace_plugins.py:169-180]()

- **Content Extraction**: The backend parses the plugin manifest to extract human-readable lists of skills, commands, and agents using `_extract_content_items`. [orchestrator/api/marketplace_plugins.py:133-162]()
- **Security Status**: Displays `security_status` (safe, review_required, blocked) derived from automated scanners. [frontend/components/marketplace/marketplace-plugin-detail-modal.tsx:197-228]()

### Skills & Capabilities
`GET /api/workspaces/{workspace_id}/skills/available`
Lists skills that can be injected into agents within a specific workspace. [frontend/components/marketplace/marketplace-skills-tab.tsx:82-95]()

---

## Technical Implementation Details

### Multi-Tier Search & Filtering
The Marketplace UI implements complex client-side and server-side filtering:
1. **Category Normalization**: For agents, legacy categories are mapped to a unified system via `normalizeCategory`. [frontend/components/marketplace/marketplace-agents-tab.tsx:39-45]()
2. **Model search**: The model popup searches and filters on the server (what a model accepts, what it can do, who pays), sixty models at a time. [frontend/components/models/use-model-catalog.ts]()

### Marketplace Tool Execution Flow

This diagram shows how the frontend components interact with the `apiClient` to manage marketplace assets.

```mermaid
graph TD
    subgraph "Frontend Components"
        Home["MarketplaceHomepage"]
        PTab["MarketplacePluginsTab"]
        STab["MarketplaceSkillsTab"]
    end

    subgraph "API Client (lib/api-client)"
        GET["apiClient.get()"]
    end

    subgraph "Backend Routers"
        PLG_R["api/marketplace_plugins.py"]
        WS_R["api/workspaces/{id}/skills"]
    end

    Home --> PTab
    Home --> STab

    PTab -- "/api/marketplace/plugins" --> GET
    STab -- "/available" --> GET

    GET --> PLG_R
    GET --> WS_R

```
**Sources:** [frontend/components/marketplace/marketplace-homepage.tsx:53-74](), [frontend/components/marketplace/marketplace-plugins-tab.tsx:160-170](), [frontend/components/marketplace/marketplace-skills-tab.tsx:82-90]()

---

## Security and Admin Operations

- **Admin Visibility**: Admins can see pending items. For plugins, the frontend merges results from `/api/marketplace/plugins` and `/api/admin/plugins/pending`. [frontend/components/marketplace/marketplace-plugins-tab.tsx:174-180]()
- **Approval Workflow**: Admins approve items via POST requests (e.g., `/api/admin/plugins/{id}/approve`), which updates the `approval_status` and makes the item public. [frontend/components/marketplace/marketplace-plugin-detail-modal.tsx:160-173]()
- **Data Isolation**: All workspace-specific operations (like enabling a skill) require a `workspace_id` in the URL or payload, ensuring cross-tenant isolation. [frontend/components/marketplace/marketplace-skills-tab.tsx:102-107]()

**Sources:** [orchestrator/api/marketplace_plugins.py:30-32](), [frontend/components/marketplace/marketplace-agents-tab.tsx:108-122]()

---