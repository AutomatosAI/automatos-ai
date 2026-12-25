# Marketplace Backend & LLM Catalog

> **Models are not a Marketplace item (PRD-287).** The Marketplace has no LLMs tab, for members or signed-out
> visitors, and a model is never added to a workspace. A model is chosen in the model popup wherever a model is
> chosen, and keys and models live in **Settings → Models**; an old `/marketplace?tab=llms` link opens that tab.
> Under `/api/marketplace/llm` the backend serves the catalogue read and its refresh (below).

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [frontend/components/marketplace/marketplace-agents-tab.tsx](frontend/components/marketplace/marketplace-agents-tab.tsx)
- [frontend/components/marketplace/marketplace-plugin-detail-modal.tsx](frontend/components/marketplace/marketplace-plugin-detail-modal.tsx)
- [frontend/components/marketplace/marketplace-plugins-tab.tsx](frontend/components/marketplace/marketplace-plugins-tab.tsx)
- [frontend/components/marketplace/marketplace-skills-tab.tsx](frontend/components/marketplace/marketplace-skills-tab.tsx)
- [frontend/components/models/model-popup.tsx](frontend/components/models/model-popup.tsx)
- [frontend/components/settings/sections/models/models-section.tsx](frontend/components/settings/sections/models/models-section.tsx)
- [orchestrator/api/llm_marketplace.py](orchestrator/api/llm_marketplace.py)
- [orchestrator/api/marketplace.py](orchestrator/api/marketplace.py)
- [orchestrator/api/marketplace_plugins.py](orchestrator/api/marketplace_plugins.py)
- [orchestrator/api/user_api_keys.py](orchestrator/api/user_api_keys.py)
- [orchestrator/core/database/migrations/042_openrouter_models_cache.sql](orchestrator/core/database/migrations/042_openrouter_models_cache.sql)
- [orchestrator/core/llm/clients/__init__.py](orchestrator/core/llm/clients/__init__.py)
- [orchestrator/core/llm/usage_tracker.py](orchestrator/core/llm/usage_tracker.py)
- [orchestrator/scripts/seed_llm_marketplace.py](orchestrator/scripts/seed_llm_marketplace.py)
- [orchestrator/services/model_catalog_read.py](orchestrator/services/model_catalog_read.py)

</details>



This page details the backend implementation of the Automatos AI Marketplace, focusing on the core `marketplace.py` router and the `marketplace_plugins.py` router, and of the model catalogue (`llm_marketplace.py`) that the model popup and Settings → Models read. It covers the mechanisms for listing, installing, and managing marketplace items (Agents, Recipes, Plugins, Skills), the model catalogue, API key management for model providers, and usage tracking.

---

## Architecture Overview

The marketplace is implemented across several specialized routers:
- `orchestrator/api/marketplace.py` for core items (Agents/Recipes).
- `orchestrator/api/marketplace_plugins.py` for plugins.
- `orchestrator/api/llm_marketplace.py` for the model catalogue, which is not a Marketplace tab.

### Data Isolation & Ownership
The system distinguishes between public marketplace assets and private workspace clones using the `owner_type` field for Agents and WorkflowTemplates, and `workspace_id` for LLMModel and Skill.

| Field | Marketplace Value | Workspace Value |
| :--- | :--- | :--- |
| `owner_type` (Agent, WorkflowTemplate) | `"marketplace"` | `"workspace"` |
| `workspace_id` (LLMModel, Skill) | `NULL` | `UUID` of the specific workspace |
| `is_approved` | `BOOLEAN` (Admin gated) | Always `TRUE` |
| `install_count` | `INTEGER` (Global counter) | `NULL` or `0` |

Sources: [orchestrator/api/marketplace.py:158-161](), [orchestrator/api/marketplace.py:255-260](), [orchestrator/api/marketplace.py:485-495]()

### Code Entity Mapping
The following diagram maps high-level marketplace concepts to their specific implementation classes and database models.

**Marketplace Entity Mapping**
```mermaid
graph TD
    subgraph "Natural Language Space"
        MA["Marketplace Agent"]
        MR["Marketplace Recipe"]
        MP["Marketplace Plugin"]
        MS["Marketplace Skill"]
        MLLM["Model catalogue (not a Marketplace item)"]
        MT["Marketplace Tool (Composio App)"]
    end

    subgraph "Code Entity Space (SQLAlchemy Models)"
        ModelAgent["Agent (owner_type='marketplace')"]
        ModelRecipe["WorkflowTemplate (owner_type='marketplace')"]
        ModelPlugin["MarketplacePlugin"]
        ModelSkill["Skill (workspace_id=NULL)"]
        ModelLLM["LLMModel"]
        ModelTool["ComposioAppCache (composio_apps_cache)"]
    end

    subgraph "Backend API Routers"
        RouterMarketplace["orchestrator/api/marketplace.py"]
        RouterPlugins["orchestrator/api/marketplace_plugins.py"]
        RouterLLM["orchestrator/api/llm_marketplace.py"]
        RouterTools["orchestrator/api/tools.py"]
    end

    MA --> ModelAgent
    MR --> ModelRecipe
    MP --> ModelPlugin
    MS --> ModelSkill
    MLLM --> ModelLLM
    MT --> ModelTool

    ModelAgent -- "Lists/Installs" --> RouterMarketplace
    ModelRecipe -- "Lists/Installs" --> RouterMarketplace
    ModelPlugin -- "Lists/Details" --> RouterPlugins
    ModelSkill -- "Lists/Enables" --> RouterMarketplace
    ModelLLM -- "Lists/Refreshes" --> RouterLLM
    ModelTool -- "Lists/Connects" --> RouterTools
```
Sources: [orchestrator/api/marketplace.py:26-27](), [orchestrator/api/marketplace.py:158-161](), [orchestrator/api/marketplace.py:468-480](), [orchestrator/api/marketplace_plugins.py:36](), [orchestrator/api/llm_marketplace.py:26]()

---

## Installation & Cloning Logic

When an item is "installed," the backend performs a deep clone of the marketplace template into the target workspace.

### The Cloning Sequence
1.  **Validation**: The system verifies the item exists and is approved (for non-admins) via `is_approved` check [orchestrator/api/marketplace.py:160-161]().
2.  **Duplication**: A new record is created in the same table (e.g., `Agent`) but with `owner_type="workspace"` and the current `workspace_id` from `RequestContext` [orchestrator/api/marketplace.py:485-500]().
3.  **Dependency Resolution**:
    -   **Agents**: The system copies tool assignments and skill assignments from the template to the new workspace instance [orchestrator/api/marketplace.py:510-525]().
    -   **Recipes**: The system clones the `WorkflowTemplate`, mapping internal step logic to the user's workspace context and ensuring any required agents are also referenced or cloned [orchestrator/api/marketplace.py:645-660]().
4.  **Telemetry**: The `install_count` on the source marketplace item is incremented atomically using `func.coalesce` to handle nulls [orchestrator/api/marketplace.py:530-534]().

**Agent Installation Data Flow**
```mermaid
sequenceDiagram
    participant U as User (Frontend)
    participant API as marketplace.py:install_item
    participant DB as PostgreSQL (SQLAlchemy)

    U->>API: POST /api/marketplace/install {item_id}
    API->>DB: SELECT FROM agents WHERE id={item_id} AND owner_type='marketplace'
    DB-->>API: Agent Template Row
    API->>API: clone_agent(workspace_id=ctx.workspace_id)
    API->>DB: INSERT INTO agents (owner_type='workspace', workspace_id=...)
    API->>DB: UPDATE agents SET install_count = coalesce(install_count, 0) + 1 WHERE id={item_id}
    API-->>U: 200 OK (InstallResponse)
```
Sources: [orchestrator/api/marketplace.py:468-580](), [orchestrator/api/marketplace.py:645-696](), [orchestrator/api/marketplace.py:530-534]()

---

## Model Catalogue (`llm_marketplace.py`)

The model catalogue is every model a workspace may choose, one row per route (serving provider and model). It is not a Marketplace tab: the model popup (`frontend/components/models/`) reads it wherever a model is chosen, and Settings → Models reads it for its header and its "All models" list. Nothing is added to a workspace: choosing a model saves its route on the agent, or on Auto.

### Data Models
-   `LLMModel` (`llm_models`): one row per route, with its provider, model id, sizes, prices, abilities and `is_suggested`. A row with no `workspace_id` is the install's; a row with one is a model that workspace added itself (on its own model server, or an Azure deployment it named) and no other workspace sees it.
-   `OpenRouterModelCache`: OpenRouter's model list, kept by the OpenRouter refresh and used to fill and to describe `LLMModel` rows [orchestrator/core/database/migrations/042_openrouter_models_cache.sql]().
-   `WorkspaceModel` (`workspace_models`): a workspace's own approval state for a model, a quarantine or the roles it is approved for (PRD-223). A model with no row there is not restricted, and choosing one needs no row.

### Endpoints
-   `GET /api/marketplace/llm/catalog`: the catalogue, filtered and paged on the server (`search`, `provider`, `vendor`, `price_tier`, `min_context`, `max_cost`, `supports_tools`, `supports_vision`, and PRD-287's `purpose`, `callable_only`, `accepts`, `can`, `who_pays`, `include_no_tools`). Each model says whether this workspace can call it (`callable`), who pays, and why it cannot be chosen for the purpose asked. `provider_groups` lists every chat provider as this workspace can call it, with what a key would add. With no `sort_by`, the order is the same for every purpose: the providers this workspace can call first, then each provider's suggested model, then the display name, then the row id, so paging neither repeats nor skips a model. Under an install model lock, only the lock's models are listed.
-   `GET /api/marketplace/llm/sync/status`: when each provider with a list was last refreshed.
-   `POST /api/marketplace/llm/sync/{provider}`: refreshes one provider's list; for a system admin (Settings → Models, **Update list**). A key that works also refreshes its provider's list when it is saved.
-   `/api/marketplace/llm/own-server/models` and `/api/marketplace/llm/azure/deployments`: a workspace's models on its own model server and its named Azure deployments (owners and admins). Each adds the workspace's own `LLMModel` row, which is the model added.
-   `/api/models/azure/deployments`: deployments on the install's own Azure, for a system admin. Each is an `LLMModel` row with no workspace, which every workspace of the install can choose.

### Finding a model's row
`route_for_workspace` looks a model up by id for a save: on the route asked; with no route, OpenRouter's row, else any row. On your own model server or Azure it finds only the caller's own row or the install's. A model id that OpenRouter lists but the catalogue has no row for yet gets one from `OpenRouterModelCache` (`_get_or_create_from_cache`) [orchestrator/api/llm_marketplace.py]().

**Model Catalogue Data Flow**
```mermaid
graph TD
    subgraph "Frontend"
        FE[("Model popup, Settings → Models")]
    end

    subgraph "Backend (orchestrator)"
        RouterLLM[("llm_marketplace.py")]
        Read[("services/model_catalog_read.py")]
        RouterKeys[("user_api_keys.py")]
        ServiceLLM[("core/llm/usage_tracker.py")]
    end

    subgraph "Database (PostgreSQL)"
        DB_LLMModel["LLMModel"]
        DB_WorkspaceModel["WorkspaceModel (quarantine only)"]
        DB_OpenRouterCache["OpenRouterModelCache"]
        DB_UserApiKey["UserApiKey"]
        DB_LLMUsage["LLMUsage"]
    end

    subgraph "External"
        ProviderAPIs["Provider model lists"]
    end

    FE -- "GET /api/marketplace/llm/catalog" --> RouterLLM
    RouterLLM -- "access, lock, order, reasons" --> Read
    Read -- "Query LLMModel" --> DB_LLMModel
    Read -- "Quarantine of the page's models" --> DB_WorkspaceModel
    Read -- "Key states" --> DB_UserApiKey

    FE -- "POST /api/keys" --> RouterKeys
    RouterKeys -- "Encrypt & Store API Key" --> DB_UserApiKey
    RouterKeys -- "A key that works refreshes its list" --> ProviderAPIs

    FE -- "POST /api/marketplace/llm/sync/{provider}" --> RouterLLM
    RouterLLM -- "Refresh" --> ProviderAPIs
    ProviderAPIs -- "Sync" --> DB_OpenRouterCache
    ProviderAPIs -- "Sync" --> DB_LLMModel

    ServiceLLM -- "Track LLM usage" --> DB_LLMUsage
```
Sources: [orchestrator/api/llm_marketplace.py](), [orchestrator/services/model_catalog_read.py](), [orchestrator/api/user_api_keys.py]()

---

## Plugins Marketplace (`marketplace_plugins.py`)

The Plugins Marketplace provides a catalog of reusable code modules that extend the platform's capabilities.

### Data Models
-   `MarketplacePlugin`: Stores metadata about plugins, including name, version, description, category, security status, and approval status.
-   `PluginCategory`: Organizes plugins into categories.

### Key Endpoints
-   `GET /api/marketplace/plugins`: Lists approved and active plugins, with filtering by category, search query, and tags. Supports sorting by popularity, newest, or name [orchestrator/api/marketplace_plugins.py:170-300]().
-   `GET /api/marketplace/plugins/{plugin_id}`: Retrieves detailed information about a specific plugin, including its manifest and enriched lists of contained skills, commands, and agents [orchestrator/api/marketplace_plugins.py:303-360]().
-   `GET /api/marketplace/plugins/categories`: Lists available plugin categories [orchestrator/api/marketplace_plugins.py:363-380]().
-   `GET /api/marketplace/plugins/{plugin_id}/content`: Fetches the raw file content of a plugin, typically used for installation or inspection [orchestrator/api/marketplace_plugins.py:383-438]().

### Plugin Content Extraction
The `_extract_content_items` helper function parses the plugin's manifest to extract and normalize lists of skills, commands, and agents, making them presentable in the UI [orchestrator/api/marketplace_plugins.py:135-165]().

Sources: [orchestrator/api/marketplace_plugins.py:170-300](), [orchestrator/api/marketplace_plugins.py:303-360](), [orchestrator/api/marketplace_plugins.py:363-380](), [orchestrator/api/marketplace_plugins.py:383-438](), [orchestrator/api/marketplace_plugins.py:135-165]()

---

## User API Keys (`user_api_keys.py`)

This module handles the management of "Bring Your Own Key" (BYOK) API keys for LLM providers. These keys are encrypted at rest and validated upon submission.

### Data Model
-   `UserApiKey`: Stores encrypted API keys provided by users for various LLM providers, along with metadata like `provider`, `display_name`, `is_active`, `last_used_at`, and `usage_count`, and the key's state: `check_status` (`works`, `refused` or `not_checked`), `checked_at` and `check_message`, the provider's own words with the key cut out.

### Key Endpoints
-   `POST /api/keys`: Adds a new BYOK API key for the current workspace (owners and admins). The key is encrypted and checked against the provider before being stored. A key that passes is stored active, switches its provider's "use my key" on and refreshes that provider's model list; the answer also says whether Auto moved to the provider's suggested model (`auto_move`) and lists the agents whose model still cannot be called (`agents_to_move`) [orchestrator/api/user_api_keys.py]().
-   `GET /api/keys`: Lists all BYOK API keys for the current workspace, with keys masked for security [orchestrator/api/user_api_keys.py:203-225]().
-   `DELETE /api/keys/{key_id}`: Deletes a specific BYOK API key [orchestrator/api/user_api_keys.py:228-245]().
-   `POST /api/keys/{key_id}/test`: Tests a stored key and records its state. A key that passes carries the same `auto_move` and `agents_to_move` as a save [orchestrator/api/user_api_keys.py]().
-   `GET /api/keys/platform-status`: Which providers the install holds a stored key for, as booleans; no key value is returned [orchestrator/api/user_api_keys.py]().
-   `PUT /api/keys/platform`, `DELETE /api/keys/platform/{provider}`: set or remove the install's own key for a provider, for a system admin.
-   `GET /api/keys/providers`: the provider registry as the screens draw it, including whether a workspace may add a key of its own (`workspace_keys`).
-   `PUT /api/workspaces/current/byok-preferences`: Manages workspace-specific preferences for BYOK overrides, allowing users to choose between platform keys and their own keys for a given provider [frontend/components/settings/sections/models/models-section.tsx]().

### Key Validation
`validate_provider_key` (`orchestrator/core/llm/key_check.py`) makes a live, minimal call to the provider to check the key. The same check runs when a key is saved and when it is tested, so only a key that works is stored active. Where the install keeps keys to itself (`WORKSPACE_KEYS_ALLOWED` off), saving and testing a key are refused with the reason.

### Encryption
The `get_encryption_service()` is used to encrypt and decrypt API keys, ensuring they are stored securely at rest [orchestrator/api/user_api_keys.py:180-181]().

Sources: [orchestrator/api/user_api_keys.py:165-200](), [orchestrator/api/user_api_keys.py:203-225](), [orchestrator/api/user_api_keys.py:228-245](), [orchestrator/api/user_api_keys.py:248-265](), [orchestrator/api/user_api_keys.py:268-290](), [orchestrator/api/user_api_keys.py:293-315](), [orchestrator/api/user_api_keys.py:120-161](), [orchestrator/api/user_api_keys.py:180-181](), [frontend/components/settings/sections/models/models-section.tsx]()

---

## Tool Integration & Discovery

Tools in the marketplace are primarily managed via the **Composio** ecosystem, supplemented by platform-specific actions.

### Marketplace Tools Sync
The backend leverages the `composio_apps_cache` to resolve metadata like logos and categories. When browsing the marketplace, the `list_items` endpoint can enrich agent cards with tool icons by joining `agent_tool_assignments` with the apps cache [orchestrator/api/marketplace.py:193-198](). The Tools & Integrations page fetches the app catalogue from `/api/tools/marketplace`, which is a DB-cached endpoint for faster retrieval.

### Platform Management Skills
A specialized `platform-management` skill provides agents with the ability to browse and install items autonomously. This includes tools like `platform_browse_marketplace_agents` and `platform_install_skill` [orchestrator/core/seeds/platform-management-skill.md:8-17]().

Sources: [orchestrator/api/marketplace.py:193-198](), [orchestrator/core/seeds/platform-management-skill.md:8-17]()

---

## Mission Zero & Org Chart Integration

Marketplace items play a critical role in the "Mission Zero" onboarding flow, where a "CTO agent" audits the roster and installs necessary agents from the marketplace to build an organizational structure.

### Organizational Fields
To support hierarchical structures, the `Agent` model includes fields for team alignment and reporting lines:
-   `team`: String (100) identifying the agent's department [orchestrator/alembic/versions/mission_zero_org_fields.py:15]().
-   `job_title`: String (200) for the agent's specific role [orchestrator/alembic/versions/mission_zero_org_fields.py:16]().
-   `reports_to_id`: Foreign key to another `Agent.id` for building the org tree [orchestrator/alembic/versions/mission_zero_org_fields.py:20-25]().

### Org Chart Visualization
The frontend consumes these fields via the `/api/agents/org-chart` endpoint [frontend/components/agents/org-chart-tab.tsx:22](). The `OrgChartCanvas` uses a hierarchical tree layout to position agents based on their `reports_to_id` and `team` assignments [frontend/components/agents/org-chart-canvas.tsx:56-90]().

Sources: [orchestrator/alembic/versions/mission_zero_org_fields.py:14-28](), [frontend/components/agents/org-chart-tab.tsx:19-24](), [frontend/components/agents/org-chart-canvas.tsx:56-90]()

---

## Admin Approval & Moderation

Items submitted to the marketplace are not public by default. They enter a "Pending" state where `is_approved = FALSE`.

### Administrative Actions
-   **Approval**: `POST /api/marketplace/items/{id}/approve` transitions an item to public status [orchestrator/api/marketplace.py:720-740](). For plugins, `POST /api/admin/plugins/{plugin_id}/approve` is used [frontend/components/marketplace/marketplace-plugin-detail-modal.tsx:161-172]().
-   **Featuring**: `POST /api/marketplace/items/{id}/feature` toggles the `is_featured` flag, which is used as a filter in the `list_items` endpoint [orchestrator/api/marketplace.py:173-174]().
-   **Deletion**: Admins can remove items via `DELETE /api/marketplace/items/{id}` [orchestrator/api/marketplace.py:780-790]().

Sources: [orchestrator/api/marketplace.py:173-174](), [orchestrator/api/marketplace.py:720-740](), [orchestrator/api/marketplace.py:780-790](), [frontend/components/marketplace/marketplace-plugin-detail-modal.tsx:161-172]()

---

## Analytics & Tracking

The marketplace tracks global popularity and per-workspace usage to inform the "Featured" algorithm.

### Usage Telemetry
-   **Install Count**: Incremented atomically during the `install_item` flow for Agents/Recipes [orchestrator/api/marketplace.py:530-534]().
-   **Global Pagination**: When listing all item types, the backend applies global pagination across both Agents and Recipes to ensure a unified browsing experience [orchestrator/api/marketplace.py:137-141]().
-   **LLM Usage Tracking**: The `core/llm/usage_tracker.py` module is responsible for tracking LLM usage, including costs, which is then surfaced in analytics dashboards.

Sources: [orchestrator/api/marketplace.py:137-141](), [orchestrator/api/marketplace.py:530-534](), [orchestrator/core/llm/usage_tracker.py]()

---