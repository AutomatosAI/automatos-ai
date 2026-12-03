# Marketplace Backend & API

> **Models are not a Marketplace item (PRD-287).** The Marketplace has no LLMs tab, for members or signed-out
> visitors, and a model is never added to a workspace. A model is chosen in the model popup wherever a model is
> chosen, and keys and models live in **Settings → Models**; an old `/marketplace?tab=llms` link opens that tab.
> Under `/api/marketplace/llm` the backend serves the model catalogue and its refresh (§3).

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [frontend/hooks/use-marketplace-api.ts](frontend/hooks/use-marketplace-api.ts)
- [frontend/components/models/use-model-catalog.ts](frontend/components/models/use-model-catalog.ts)
- [frontend/hooks/use-model-api.ts](frontend/hooks/use-model-api.ts)
- [frontend/hooks/use-playbook-api.ts](frontend/hooks/use-playbook-api.ts)
- [frontend/lib/__tests__/socials-media-lane.test.ts](frontend/lib/__tests__/socials-media-lane.test.ts)
- [orchestrator/alembic/versions/agents_public_id_default.py](orchestrator/alembic/versions/agents_public_id_default.py)
- [orchestrator/api/agent_endpoints.py](orchestrator/api/agent_endpoints.py)
- [orchestrator/api/llm_analytics.py](orchestrator/api/llm_analytics.py)
- [orchestrator/api/llm_marketplace.py](orchestrator/api/llm_marketplace.py)
- [orchestrator/services/model_catalog_read.py](orchestrator/services/model_catalog_read.py)
- [orchestrator/api/marketplace.py](orchestrator/api/marketplace.py)
- [orchestrator/core/database/migrations/042_openrouter_models_cache.sql](orchestrator/core/database/migrations/042_openrouter_models_cache.sql)
- [orchestrator/core/llm/anthropic_ids.py](orchestrator/core/llm/anthropic_ids.py)
- [orchestrator/core/llm/openrouter_analytics.py](orchestrator/core/llm/openrouter_analytics.py)
- [orchestrator/core/llm/usage_tracker.py](orchestrator/core/llm/usage_tracker.py)
- [orchestrator/core/services/anthropic_catalog_sync.py](orchestrator/core/services/anthropic_catalog_sync.py)
- [orchestrator/core/services/provider_catalog_sync.py](orchestrator/core/services/provider_catalog_sync.py)
- [orchestrator/modules/tools/discovery/actions_packages.py](orchestrator/modules/tools/discovery/actions_packages.py)
- [orchestrator/modules/tools/discovery/cascade_installer.py](orchestrator/modules/tools/discovery/cascade_installer.py)
- [orchestrator/modules/tools/discovery/handlers_assignments.py](orchestrator/modules/tools/discovery/handlers_assignments.py)
- [orchestrator/modules/tools/discovery/handlers_marketplace.py](orchestrator/modules/tools/discovery/handlers_marketplace.py)
- [orchestrator/modules/tools/discovery/handlers_packages.py](orchestrator/modules/tools/discovery/handlers_packages.py)
- [orchestrator/modules/tools/discovery/not_found_candidates.py](orchestrator/modules/tools/discovery/not_found_candidates.py)
- [orchestrator/scripts/seed_llm_marketplace.py](orchestrator/scripts/seed_llm_marketplace.py)
- [orchestrator/tests/test_829_anthropic_models_refresh_from_the_owners_key.py](orchestrator/tests/test_829_anthropic_models_refresh_from_the_owners_key.py)
- [orchestrator/tests/test_f184_a_catalogue_miss_names_what_there_is.py](orchestrator/tests/test_f184_a_catalogue_miss_names_what_there_is.py)
- [orchestrator/tests/test_f200_a_package_name_installs_the_package.py](orchestrator/tests/test_f200_a_package_name_installs_the_package.py)
- [orchestrator/tests/test_f208_a_the_credit_balance_is_read.py](orchestrator/tests/test_f208_a_the_credit_balance_is_read.py)
- [orchestrator/tests/test_f223_an_installed_playbook_names_no_helper_it_lacks.py](orchestrator/tests/test_f223_an_installed_playbook_names_no_helper_it_lacks.py)
- [orchestrator/tests/test_llm_catalog_a_list_of_capabilities_is_no_500.py](orchestrator/tests/test_llm_catalog_a_list_of_capabilities_is_no_500.py)
- [orchestrator/tests/test_marketplace_pending_items_route.py](orchestrator/tests/test_marketplace_pending_items_route.py)
- [orchestrator/tests/test_prd143_obs_routers_batch2.py](orchestrator/tests/test_prd143_obs_routers_batch2.py)
- [orchestrator/tests/test_prd222_not_found_names_candidates.py](orchestrator/tests/test_prd222_not_found_names_candidates.py)
- [orchestrator/tests/test_prd251w1_media_lane.py](orchestrator/tests/test_prd251w1_media_lane.py)

</details>



## Purpose and Scope

This page documents the marketplace backend surfaces evidenced in the supplied code: marketplace-owned agents and recipes, the `owner_type` visibility boundary, workspace-specific agent clones, the core marketplace router and the model catalogue router, and install-count fields. It also maps frontend marketplace requests to backend entities where the supplied files show that connection. [orchestrator/api/marketplace.py:1-9](), [orchestrator/api/marketplace.py:27-32](), [orchestrator/api/llm_marketplace.py:1-16](), [orchestrator/modules/tools/discovery/cascade_installer.py:118-177]()

Sources: [orchestrator/api/marketplace.py:1-9](), [orchestrator/api/marketplace.py:27-32](), [orchestrator/api/llm_marketplace.py:1-16](), [orchestrator/modules/tools/discovery/cascade_installer.py:118-177]()

---

## 1. Marketplace Routers & API Endpoints

The core marketplace router is mounted at `/api/marketplace`. Its module describes browsing, filtering, installing, submission for approval, and update checks as its responsibilities. [orchestrator/api/marketplace.py:1-9](), [orchestrator/api/marketplace.py:17-32]() The model catalogue is a separate router at `/api/marketplace/llm`; it lists each model as a serving route, rather than only as a vendor model, and it is not a Marketplace tab: the model popup and Settings → Models read it. [orchestrator/api/llm_marketplace.py:1-16](), [orchestrator/api/llm_marketplace.py:22-37]()

The core marketplace API imports `Agent`, `Skill`, `User`, and `WorkflowTemplate` under the `WorkflowRecipe` name. The shown `GET /api/marketplace/items` endpoint queries marketplace agents and recipes, while its response schema also allows item types such as skill, LLM, and tool. [orchestrator/api/marketplace.py:27-28](), [orchestrator/api/marketplace.py:79-105](), [orchestrator/api/marketplace.py:145-163]()

### Router Overview

| Router or surface | Prefix or path | What the supplied code establishes |
|---|---|---|
| Core marketplace | `/api/marketplace` | Router for marketplace operations; the shown listing endpoint is `GET /items`. [orchestrator/api/marketplace.py:1-9](), [orchestrator/api/marketplace.py:32-32](), [orchestrator/api/marketplace.py:145-163]() |
| Model catalogue | `/api/marketplace/llm` | The catalogue read (`GET /catalog`) and its refresh (`GET /sync/status`, `POST /sync/{provider}`); routes are keyed by serving provider and model ID. A workspace's own models live under `/own-server/models` and `/azure/deployments`. [orchestrator/api/llm_marketplace.py]() |
| The install's and the workspace's model settings | `/api/models` | The owner's limit (`/limit/...`), the agents that cannot run and the move (`/agents/cannot-run`, `/agents/move`), deployments on the install's own Azure (`/azure/deployments`, system admin), each provider's suggested model (`/suggested/{provider}`, system admin), the install's default (`/platform-default`), the policy (`/policy`) and where calls other than an agent's go (`/where-calls-go`). |
| Model popup | `/api/marketplace/llm/catalog` | `useModelCatalog` reads the catalogue for the popup, filtered and paged on the server, sixty models at a time. [frontend/components/models/use-model-catalog.ts]() |
| Workspace plugin and skill handlers | Platform-action handlers | `handlers_marketplace.py` browses approved plugins, active marketplace agents, and global skills, then cross-references workspace enablement or clones. [orchestrator/modules/tools/discovery/handlers_marketplace.py:12-79](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:82-155](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:158-205]() |

Sources: [orchestrator/api/marketplace.py:1-9](), [orchestrator/api/marketplace.py:27-32](), [orchestrator/api/marketplace.py:79-105](), [orchestrator/api/marketplace.py:145-163](), [orchestrator/api/llm_marketplace.py](), [frontend/components/models/use-model-catalog.ts](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:12-79](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:82-155](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:158-205]()

### Natural-Language Concepts Mapped to Code Entities

Marketplace agents and playbooks are backed by `Agent` and `WorkflowRecipe` (an alias for `WorkflowTemplate`) in the core marketplace API. [orchestrator/api/marketplace.py:27-28](), [orchestrator/api/marketplace.py:54-60]() In the model catalogue, a route is a row in `llm_models`, identified by `(serving_provider, model_id)`; choosing a model saves that route on the agent, with nothing added to the workspace. `WorkspaceModel` holds only a workspace's own approval state for a model (a quarantine, the roles it is approved for). [orchestrator/api/llm_marketplace.py:5-10](), [orchestrator/api/llm_marketplace.py:31-37]()

**Diagram: Marketplace concepts mapped to code entities**

```mermaid
graph LR
    subgraph "NaturalLanguageSpace"
        MarketplaceAgent["Marketplace agent"]
        MarketplacePlaybook["Marketplace playbook"]
        LLMServingRoute["Model serving route"]
        WorkspaceApproval["A workspace's quarantine of a model"]
    end

    subgraph "CodeEntitySpace"
        AgentModel["Agent"]
        RecipeModel["WorkflowRecipe"]
        LLMRouteRow["LLMModel serving_provider plus model_id"]
        WorkspaceRouteRow["WorkspaceModel"]
    end

    MarketplaceAgent --> AgentModel
    MarketplacePlaybook --> RecipeModel
    LLMServingRoute --> LLMRouteRow
    WorkspaceApproval --> WorkspaceRouteRow
```

Sources: [orchestrator/api/marketplace.py:27-28](), [orchestrator/api/marketplace.py:54-60](), [orchestrator/api/llm_marketplace.py:5-10](), [orchestrator/api/llm_marketplace.py:31-37]()

### Natural-Language Operations Mapped to API Functions

The core listing path begins at `list_items`; marketplace agent and recipe queries use `owner_type == 'marketplace'`. [orchestrator/api/marketplace.py:149-183]() Model routes are browsed in the model popup (`frontend/components/models/`), which reads the catalogue; choosing one saves it on the agent through `PUT /api/agents/{id}/model-config`, or on Auto through `PUT /api/workspaces/current/orchestrator`. [frontend/components/models/use-model-catalog.ts]()

**Diagram: Browse and choose operations mapped to code identifiers**

```mermaid
graph TD
    subgraph "MarketplaceUserOperations"
        BrowseItems["Browse marketplace items"]
        BrowseRoutes["Browse model routes"]
        ChooseRoute["Choose a route for an agent"]
    end

    subgraph "CodeEntities"
        ListItems["marketplace.py list_items"]
        MarketplaceFilter["Agent.owner_type marketplace"]
        RecipeFilter["WorkflowRecipe.owner_type marketplace"]
        CatalogQuery["use-model-catalog.ts catalogue query"]
        ModelSave["PUT /api/agents/{id}/model-config"]
        RouteIdentity["serving_provider:model_id"]
        AgentModelConfig["Agent.model_config"]
    end

    BrowseItems --> ListItems
    ListItems --> MarketplaceFilter
    ListItems --> RecipeFilter
    BrowseRoutes --> CatalogQuery
    CatalogQuery --> RouteIdentity
    ChooseRoute --> ModelSave
    ModelSave --> AgentModelConfig
```

Sources: [orchestrator/api/marketplace.py:54-72](), [orchestrator/api/marketplace.py:149-183](), [orchestrator/api/llm_marketplace.py](), [frontend/components/models/use-model-catalog.ts]()

---

## 2. Data Isolation, Workspace Scoping & The `owner_type` Field

For marketplace agents and recipes, `owner_type == 'marketplace'` identifies catalogue rows. `_find_marketplace_item` selects the model from `_ITEM_MODELS` using the supplied item type, filters by item ID and marketplace ownership, and optionally adds an approval filter. If no row matches, it raises HTTP 404. [orchestrator/api/marketplace.py:54-72]()

The API requires an item type for this lookup because the agent and recipe tables use separate ID sequences; the supported lookup types are `agent` and `recipe`. [orchestrator/api/marketplace.py:54-60]() The shown `list_items` endpoint accepts filters for type, category, search text, featured status, limit, and offset. It determines whether the caller is an admin and begins marketplace-agent queries with the marketplace ownership predicate. [orchestrator/api/marketplace.py:149-183]()

### Core Marketplace Item Visibility

| Field or rule | Implementation |
|---|---|
| `owner_type == 'marketplace'` | Restricts `_find_marketplace_item` to marketplace-owned rows; the listing query applies the same ownership condition to agents. [orchestrator/api/marketplace.py:63-71](), [orchestrator/api/marketplace.py:178-183]() |
| `item_type` | Selects `Agent` or `WorkflowRecipe` from `_ITEM_MODELS`, disambiguating the row ID. [orchestrator/api/marketplace.py:54-60]() |
| `approved_only` | Adds `model.is_approved == True` when requested by `_find_marketplace_item`. [orchestrator/api/marketplace.py:63-69]() |
| Admin context | `is_admin` delegates to `caller_is_admin`; `list_items` computes this status before building its result set. [orchestrator/api/marketplace.py:39-45](), [orchestrator/api/marketplace.py:165-183]() |
| Workspace clone | `clone_agent_to_workspace` writes `owner_type='workspace'`, sets the destination `workspace_id`, and records the marketplace source in `cloned_from_id`. [orchestrator/modules/tools/discovery/cascade_installer.py:118-159]() |

Workspace isolation is explicit in the agent clone path: it checks for a same-name workspace-owned agent within the destination workspace, applies the agent quota check to that workspace, and assigns the new clone to that workspace. [orchestrator/modules/tools/discovery/cascade_installer.py:118-159]() `workspace_clone_of` is documented as finding the workspace’s existing copy of a marketplace agent so an install can reuse it. [orchestrator/modules/tools/discovery/cascade_installer.py:180-187]()

The platform-action marketplace handlers also scope workspace associations: plugin and skill enabled-state queries filter by `workspace_id`, while agent discovery checks clones whose `workspace_id` matches the requesting workspace. [orchestrator/modules/tools/discovery/handlers_marketplace.py:43-53](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:107-119](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:182-192]()

Sources: [orchestrator/api/marketplace.py:39-45](), [orchestrator/api/marketplace.py:54-72](), [orchestrator/api/marketplace.py:149-183](), [orchestrator/modules/tools/discovery/cascade_installer.py:118-159](), [orchestrator/modules/tools/discovery/cascade_installer.py:180-187](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:43-53](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:107-119](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:182-192]()

### Workspace Clone Data Flow

`clone_agent_to_workspace` checks agent quota, handles a name collision by appending `-copy`, and constructs a new `Agent` with workspace ownership and source lineage. [orchestrator/modules/tools/discovery/cascade_installer.py:118-159]() It normalizes the runtime configuration, keeps a persona only when `_shared_persona_id` determines it is global, flushes the new row to obtain its ID, and copies the marketplace agent’s skills relationship. [orchestrator/modules/tools/discovery/cascade_installer.py:78-115](), [orchestrator/modules/tools/discovery/cascade_installer.py:145-177]()

**Diagram: Marketplace agent clone and workspace scoping**

```mermaid
sequenceDiagram
    participant Installer as "Marketplace installer"
    participant Clone as "clone_agent_to_workspace"
    participant Quota as "require_agent_room"
    participant AgentTable as "Agent"
    participant Workspace as "destination workspace"

    Installer->>Clone: "Clone marketplace agent"
    Clone->>Quota: "Check workspace agent capacity"
    Clone->>AgentTable: "Check workspace name collision"
    Clone->>AgentTable: "Create owner_type workspace row"
    Note over Clone,AgentTable: "Set workspace_id and cloned_from_id"
    Clone->>AgentTable: "Flush row and copy skills"
    Clone-->>Workspace: "Return workspace-owned clone"
```

Sources: [orchestrator/modules/tools/discovery/cascade_installer.py:118-177]()

---

## 3. The Model Catalogue & Route Identity

The model catalogue represents an offering as a route keyed by `(serving_provider, model_id)`. The same vendor model ID can therefore appear as separate routes through different serving providers, with route-specific pricing. [orchestrator/api/llm_marketplace.py]() The router is at `/api/marketplace/llm`; it serves the catalogue read and its refresh, and nothing is installed through it.

### Route Identity & Pricing Engine

`route_key(serving_provider, model_id)` builds a composite key in the form `serving_provider:model_id`. [orchestrator/api/llm_marketplace.py]()

`route_price(m)` returns input and output costs per 1,000 tokens and a free-route boolean. When both catalogue cost fields are absent, it consults `list_rates`; that fallback is explicitly not treated as free. [orchestrator/api/llm_marketplace.py]() `price_tier_for` classifies a cost as `free`, `budget`, `mid`, or `premium` using the module’s configured thresholds. [orchestrator/api/llm_marketplace.py]()

### Catalogue Response Schema

`LLMModelOut` provides the catalogue response shape, including vendor and serving provider, route labels, pricing, the model's facts, and whether this workspace can call the route. [orchestrator/api/llm_marketplace.py]()

| Schema field | Meaning in the API |
|---|---|
| `provider` / `vendor` | Vendor identity; the schema documents `provider` as the vendor and exposes `vendor` as its UI alias. |
| `serving_provider` | Provider serving the route, distinct from the vendor. |
| `route_label` | Human-readable route label. |
| `input_cost_per_1k` / `output_cost_per_1k` | Input and output prices per 1,000 tokens. |
| `price_known` / `price_tier` | Indicates whether catalogue or list pricing is known and classifies the route’s price tier. |
| `supports_functions`, `supports_vision`, `input_modalities`, `supports_json_mode`, `supports_reasoning` | What the model can do and takes in, as the catalogue records it; empty where it is not known. The answer carries no ratings and no "recommended for" (D7). |
| `key_available` | Whether the workspace can call the route now; the same answer as `callable`. |

`CatalogOut` wraps the model list with a total, serving-provider counts and labels, vendor counts, last-sync information, a list of syncable providers, and `provider_groups`. [orchestrator/api/llm_marketplace.py]()

### What the model popup reads (PRD-287 US-301)

`GET /api/marketplace/llm/catalog` takes the filters above (`search`, `provider`, `vendor`, `category`, `price_tier`, `min_context`, `max_cost`, `supports_tools`, `supports_vision`), pages with `limit` and `offset`, and takes the parameters below. With no `sort_by` (or `cost`, `context`, `name`, `newest`), the order is the same for every purpose: the providers this workspace can call first, then each provider's suggested model, then the display name, then the row id, so paging neither repeats nor skips a model. The catalogue records no release date, so the order has no "newest" key. The logic lives in `orchestrator/services/model_catalog_read.py` (the parameters, the providers block) and `orchestrator/services/model_choice.py` (the reasons, shared with the two model saves).

The model-choice parameters (an unknown value is a 422):

| Parameter | Values | What it does |
|---|---|---|
| `purpose` | `auto`, `agent`, `list` (default `list`) | What the model is chosen for. For `auto` and `agent`, a model that does not do tool calling, or whose tool calling is not known, is left out (D6); for `auto`, Auto's seat rules are applied too. |
| `include_no_tools` | `true`, `false` (default) | For `auto` and `agent`: list the models without tool calling as well. They stay choosable and carry a `note`. |
| `callable_only` | `true`, `false` (default) | Only models whose provider this workspace can call now. |
| `accepts` | `text`, `image`, `file`, `audio`, `video` | Only models whose `input_modalities` include it. |
| `can` | `tools`, `vision`, `json`, `reasoning` | Only models that say they can (`supports_functions`, `supports_vision`, `supports_json_mode`, `supports_reasoning`); not known is not "yes". |
| `who_pays` | `own_key`, `credits`, `install_key`, `free`, `own_server` | Only models of the providers paid that way for this workspace. |

Each model also carries:

| Field | Meaning |
|---|---|
| `callable` | This workspace can call the model's provider now (`services.provider_access`). The same answer as `key_available`. |
| `who_pays` | `own_key`, `credits`, `install_key`, `free` or `own_server`; empty while the model is not callable. |
| `choosable` | False when a rule bars the model for the `purpose` asked. |
| `not_choosable_reason` | `{code, message}`: the first rule that bars it, with that rule's own sentence. |
| `note` | `{code, message}` on a model shown for `auto` or `agent` without tool calling: `no_tool_calling`, or `tool_calling_not_known`. It does not bar the model. |
| `served_by` | `openrouter` when the model's own provider cannot be called and OpenRouter serves an agent already on it (R6); the model stays not choosable, so a new choice never relies on it. |

Each model also carries the facts `input_modalities`, `supports_json_mode` and `supports_reasoning`, and `is_suggested`.

The reasons, in the order the saves apply them:

| Code | Rule it reuses |
|---|---|
| `locked` | The install lock (`model_policy_install.check_install_chat_model`). |
| `quarantined` | The workspace quarantined the model (`workspace_models.approval_status`, `model_policy.workspace_row_refusal`). Every purpose. |
| `not_approved_for_auto` | For `auto`: the workspace's role list for the model leaves out Auto's seat (`model_policy.workspace_row_refusal`). |
| `quarantined_for_auto`, `not_on_auto_allowlist` | For `auto`: the platform's orchestrator quarantine and strict allowlist (`model_policy.orchestrator_list_refusal`). |
| `outside_limit` | The workspace is limited to chosen models and the model has no active `workspace_models` row (PRD-287 US-401, `services/model_limit.py`). Only while the limit is on. |
| `install_deployment_on_own_key`, `own_deployment_off_own_key` | A named Azure deployment on a key the workspace's Azure calls do not go out on (`model_choice.deployment_lane_reason`, from the access answer's lane): the install's deployment while the workspace calls Azure on its own key, or the workspace's own while it does not. The sentence says how to fix it. Such a row is not `callable`, and `callable_only` and `who_pays` leave it out. Your own model server keeps its own rules. |
| `no_key`, `no_credits`, `own_key_only`, `key_refused`, `locked` | The model's provider is not callable (`services.provider_access`, with its sentence). `key_refused`: where the edition bills, the provider refused the workspace's own key, and the sentence names the key. |

The answer also carries `provider_groups`: every chat provider in the registry, the callable ones first, each with `provider`, `label`, `callable`, `who_pays`, `reason` (`{code, message}` when closed), `key_state` (this workspace's own key: `works`, `refused`, `not_checked`, or empty with none; never the provider's own words about the key), `model_count` (its models this workspace may list) and `models_a_key_would_add` (its models this workspace cannot call now). It describes the caller's workspace only. The `providers` field is the count per serving provider.

Under the install lock the answer is the lock's models and nothing else (also in the counts), and `provider_groups` is empty. A workspace's own rows (its named Azure deployments, the models on its own model server) are listed for that workspace alone.

One request reads the access answer, the workspace's rows of the models on the page (`workspace_models`, for the quarantine only: a model with no row is not quarantined), and the workspace's key states once each, and for `auto` the platform's two orchestrator lists once each: nothing is read per model. A model carries no install state: there is nothing to install.

Sources: [orchestrator/api/llm_marketplace.py](), [orchestrator/services/model_catalog_read.py](), [orchestrator/services/model_choice.py]()

The answer also carries `limited` (PRD-287 US-401): true while the caller's workspace is limited to chosen models. Then `auto` and `agent` list and count only the workspace's list (models, `total`, `providers`, `provider_groups`), and `list` shows every model with those off the list not choosable (`outside_limit`). The switch is read once a request; the list narrows the page's own queries, so nothing is read per model. With the limit off, nothing changes.

### The owner's limit (PRD-287 US-401)

An optional switch, off by default: "Limit this workspace to chosen models". It is kept in `workspaces.settings["models_limited"]`; the list is the workspace's active `workspace_models` rows, and switching on writes no row. While it is on, a model off the list can be neither chosen (the catalogue, both model saves, Auto's agent tools) nor called by an agent. Owners and admins change it (`workspace:manage`); any member reads it (`agents:read`). Every route acts on the caller's workspace alone. Router: `orchestrator/api/model_limit.py`.

| Method and path | Body | Answer |
|---|---|---|
| `GET /api/models/limit/models` | none | `LimitOut`: `limited`, `can_change`, `models` (each `provider`, `provider_label`, `model_id`, `display_name`), `default` (`provider`, `model_id`, `inside`). |
| `PUT /api/models/limit/switch` | `{limited, confirm=false, move_agents=false}` | `ChangeOut` |
| `POST /api/models/limit/models` | `{models: [{provider, model_id}]}` (1 to 200) | `LimitOut`. A model not in the catalogue, locked by the install or no longer offered is a 422 with a plain sentence, and nothing is added. |
| `POST /api/models/limit/models/remove` | `{models: [...], confirm=false, move_agents=false}` | `ChangeOut`. A model not on the list is a 422. |

`ChangeOut` is `{done, preview, moved, limit}`. Without `confirm` nothing changes: `done` is false and `preview` names the agents that would stop (`would_stop`: `agent_id`, `name`, `provider`, `model_id`), the workspace's default (the model Auto runs on, else the install's default; `services/workspace_default_model.workspace_default_route`), whether moving them to it is offered (`move_offered`) and, when it is not because the default is off the list, why (`no_move_reason`). With `confirm` the change is made; with `move_agents` too, each agent is moved to the default through the ordinary checked save, and all of it commits once. A move that is refused is a 409 naming the agent and the reason, and nothing changes. `moved` lists the agents moved; `limit` is the read after the change.

### Agents that cannot run (PRD-287 US-403, US-405)

Router: `orchestrator/api/agent_model_moves.py`. Both act on the caller's workspace alone.

| Method and path | Who | Answer |
|---|---|---|
| `GET /api/models/agents/cannot-run` | Any member (`agents:read`) | `{agents, total, more, listed_max, running_by_fallback, limited}`. Each agent that cannot run, with its model, the reason (`not_callable`, `key_refused`, `retired`, `outside_limit`) and its sentence, and the fix when a provider is callable: that provider's suggested model. `running_by_fallback` names the agents OpenRouter serves because their own provider cannot be called. Session agents are left out. |
| `POST /api/models/agents/move` | `agents:update` | Body `{agent_ids, to}` (1 to 100 ids), `to` being `default` (the workspace's default, the model Auto runs on) or `fix` (the fix worked out again on the server). Each agent goes through the ordinary checked save. Auto is moved only by `fix`, through Auto's own save's check, and only for an owner or admin (`workspace:manage`). The answer is `{moved, not_moved}`; an agent the save refuses is left, named with the reason. |

### The Model Popup's Data Flow

The popup builds its query from the search box and its filters and reads `/api/marketplace/llm/catalog`, sixty models at a time; choosing a model saves it on the agent. [frontend/components/models/use-model-catalog.ts]()

**Diagram: from the catalogue to an agent's model**

```mermaid
sequenceDiagram
    participant Popup as "Model popup"
    participant API as "apiClient"
    participant Router as "llm_marketplace router"
    participant Read as "model_catalog_read"
    participant Save as "agent model-config save"

    Popup->>API: "GET /api/marketplace/llm/catalog with filters"
    API->>Router: "Catalogue request"
    Router->>Read: "Access answer, lock, order, reasons"
    Read-->>Router: "Route rows, judged for the purpose"
    Router-->>Popup: "CatalogOut with LLMModelOut entries and provider_groups"
    Popup->>API: "PUT /api/agents/{id}/model-config"
    API->>Save: "Refuses a model the workspace cannot call, with the reason"
```

Sources: [orchestrator/api/llm_marketplace.py](), [orchestrator/services/model_catalog_read.py](), [frontend/components/models/use-model-catalog.ts]()

---

## 4. Installation, Cloning & Install Stats

The core marketplace API defines `InstallRequest` and `InstallResponse` schemas. The response can report cloned items, installed dependencies, and warnings. [orchestrator/api/marketplace.py:115-125]() The cascade installer provides the agent clone implementation: it checks workspace quota, sets workspace ownership and source lineage, flushes the clone, and copies the source agent’s skills relationship. [orchestrator/modules/tools/discovery/cascade_installer.py:118-177]()

### Install Statistics & Tracking

The core marketplace item response includes `install_count`. [orchestrator/api/marketplace.py:79-94]() The platform-action agent browser orders marketplace agents by `Agent.install_count` and returns the count in each result. [orchestrator/modules/tools/discovery/handlers_marketplace.py:104-148]()

The supplied code establishes that install counts are exposed or used for ordering. It does not show the complete core install handler, so the count-increment mechanism and its transaction semantics are not specified here.

Sources: [orchestrator/api/marketplace.py:79-94](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:104-148]()

---

## 5. Admin Moderation & Approval

`is_admin(ctx)` returns false when there is no user context; otherwise it delegates to `caller_is_admin`. `assert_admin(ctx)` raises HTTP 403 when that check fails. [orchestrator/api/marketplace.py:39-51]() `MarketplaceItemOut` includes `is_approved` and `is_featured` fields, and `_find_marketplace_item` can enforce approval when called with `approved_only=True`. [orchestrator/api/marketplace.py:63-72](), [orchestrator/api/marketplace.py:79-94]()

The plugin discovery handler independently limits its query to plugins with `approval_status == "approved"` and `is_active == True`. [orchestrator/modules/tools/discovery/handlers_marketplace.py:12-22]() The marketplace item listing endpoint computes admin status before constructing queries; the supplied excerpt shows the start of its agent-query branch but not the complete approval-filter behavior for all item types. [orchestrator/api/marketplace.py:149-183]()

Sources: [orchestrator/api/marketplace.py:39-51](), [orchestrator/api/marketplace.py:63-72](), [orchestrator/api/marketplace.py:79-94](), [orchestrator/api/marketplace.py:149-183](), [orchestrator/modules/tools/discovery/handlers_marketplace.py:12-22]()

---