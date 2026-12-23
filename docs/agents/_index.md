# Agents

<details>
<summary>Relevant source files</summary>

The following files were used as context for this page:

- [frontend/app/agents/page.tsx](frontend/app/agents/page.tsx)
- [frontend/app/agents/[agentId]/layout.tsx](frontend/app/agents/[agentId]/layout.tsx)
- [frontend/app/agents/new/page.tsx](frontend/app/agents/new/page.tsx)
- [frontend/app/agents/org-chart/page.tsx](frontend/app/agents/org-chart/page.tsx)
- [frontend/app/agents/skills/page.tsx](frontend/app/agents/skills/page.tsx)
- [frontend/components/agents/page/README.md](frontend/components/agents/page/README.md)
- [frontend/components/agents/roster/use-roster-data.ts](frontend/components/agents/roster/use-roster-data.ts)
- [frontend/components/agents/agent-roster.tsx](frontend/components/agents/agent-roster.tsx)
- [frontend/components/agents/agent-skills.tsx](frontend/components/agents/agent-skills.tsx)
- [frontend/components/agents/create-skill-modal.tsx](frontend/components/agents/create-skill-modal.tsx)
- [frontend/components/agents/skill-configuration-modal.tsx](frontend/components/agents/skill-configuration-modal.tsx)
- [frontend/hooks/use-agent-api.ts](frontend/hooks/use-agent-api.ts)
- [frontend/lib/agent-constants.ts](frontend/lib/agent-constants.ts)
- [frontend/lib/agents/agent-address.ts](frontend/lib/agents/agent-address.ts)
- [orchestrator/alembic/versions/add_job_title_to_agents.py](orchestrator/alembic/versions/add_job_title_to_agents.py)
- [orchestrator/api/agents.py](orchestrator/api/agents.py)

</details>



## Purpose and Scope

This document provides a high-level overview of the **Agent Management System** within Automatos AI. Agents are autonomous entities responsible for executing tasks, orchestrating workflows, maintaining state, and interacting with external tools and services.

In the app, **Agent Management** has three pages, each a sub-entry under Agent Management in the menu: **Roster** (`/agents`), **Org Chart** (`/agents/org-chart`) and **Skills** (`/agents/skills`). Each agent has its own page, `/agents/<id>`, with seven tabs (General, Persona, Capabilities, Model, Tools, Heartbeat, Activity) and one Save; `/agents/new` creates an agent.

This is a parent page. For detailed technical specifications, implementation flows, and code hooks, refer to the child pages:
- [Creating Agents](creating-agents.md) — The New agent form at `/agents/new`, the create route, and what a new agent is given
- [The Agent Page](agent-configuration.md) — The agent's page: its addresses, head, seven tabs, one Save and runtime validation
- [Agent Personas](agent-personas.md) — Persona system, predefined vs custom prompts, the Auto CTO soul seeds, and voice profiles
- [Agent Plugins & Skills](agent-plugins-skills.md) — Plugin and skill assignment, skill loader/materializer, workspace-enabled items, portability and L1/L3 skill execution
- [Agent Factory & Runtime](agent-factory-runtime.md) — `AgentLifecycle`, `activate_agent`, `execute_with_prompt`, tool loop with deduplication
- [LLM Provider Management](llm-provider-management.md) — `LLMManager` initialization, embeddings/rerank managers, 3-tier API key resolution (BYOK, credential store, env), provider auto-detection, LLM marketplace
- [Agent API Reference](agent-api-reference.md) — Backend API endpoints for agent CRUD, status, execution, plugins, model-config, assembled-context

Sources:
- [orchestrator/api/agents.py]()
- [frontend/components/agents/page/README.md]()

---

## Agent Entity Model

Agents are represented by the `Agent` SQLAlchemy model (`orchestrator/core/models/core.py`). Every workspace is provisioned with a default system agent named **Auto**, which serves as the workspace's primary orchestrator and settings anchor. Agents track performance metrics, model usage configurations, and workspace-specific metadata.

| Field | Type | Description |
|-------|------|-------------|
| `id` | Integer | Primary key |
| `name` | String | Agent display name (e.g., "Auto") |
| `agent_type` | String | Role classification (e.g., `assistant`, `support`, `custom`) |
| `status` | String | Stored as `active`, `inactive`, `training` or `paused` (set by a module on its agents while it is off). The app shows **Active** or **Paused** (anything but `active`), and **Error** when the agent cannot run. |
| `configuration` | JSONB | The category, the runtime and session fields, a Lean agent's allowed models, and the heartbeat settings |
| `performance_metrics` | JSONB | Success rate, total tasks, and execution time stats |
| `workspace_id` | UUID | Multi-tenant isolation foreign key |
| `job_title` | String | Agent's specific job title |

### Agent Data Model Relationships

The following diagram bridges natural language entity descriptions to concrete database models and association tables in the codebase.

**Diagram: AgentDatabaseSchemaMapping**

```mermaid
graph TD
    Agent["Agent<br/>core.models.Agent<br/>━━━━━<br/>id: Integer PK<br/>agent_type: String<br/>workspace_id: UUID FK<br/>job_title: String"]
    AgentSkills["agent_skills<br/>core.models.agent_skills<br/>━━━━━<br/>agent_id: Integer FK<br/>skill_id: Integer FK"]
    Skill["Skill<br/>core.models.Skill<br/>━━━━━<br/>id: Integer PK<br/>name: String"]
    AgentAppAssignment["AgentAppAssignment<br/>core.models.composio_cache.AgentAppAssignment<br/>━━━━━<br/>id: Integer PK<br/>agent_id: Integer FK<br/>app_name: String<br/>is_active: Boolean"]
    AgentAssignedPlugin["AgentAssignedPlugin<br/>core.models.marketplace_plugins.AgentAssignedPlugin<br/>━━━━━<br/>id: Integer PK<br/>agent_id: Integer FK<br/>plugin_id: UUID FK"]
    ComposioAppCache["ComposioAppCache<br/>core.models.composio_cache.ComposioAppCache<br/>━━━━━<br/>id: Integer PK<br/>app_name: String"]
    MarketplacePlugin["MarketplacePlugin<br/>core.models.marketplace_plugins.MarketplacePlugin<br/>━━━━━<br/>id: UUID PK<br/>slug: String"]
    
    Agent -->|"has many"| AgentSkills
    AgentSkills -->|"links to"| Skill
    Agent -->|"has many"| AgentAppAssignment
    AgentAppAssignment -->|"references"| ComposioAppCache
    Agent -->|"has many"| AgentAssignedPlugin
    AgentAssignedPlugin -->|"references"| MarketplacePlugin
```

Sources:
- [orchestrator/api/agents.py]()
- [orchestrator/core/models/core.py]()

---

## The Roster

The Roster (`/agents`) lists the workspace's agents as cards or rows, with search, the status pills (All, Active, Paused and, when an agent cannot run, Needs attention) and Grid or List. Its head has Refresh and **New agent**. A card says the agent's name, model and state and when it last ran, then its tasks, success rate, team and up to three tools or skills, each only when it has some. A card opens the agent's page; a pinned agent carries a pin mark. It has no number cards, no Configuration tab and no card menu. The Roster reads the agent list (`GET /api/agents/`) and the agents that cannot run (`GET /api/models/agents/cannot-run`) through `useRosterData`.

Sources:
- [frontend/components/agents/roster/use-roster-data.ts]()

---

## Creating Agents

**New agent** opens `/agents/new`: Category (required), Agent name (required), Description and Tags, then **Create agent** (`POST /api/agents/`). The agent starts on the workspace's default model and opens on its General tab; everything else is set on its tabs. Categories like 'Analytics', 'Business' and 'Development' map to database `agent_type` values through `CATEGORY_TO_DB_MAP` (`frontend/lib/agent-constants.ts`).

For details, see [Creating Agents](creating-agents.md).

Sources:
- [frontend/components/agents/page/new-agent/new-agent-model.ts]()
- [frontend/lib/agent-constants.ts]()

---

## The Agent Page

Each agent's settings are on its page, `/agents/<id>`: General, Persona, Capabilities, Model, Tools, Heartbeat and Activity, saved together by one **Save**. The head holds the status control (Active or Paused), Chat, Pin to Chat and Save. The `_reject_invalid_runtime` function validates runtime fields such as `cli` session mode configurations (`orchestrator/api/agents.py`).

For details, see [The Agent Page](agent-configuration.md).

Sources:
- [frontend/components/agents/page/README.md]()
- [orchestrator/api/agents.py]()

---

## Agent Personas

Agent personas define specialized behavioral constraints and system prompts across modes like `none`, `predefined`, and `custom`. Predefined soul seeds such as the "Auto CTO" provide ready-to-use configurations for common engineering and operational roles. An agent's persona is chosen on its **Persona** tab, which reads the personas from `/api/personas` and saves with `PUT /api/agents/{id}/persona`.

For details, see [Agent Personas](agent-personas.md).

Sources:
- [frontend/components/agents/page/tabs/persona-tab.tsx]()

---

## Agent Plugins & Skills

Agents can be assigned portable skills and plugins via workspace association tables (`agent_skills`, `AgentAssignedPlugin`). The skill loader materializes these capabilities into active execution contexts during prompt assembly, utilizing functions like `_fetch_attachable_skills` to guarantee proper workspace scoping (`orchestrator/api/agents.py`). On the agent's page, the **Capabilities** tab switches them, and the page's **Save** sends the changes: plugins from `/api/workspaces/{workspaceId}/plugins` against `/api/agents/{agentId}/plugins`, and skills from `/api/workspaces/{workspaceId}/skills` against `/api/agents/{agentId}/skills`. The workspace's skills are managed on **Agent Management → Skills** (`/agents/skills`).

For details, see [Agent Plugins & Skills](agent-plugins-skills.md).

Sources:
- [orchestrator/api/agents.py]()
- [frontend/components/agents/page/tabs/capabilities/use-capabilities.ts]()

---

## Agent Factory & Runtime

The execution runtime centers around `AgentLifecycle` and related services. The factory manages agent instance creation, while the lifecycle handles activation, execution loops, tool call deduplication, and periodic health checks. The `_reindex_agent_embedding` function triggers semantic re-embedding for agents (`orchestrator/api/agents.py`). Agent runtime configurations can specify `api` or `cli` modes, with `cli` mode requiring specific provider and model shapes.

The following diagram maps the logical runtime pipeline from UI initiation down to core factory execution classes in the codebase.

**Diagram: RuntimeExecutionPipeline**

```mermaid
graph TD
    UI["New agent form<br/>frontend/components/agents/page/new-agent-form.tsx"]
    API_CreateAgent["POST /api/agents<br/>orchestrator/api/agents.py"]
    API_GetAgentStatus["GET /api/agents/{agent_id}<br/>orchestrator/api/agents.py"]
    AgentModel["Agent<br/>core.models.Agent"]
    SemanticIndexer["semantic_indexer.embed_agent<br/>core.routing.semantic_indexer.py"]
    RuntimeValidator["_reject_invalid_runtime<br/>orchestrator/api/agents.py"]
    
    UI -->|"1. User creates agent"| API_CreateAgent
    API_CreateAgent -->|"2. Validates runtime config"| RuntimeValidator
    RuntimeValidator -- "If valid" --> API_CreateAgent
    API_CreateAgent -->|"3. Creates Agent record"| AgentModel
    AgentModel -->|"4. Triggers re-embedding"| SemanticIndexer
    SemanticIndexer -->|"5. Updates agent embedding"| AgentModel
    API_CreateAgent -->|"6. Returns agent details"| UI
    API_GetAgentStatus -->|"7. Retrieves agent data"| AgentModel
```

For details, see [Agent Factory & Runtime](agent-factory-runtime.md).

Sources:
- [orchestrator/api/agents.py]()

---

## LLM Provider Management

`LLMManager` coordinates multi-model access. A call's key comes from one resolver: the workspace's own key while its "use my key" switch is on, then the operator workspace's key, the credential store, the environment key and the pod's cloud role [orchestrator/core/llm/key_resolver.py](). A model can be chosen when its provider can be called by the workspace (`orchestrator/services/provider_access.py`). An agent's model is chosen on its **Model** tab with the closed model field, `AgentModelField` [frontend/components/agents/agent-model-field.tsx](), which opens the model popup (`frontend/components/models/`). A new agent starts on the workspace's default model, the model Auto runs on, which the create route gives it (`new_agent_model_within_limit`).

For details, see [LLM Provider Management](llm-provider-management.md).

Sources:
- [frontend/components/agents/agent-model-field.tsx]()
- [orchestrator/api/agents.py]()

---

## Agent API Reference

Backend endpoints under `/api/agents` (`orchestrator/api/agents.py`, `agent_endpoints.py`, `agent_plugins.py`, `agent_execute.py`) manage agent CRUD operations, status, performance, skills, plugins, model configuration, semantic re-indexing, and tool ID resolution. Key functions include `_resolve_tool_ids_to_app_names` for mapping tool IDs to connected application names and `_fetch_attachable_skills` for skill visibility. Pausing an agent stores `status: inactive` through `PUT /api/agents/{id}`.

For details, see [Agent API Reference](agent-api-reference.md).

Sources:
- [orchestrator/api/agents.py]()
- [frontend/hooks/use-agent-api.ts]()

---
