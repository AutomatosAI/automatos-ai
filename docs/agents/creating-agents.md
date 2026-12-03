# Creating Agents

<details>
<summary>Relevant source files</summary>

The following files were used as context for this page:

- [frontend/app/agents/new/page.tsx](frontend/app/agents/new/page.tsx)
- [frontend/components/agents/page/new-agent-form.tsx](frontend/components/agents/page/new-agent-form.tsx)
- [frontend/components/agents/page/new-agent/new-agent-model.ts](frontend/components/agents/page/new-agent/new-agent-model.ts)
- [frontend/components/agents/page/new-agent/new-agent-fields.tsx](frontend/components/agents/page/new-agent/new-agent-fields.tsx)
- [frontend/components/agents/page/new-agent/use-new-agent.ts](frontend/components/agents/page/new-agent/use-new-agent.ts)
- [frontend/components/agents/roster/roster-head-actions.tsx](frontend/components/agents/roster/roster-head-actions.tsx)
- [frontend/lib/agent-constants.ts](frontend/lib/agent-constants.ts)
- [frontend/lib/agents/agent-address.ts](frontend/lib/agents/agent-address.ts)
- [frontend/lib/api-client.ts](frontend/lib/api-client.ts)
- [orchestrator/api/agents.py](orchestrator/api/agents.py)

</details>



This page covers how an agent is created: the New agent form at `/agents/new`, the create route, and what the agent is given on creation. Everything else about an agent (persona, model, tools, capabilities, heartbeat) is set afterwards on the agent's own page; see [The Agent Page](agent-configuration.md).

---

## Overview

**New agent** on the Roster's head, and in the agent list on an agent's page, opens `/agents/new`. The form has:

| Field | Required | Stored as |
|---|---|---|
| Category | Yes, chosen first | `agent_type` (through `CATEGORY_TO_DB_MAP`, else `custom`), `marketplace_category` and `configuration.category` |
| Agent name | Yes | `name` |
| Description | No | `description` |
| Tags | No (typed, separated by commas) | `tags` |
| Runtime | Drawn only while session mode is on | `configuration` (the runtime fields) |

**Create agent** sends `POST /api/agents/` through `apiClient.createAgent`. When it answers, the page opens the new agent on General (`/agents/<id>`), with every tab available.

The form sends no model, persona, tools or plugins:

- **Model.** The create route gives the new agent the workspace's default model, the one Auto runs on there. It refuses, with the limit's sentence, when that model is outside the owner's limit (PRD-287 D23, US-404). The model is changed afterwards on the Model tab.
- **Persona, tools, capabilities, heartbeat.** Each is set on its tab once the agent exists.
- **Sharing to the Marketplace** is **Share to Marketplace** on General.

A workspace viewer cannot create an agent: **New agent** is disabled, with the reason.

Sources: [frontend/components/agents/page/new-agent/new-agent-model.ts](), [frontend/components/agents/page/new-agent/use-new-agent.ts]()

---

## Agent Creation Flow

Title: "Agent Creation Sequence Diagram"
```mermaid
sequenceDiagram
    participant Person as "Person"
    participant Form as "NewAgentForm (/agents/new)"
    participant Client as "apiClient.createAgent"
    participant AgentsRouter as "orchestrator/api/agents.py"
    participant Agent as "core/models Agent"

    Person->>Form: "Category, name, description, tags; Create agent"
    Form->>Form: "Check category and name"
    Form->>Client: "createAgentPayload(values)"
    Client->>AgentsRouter: "POST /api/agents/"
    AgentsRouter->>AgentsRouter: "Default model, inside the owner's limit"
    AgentsRouter->>Agent: "Create Agent record"
    AgentsRouter-->>Client: "The new agent"
    Client-->>Form: "Its id"
    Form->>Person: "Open /agents/<id> on General"
```

---

## The Create Route

`POST /api/agents/` (`create_agent` in `orchestrator/api/agents.py`) creates the agent in the caller's workspace, on the model `new_agent_model_within_limit` gives it. Its body is `AgentCreate` (`orchestrator/core/models/core.py`), which also accepts fields the form does not send: `job_title`, `skill_ids`, `tool_ids`, `team` and `reports_to_id`. `POST /api/agents/bulk` creates several at once.

Before it saves, the route checks the runtime fields with `_reject_invalid_runtime`: an agent set to `runtime: cli` (a session agent) needs `CLI_RUNTIME_ENABLED` on the server and a valid CLI and model, else the route answers 400 and creates nothing. After a create, `_reindex_agent_embedding` updates the agent's search embedding.

Agents can also be created by Auto in chat (`platform_create_agent`) and by installing an agent template from the Marketplace.

Sources: [orchestrator/api/agents.py]()
