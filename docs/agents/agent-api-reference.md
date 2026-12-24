# Agent API Reference

<details>
<summary>Relevant source files</summary>

The following files were used as context for this page:

- [orchestrator/api/agents.py](orchestrator/api/agents.py)
- [orchestrator/api/agent_endpoints.py](orchestrator/api/agent_endpoints.py)
- [orchestrator/api/agent_plugins.py](orchestrator/api/agent_plugins.py)
- [orchestrator/api/agent_execute.py](orchestrator/api/agent_execute.py)
- [orchestrator/services/run_callbacks.py](orchestrator/services/run_callbacks.py)
- [orchestrator/api/agent_model_config.py](orchestrator/api/agent_model_config.py)
- [orchestrator/api/agent_model_moves.py](orchestrator/api/agent_model_moves.py)
- [orchestrator/api/personas.py](orchestrator/api/personas.py)
- [orchestrator/api/missions.py](orchestrator/api/missions.py)
- [orchestrator/core/models/core.py](orchestrator/core/models/core.py)
- [orchestrator/modules/tools/discovery/handlers_agents.py](orchestrator/modules/tools/discovery/handlers_agents.py)
- [orchestrator/reports/route-manifest.json](orchestrator/reports/route-manifest.json)
- [frontend/hooks/use-agent-api.ts](frontend/hooks/use-agent-api.ts)
- [frontend/hooks/use-model-api.ts](frontend/hooks/use-model-api.ts)
- [frontend/components/agents/page/README.md](frontend/components/agents/page/README.md)

</details>



This page lists the REST routes under `/api/agents`, their request and answer models, and which screens use them. The committed list of every route is `orchestrator/reports/route-manifest.json`. Auto's agent actions (`platform_list_agents`, `platform_get_agent` and the rest) are platform actions, not REST routes; they are described at the end.

Every route reads the caller through `get_request_context_hybrid` (a signed-in session, or a workspace API key), and answers only for an agent of the caller's workspace. Routes that change an agent also require a workspace permission (`agents:create`, `agents:update`, `agents:delete`, `agents:execute`).

---

## Routers

Five routers share the `/api/agents` prefix:

| Router | File | Holds |
|---|---|---|
| `agents` | `orchestrator/api/agents.py` | List, create, read, update and delete; skills; status; stats; types; the org chart; embeddings |
| `agent-endpoints` | `orchestrator/api/agent_endpoints.py` | Performance, capability test, the runtime's active agents and health, model configuration and model usage |
| `Agent Plugins` | `orchestrator/api/agent_plugins.py` | Plugin assignments and the assembled context |
| `agents` | `orchestrator/api/agent_execute.py` | Starting an agent's run from a product's own server |
| `agent-telemetry` | `orchestrator/api/missions.py` | An agent's mission history |

The persona routes (`/api/agents/{agent_id}/persona`) are in `orchestrator/api/personas.py`, under that router's `/api` prefix. The two routes for agents whose model cannot run are under `/api/models/agents` (`orchestrator/api/agent_model_moves.py`).

---

## Routes

| Method | Path | What it does |
|---|---|---|
| GET | `/api/agents/` | Lists the workspace's agents (`List[AgentResponse]`). Filters: `skip`, `limit`, `status`, `agent_type`, `search`, `include_workspace_system` (adds the workspace's system agents, such as Auto, for task assignee pickers). Each agent carries `unavailable` when it cannot run now. |
| POST | `/api/agents/` | Creates an agent (`AgentCreate`). It starts on the workspace's default model, the one Auto runs on, and is refused with 422 when the owner's limit is on and that model is off its list. |
| POST | `/api/agents/bulk` | Creates several agents at once, by the same rules. |
| GET | `/api/agents/{agent_id}` | One agent, with its skills, tools and session tool groups; `?groups=a,b` previews other groups. |
| PUT | `/api/agents/{agent_id}` | Updates an agent (`AgentUpdate`). Only the fields sent change. |
| DELETE | `/api/agents/{agent_id}` | Deletes an agent and its related records. |
| GET | `/api/agents/{agent_id}/status` | The agent's status, type, configuration and timestamps. |
| GET | `/api/agents/{agent_id}/skills` | The agent's skills. |
| POST | `/api/agents/{agent_id}/skills` | Adds skills (a list of skill ids). |
| DELETE | `/api/agents/{agent_id}/skills/{skill_id}` | Removes one skill. |
| POST | `/api/agents/{agent_id}/add-skills` | Adds skills, by name, to an agent loaded in the runtime and to its system prompt; 404 when the agent is not loaded for the caller. |
| GET | `/api/agents/{agent_id}/plugins` | The agent's plugins, joined with the Marketplace plugin rows. |
| PUT | `/api/agents/{agent_id}/plugins` | Replaces the agent's plugin list. |
| GET | `/api/agents/{agent_id}/assembled-context` | The context a turn of this agent would be given. |
| GET | `/api/agents/{agent_id}/persona` | The agent's persona: none, a predefined persona, or a custom prompt. |
| PUT | `/api/agents/{agent_id}/persona` | Sets the persona. |
| GET | `/api/agents/{agent_id}/model-config` | The agent's model and its settings. |
| PUT | `/api/agents/{agent_id}/model-config` | Saves the model and its settings (see Model configuration). |
| GET | `/api/agents/{agent_id}/model-usage` | The agent's model usage. |
| GET | `/api/agents/{agent_id}/performance` | The agent's performance figures (see below). |
| GET | `/api/agents/{agent_id}/mission-history` | The missions the agent took part in. |
| POST | `/api/agents/{agent_id}/test-capabilities` | Runs capability tests on the agent. |
| POST | `/api/agents/{agent_id}/execute` | Starts the agent's run from a product's own server (a server key with `agents:execute`). `agent_id` is the agent's integer id or its public id (`agents.public_id`, the id a product's workspace answer gives); a public id no agent of the caller's workspace carries is a 404, as an unknown integer is. The run is a board task assigned to the agent; it answers 202 (see A run's answer). Its `input` is at most the install's `agent_runs.input_max_chars` characters (20,000 unless set; Settings → Limits, Advanced); a longer one is a 422. |
| GET | `/api/agents/stats` | Counts of the workspace's agents: total, active, inactive and by type. |
| GET | `/api/agents/types` | The agent types. |
| GET | `/api/agents/org-chart` | The org chart: one node per agent and an edge for each `reports_to_id`. |
| GET | `/api/agents/active` | The caller's workspace's agents active in the runtime, with their status; `total` is the number listed. |
| GET | `/api/agents/health` | The agent runtime's health for the caller's workspace: each of the workspace's agents active in this process, with its state, run count and model provider. |
| POST | `/api/agents/reindex-embeddings` | Re-embeds the workspace's agents for routing. |
| GET | `/api/models/agents/cannot-run` | Agents whose model cannot run, with the reason and a fix (`agents:read`). |
| POST | `/api/models/agents/move` | Moves agents to the default model or to their fix (`agents:update`). |

---

## Request and Answer Models

All three are in `orchestrator/core/models/core.py`.

**`AgentCreate`**: `name` (required), `agent_type` (required), `description`, `job_title`, `configuration`, `skill_ids`, `tool_ids`, `tags`, `marketplace_category`, `team`, `reports_to_id`.

**`AgentUpdate`**: the same fields, all optional, plus `status` (`active`, `inactive`, `training`, or `paused`, which the route accepts only for an agent of a module that is off). An empty `team` clears it, and `reports_to_id: 0` clears the manager.

**`AgentResponse`**: `id`, `public_id`, `name`, `description`, `job_title`, `team`, `reports_to_id`, `agent_type`, `status`, `configuration`, `performance_metrics`, `tags`, `created_at`, `updated_at`, `created_by`, `skills`, `tools`, `plugins`, `agent_model_config`, `model_usage_stats`, `is_system_agent`, `slug`, `required_role`, `marketplace_category`, `session_tool_gaps` (the tools an agent's skills name that its sessions cannot call) and `unavailable` (why the agent cannot run now, or null). The list (`GET /api/agents/`) always answers `session_tool_gaps` as null, which does not mean that nothing is missing; `GET /api/agents/{agent_id}` and the create and update answers work it out.

The list takes no priority filter: a request that still sends `?priority_level=` is answered as if it had not, since FastAPI ignores a query parameter the route does not declare. An agent has no priority, start-on-boot or task-limit setting.

### A run's answer

`POST /api/agents/{agent_id}/execute` answers 202 with:

```json
{
    "task_id": 4211,
    "agent_id": 57,
    "agent_public_id": "3f2b8c4e-6a1d-4f7e-9b2a-5c8d1e0f7a64",
    "agent_name": "Billing",
    "status": "assigned",
    "task_url": "/api/v1/tasks/4211",
    "callback_url": "https://hooks.example.com/runs"
}
```

`agent_id` is the agent's integer id and `agent_public_id` its public id (`agents.public_id`), the id a product's workspace answer names it by, or null for an agent that carries none. Both are given whichever id the path named. A repeat under the same `Idempotency-Key` answers 200 with the same fields, with `status` as the run stands now, the header `Idempotent-Replayed: true` and `"replayed": true`.

A product's server key can also put an agent in a room with the product's end users and ask it to post there (PRD-303): see [Product Rooms API](../chat-interface/product-rooms-api.md). An agent in a room answers in front of everyone, so app context for a room turn holds only what every member of that room may see.

A server key's chat turn and a product room's post may each carry one JPEG or PNG picture for the agent to read; core keeps no copy (PRD-310): see [Chat API & Streaming](../chat-interface/chat-api-streaming.md#a-server-keys-turn-and-a-picture).

`task_url` reads the run as it goes (`GET /api/v1/tasks/{task_id}`). That answer names the agent the same way: `assigned_agent_id` beside `agent_public_id`.

### Callbacks

When the request names a `callback_url`, the run's ending is POSTed there as JSON when its task ends (done, review, failed or cancelled). Delivery is at least once: a receiver can get the same delivery more than once (`orchestrator/services/run_callbacks.py`). The body carries `event`, `delivery_id`, `task_id`, `run_id`, `agent_id`, `agent_public_id`, `workspace_id`, `status`, `result` (cut at 50,000 characters), `error`, `started_at`, `completed_at` and `cost`. `agent_public_id` follows the execute answer's rule, and is null, as `agent_id` is, when the agent has been deleted since the run.

- **The URL.** `callback_url` must be https. Every address its host resolves to must be public: a private (10/8, 172.16/12, 192.168/16, IPv6 ULA), loopback, link-local (the cloud metadata address among them), carrier-grade NAT (100.64/10), `0.0.0.0/8` or unspecified address is refused, as is an IPv6 address that carries one of them, and so is a host on, or under, the install's `WEB_ACCESS_DENY` list. No setting lets a callback reach a private address. It is checked when the run is requested (a 422) and again before every attempt; the POST goes to the address just checked. An address refused at send time counts as no answer.
- **Headers.** `Content-Type: application/json`, `X-Automatos-Event: agent_run.finished`, `X-Automatos-Delivery: <delivery id>` and `X-Automatos-Signature: t=<unix seconds>,v1=<hex>`.
- **Checking the signature.** Compute HMAC-SHA256, as hex, over the bytes `<t>.` followed by the raw request body exactly as received (not a re-serialised copy), keyed with the workspace's signing secret as text, exactly as given, `whsec_` prefix included. Compare it with `v1` in constant time, and refuse a `t` more than 300 seconds from your own clock.
- **The secret.** A workspace member with `workspace:manage` and a recent sign-in reads it at `GET /api/v1/callbacks/signing-secret` (made on first use) and rotates it at `POST /api/v1/callbacks/signing-secret/rotate`; a product reads the secret of a workspace it made at `GET /api/products/{product_id}/workspaces/{workspace_id}/callback-signing-secret`. The old secret is not kept after a rotation: every attempt from then on, a retry of an earlier delivery included, is signed with the new one.
- **Repeats.** `delivery_id` in the body and `X-Automatos-Delivery` are the same on every attempt of one delivery. A receiver that has already handled a delivery id answers 2xx and does nothing more. The body is built afresh on each attempt, so it can differ if the run changed in between.
- **Retries.** At most 5 attempts, with waits of 5, 30, 120 and 600 seconds between them. A 5xx, a 429 or no answer (a network error, or none within 10 seconds) is retried. Any 2xx is delivered. Any other answer below 500 is a failure and is not retried; that includes a redirect, which is never followed.

When you write a receiver: after checking the signature, compare the callback's `task_id` with the task ids your own server started (the `task_id` each execute call answered with), and refuse a callback for a task you did not start. The signing secret belongs to the workspace, and every run in that workspace is signed with it, so a valid signature shows that the callback came from your workspace; `task_id` is what ties it to the run you started.

### Status

An agent's stored status is `active`, `inactive`, `training` or `paused`. A module sets `paused` on its agents while it is switched off; a person never sets it. The agent page offers **Active** and **Paused**; its Paused is stored as `inactive`, and any stored status but `active` reads as Paused. **Error** is never stored: the page shows it when the agent cannot run (`unavailable`, or `GET /api/models/agents/cannot-run`).

---

## Which Screens Use Them

| Screen | Routes |
|---|---|
| Roster (`/agents`) | `GET /api/agents/`, `GET /api/models/agents/cannot-run` |
| Agent page, head (`/agents/<id>`) | `GET /api/agents/{agent_id}`, `PUT /api/agents/{agent_id}` (status), `DELETE` from General |
| General, Model, Tools (one Save) | `PUT /api/agents/{agent_id}`, `PUT /api/agents/{agent_id}/model-config` |
| Persona | `GET` and `PUT /api/agents/{agent_id}/persona`, `GET /api/personas` |
| Capabilities | `GET` and `PUT /api/agents/{agent_id}/plugins`, `GET` and `POST /api/agents/{agent_id}/skills`, `DELETE /api/agents/{agent_id}/skills/{skill_id}` |
| Heartbeat | `/api/heartbeat/agents/{agent_id}/config`, `/run`, `/last` |
| Activity | `GET /api/agents/{agent_id}/performance`, the run feed (`GET /api/activity/feed?agent_id=`), the agent's reports |
| New agent (`/agents/new`) | `POST /api/agents/` |
| Org Chart (`/agents/org-chart`) | `GET /api/agents/org-chart` |

The frontend calls them through `apiClient` (`frontend/lib/api-client.ts`) and the hooks in `frontend/hooks/use-agent-api.ts` and `frontend/hooks/use-model-api.ts`.

---

## Performance

`GET /api/agents/{agent_id}/performance` takes `period` (`all`, `7d`, `30d`, `24h`) but answers for all time. It reads the agent's `performance_metrics` and `model_usage_stats`, and its stored status; `runtime` and `llm_info` are always null.

```json
{
    "agent_id": 123,
    "agent_name": "MyAgent",
    "period": "all",
    "status": "active",
    "overall_score": 90,
    "success_rate": 90.5,
    "average_response_time": 1.25,
    "total_tasks": 100,
    "completed_tasks": 90,
    "failed_tasks": 10,
    "average_tokens_per_task": 500,
    "total_tokens_used": 50000,
    "total_cost": 0.50,
    "total_requests": 100,
    "runtime": null,
    "llm_info": null,
    "raw_performance_metrics": {},
    "raw_model_stats": {}
}
```

`overall_score` is null when the agent has no metrics. The Activity tab reads the success rate, task counts, average response time and usage.

---

## Model Configuration

`GET` and `PUT /api/agents/{agent_id}/model-config` (`agent_endpoints.py`, rules in `agent_model_config.py`) read and save the agent's model as the pair `{ model_id, provider }`, where `provider` is the provider that serves the call, with its settings (temperature, max output tokens, top P and the two penalties). The save refuses, with the reason, a model under the install lock, a model the workspace quarantined, a model outside the owner's limit while the limit is on, and a change to a model the workspace cannot call. A save that keeps the agent's current model is never refused for want of a key (PRD-287 US-301). Nothing is added to the workspace: the saved pair is the agent's model.

`GET /api/models/agents/cannot-run` lists each agent whose model cannot run, with its model, the reason (`not_callable`, `key_refused`, `retired`, `outside_limit`) and a fix where a provider is callable, plus the agents running through OpenRouter. `POST /api/models/agents/move` with `{"agent_ids": [...], "to": "default" | "fix"}` moves each agent through the same checks as the model save and answers who moved and who did not, with the reason.

---

## Validation Helpers

- **`_reject_invalid_runtime(configuration)`** (`agents.py`) runs on create and update. It calls `reject_unknown_tool_groups`, then `validate_runtime_configuration` with `config.CLI_RUNTIME_ENABLED`. A session agent (`runtime: cli`) on a server without session mode, or with a bad CLI or model, is refused with 400 and an `errors` object. API agents pass.
- **`_fetch_attachable_skills`** returns only the requested skills the caller can see, and answers 404 naming the ids it could not.
- **`_resolve_tool_ids_to_app_names`** turns `tool_ids` (the frontend's stable negative hashes, or `ComposioAppCache.id`) into app names. An app is accepted when the workspace has it connected or the agent already has it.
- **`_reindex_agent_embedding`** re-embeds the agent for routing after a create or an update.

---

## Auto's Agent Actions

`orchestrator/modules/tools/discovery/handlers_agents.py` holds the handlers behind Auto's `platform_list_agents` and `platform_get_agent`. Both read only the caller's workspace. `list_agents` takes `status_filter` (`active`, `inactive`, `all`). `get_agent` takes `agent_id` or `agent_name`. A widget turn gets only the agent's name, a short description and its status; other callers get its tools, skills, runtime and model, heartbeat and other fields.

Both carry `model_cannot_run` (`code`, `reason`, `fix`, `key_card`) for an agent whose model cannot run, or `served_by` and `running_through` when OpenRouter serves its model. `platform_create_agent` and `platform_update_agent` refuse a model the workspace cannot call, adding `key_card_provider` where a key of the workspace's own would open it (`agent_model_state.py`, `agent_model_checks.py`).
