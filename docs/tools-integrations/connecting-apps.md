# Connecting Apps

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [docs/PRDS/42-PLUGIN-SKILLS-MARKETPLACE.md](docs/PRDS/42-PLUGIN-SKILLS-MARKETPLACE.md)
- [frontend/components/agents/agent-plugins-tab.tsx](frontend/components/agents/agent-plugins-tab.tsx)
- [frontend/components/marketplace/__tests__/marketplace-item-modal.type.test.tsx](frontend/components/marketplace/__tests__/marketplace-item-modal.type.test.tsx)
- [frontend/components/marketplace/featured-showcase-card.tsx](frontend/components/marketplace/featured-showcase-card.tsx)
- [frontend/components/marketplace/github-import-modal.tsx](frontend/components/marketplace/github-import-modal.tsx)
- [frontend/components/marketplace/marketplace-agent-cards.tsx](frontend/components/marketplace/marketplace-agent-cards.tsx)
- [frontend/components/marketplace/marketplace-agents-tab.tsx](frontend/components/marketplace/marketplace-agents-tab.tsx)
- [frontend/components/marketplace/marketplace-card.tsx](frontend/components/marketplace/marketplace-card.tsx)
- [frontend/components/marketplace/marketplace-grid.tsx](frontend/components/marketplace/marketplace-grid.tsx)
- [frontend/components/marketplace/marketplace-homepage.tsx](frontend/components/marketplace/marketplace-homepage.tsx)
- [frontend/components/marketplace/marketplace-item-modal.tsx](frontend/components/marketplace/marketplace-item-modal.tsx)
- [frontend/components/marketplace/marketplace-item-ref.ts](frontend/components/marketplace/marketplace-item-ref.ts)
- [frontend/components/marketplace/marketplace-item-sections.tsx](frontend/components/marketplace/marketplace-item-sections.tsx)
- [frontend/components/marketplace/marketplace-playbooks-tab.tsx](frontend/components/marketplace/marketplace-playbooks-tab.tsx)
- [frontend/components/marketplace/marketplace-plugin-detail-modal.tsx](frontend/components/marketplace/marketplace-plugin-detail-modal.tsx)
- [frontend/components/marketplace/marketplace-plugins-tab.tsx](frontend/components/marketplace/marketplace-plugins-tab.tsx)
- [frontend/components/marketplace/marketplace-skills-tab.tsx](frontend/components/marketplace/marketplace-skills-tab.tsx)
- [frontend/components/workflows/execution-kitchen.tsx](frontend/components/workflows/execution-kitchen.tsx)
- [orchestrator/alembic/versions/dedupe_skills_unique_workspace_name.py](orchestrator/alembic/versions/dedupe_skills_unique_workspace_name.py)
- [orchestrator/api/composio.py](orchestrator/api/composio.py)
- [orchestrator/api/marketplace_plugins.py](orchestrator/api/marketplace_plugins.py)
- [orchestrator/api/patterns.py](orchestrator/api/patterns.py)
- [orchestrator/api/recipe_executor.py](orchestrator/api/recipe_executor.py)
- [orchestrator/api/skills.py](orchestrator/api/skills.py)
- [orchestrator/api/templates.py](orchestrator/api/templates.py)
- [orchestrator/api/tools.py](orchestrator/api/tools.py)
- [orchestrator/api/webhooks.py](orchestrator/api/webhooks.py)
- [orchestrator/api/workflow_recipes.py](orchestrator/api/workflow_recipes.py)
- [orchestrator/core/composio/client.py](orchestrator/core/composio/client.py)
- [orchestrator/core/composio/linkedin_image_workaround.py](orchestrator/core/composio/linkedin_image_workaround.py)
- [orchestrator/core/credentials/tester.py](orchestrator/core/credentials/tester.py)
- [orchestrator/core/credentials/types.py](orchestrator/core/credentials/types.py)
- [orchestrator/core/database/credential_types_seed.json](orchestrator/core/database/credential_types_seed.json)
- [orchestrator/core/routing/ingestors/webhook.py](orchestrator/core/routing/ingestors/webhook.py)
- [orchestrator/core/services/skill_materializer.py](orchestrator/core/services/skill_materializer.py)
- [orchestrator/modules/agents/services/skill_loader.py](orchestrator/modules/agents/services/skill_loader.py)
- [orchestrator/services/metadata_sync_service.py](orchestrator/services/metadata_sync_service.py)
- [orchestrator/services/webhook_dedup.py](orchestrator/services/webhook_dedup.py)
- [orchestrator/tests/test_p2w2_webhook_dedup.py](orchestrator/tests/test_p2w2_webhook_dedup.py)
- [orchestrator/tests/test_p2w2_webhook_signature_reject.py](orchestrator/tests/test_p2w2_webhook_signature_reject.py)
- [orchestrator/tests/test_prd251_linkedin_scope.py](orchestrator/tests/test_prd251_linkedin_scope.py)

</details>



## Purpose and Scope

This page describes how people find, connect and disconnect apps on the Tools & Integrations page, and how the frontend and backend represent a connection. An **app** is a third-party service an agent can use, such as Gmail or GitHub. A **tool** is one action an app gives an agent. **Connected** means the workspace is signed in to that app. The backend exposes the tools and Composio API routers, with `ComposioClient` wrapping the Composio SDK. [orchestrator/api/tools.py:35-35]() [orchestrator/api/composio.py:43-43]() [orchestrator/core/composio/client.py:66-75]()

Everything about apps happens on the **Tools & Integrations** page. The Marketplace has no Applications tab. Only a workspace owner or admin can connect or disconnect an app; everyone else can browse and search.

Sources: [orchestrator/api/tools.py:35-35]() [orchestrator/api/composio.py:43-43]() [orchestrator/core/composio/client.py:66-75]()

---

## The Tools & Integrations page

The page has three parts:

- **Needs connecting** lists apps an agent has been given that are not connected yet. It is shown only when there are any.
- **Your apps** lists the connected apps.
- **All apps** is the catalogue, without the connected apps. A search box and category filters narrow it, and more apps load as you scroll.

Clicking an app opens its details: what it can do (its tools and triggers) and how it signs in. For a connected app, the details also have an on/off switch for each tool, and **Disconnect**.

To connect an app, an owner or admin presses **Connect** on its card or in its details. The sign-in window opens, and when the sign-in finishes the app moves to **Your apps**. An app that needs no sign-in is connected at once.

To disconnect, press **Disconnect** in the app's details. This signs the app out at the provider. Agents keep the app assigned but cannot use it until it is connected again, and the app then shows under **Needs connecting**.

Installing an agent, Playbook or package from the Marketplace assigns the apps the agent needs. They show under **Needs connecting** until someone connects them. An app that needs no sign-in is connected at install.

### Sync

The **Sync** button refreshes the app catalogue for the whole install. It is on the Tools & Integrations page and is shown to system admins only: the operator of a local install, and platform staff on the hosted edition.

---

## Connection Architecture & Data Flow

The page reads the catalogue from `/api/tools/marketplace` and the workspace's connected apps from `/api/tools/connected`. The catalogue read takes `exclude_connected`, which leaves the connected apps out so the All apps section only lists apps that can be connected. The connected read answers `apps` (connected apps only), `total` and `needs_connecting` (the apps an agent has been given that are not connected, with the agents that need them). [orchestrator/api/tools.py:186-230]() [orchestrator/api/tools.py:343-360]()

The backend catalogue endpoint reads active connections for the current workspace through `EntityManager`; its comments specify that this page-load path reads connection state from the database rather than synchronizing pending connections with Composio. The separate `/api/composio/apps` endpoint obtains app metadata through `ComposioClient` and also derives workspace connection status through `EntityManager`. [orchestrator/api/tools.py:159-183]() [orchestrator/api/composio.py:130-180]()

### Diagram: Natural Language to Code Entity Space — Discovering Apps

```mermaid
flowchart LR
    subgraph NaturalLanguageSpace["Natural Language Space"]
        User["User opens Tools & Integrations"]
        Choose["User searches or filters apps by category"]
    end

    subgraph CodeEntitySpace["Code Entity Space"]
        Page[ToolsDashboard]
        Endpoint["GET /api/tools/marketplace"]
        Marketplace[marketplace]
        EntityManager[EntityManager]
        AppOut[AppOut]
    end

    User --> Page
    Choose --> Page
    Page -->|"apiClient.get"| Endpoint
    Endpoint --> Marketplace
    Marketplace --> EntityManager
    Marketplace --> AppOut
```

Sources: [orchestrator/api/tools.py:107-120]() [orchestrator/api/tools.py:159-183]()

### Diagram: Natural Language to Code Entity Space — Requesting a Connection

```mermaid
flowchart LR
    subgraph NaturalLanguageSpace["Natural Language Space"]
        User["User selects an app to connect"]
        Auth["User authorizes app access"]
    end

    subgraph CodeEntitySpace["Code Entity Space"]
        Page[ToolsDashboard]
        Hook[useConnectApp]
        ComposioRouter["POST /api/composio/connect/{app}"]
        InitiateRequest[InitiateConnectionRequest]
        ComposioClient["ComposioClient.initiate_connection"]
        Response[InitiateConnectionResponse]
    end

    User --> Page
    Page --> Hook
    Hook -->|useInitiateConnection| ComposioRouter
    ComposioRouter -.-> InitiateRequest
    InitiateRequest -.-> ComposioClient
    ComposioClient -.-> Response
    Response -.-> Auth
```

Dotted edges indicate the connection between interface elements, not a verified call chain in the shown excerpts: the request and response models are defined by the API, but the route body is not included. [orchestrator/api/composio.py:82-98]() [orchestrator/core/composio/client.py:66-95]()

Sources: [orchestrator/api/composio.py:43-43]() [orchestrator/api/composio.py:82-98]() [orchestrator/core/composio/client.py:66-95]()

---

## The Connection Lifecycle

The catalogue representation includes `is_connected`, and its backend derives that value by matching app names against active workspace connections. The Composio app-list response also exposes `is_connected`, with connection data obtained from the workspace's `ComposioEntity` through `EntityManager`. [orchestrator/api/tools.py:107-120]() [orchestrator/api/tools.py:168-183]() [orchestrator/api/composio.py:50-62]() [orchestrator/api/composio.py:149-179]()

The API defines a connection response with `app_name`, `status`, optional `connected_at`, and optional `connection_id`. The visible model does not define a closed set of status values, so the table below describes the fields and values that can be verified from the provided excerpts rather than asserting a complete state machine. [orchestrator/api/composio.py:74-80]()

| API field or value | Meaning established by the code |
|---|---|
| `app_name` | Identifies the app associated with the connection response. [orchestrator/api/composio.py:74-80]() |
| `status` | Reports a connection status; the response model does not constrain its possible values. [orchestrator/api/composio.py:74-80]() |
| `connected_at` | Optional connection timestamp. [orchestrator/api/composio.py:74-80]() |
| `connection_id` | Optional identifier for the connection. [orchestrator/api/composio.py:74-80]() |
| `active` | The catalogue endpoint treats connections with this status as connected. [orchestrator/api/tools.py:174-183]() |

### Workspace-scoped connection lookup

The catalogue endpoint constructs an `EntityManager` using the request database session, looks up the entity for `ctx.workspace_id`, and builds a set from that entity's active connections. The Composio app-list endpoint follows the same workspace-oriented pattern: it gets the entity for the workspace and reads its connections to determine the connected-app set. [orchestrator/api/tools.py:165-183]() [orchestrator/api/composio.py:149-159]()

The catalogue listing intentionally avoids making Composio API calls to synchronize pending connections during normal page loads. Its comments identify post-OAuth callback handling and a manual refresh endpoint as the synchronization paths. [orchestrator/api/tools.py:168-173]()

### Routes

| Action | Route |
|---|---|
| Read the catalogue (optionally without connected apps) | `GET /api/tools/marketplace?exclude_connected=true` |
| Read the workspace's connected apps and Needs connecting | `GET /api/tools/connected` |
| Connect an app | `POST /api/composio/connect/{app}` |
| Disconnect an app | `DELETE /api/composio/connections/{app}` |

Connect and disconnect need the `workspace:manage` permission, which owners and admins hold. [orchestrator/api/composio.py:289-290]() [orchestrator/api/composio.py:328-329]()

Sources: [orchestrator/api/tools.py:107-120]() [orchestrator/api/tools.py:159-183]() [orchestrator/api/composio.py:50-62]() [orchestrator/api/composio.py:74-80]() [orchestrator/api/composio.py:149-179]() [orchestrator/api/composio.py:289-329]()

---

## Connection Methods & Authentication Flows

### Hosted-auth connection contract

The Composio API defines `InitiateConnectionRequest`, which accepts an optional `callback_url`, `auth_scheme`, and `auth_config_id`. The comments describe the latter two as per-workspace overrides for hosted-auth scheme selection, including an `API_KEY` option and an explicit Composio configuration pin. [orchestrator/api/composio.py:82-90]()

The corresponding `InitiateConnectionResponse` contains a `redirect_url`, `app_name`, and optional selected `auth_config_id` and `auth_scheme`. `ComposioClient` documents `initiate_connection` as returning a redirect URL and the auth configuration actually used, and says that the auth configuration should be persisted against the workspace's connection row for reconnects. [orchestrator/api/composio.py:92-98]() [orchestrator/core/composio/client.py:80-88]()

### Apps that need no sign-in

An app that needs no sign-in is connected as soon as Connect is pressed, and is connected at install when an agent that needs it is installed from the Marketplace. The catalogue exposes each app's `auth_schemes`, which the page shows as how the app signs in. [orchestrator/api/tools.py:107-120]()

### Authentication flow boundaries

The available code establishes the hosted-auth request/response shape and that the Composio client supports hosted OAuth authentication. The API comments establish that pending-connection synchronization occurs after the OAuth callback or through manual refresh, rather than on catalogue page loads. [orchestrator/core/composio/client.py:66-75]() [orchestrator/api/composio.py:82-98]() [orchestrator/api/tools.py:168-173]()

Sources: [orchestrator/api/tools.py:107-120]() [orchestrator/api/tools.py:168-173]() [orchestrator/api/composio.py:82-98]() [orchestrator/core/composio/client.py:66-88]()

---

## UI Components

### ToolsDashboard

`ToolsDashboard` is the component behind the Tools & Integrations page, in both the Classic and Studio styles. It only assembles the page; each part is its own file beside it: `tools-header.tsx` (the header and the Sync button), `app-sections.tsx` (Needs connecting and Your apps), `catalogue-section.tsx` and `catalogue-card.tsx` (All apps), `connected-app-card.tsx`, `tool-details-modal.tsx` (the app details popup, which shows an app's tools and triggers read-only when it is not connected, and with on/off switches and **Disconnect** when it is) and `disconnect-dialog.tsx`. [frontend/components/tools/tools-dashboard.tsx]()

The Connect button on a card and in the details popup use one shared hook, `useConnectApp` in `hooks/use-connect-app.ts`, which opens the sign-in window through `useInitiateConnection`. Disconnect uses `useDisconnectApp`. Both mutation hooks are in `hooks/use-composio-api.ts`. [frontend/hooks/use-connect-app.ts]() [frontend/hooks/use-composio-api.ts]()

Sources: [frontend/components/tools/tools-dashboard.tsx]() [frontend/hooks/use-connect-app.ts]() [frontend/hooks/use-composio-api.ts]()

---

## Technical Data Flow: Connection Finalization

The backend comments identify the OAuth callback as one point where pending connections are synchronized. The catalogue endpoint then reads active workspace connections from the database to compute each app's `is_connected` value. The supplied excerpts do not show the callback route's code. [orchestrator/api/tools.py:168-183]()

### Diagram: Natural Language to Code Entity Space — Finalization Boundary

```mermaid
flowchart LR
    subgraph NaturalLanguageSpace["Natural Language Space"]
        User["User completes hosted authorization"]
        Refresh["Tools & Integrations displays current connection state"]
    end

    subgraph CodeEntitySpace["Code Entity Space"]
        Callback["OAuth callback synchronization"]
        Pending["PENDING"]
        SettlePending["settle_pending"]
        Connected["CONNECTED"]
        Marketplace["marketplace"]
        EntityManager["EntityManager"]
        IsConnected["AppOut.is_connected"]
    end

    User -.-> Callback
    Callback -.-> Pending
    Callback -.-> SettlePending
    SettlePending -.-> Connected
    Refresh --> Marketplace
    Marketplace --> EntityManager
    EntityManager --> IsConnected
```

The named `PENDING`, `CONNECTED`, `settle_pending`, and `is_pending` symbols are imported by `orchestrator/api/tools.py`; the excerpt does not show their use in the callback implementation. The solid lookup edges reflect the visible endpoint behavior; dotted callback edges represent the callback synchronization boundary described in comments, not a complete verified call chain. [orchestrator/api/tools.py:25-30]() [orchestrator/api/tools.py:168-183]()

Sources: [orchestrator/api/tools.py:25-30]() [orchestrator/api/tools.py:168-183]() [orchestrator/api/composio.py:30-32]()

---
