# Channel API Reference

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [docs/PRDS/55-AUTONOMOUS-ASSISTANT-PLATFORM.md](docs/PRDS/55-AUTONOMOUS-ASSISTANT-PLATFORM.md)
- [frontend/components/settings/sections/channels/channels-section.tsx](frontend/components/settings/sections/channels/channels-section.tsx)
- [frontend/components/settings/sections/channels/__tests__/channel-platforms-local.test.ts](frontend/components/settings/sections/channels/__tests__/channel-platforms-local.test.ts)
- [orchestrator/alembic/versions/20260215_add_heartbeat_and_channels.py](orchestrator/alembic/versions/20260215_add_heartbeat_and_channels.py)
- [orchestrator/api/channels.py](orchestrator/api/channels.py)
- [orchestrator/api/heartbeat.py](orchestrator/api/heartbeat.py)
- [orchestrator/channels/manager.py](orchestrator/channels/manager.py)
- [orchestrator/channels/telegram_adapter.py](orchestrator/channels/telegram_adapter.py)
- [orchestrator/core/models/channels.py](orchestrator/core/models/channels.py)
- [orchestrator/tests/test_prd225_polling_answer_bridge.py](orchestrator/tests/test_prd225_polling_answer_bridge.py)

</details>



## Purpose and scope

This page documents the channel-management API surface visible in the provided implementation, the `ChannelConnection` record, driver and adapter lifecycle boundaries, and the Channels settings tab. The API module describes itself as platform-agnostic: per-platform behavior belongs to `channels/drivers/`, while channel records and runtime adapter state are handled separately [orchestrator/api/channels.py:1-10](), [orchestrator/core/models/channels.py:19-45](), [orchestrator/channels/manager.py:22-26]().

Sources: [orchestrator/api/channels.py:1-10](), [orchestrator/core/models/channels.py:19-45](), [orchestrator/channels/manager.py:22-26]()

---

## 1. Overview

The API router is declared with the `/api/channels` prefix and the `channels` tag. It imports hybrid request context, database-session, and workspace-permission dependencies, along with the channel driver registry and trigger-mode helpers [orchestrator/api/channels.py:19-46]().

The driver boundary is intended to describe required configuration and supported connectivity modes, and to provide operations for verification, sending, webhook installation and removal, and polling lifecycle [orchestrator/api/channels.py:5-10](). The `ChannelConnection` model stores workspace and platform identifiers, configuration, status, mode, webhook URL, verification fields, metadata, optional default-agent routing, and activity counters [orchestrator/core/models/channels.py:19-45]().

The provided API excerpt shows `GET /api/channels` and its workspace context/database dependencies. Its documentation says the response reconciles stored status with `ChannelManager` runtime state, so an adapter that is running can be represented as active even when the database row says inactive [orchestrator/api/channels.py:177-188](). `ChannelManager.is_running()` checks loaded adapter state and is documented as supporting this read-time reconciliation [orchestrator/channels/manager.py:176-187]().

Sources: [orchestrator/api/channels.py:5-10](), [orchestrator/api/channels.py:19-46](), [orchestrator/api/channels.py:177-188](), [orchestrator/core/models/channels.py:19-45](), [orchestrator/channels/manager.py:176-187]()

---

## 2. API route mapping

**Diagram: Channel-management concepts mapped to code entities**

```mermaid
graph TB
    subgraph "NaturalLanguageSpace"
        UserChannels["Manage channel connections"]
        TestConnection["Test channel credentials"]
        RuntimeState["Observe running polling adapters"]
        SettingsUI["Configure channels in settings"]
    end

    subgraph "CodeEntitySpace"
        ChannelsSection["ChannelsSection"]
        ApiRouter["APIRouter /api/channels"]
        list_channels["list_channels"]
        ChannelConnection["ChannelConnection"]
        ChannelManager["ChannelManager"]
        is_running["is_running"]
        DriverRegistry["get_driver / list_platforms"]
        VerifyResult["VerifyResult"]
    end

    UserChannels --> ChannelsSection
    SettingsUI --> ChannelsSection
    ChannelsSection --> ApiRouter
    ApiRouter --> list_channels
    list_channels --> ChannelConnection
    list_channels --> is_running
    is_running --> ChannelManager
    TestConnection --> DriverRegistry
    DriverRegistry --> VerifyResult
    ApiRouter --> DriverRegistry
```

The diagram maps the UI component and the API router to the specific handler and runtime/model entities named in the provided files. The driver registry imports include `get_driver`, `list_platforms`, and `VerifyResult`; the provided excerpt does not show the remaining route handlers or their call sites [frontend/components/settings/sections/channels/use-channels.ts](), [orchestrator/api/channels.py:29-46](), [orchestrator/api/channels.py:177-188](), [orchestrator/channels/manager.py:176-187](), [orchestrator/core/models/channels.py:19-45]().

Sources: [frontend/components/settings/sections/channels/use-channels.ts](), [orchestrator/api/channels.py:29-46](), [orchestrator/api/channels.py:177-188](), [orchestrator/channels/manager.py:176-187](), [orchestrator/core/models/channels.py:19-45]()

---

## 3. Endpoint reference

### `GET /api/channels`

- **Handler:** `list_channels` [orchestrator/api/channels.py:177-181]().
- **Dependencies:** `get_request_context_hybrid` supplies `RequestContext`; `get_db` supplies the SQLAlchemy session [orchestrator/api/channels.py:177-181]().
- **Purpose:** Lists channel connections for the current workspace. The handler documentation states that status is reconciled against `ChannelManager` at read time [orchestrator/api/channels.py:182-188]().
- **Runtime check:** `ChannelManager.is_running()` checks whether an adapter is loaded and running; its documentation identifies it as a source used by `GET /api/channels` status reconciliation [orchestrator/channels/manager.py:176-187]().
- **Webhook address:** each connection's `webhook_url` is given to the workspace's owners and admins (`workspace:manage`); it is `null` for every other role [orchestrator/core/auth/workspace_permission.py]().
- **Facts (PRD-293 US-209, US-210):** each entry also carries the channel's facts, each read from where it already lives; one that nothing records is `null`. The read calls no platform [orchestrator/channels/facts.py]().

| Field | Meaning | From |
|---|---|---|
| `connected_as` | The account the channel is connected as: Telegram's `@` handle, Slack's team (else its user), Discord's username, WhatsApp's verified name (else its number); `null` for the Webhook URL channel and before a verify passed | the verify metadata the driver stored on the row (`ChannelDriver.account_of`) |
| `state` | `connected`, `not_connected` or `error` | `status`, as reconciled above |
| `last_error` | The last failure's text, with the channel's credential values, any platform-shaped token and every URL's path and query replaced by `REDACTED` | `last_error` (`clean_error`) |
| `created_at` / `last_activity_at` / `mode` | When it was connected, its last message, its connection mode | the row's own columns; a message counts whether it was polled or arrived by webhook (`channels.base.record_channel_activity`; a webhook message counts once the handler accepts it, on the workspace's oldest channel of the platform, `channels/inbound_activity.py`) |
| `last_test` | `{ok, at}` of the last **Test** (`POST /api/channels/{id}/test`); `null` until one ran | `last_test_ok`, `last_test_at` |
| `used_by` | A list of `{use: "auto_questions"}` (the first channel of the platform Auto's questions go to, resolved from the workspace's settings as the readiness item resolves it: `services/readiness/questions_channel.py`), `{use: "notifications", events: [...]}` (the first channel of a platform the notification settings deliver to) and `{use: "agent", agent_id, name}` (its default agent, when that agent is the workspace's own) | workspace settings, `notification_preferences`, `agents` |
| `set_at` / `set_by_name` | When a person last set the channel's credentials, and that person's name; both `null` when no person did (an API key, Auto) or before this was recorded | `set_at`, `set_by` joined to `users` |

Every time in the answer (`created_at`, `last_activity_at`, `last_verified`, `last_test.at`, `set_at`) is UTC with its offset written out (`+00:00`). The answers of `POST /api/channels` and `POST /api/channels/{id}/test` carry the same cleaned error text in `detail`. A config change from `POST /api/channels`, `PUT /api/channels/{id}` or Auto's channel tool records `set_at` and `set_by` for the person behind it, and clears both when there is none, only when it changes a credential (any config value but `trigger_mode`); a change that touches no credential records nothing (`credential_set_values` in `orchestrator/channels/facts.py`).

Sources: [orchestrator/api/channels.py:177-188](), [orchestrator/channels/manager.py:176-187](), [orchestrator/channels/facts.py]()

### Other channel operations

The API module’s documentation describes CRUD endpoints and says drivers mediate verification, sending, webhook installation/removal, and polling start/stop behavior [orchestrator/api/channels.py:5-10](). The provided API excerpt does not show the definitions of the create, update, delete, test, start, stop, or analytics routes; therefore, their paths, payloads, response schemas, and authorization details cannot be specified from the supplied lines [orchestrator/api/channels.py:1-10](), [orchestrator/api/channels.py:177-188]().

`ChannelManager` exposes bulk and per-adapter lifecycle methods: `start_all()`, `stop_all()`, `start_adapter()`, `stop_adapter()`, and `is_running()` [orchestrator/channels/manager.py:32-41](), [orchestrator/channels/manager.py:74-82](), [orchestrator/channels/manager.py:88-121](), [orchestrator/channels/manager.py:176-187]().

Sources: [orchestrator/api/channels.py:1-10](), [orchestrator/api/channels.py:177-188](), [orchestrator/channels/manager.py:32-41](), [orchestrator/channels/manager.py:74-82](), [orchestrator/channels/manager.py:88-121](), [orchestrator/channels/manager.py:176-187]()

---

## 4. Connection data and driver configuration

### Stored connection fields

`ChannelConnection` maps to the `channel_connections` table. The UUID primary key and indexed workspace identifier scope each record; platform, JSON configuration, status, mode, webhook URL, verification outcome, metadata, routing, and activity fields describe its configuration and state [orchestrator/core/models/channels.py:19-45]().

| Field | Model meaning |
|---|---|
| `id` | UUID primary key [orchestrator/core/models/channels.py:23]() |
| `workspace_id` | Non-null, indexed workspace UUID [orchestrator/core/models/channels.py:24]() |
| `platform` | Platform name [orchestrator/core/models/channels.py:25]() |
| `config` | JSON configuration [orchestrator/core/models/channels.py:26-29]() |
| `status` | Connection status; server default is `inactive` [orchestrator/core/models/channels.py:30]() |
| `mode` | Connectivity mode, documented as `webhook` or `polling` [orchestrator/core/models/channels.py:31-36]() |
| `webhook_url` | Optional URL used for webhook-mode inbound traffic [orchestrator/core/models/channels.py:32-37]() |
| `last_verified` | Timestamp updated when driver verification succeeds [orchestrator/core/models/channels.py:32-38]() |
| `last_error` | Most recent verification failure reason [orchestrator/core/models/channels.py:33-39]() |
| `metadata_` | Python attribute mapped to the database column `metadata` [orchestrator/core/models/channels.py:40]() |
| `default_agent_id` | Optional default-routing agent identifier [orchestrator/core/models/channels.py:41]() |
| `message_count` / `last_activity_at` | Message activity count and latest activity timestamp [orchestrator/core/models/channels.py:42-43]() |
| `created_at` / `updated_at` | Creation and update timestamps [orchestrator/core/models/channels.py:44-45]() |
| `last_test_at` / `last_test_ok` | Time and outcome of the last **Test**; empty until one runs (PRD-293 US-209) [orchestrator/core/models/channels.py]() |
| `set_at` / `set_by` | When a person last set the credentials, and that person's `users.id`; empty when no person did (PRD-293 US-210) [orchestrator/core/models/secret_set.py]() |

Sources: [orchestrator/core/models/channels.py:19-45]()

### Connectable platforms and their fields

The channel drivers are the one list of platforms a channel can be connected to. `GET /api/channels/platforms` answers one entry per registered driver: `platform`, `display_name`, `modes`, `default_mode`, `required_config` and `optional_config` (each field a `key`, `label` and `placeholder`), and `connected`: whether the caller's workspace has a connected channel on that platform (PRD-293 US-209; `false` for every platform when the request names no workspace). Connecting (`POST /api/channels`) refuses a platform with no driver and any field its driver requires that is left empty, before a row is written [orchestrator/api/channels.py:237-258](), [orchestrator/api/channels.py:579-605](). Settings → Channels lists each entry with no stored channel under Available; its connect form takes its fields from the entry and its mode choice from `modes` [frontend/components/settings/sections/channels/channel-list.tsx](), [frontend/components/settings/sections/channels/connect-fields.tsx]().

| Platform | Name shown | Required fields | Optional fields | Modes |
|---|---|---|---|---|
| `discord` | Discord | `bot_token` | none | webhook |
| `slack` | Slack | `bot_token`, `signing_secret` | `default_channel` | webhook |
| `telegram` | Telegram | `bot_token` | none | webhook, polling |
| `webhook` | Webhook URL | `webhook_url` | none | webhook |
| `whatsapp` | WhatsApp | `phone_number_id`, `access_token` | `verify_token` | webhook |

A stored channel whose platform has no driver is still returned by `GET /api/channels`. Settings → Channels lists it under "No longer available", says so in words, and offers Remove (`DELETE /api/channels/{id}`, after one question); nothing deletes it unasked [frontend/components/settings/sections/channels/channel-list.tsx]().

Sources: [orchestrator/channels/drivers/__init__.py](), [orchestrator/channels/drivers/base.py:99-112](), [orchestrator/api/channels.py:237-258](), [orchestrator/api/channels.py:579-605]()

---

## 5. Channel lifecycle and verification

`ChannelManager` stores loaded adapters in `_adapters`, keyed by connection ID [orchestrator/channels/manager.py:22-26](). At startup, `start_all()` queries `ChannelConnection` records whose status is `active` and mode is `polling`, then invokes `start_adapter()` for each. Webhook-mode rows are intentionally skipped because inbound requests go directly to the workspace webhook URL rather than requiring an in-process polling adapter [orchestrator/channels/manager.py:32-63]().

`start_adapter()` stops an existing adapter for the same connection ID before creating and starting a replacement. `_create_adapter()` selects a platform adapter through a mapping and lazy imports; the shown mapping includes Telegram, Slack, Discord, and WhatsApp [orchestrator/channels/manager.py:88-114](), [orchestrator/channels/manager.py:126-170](). `stop_adapter()` removes the adapter from the in-memory mapping and stops it when present [orchestrator/channels/manager.py:116-120]().

The API helper `_save_verify_outcome()` is documented as best-effort. It sets status to `active` on successful verification or `error` on failure, updates `last_verified` only on success, writes `last_error`, merges returned and extra metadata, records `last_test_at` and `last_test_ok` when the verify was a **Test**, and commits; on exception it logs and rolls back [orchestrator/api/channels.py:95-148]().

**Diagram: Verification and polling lifecycle code flow**

```mermaid
graph TB
    subgraph "NaturalLanguageSpace"
        TestCredentials["Test channel credentials"]
        StartPolling["Start a polling connection"]
        BootPolling["Load active polling connections at boot"]
    end

    subgraph "CodeEntitySpace"
        VerifyResult["VerifyResult"]
        saveOutcome["_save_verify_outcome"]
        channelTable["channel_connections"]
        startAll["ChannelManager.start_all"]
        startAdapter["ChannelManager.start_adapter"]
        createAdapter["ChannelManager._create_adapter"]
        TelegramAdapter["TelegramAdapter.start"]
    end

    TestCredentials --> VerifyResult
    VerifyResult --> saveOutcome
    saveOutcome --> channelTable
    BootPolling --> startAll
    startAll --> startAdapter
    StartPolling --> startAdapter
    startAdapter --> createAdapter
    createAdapter --> TelegramAdapter
```

The API helper persists the verification outcome, while the manager loads active polling rows and starts adapters through its factory; `TelegramAdapter.start()` initializes and starts the Telegram application and polling task [orchestrator/api/channels.py:95-148](), [orchestrator/channels/manager.py:32-63](), [orchestrator/channels/manager.py:88-170](), [orchestrator/channels/telegram_adapter.py:32-63]().

Sources: [orchestrator/api/channels.py:95-148](), [orchestrator/channels/manager.py:32-63](), [orchestrator/channels/manager.py:88-170](), [orchestrator/channels/telegram_adapter.py:32-63]()

---

## 6. Settings → Channels

`ChannelsSection` (`/settings/channels`, PRD-293 US-407) is the Settings section. It reads the served platforms and the workspace's stored channels through `useChannelPlatforms` and `useConnectedChannels`, and connects, removes and tests through `useChannelActions` [frontend/components/settings/sections/channels/use-channels.ts](). It draws the list shape: **Connected** (each stored channel on a served platform: the account it is connected as, its state, Test and Disconnect), **Available** (each served platform with no channel, and Connect) and **No longer available** (above). A failed read of either list shows the failed card with Retry, never an empty list [frontend/components/settings/sections/channels/channels-section.tsx]().

`?open=<id>` opens one in place: a stored channel by its id (its Connection card: each required field as a secret row, "Set" with when and by whom, never its value; its mode; its webhook address with Copy; its last error; and in the side column its facts, last Test and what uses it), or a served platform by its id (its connect form, `POST /api/channels`; on success the new channel opens). An id the workspace lacks shows the list with a line saying so. Workspace owners and admins act; editors and viewers read every value as text with no control [frontend/components/settings/sections/channels/channel-open.tsx](), [frontend/components/settings/sections/channels/connect-open.tsx]().

A platform whose driver declares more than one mode gets a mode choice (Telegram: webhook and polling). `defaultModeFor()` selects polling in the local edition when the platform can poll and otherwise the driver's default mode. `needsPublicUrlLocally()` says whether the local edition needs a public URL for a platform that cannot poll [frontend/components/settings/sections/channels/channel-platforms.ts]().

Sources: [frontend/components/settings/sections/channels/channels-section.tsx](), [frontend/components/settings/sections/channels/use-channels.ts](), [frontend/components/settings/sections/channels/channel-platforms.ts]()

---

## 7. Supporting implementation details

### Webhook URL construction

`_webhook_url_for()` queries `workspaces.webhook_key`; if a key exists, it constructs an inbound URL on `config.PUBLIC_API_HOST` with the `/api/webhooks/ws/{webhook_key}` path (`channel_webhook_address` in `orchestrator/services/workspace_webhook_address.py`, which Replace address also uses). If the key is absent, it returns `None` [orchestrator/api/channels.py:67-79]().

Sources: [orchestrator/api/channels.py:67-79]()

### Telegram adapter

`TelegramAdapter.start()` requires `bot_token`, builds the Telegram application, registers command and message handlers, initializes and starts the application, and starts polling in an asynchronous task. `stop()` stops the updater and application and cancels the task when present [orchestrator/channels/telegram_adapter.py:24-77]().

`send_message()` splits text into chunks of at most 4096 characters and sends each chunk to the Telegram chat. `test_connection()` calls Telegram’s `getMe` endpoint and returns a connected result with the bot username on HTTP 200, otherwise an error result [orchestrator/channels/telegram_adapter.py:79-105]().

On `/start` or `/help`, the adapter persists the chat ID as the workspace’s default Telegram chat ID only if it is not already set; it does not retarget the stored destination from later inbound messages [orchestrator/channels/telegram_adapter.py:106-122](), [orchestrator/channels/telegram_adapter.py:136-167]().

Sources: [orchestrator/channels/telegram_adapter.py:24-105](), [orchestrator/channels/telegram_adapter.py:106-122](), [orchestrator/channels/telegram_adapter.py:136-167]()

---