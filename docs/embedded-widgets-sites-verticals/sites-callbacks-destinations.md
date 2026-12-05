# Sites, Callbacks & Destinations

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [frontend/components/settings/sections/widget/widget-section.tsx](frontend/components/settings/sections/widget/widget-section.tsx)
- [frontend/components/settings/sections/widget/callback-card.tsx](frontend/components/settings/sections/widget/callback-card.tsx)
- [frontend/components/settings/sections/widget/cart-idle-card.tsx](frontend/components/settings/sections/widget/cart-idle-card.tsx)
- [frontend/components/settings/sections/widget/shopify-store-card.tsx](frontend/components/settings/sections/widget/shopify-store-card.tsx)
- [frontend/components/settings/sections/widget/catalog-sync-card.tsx](frontend/components/settings/sections/widget/catalog-sync-card.tsx)
- [frontend/lib/sites/api.ts](frontend/lib/sites/api.ts)
- [frontend/lib/sites/types.ts](frontend/lib/sites/types.ts)
- [orchestrator/api/sites.py](orchestrator/api/sites.py)
- [orchestrator/services/destinations/base.py](orchestrator/services/destinations/base.py)
- [orchestrator/services/destinations/dispatcher.py](orchestrator/services/destinations/dispatcher.py)
- [orchestrator/tests/api/test_deliverables_api.py](orchestrator/tests/api/test_deliverables_api.py)
- [orchestrator/tests/modules/tools/execution/test_exec_workspace_deliverable.py](orchestrator/tests/modules/tools/execution/test_exec_workspace_deliverable.py)
- [orchestrator/tests/test_eval_graph_mode.py](orchestrator/tests/test_eval_graph_mode.py)
- [orchestrator/tests/test_prd008a_callback_test_endpoint.py](orchestrator/tests/test_prd008a_callback_test_endpoint.py)
- [orchestrator/tests/test_prd008a_destinations.py](orchestrator/tests/test_prd008a_destinations.py)

</details>



## Purpose and Scope

Section 27.2 documents the workspace-scoped Sites resource and its dashboard-facing API, callback handoff configuration, destination dispatch, widget trigger settings, and frontend sites library. It also describes the catalog-sync panels where they are part of the Sites dashboard surface. Details that require source files not included here—such as the callback submission endpoint implementation and the cart-idle panel’s trigger behavior—are identified as outside the available implementation evidence rather than inferred.

Sources: [orchestrator/api/sites.py:1-23](), [frontend/components/settings/sections/widget/widget-section.tsx](), [frontend/lib/sites/types.ts:18-73]()

---

## 1. Sites Service & API Layer

A Site is a workspace-scoped resource for an external property such as a Shopify store, Wix site, WooCommerce site, or custom embed. The API derives the workspace from `get_request_context_hybrid`; its documentation states that a Site owned by another workspace is returned as not found, avoiding an existence leak. [orchestrator/api/sites.py:21-23]()

### API routes and service responsibilities

The router is mounted with the `/api/sites` prefix. Its documented operations are listing and creating Sites, fetching and updating a Site, and shallow-merging top-level keys into `settings`. [orchestrator/api/sites.py:7-14]()

| Route | Behavior and access details |
|---|---|
| `GET /api/sites` | Runs `ensure_shopify_site_for_workspace` as an idempotent self-healing step when the workspace exists, then calls `list_sites` and serializes each result with `public_site_dict`. A failure during the healing step is logged and does not fail the list request. [orchestrator/api/sites.py:99-117]() |
| `POST /api/sites` | Requires `workspace:manage`. Accepts `type`, `display_name`, optional `external_id`, and optional `settings`; validates supplied settings for AI disclosure before calling `create_site`. A `ValueError` becomes HTTP 400. [orchestrator/api/sites.py:67-72](), [orchestrator/api/sites.py:120-139]() |
| `GET /api/sites/{site_id}` | Calls `get_site` with the authenticated workspace ID and returns HTTP 404 if no workspace-owned Site is found. [orchestrator/api/sites.py:142-152]() |
| `PATCH /api/sites/{site_id}` | Requires `workspace:manage`; accepts `display_name` and/or `status`, rejects a request with no fields, and maps service validation errors to HTTP 400. [orchestrator/api/sites.py:74-80](), [orchestrator/api/sites.py:154-175]() |
| `PATCH /api/sites/{site_id}/settings` | The router documentation describes shallow merging of supplied top-level settings keys. The request model requires a `settings` object; the service function `update_site_settings` is imported by the router. [orchestrator/api/sites.py:7-14](), [orchestrator/api/sites.py:82-84](), [orchestrator/api/sites.py:47-56]() |

The API uses `public_site_dict` for Site responses. The router’s request/response documentation explicitly says not to expose `secrets`; the Site’s public TypeScript representation includes settings and capabilities but no secrets field. [orchestrator/api/sites.py:63-65](), [frontend/lib/sites/types.ts:75-86]()

The Sites service functions imported by the router are `create_site`, `ensure_shopify_site_for_workspace`, `get_site`, `list_sites`, `public_site_dict`, `update_site_meta`, and `update_site_settings`. Their implementation details are not shown in the provided source. [orchestrator/api/sites.py:47-56]()

### AI disclosure validation

The API calls `validate_settings` through `_refuse_a_silent_ai_notice`. An `AIDisclosureRejected` exception becomes HTTP 422. Site creation applies this validation when settings are supplied. The route module’s documentation describes the rule as refusing a save when the AI-disclosure line, in the Site’s locale, would not say that the interaction is with an AI. [orchestrator/api/sites.py:15-16](), [orchestrator/api/sites.py:86-93](), [orchestrator/api/sites.py:120-139]()

### Natural-language concepts mapped to code entities

**Diagram: Sites dashboard request mapped to router and service symbols**

```mermaid
flowchart LR
    Merchant["Merchant opens Settings → Widget"] --> SitesTab["WidgetSection"]
    SitesTab --> ListSites["listSites"]
    ListSites --> SitesRoute["GET /api/sites"]
    SitesRoute --> Auth["get_request_context_hybrid"]
    SitesRoute --> EnsureShopify["ensure_shopify_site_for_workspace"]
    SitesRoute --> ListService["list_sites"]
    ListService --> SiteRows["Site rows for ctx.workspace_id"]
    SiteRows --> PublicDict["public_site_dict"]
    PublicDict --> SitesTab
```

Sources: [frontend/components/settings/sections/widget/use-sites-read.ts](), [frontend/lib/sites/api.ts:5-8](), [orchestrator/api/sites.py:99-117](), [orchestrator/api/sites.py:47-56]()

**Diagram: Site settings update mapped to UI, client, route, and service names**

```mermaid
flowchart LR
    Merchant["Merchant edits Site settings and presses Save"] --> Panel["WidgetDraftParts"]
    Panel --> UpdateApi["updateSiteSettings"]
    UpdateApi --> SettingsRoute["PATCH /api/sites/{site_id}/settings"]
    SettingsRoute --> WorkspaceContext["ctx.workspace_id"]
    SettingsRoute --> UpdateService["update_site_settings"]
    UpdateService --> PublicResult["public_site_dict response"]
    PublicResult --> UpdatedSite["the site replaced in the sites read"]
```

Sources: [frontend/components/settings/sections/widget/widget-draft-parts.tsx](), [frontend/components/settings/sections/widget/use-sites-read.ts](), [frontend/lib/sites/api.ts:38-45](), [orchestrator/api/sites.py:7-14](), [orchestrator/api/sites.py:47-56]()

---

## 2. Destination Dispatcher & Callbacks

Callback settings are stored under the Site’s `settings.callback` object. The frontend types define `enabled` and a list of destinations; each destination names a platform and may carry a platform-specific target. Supported callback platforms are `telegram`, `slack`, `whatsapp`, and `webhook`. [frontend/lib/sites/types.ts:18-41](), [orchestrator/services/destinations/base.py:29-40]()

The dispatcher’s documented role is to route a callback to configured destinations using the same channel notification plumbing used elsewhere, rather than maintaining a separate delivery system. Its module documentation describes parallel destination dispatch, retry with exponential backoff, and delivery-state event logging. In v1, dispatch is started with `asyncio.create_task` from the callback endpoint; the module notes that a later Redis-backed worker can replace that scheduling call without changing the orchestrator function. [orchestrator/services/destinations/dispatcher.py:1-17](), [orchestrator/services/destinations/base.py:1-20]()

### Destination shapes and target resolution

`CallbackDestination` allows an optional `channel_id`, `chat_id`, or `webhook_url` depending on platform. The type documentation says Telegram and WhatsApp targets can be auto-resolved from workspace-connected channels; Slack may use a channel override; and webhook delivery requires a URL. [frontend/lib/sites/types.ts:18-35]()

The dispatcher’s `dispatch_via_channel` resolves the platform, rejects a missing or unsupported platform as a non-retryable failure, renders a text message, determines any explicit target, and delegates to `channels.sender.send_to_channel`. Slack uses `channel_id`, Telegram uses `chat_id`, and webhook uses `webhook_url`; a webhook destination without a URL returns a non-retryable failure before sending. [orchestrator/services/destinations/dispatcher.py:72-111](), [orchestrator/services/destinations/dispatcher.py:112-151]()

`_render_callback_text` formats the Site name, customer name and phone, plus optional product context, urgency, preferred time, and request ID. The `CallbackPayload` data class defines those fields; its documentation states that the phone number is forwarded to the merchant destination and is not persisted in Automatos beyond the conversation transcript. [orchestrator/services/destinations/dispatcher.py:53-70](), [orchestrator/services/destinations/base.py:60-74]()

The dispatcher configures up to three attempts, with delays of 0, 5, and 15 seconds before attempts one, two, and three. `dispatch_one_destination` retries only when the preceding result is marked retryable; it logs a `callback_delivered` widget event on success. [orchestrator/services/destinations/dispatcher.py:39-40](), [orchestrator/services/destinations/dispatcher.py:154-198]()

`DispatchResult` represents one destination attempt: it includes success, destination type, latency, optional error, retryability, and free-form context. The test suite verifies missing and unknown platforms, the required webhook URL, sender delegation, explicit Slack and webhook targets, and propagation of retryability. [orchestrator/services/destinations/base.py:42-58](), [orchestrator/tests/test_prd008a_destinations.py:53-91](), [orchestrator/tests/test_prd008a_destinations.py:98-201]()

### Callback test endpoint

The dashboard’s “Send test” action calls `POST /api/sites/{site_id}/callback/test`. The test endpoint contract verifies a 404 for a Site outside the requesting workspace, a 400 when no destinations are configured, and a successful response containing per-destination results when dispatch succeeds. The response includes a `cb_` request ID in the tested happy path. [frontend/lib/sites/api.ts:66-77](), [orchestrator/tests/test_prd008a_callback_test_endpoint.py:1-12](), [orchestrator/tests/test_prd008a_callback_test_endpoint.py:92-126]()

**Diagram: Callback configuration and dispatch mapped to code symbols**

```mermaid
flowchart LR
    Merchant["Merchant configures callback"] --> CallbackCard["CallbackCard"]
    CallbackCard --> UpdateSiteSettings["updateSiteSettings"]
    UpdateSiteSettings --> SiteSettings["Site.settings.callback"]
    Shopper["Widget callback test request"] --> TestRoute["POST /api/sites/{site_id}/callback/test"]
    TestRoute --> DispatchForSite["dispatch_callback_for_site"]
    DispatchForSite --> DispatchOne["dispatch_one_destination"]
    DispatchOne --> DispatchViaChannel["dispatch_via_channel"]
    DispatchViaChannel --> RenderText["_render_callback_text"]
    DispatchViaChannel --> Sender["channels.sender.send_to_channel"]
    Sender --> Platform["Telegram / Slack / WhatsApp / webhook"]
    DispatchOne --> WidgetEvent["log_widget_event"]
```

Sources: [frontend/components/settings/sections/widget/callback-card.tsx](), [frontend/components/settings/sections/widget/callback-test-card.tsx](), [frontend/lib/sites/api.ts:38-45](), [frontend/lib/sites/api.ts:66-77](), [orchestrator/api/sites.py:43-45](), [orchestrator/services/destinations/dispatcher.py:53-70](), [orchestrator/services/destinations/dispatcher.py:72-78](), [orchestrator/services/destinations/dispatcher.py:154-198](), [orchestrator/tests/test_prd008a_callback_test_endpoint.py:48-89]()

---

## 3. Widget Triggers, Settings & Rate Limiting

### Site trigger settings

The frontend type model defines two widget-trigger configuration blocks:

- `CartIdleSettings` contains `enabled`, `idle_seconds`, a greeting, and a frequency cap with a scope of `session`, `day`, or `product_session` and a `max_pops` limit. [frontend/lib/sites/types.ts:43-51]()
- `ProactiveSettings` contains `enabled`, page types, typed triggers with optional seconds or percentage thresholds, a frequency cap, greeting-source and fallback fields, an agent timeout, popup style, consent behavior, and dismissal persistence. [frontend/lib/sites/types.ts:53-67]()

Both are optional entries in `SiteSettings`, alongside callback settings. This establishes the persisted configuration shape; the trigger execution logic is not included in the supplied files. [frontend/lib/sites/types.ts:69-73]()

Settings → Widget edits `cart_idle` for an open Site in `CartIdleCard`: the switch saves `enabled` at once; `idle_seconds` (10 to 600) and the greeting are saved with the section's Save, which sends the whole `cart_idle` object as read with the changes set, `frequency_cap` included. A Site whose capabilities have no cart events says cart-idle is not available. `widget_proactive` has no screen. [frontend/components/settings/sections/widget/cart-idle-card.tsx](), [frontend/components/settings/sections/widget/site-model.ts]()

The supplied files do not establish the implementation of proactive widget trigger evaluation or widget API rate limiting. In particular, they do not provide source for a rate-limit middleware, Redis storage behavior, IP ceilings, or the cart-idle event runtime; those details are therefore not specified here.

**Diagram: Widget trigger settings mapped to frontend entities**

```mermaid
flowchart LR
    Merchant["Merchant opens a Site (?open=id)"] --> WidgetSection["WidgetSection"]
    WidgetSection --> OpenSite["OpenSiteMain"]
    OpenSite --> CartIdleCard["CartIdleCard"]
    CartIdleCard --> SiteSettings["Site.settings"]
    SiteSettings --> CartIdle["cart_idle"]
    SiteSettings --> Proactive["widget_proactive"]
    CartIdle --> IdleSeconds["idle_seconds"]
    CartIdle --> CartFrequency["frequency_cap"]
    Proactive --> TriggerList["triggers"]
    Proactive --> ProactiveFrequency["frequency_cap"]
```

Sources: [frontend/components/settings/sections/widget/open-site.tsx](), [frontend/components/settings/sections/widget/cart-idle-card.tsx](), [frontend/lib/sites/types.ts:43-73]()

---

## 4. Frontend Sites Library, Catalog Sync & Dashboard UI

### Frontend sites API client

`frontend/lib/sites/api.ts` wraps `apiClient` and supplies typed operations for Sites, callback channels, callback tests, and Shopify synchronization. [frontend/lib/sites/api.ts:1-3]()

| Helper | Responsibility |
|---|---|
| `listSites()` | Reads `/api/sites` and returns `resp.sites`, defaulting to an empty array when absent. [frontend/lib/sites/api.ts:5-8]() |
| `listCallbackChannels()` | Reads `/api/channels`, retains platforms in `CALLBACK_PLATFORMS`, and sorts by descending `last_activity_at`. [frontend/lib/sites/api.ts:10-25]() |
| `getSite()` | Fetches `/api/sites/{siteId}`. [frontend/lib/sites/api.ts:27-29]() |
| `updateSiteMeta()` | Patches Site metadata at `/api/sites/{siteId}`. [frontend/lib/sites/api.ts:31-36]() |
| `updateSiteSettings()` | Sends a settings patch inside the API request’s `settings` field to `/api/sites/{siteId}/settings`. [frontend/lib/sites/api.ts:38-45]() |
| `sendCallbackTest()` | Posts an empty request body to `/api/sites/{siteId}/callback/test`. [frontend/lib/sites/api.ts:66-77]() |
| `getShopifySyncStatus()` / `startShopifySync()` | Fetches product-sync status or starts product synchronization using a workspace ID query parameter. [frontend/lib/sites/api.ts:79-114]() |
| `getShopifyOrdersSyncStatus()` / `startShopifyOrdersSync()` | Fetches order-sync status or starts order synchronization; start options can include `days` and `min_support`. [frontend/lib/sites/api.ts:116-151]() |

The product sync status type includes lifecycle states (`never_synced`, `running`, `complete`, `error`) and optional counts and timestamps. The orders status type includes order-analysis and frequently-bought-together edge fields. [frontend/lib/sites/api.ts:83-96](), [frontend/lib/sites/api.ts:117-132]()

### Dashboard panels

Sites are set on **Settings → Widget** (`/settings/widget`, PRD-293 US-409), for a workspace's owners and admins on the hosted and enterprise editions. `WidgetSection` reads the Sites with `listSites` and lists them (type, domain, state in words, Open); a Site opens in place at `/settings/widget?open=<id>`. With no Site the list says how the first appears; a failed read is the section's failed card with Retry. After a save the answered Site replaces its entry in the read. [frontend/components/settings/sections/widget/widget-section.tsx](), [frontend/components/settings/sections/widget/site-list.tsx](), [frontend/components/settings/sections/widget/use-sites-read.ts]()

`CallbackCard` shows `site.settings.callback`, defaulting to off with no destination. Its switch saves `enabled` at once; "Send to" and the channel's own field (Slack channel id, Telegram chat id, webhook URL) are saved with the section's Save, which refuses a webhook URL without an http(s) prefix before sending. Only connected chat platforms can be chosen. `CallbackTestCard` calls `sendCallbackTest` and waits, saying why, while the callback has unsaved changes, is off, or has no destination. [frontend/components/settings/sections/widget/callback-card.tsx](), [frontend/components/settings/sections/widget/callback-test-card.tsx](), [frontend/components/settings/sections/widget/widget-draft-parts.tsx]()

The screen shows one destination at a time, even though the stored type is an array and the dispatcher fans out across configured destinations: `callbackOf` shows and saves the first valid entry. [frontend/components/settings/sections/widget/site-model.ts](), [orchestrator/services/destinations/dispatcher.py:1-17]()

The side column of an open Site holds the catalog and order syncs for every Site type, because connectivity is workspace-level rather than derived from Site type. Each reads its status, reads it again every five seconds while a run is going, lets a run stuck past its time be started again, and shows a start the server refused with its reason. A Shopify Site also shows its store's domain, links and capabilities. [frontend/components/settings/sections/widget/use-sync-run.ts](), [frontend/components/settings/sections/widget/catalog-sync-card.tsx](), [frontend/components/settings/sections/widget/orders-sync-card.tsx](), [frontend/components/settings/sections/widget/shopify-store-card.tsx]()

Sources: [frontend/lib/sites/api.ts:1-151](), [frontend/components/settings/sections/widget/widget-section.tsx](), [frontend/components/settings/sections/widget/callback-card.tsx](), [frontend/components/settings/sections/widget/site-model.ts](), [frontend/components/settings/sections/widget/use-sync-run.ts](), [orchestrator/services/destinations/dispatcher.py:1-17]()

---