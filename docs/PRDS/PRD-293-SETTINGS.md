# PRD-293: Settings — one list of sections, each with its own address, the same page for every role, and only settings that do something

**Status:** Written 4 Dec 2026; decisions completed 5 Dec 2026. Wave 1 is being built. D1 to D7 and D24 to D30 in §7 are the owner's, given on 4 and 5 Dec 2026 as answers to multiple-choice questions. D8 to D23 are the author's and stand unless the owner changes them. Nothing is open.

**Follows:** `PRD-291` (the agent page) and `PRD-292` (Command Center). It reuses what they built: the main and side columns (`TabColumns`), the Save bar, the leave question and the read-only line. US-401 moves them to one shared folder, `components/shared/page/` (`columns.tsx`, `draft/save-bar.tsx`, `draft/leave-guard.tsx`, `read-only-line.tsx`, words in `page-copy.ts`), and both pages use them from there, the catch-all route and old-address redirects (`lib/command-center/sections.ts`). And their rule: **nothing that works is lost, and what nothing reads is removed together with its code, seeds, routes and columns.**

---

## 1. Introduction

Settings is one page with a row of up to 18 tabs, one of which (System Settings) holds a second row of 11. The owner's words: it is "complex, overwhelming and probably a lot that doesn't need to be there". An inventory of the page's code, read on 4 Dec 2026, found that about half of the install-wide settings it shows are read by nothing, that three screens change nothing at all, and that real settings (a daily spend stop among them) have no screen.

This PRD makes four changes:

- **Sort.** Every setting is removed (nothing reads it), repaired (useful but broken), shown (real, no screen) or put to the owner. Repaired, not deleted, where it is useful.
- **One list of sections.** Settings becomes a list of sections beside the open section, in five groups, each section at `/settings/<section>`. Every old address redirects.
- **One page for every role.** A person sees the sections that are theirs. A control a person may not change is drawn read-only, never as a live button the server refuses.
- **One anatomy.** Every section has the same head, columns, cards, one Save, loading and failed states, and the same rows for a value's source, a secret and a locked setting. A register in code lists every setting, and CI fails when one has no reader.

---

## 2. What exists today

Paths are under `frontend/` unless they start with `orchestrator/`. **[T]** marks what was re-read in the code at core `ccabafced`. Unmarked facts come from the inventory and were not re-read.

### 2.1 The page

- `app/settings/page.tsx` renders `components/settings/SettingsPanel.tsx`. Two more pages exist: `app/settings/profile/page.tsx` and `app/settings/notifications/page.tsx`, which renders the same `NotificationsSettingsTab` as the Notifications tab under its own header **[T]**.
- `SettingsPanel.tsx` (`allTabs`, :92-111) builds 18 tabs, in this order: Profile (local only), Session mode (local only), System Settings (`useSystemRole().isAdmin`), Orchestrator, Webhooks, API keys, Models, Billing, Credentials, Channels, Notifications, Phones & devices, Voice, Socials, Appearance, Automatos Cloud (`useHasAutomatosCloudTab()`), Modules, Widget SDK **[T]**. The local edition keeps only `LOCAL_EDITION_SETTINGS_TABS` (:71-86), which leaves out Webhooks, API keys, Billing and Widget SDK **[T]**. There is no enterprise branch: the enterprise edition shows every tab **[T]**.
- The open tab is `?tab=` (`use-settings-tab.ts`); `?tab=model-keys` is rewritten to `models`; a tab the person lacks opens the default, which is System Settings for a system admin and Orchestrator for everyone else (:114) **[T]**.
- System Settings (`SystemSettingsTab.tsx`) holds 11 sub-tabs: General, System & Embeddings, Logging, Rate Limiting, API Keys, Audit Logs, Prompts, Icons, Voice, Socials, Composio (:194-226). The open sub-tab is `useState('general')` (:50): **sub-tabs have no address** **[T]**. Its head shows "N Settings", "N Categories" (it prints the row count of `general`, :181) and "N Sensitive" **[T]**.
- No tab draws by role, except System Settings. Every workspace role sees every other tab.
- Roles. Workspace: owner, admin, editor, viewer; `workspace:manage` is owner and admin only (`orchestrator/modules/policy/roles.py` `ROLE_PERMISSIONS`) **[T]**. The frontend repeats the owner-and-admin rule three times: `canManageProactive` (`lib/proactive/settings.ts`), `canManageVoiceLive` (`lib/voice/live/workspace-switch.ts`), `canManageThemes` (`components/settings/themes/theme-labels.ts`) **[T]**. System admin: `useSystemRole().isAdmin` (`contexts/role-context.tsx`), which every person is on the local edition (`editionRole = 'super_admin'` when not hosted) **[T]**.

### 2.2 Settings in the menu

The served menu's footer entry `settings` carries `needs=frozenset({NEED_SYSTEM_ADMIN})` (`orchestrator/services/core_menu/entries.py:197-198`), so Studio's menu shows Settings to system admins only **[T]**. A sub-entry has no gate of its own: it is served with its entry (`entries.py` docstring, :20-24) **[T]**. The classic rail draws its own Settings link for everyone (`components/layout/sidebar.tsx:229-261`); the classic phone menu draws it for admins only (`components/layout/mobile-sidebar.tsx:170-187`) **[T]**. Both mark it active only on `pathname === '/settings'` **[T]**. The entry's description, "Profile, API keys, preferences", names two tabs most people do not have.

### 2.3 The install-wide settings

- **120 seeded keys** **[T]**: 112 from `orchestrator/core/seeds/seed_system_settings.py` (89 literal entries, 5 `credential_name_*`, and 9 keys for each of the two model tiers from `core/seeds/llm_tier_settings.py`), and 8 from migrations (`prd207_voice_live.py` 4, `prd251_socials.py` and `prd251_wave1.py` 4).
- A new row is written with `value = target_default` (`seed_system_settings.py:946-947`) **[T]**. **A seeded row therefore looks set though nobody set it.** Later boots rewrite `default_value` and `description`, never `value`.
- The inventory's sort, by reader: 59 read at runtime; 4 read by nothing because the environment decides (`general.environment`, `general.log_level`, `system_logging.log_level`, `system_logging.log_format`; `config.py:1135-1136` read `LOG_FORMAT` and `LOG_LEVEL` from the environment) **[T]**; 47 on a screen and read by nothing; 10 on no screen and read by nothing. Of the 59 live keys, 39 have no screen (by this PRD's count; the inventory said about 38).
- A search for each dead key's name outside tests, migrations and the seed finds no reader **[T]**: the five `deploy_*` keys, `next_public_api_url`, `nextauth_secret`, `nextauth_url`; ten `system_logging` keys; the eleven `api_rate_limiting` keys (`window_seconds` matches only other code's local names; the two per-minute keys are kept and wired in US-202); the eleven `backend_api_keys` fields other than `cohere_api_key`; `embeddings.chunk_overlap`; `embeddings.max_seq_length`, `vector_store_type`; `llm_cost_audit.enabled`, `log_every_call`. `coordinator.task_max_tool_iterations` is read only by `config.COORDINATOR_TASK_MAX_TOOL_ITERATIONS` (`config.py:624-626`), which nothing calls **[T]**.
- **General, Logging and Rate Limiting change nothing.** Logging is set at import from the environment (`main.py:192-193` `setup_logging`) **[T]**. The global limiter's number is fixed at import (`main.py:952-955` `default_limits=[f"{APP_RATE_LIMIT_PER_MINUTE}/minute"]`) and its middleware is added only when the policy plane is on (`main.py:950, 966-967`; `AUTOMATOS_POLICY_PLANE`, default `off`, `config.py:1267`) **[T]**. Only 2 of the 11 rate-limit keys map to a real limit (the per-minute number); the server-key ceiling is `SERVER_KEY_REQUESTS_PER_MINUTE` (`config.py:881`, read per request in `services/key_limits.py:71`) **[T]**.
- Saving a System Settings sub-tab sends **every row of its category** from the snapshot loaded when the tab opened (`SystemSettingsTab.tsx:73-107`, `setting.value || setting.default_value`) **[T]**.
- **"Reset All Settings to Defaults"** (`SystemSettingsTab.tsx:318-343`) is one click with no confirm **[T]**. It calls `POST /api/system-settings/reset-to-defaults` (`orchestrator/api/system_settings.py:397-424`), which writes `value = default_value` for every row with a default (an empty default included) and restamps Auto agents on the platform default; it records only a log line with a count (:421) **[T]**. Each sub-tab's Reset does the same for its category, also with no confirm **[T]**. It is a system admin's control.

### 2.4 The daily spend stop

`services/daily_spend_guard.py` `ceiling_usd` reads `llm_cost_audit.spend_ceiling_usd` (seeded by nothing), then the legacy key `daily_budget_alert_usd`, then the environment's `SPEND_CEILING_USD` **[T]**. The legacy key is seeded at `"20.00"` with the description "Log a CRITICAL alert when daily LLM spend exceeds this (USD)" (`seed_system_settings.py:480-482`) **[T]**, so every install has a $20 ceiling and the environment's value is never reached. It is not an alert: when a workspace's spend in the current spend day (from `SPEND_DAY_START_HOUR` in `SPEND_TIMEZONE`, `config.py:1481-1483`) reaches it, `refuse_new_work` refuses new board tickets (`api/board_tasks.py:1909-1911`), missions (`services/coordinator_service.py:3032-3034`) and Proactive Auto's suggestions (`services/proactive/decisions.py:177-179`) **[T]**. The ceiling is install-wide; the spend is counted per workspace (`spent_today_usd`) **[T]**. It has no screen.

### 2.5 The Orchestrator tab (Auto)

- Blocks: What Auto depends on, Proactive Auto (with a per-person "Pause suggestions", `/api/proactive/me`), LLM Configuration, Soul & Personality, Orchestrator Heartbeat, HARNESS (`SettingsPanel.tsx`, the orchestrator tab) **[T]**.
- **Thinking level** is saved (`api/workspaces.py:604, 624`; copied to Auto's `configuration` by `services/orchestrator_auto_agent.py:31`) and read by nothing **[T]**.
- **Retry attempts, concurrent requests, cache TTL** (`orchestrator-llm-section.tsx:180-197`) are read from nothing and saved nowhere: the LLM save sends `{llm}` only (`use-orchestrator-settings.ts:142`) **[T]**.
- **Stop sequences and request timeout** are saved into Auto's `model_config` (`orchestrator_auto_agent.py:59-60`) and do not reach the model: Auto's turn builds its config in `_tier_llm_config` (`orchestrator/modules/agents/factory/agent_factory.py:785-830`), which carries only provider, model, temperature, max tokens and the output ceiling, so `stop` and `timeout` at :943-944 are always empty **[T]**. **Top P and the two penalties take the same path** and are empty there too (:940-942) **[T]**.
- **Heartbeat** settings apply only at restart: `schedule_orchestrator_heartbeat` is called only by the startup loader (`services/heartbeat_service.py:375`), bakes the config into the job (`:425`), and the leader's reconcile tick covers agent heartbeats only (`services/schedule_reconcile.py:49`) **[T]**. The heartbeat's "Notification Channel" has no reader.
- **Run now and history** are super admin only (`api/heartbeat.py:55, 231, 246`), pinned by `orchestrator/tests/test_heartbeat_routes_workspace_gate.py:77-78, 350-351` **[T]**. History returns a bare list (`api/heartbeat.py:264`); the tab reads `data.results[0]` (`use-orchestrator-settings.ts:220-222`), so the last result never shows **[T]**.
- **A failed load is shown as defaults.** When the read fails the tab sets `fallbackOrchestratorConfig()` (`use-orchestrator-settings.ts:87-90`), which carries a default model; "Save Orchestrator Settings" then sends that over the saved personality, heartbeat and model (`:174-185`) **[T]**.
- Every role sees the Save buttons; the server answers 403 to anyone without `workspace:manage`. The tab also reads `GET /api/system-settings/?category=orchestrator_llm` (`:48`), a system admin's route, so other people get "Failed to load LLM settings" **[T]**.

### 2.6 Other tabs

- **Channels** draws 11 hard-coded cards (`ChannelsSettingsTab.tsx:27-139`); 5 drivers exist: telegram, slack, whatsapp, discord, webhook (`orchestrator/channels/drivers/*.py` `register_driver`) **[T]**. `GET /api/channels/platforms` (`api/channels.py:615`) lists the drivers; the tab never calls it; a second list `_REQUIRED_CONFIG` (:163) disagrees with four cards' field names **[T]**. There is no Webhook card.
- **Notifications** offers 9 events (`NotificationsSettingsTab.tsx`) of the dispatcher's 38 (`core/services/notification_dispatcher.py` `VALID_EVENT_TYPES`, plus `room_mention`, which only phone switches use) **[T]**. A Telegram, Slack or webhook destination with no such channel connected delivers nothing, without a word.
- **Credentials** shows Add, Test, Edit and Delete to every role; the server needs `workspace:manage`. A failed list shows "No Credentials Found". `CredentialTypesTab.tsx` (365 lines) is imported by nothing **[T]**.
- **Credential audit** (System Settings → Audit Logs, `CredentialAuditTab.tsx`) calls `GET /api/credentials/audit/logs` (`api/credentials.py:771-811`), which reads `log.tool_id`, `log.details` and `log.timestamp` (:798-805); the model has none of them (`core/models/credentials.py:110-123`: `audit_metadata`, `created_at`) **[T]**. With one row or more the route answers 500. Command Center's Governance has its own audit (`GET /api/v1/governance/audit-log`).
- **Prompts** edits 15 seeded prompts (`core/seeds/seed_system_prompts.py`); one is read by the code, `routing-classifier` (`core/routing/engine.py:882-883`) **[T]**. Its third-party scoring switch calls `/api/admin/prompts/{id}/futureagi-toggle` (`SystemPromptsTab.tsx:250-253`) **[T]**.
- **Icons** edit install-wide rows (`/api/system/config`: one row for each key, for the whole install); a write is a system admin's.
- **Webhooks** shows the workspace's address, `/api/webhooks/ws/{webhook_key}`, to the workspace's owners and admins; Channels' inbound uses the same key (`api/channels.py:74-79`) **[T]**. No route replaces the key **[T]**.
- **Profile** (hosted) draws Change Password, Enable Two-Factor Authentication and Delete Account with no handler (`app/settings/profile/page.tsx:459, 465, 481`) **[T]**. `@clerk/nextjs` is `^6.37.3` (`package.json:47`) **[T]**; `<UserProfile>` is used nowhere.
- **Voice** and **Socials** each have a workspace switch (tab) and an install switch (System Settings sub-tab). The workspace card ignores the install's state, so it can say "ON" while the install has Live off.
- **Appearance** mixes a person's own theme choice with a manager's install, update, default and settings rows.
- **Session mode**, **Automatos Cloud**: every role sees the tab where it is shown; a failed host read shows "No host paired yet."

### 2.7 Secrets

A secret is handled differently from screen to screen: Voice and System Settings → API Keys use password inputs (`VoiceLiveArmingTab.tsx`, `BackendAPIKeysSettingsTab.tsx`); Models shows a masked key with Replace (`models/replace-key-dialog.tsx`); the install's provider keys card (`PlatformApiKeysCard.tsx`) saves through `/api/keys/platform`; Channels takes tokens in password inputs and shows none back; API keys and a module's key are shown once, at creation. There is no one rule for what a screen is sent, what an empty field means on Save, or how a secret is replaced or removed.

### 2.8 Dead code

- Frontend `lib/api/system-settings.ts`: `listSettingCategories`, `getSystemSetting`, `updateSystemSetting`, `createSystemSetting`, `deleteSystemSetting`, `updateCategorySettings` have no caller **[T]**.
- Backend routes with no caller in the web app: `GET /api/system-settings/categories`, `GET`, `PUT`, `DELETE /api/system-settings/{id}`, `POST /api/system-settings/` (`api/system_settings.py:131, 203, 220, 254, 293`) **[T]**. Two of them have a caller outside it: an operator doc (`docs/proactive-auto/engineering/operations.md`) creates the `proactive.mode` row with `POST /` and changes it with `PUT /{id}`, because no seed creates that row **[T]**. `GET /api/system-settings/stats` fed only the head badges. Automatos Go's copy of the route manifest lists them; no Go code calls them (Go main `fa78b3e`) **[T]**.
- `SettingCategory` members `PERFORMANCE`, `SECURITY`, `BACKUPS`, `MONITORING` (`core/models/system_settings.py`) have no seed and no reader.

### 2.9 Links into Settings

- Frontend: `lib/settings/models-links.ts` (`?tab=models`, `&model=`, `#model-limit`; used by the first-run nudge, Marketplace's category tabs, the agent page's cannot-run band, the models browser), `components/notifications/notification-bell.tsx:38, 247` (`?tab=models`, `/settings/notifications`), `components/onboarding/trial-exhausted-banner.tsx:10` and `lib/proactive/evidence.ts:60` (`?tab=billing`), `components/settings/billing/use-checkout-return.ts:7`, `components/settings/WidgetSdkTab.tsx:111` (`?tab=api-keys`), `lib/modules/labels.ts:9-10` (`?tab=modules`), `app/marketplace/page.tsx:20` (retired `?tab=llms`), `components/agents/page/tabs/heartbeat/heartbeat-copy.ts:34` (`/settings/notifications`), `components/auth/profile-menu.tsx:112, 123` and `user-profile-button.tsx:48, 129` (`/settings/profile`, `/settings`), `hooks/use-global-search.ts:46`. Two links name a tab and open plain `/settings`: `components/models/key-card/key-card-copy.ts:15` ("Settings → Credentials") and `components/sites/CallbackPanel.tsx:239, 252` ("Settings → Channels") **[T]**.
- Backend: readiness fixes `/settings?tab=orchestrator|models|phones-devices` (`orchestrator/services/readiness/items.py:83-85`); `services/billing/checkout.py:32` (Stripe's return address, so old addresses stay valid for in-flight payments) and `services/plan_tiers.py:83, 146` (`?tab=billing&plan=`) **[T]**.
- Auto's product facts (`orchestrator/modules/context/sections/product_facts.py:70-80`) name tabs as code: the local list includes Webhooks and Widget SDK, which the local page does not show; the organisation list leaves out Billing and Widget SDK, which the enterprise page shows **[T]**. Backend prose also names places that do not exist ("Settings > General > Embedding Provider", "Settings > System LLM", "Settings → Data Sources", "Settings > Tools").
- **Automatos Go** follows a readiness fix only to a screen the phone has; "any other path (Studio's settings) shows no fix" (`src/readiness/view-model.ts`), and its schema accepts any app path (`src/readiness/schema.ts` `isAppPath`) **[T]** (Go main `fa78b3e`). No Go change is needed.

### 2.10 Themes and the kit

`/settings` is in `HOST_OWNED_ROUTES` and matched with every path under it (`lib/theme-host/package-manifest.ts:64-65, 253-254`): no installed theme replaces a Settings page **[T]**. The kit's harness mirrors core's menu with Settings as `requiredRole: 'admin'` and the old description (`packages/theme-harness/src/internal/core-menu.ts:62`), and three kit tests use `/settings?tab=integrations`, a tab that does not exist **[T]** (kit main `23ced86`).

---

## 3. Goals and non-goals

### Goals
1. Every setting on a screen changes something, and the register in code proves it in CI.
2. Every section has an address; every old address, stored or live, opens the right section.
3. A person sees only the sections that are theirs and never a button the server refuses.
4. One page per subject: where the operator decides for the whole install, that is one more card on the same section.
5. Each install-wide value says where it comes from, and a secret is never sent to the browser.
6. Useful but broken settings work: limits, logging, thinking, heartbeat, reranking, channels, notifications, Run now, the audit.

### Non-goals
- Prompt testing, versions shown side by side, and the removal of the prompts' third-party scoring: PRD-294 (D6). This PRD gives Prompts its place and moves today's screen into it.
- New settings beyond those named here.
- Automatos Go's own settings screens.

---

## 4. Design

### 4.1 Groups, sections and gates

Who: **everyone** is any workspace member; a **manager** is a workspace owner or admin (`workspace:manage`); the **operator** is a system admin (`useSystemRole().isAdmin` in the browser, `caller_is_admin` on the server), which every person is on the local edition. Edition gates use `isSaaS`, `isLocal`, `isEnterprise` (`lib/auth-edition.ts`) and the server's `editions.current()` capabilities, never a role (AGENTS.md).

| Group | Section | Address | Seen by | Edition | Operator's card "For the whole install" |
|---|---|---|---|---|---|
| You | Profile | `/settings/profile` | everyone | all; hosted: the account panel (D7), local: the form, enterprise: read-only | — |
| You | Notifications | `/settings/notifications` | everyone | all | — |
| You | Phones & devices | `/settings/phones-devices` | everyone | all; pairing where discovery says paired | Phone notifications through the push service (local, enterprise) |
| You | Theme | `/settings/theme` | everyone | all | — |
| Workspace | Auto | `/settings/auto` | manager | all | — |
| Workspace | Models | `/settings/models` | manager | all | Platform default for Auto; System model; Embeddings; install provider keys; reranking key |
| Workspace | Modules | `/settings/modules` | manager | all | Add a module |
| Workspace | Themes | `/settings/themes` | manager | all | — |
| Workspace | Billing | `/settings/billing` | manager | `editions.current().billing` (hosted) | — |
| Connections | Channels | `/settings/channels` | manager | all | — |
| Connections | Credentials | `/settings/credentials` | manager | all | — |
| Connections | Voice | `/settings/voice` | manager | all | Auto Live for the install, the voice provider's key, agent id and webhook secret |
| Connections | Socials | `/settings/socials` | manager | all | Socials for the install |
| Developer | API keys | `/settings/api-keys` | manager | every edition (D37) | — |
| Developer | Webhooks | `/settings/webhooks` | manager | hosted (enterprise: D20) | — |
| Developer | Widget | `/settings/widget` | manager | hosted (enterprise: D20) | — |
| Platform | Prompts | `/settings/prompts` | operator | all | (whole section) |
| Platform | Limits | `/settings/limits` | operator | all | (whole section) |
| Platform | Logging | `/settings/logging` | operator | all | (whole section) |
| Platform | Blocked actions | `/settings/blocked-actions` | operator | all | (whole section) |
| Platform | Icons | `/settings/icons` | operator | all | (whole section) |
| Platform | Session mode | `/settings/session-mode` | operator | `session_mode` capability (local) | (whole section) |
| Platform | Cloud sync | `/settings/cloud-sync` | operator | `useHostedService('cloudSync')` and the Sync on | (whole section) |
| Platform | About | `/settings/about` | operator | all | (whole section) |

- An editor or a viewer sees the You group, and Workspace and Connections read-only, without Credentials and Billing (D29); a hosted manager sees You, Workspace, Connections and Developer; the operator of an install sees every group (D1). In the table, "manager" on a Workspace or Connections section other than Credentials and Billing means: managers change it, editors and viewers read it.
- `/settings` opens the first section the person has. A section the person lacks, or an unknown one, is replaced with `/settings`, never the 404.
- An operator on the hosted edition is Automatos staff, so a hosted workspace's owner sees no Platform group and no install card.

### 4.2 Every place today, and where it goes

| Today | Goes to | Note |
|---|---|---|
| Tab Profile (local link card) and `/settings/profile` | Profile | One page in every edition. The version line stays (PRD-279). |
| Tab Session mode | Session mode | |
| Tab System Settings (container) | split by sub-tab below | The tab, its head badges and Global Actions are removed. |
| Tab Orchestrator → What Auto depends on, LLM, Soul & Personality, Heartbeat, HARNESS | Auto | HARNESS is named "Weekly review". |
| Tab Orchestrator → Proactive Auto switch and limits | Auto ("Acting on its own") | |
| Tab Orchestrator → Pause suggestions (per person) | Notifications | It is the person's own. |
| Tab Webhooks | Webhooks | Plus Replace address (§4.11). |
| Tab API keys | API keys | |
| Tab Models | Models | |
| Tab Billing | Billing | |
| Tab Credentials | Credentials | |
| Tab Channels | Channels | Drawn from the server's list (D15). |
| Tab Notifications and `/settings/notifications` | Notifications | One address. |
| Tab Phones & devices | Phones & devices | The push-service switch is its install card. |
| Tab Voice | Voice | |
| Tab Socials | Socials | |
| Tab Appearance → choosing a theme, opting in | Theme | |
| Tab Appearance → install, update, roll back, default, settings, pins | Themes | |
| Tab Automatos Cloud | Cloud sync | |
| Tab Modules | Modules | "Add a module" is its install card. |
| Tab Widget SDK | Widget | |
| Sub-tab General | **removed** | Nothing on it is read (§2.3). Edition and version go to About. |
| Sub-tab System & Embeddings | Models, install card | Not named in D1's list; one page per subject puts it here. |
| Sub-tab Logging | Logging | Level and format kept (D12). |
| Sub-tab Rate Limiting | Limits | With the spend limit (§4.11). |
| Sub-tab API Keys → install provider keys card | Models, install card | |
| Sub-tab API Keys → 11 fields | **removed** | Read by nothing. |
| Sub-tab Audit Logs | **removed**; Settings links to Command Center → Governance | D17. |
| Sub-tab Prompts | Prompts | Scoring removed by PRD-294 (D6). |
| Sub-tab Icons | Icons | |
| Sub-tab Voice | Voice, install card | |
| Sub-tab Socials | Socials, install card | |
| Sub-tab Composio | Blocked actions | The list itself does not change. |
| Global Actions "Reset All Settings to Defaults" | **removed**; "Reset this section" per section | §4.11. |

### 4.3 Addresses and redirects (Wave 3)

- One catch-all route, `app/settings/[...section]/page.tsx`, beside `app/settings/page.tsx`, as Command Center has. The section model lives in `lib/settings/sections.ts` (sections, groups, gates, `settingsSectionHref`, `legacySettingsHref`), shaped like `lib/command-center/sections.ts`. `app/settings/profile/` and `app/settings/notifications/` fold into it and are deleted.
- **Old links redirect in place, forever** (Stripe return addresses and stored notices hold them): `?tab=<old>` → `/settings/<new>` by §4.2, keeping every other parameter and the hash (`&model=`, `#model-limit`, `&checkout=return`, `&plan=`); `?tab=model-keys` → `models`; `?tab=orchestrator` → `auto`; `?tab=automatos-cloud` → `cloud-sync`; `?tab=widget-sdk` → `widget`; `?tab=appearance` → `themes` for a manager, else `theme`; `?tab=system-settings` → the first Platform section the person has; unknown → `/settings`.
- **Every link moves to the new form** (§2.9, frontend and backend), including the two links that open plain `/settings`, the readiness fixes, `checkout.py` `BILLING_TAB_PATH` and `plan_tiers.py` `BILLING_SETTINGS_PATH`. Backend prose names a section by its new name; the stale names in §2.9 are corrected.

### 4.4 The menu (Wave 3)

- The `settings` footer entry drops `NEED_SYSTEM_ADMIN` (`entries.py:197-198`): every member has at least the You group. Its description becomes "Your profile, the workspace and the install".
- **The section list lives inside the page, not in the menu.** A sub-entry has no gate of its own and is served with its entry (`entries.py:20-24`); served as sub-entries, the Platform sections would be listed for every member. So the entry carries no `children`.
- The classic rail and the classic phone menu follow the same rule (shown to everyone) and mark Settings active on `/settings` and every address under it.

### 4.5 One anatomy (Waves 3 and 4; drawn by the design round, D3)

- **The shell:** the section list beside the open section; a search box at the top of the list (§4.8). At 1024 px the list folds into a switcher; at 390 px the list comes first and a section has a back arrow.
- **A section:** a head (name, one line, at most one action), a main column and a side column on wide screens (`TabColumns`, moved from the agent page to a shared place), cards of rows. Settings few people change sit in an "Advanced" card, folded shut until opened (D30).
- **One Save bar for the whole section,** with the leave question (`SaveBar`, `LeaveGuard`, moved the same way). A switch that turns a thing on or off saves at once. **A Save sends only the rows that changed**, never the whole category.
- **Loading and failed to load.** A section that failed to load says so, offers Retry and draws no Save: a failed load must never be saved over real settings (§2.5). A failed list never looks empty.
- **Read-only.** The line "You have read-only access." (`READ_ONLY`) and, on each locked control, who can change it. One helper replaces `canManageProactive`, `canManageVoiceLive` and `canManageThemes`; the line reuses `ViewerNotice`'s look with the Settings rule (manager, operator, or the device's own person), not Command Center's `canEdit` rule.
- **Locked by the operator.** A workspace control the install has switched off shows "Switched off for this install by the operator." (Voice and Socials today).

**From the design handoff (D35).** The frames were drawn before D24 to D30; where a frame differs from a decision in §7, the decision holds.

- **Sizes.** The section list is 248 px wide with 34 px rows; the section body has 32 px padding; the side column is 296 px with a 32 px gap, decided from the section's own width (`TabColumns`, which takes its sizes as properties so the agent page keeps its own); cards are 16 px apart; the Save bar is the agent page's. On a phone the list comes first at `/settings`, a section has a back arrow, the Save bar is fixed at the foot and touch targets are 44 px.
- **Main column and side column.** The main column holds what is edited and saved with the section's Save. The side column holds what is read once or done once (facts, a last result, a test, Run now, reset); nothing in it takes part in Save.
- **The section list.** Groups under a quiet heading; the open section carries `aria-current="page"`. A section where something relied on cannot work shows an attention mark, a dot and a word ("No key", "Not connected") (US-208). A section the person can only read says "View only".
- **Cards open and close.** A card's header is a button with `aria-expanded`. Closed, it shows its title and one line built from its current values, a "Changed" mark when it holds a value that is not the default and an "Unsaved" mark when it holds unsaved edits. "Open all" and "Close all" sit above the cards. A section with many cards (Auto) opens with them closed, except "What Auto needs"; short sections keep theirs open. The Advanced card (D30) is this card, last in the main column.
- **Rows.** A label and one line of help on the left, the control on the right; a key name may sit small under the help, never as the label. A changed row shows a "Changed" chip (a tint behind normal text) and a Reset link.
- **A switch saves at once** and shows "Saved" beside it for a moment.
- **A dangerous action** sits in a dashed block at the foot of the side column; its confirm lists what will change and has a box to tick before the button works.
- **A failed load** is a bordered card that says it failed, says nothing was changed, and offers Retry.
- **Colour** by token and by meaning only; every state is written in words, the colour supports it.

### 4.6 Where a value comes from (Wave 2)

- Each install-wide setting that has an environment twin shows one of **Default**, **Set here** (with Reset) or **Set by the environment**. A value set on the screen wins over the environment; the environment wins over the default; Reset returns the row to the environment's value or the default.
- **"Set here" needs a definition,** because a seeded row carries its default as its value (§2.3). The mechanism: two nullable columns on `system_settings`, `set_at` (timestamp) and `set_by` (the person), written by every save from a screen and by Auto's settings tool, cleared by Reset. Seeds never write them. A row is "Set here" when `set_at` is not null.
- **Alembic:** one revision adds both columns `IF NOT EXISTS`, and back-fills `set_at = updated_at` only where `value` differs from `default_value`. Safe on a `create_all` database.
- One resolver, `setting_value(category, key, env_value, default)`, reads through an in-process cache of about 30 seconds (the pattern of `core/llm/install_credentials.py`), so a save applies everywhere within the cache time and without a restart. A cache failure falls back to the environment, never fails closed.
- Today's environment-versus-row order differs by setting (§2.3, §2.4); D24 is the one order.
- **The install's lock (D24).** One environment setting (named at build, listed in `reports/config-surface.json`) makes every row the environment sets read-only on the screen: "Set by the environment. Locked for this install." The server refuses a write to a locked row, so the lock holds for Auto's settings tool too.

### 4.7 One rule for a secret (Wave 1 on the server, Wave 4 on the screen)

- The server never sends a secret's value to the browser: it sends whether it is set, and when and by whom where recorded (`set_at`, `set_by`).
- **A secret is saved on its own (D32).** The row shows "Set" or "Not set", and when and by whom. **Replace** opens an empty field under the row with its own **Save key** and Cancel; **Remove** asks once. Neither takes part in the section's Save, and the section's Save never sends a secret. A section's Reset never clears a secret.
- Applies to: `voice.retell_api_key`, `voice.retell_webhook_secret`, the reranking key (moving to the install key store, D14), every row seeded `is_sensitive`, the install provider keys, a workspace's model keys, channel tokens, credential fields, a module's key and a new API key (shown once, as today).

### 4.8 The register and search (Wave 3)

- **Where:** the seed list becomes the register. `orchestrator/core/settings_register/` holds one entry per setting: key (category and key, or a workspace settings path such as `orchestrator.heartbeat.enabled`), section, label, who may change it, where it is read (file paths), whether it is a secret, its default, its environment twin. `seed_system_settings.py` seeds from it, so a setting cannot be seeded without an entry.
- A script dumps it to `orchestrator/reports/settings-register.json`, committed, as the route manifest is.
- **CI:** a backend test fails when a seeded key has no register entry, or an entry's reader file does not contain the key; a frontend test fails when a section's field names a key the dump does not hold. This is what stops the page filling with dead settings again.
- **Search:** "Search settings" finds a section by name and a setting by its label, from the dump, filtered to the sections the person has.

### 4.9 One page per subject

Voice is the example: the workspace's switch, and for the operator one more card marked "For the whole install" with the install's switch and the provider's key, agent id and webhook secret. When the install is off, the workspace's switch is locked with "Switched off for this install by the operator." Socials, Phones & devices, Models and Modules follow the same shape (§4.1).

### 4.10 Read-only

A person sees a section only if it is theirs (§4.1). Inside it, a control the server would refuse is drawn read-only, with who can change it: an admin on "Delete records" (owner only), an admin on Themes when installing is owner-only, a manager on a row the operator locked, a person on another person's device. The server's checks do not change.

### 4.11 The four-way sort

**Remove** (nothing reads it). Each ships with its code, seeds, rows, fields, routes and frontend functions in the same pull request.

| Item | Path | Wave |
|---|---|---|
| 56 seeded rows: `general` 10 (all but `coordinator_consistency_check_enabled`, `memory_store_max_chars`); `orchestrator_llm` and `system_llm` `top_p`, `frequency_penalty`, `presence_penalty`, `timeout_seconds`, `max_retries` (10); `embeddings` `max_seq_length`, `chunk_overlap`, `vector_store_type` (3); `system_logging` 10 (all but `log_level`, `log_format`); `api_rate_limiting` 9 (all but the two per-minute keys); `backend_api_keys` 11 (all but `cohere_api_key`); `llm_cost_audit` `enabled`, `log_every_call` (2); `coordinator.task_max_tool_iterations` (1) | `core/seeds/seed_system_settings.py`, `core/seeds/llm_tier_settings.py`; one Alembic revision deletes the rows (`DELETE ... WHERE category = :c AND key = :k`, safe when absent) | 1 |
| `COORDINATOR_TASK_MAX_TOOL_ITERATIONS`; `SettingCategory` `PERFORMANCE`, `SECURITY`, `BACKUPS`, `MONITORING`, and `BACKEND_API_KEYS` once empty | `config.py:624-626`, `core/models/system_settings.py` | 1 |
| General sub-tab | `GeneralSettingsTab.tsx` | 1 |
| Dead fields on Logging, Rate Limiting, API Keys, System & Embeddings | `SystemLoggingSettingsTab.tsx`, `APIRateLimitingSettingsTab.tsx`, `BackendAPIKeysSettingsTab.tsx`, `LLMTierCard.tsx` | 1 |
| Head badges and "Reset All Settings to Defaults" | `SystemSettingsTab.tsx:170-190, 318-343` | 1 |
| Auto: retry attempts, concurrent requests, cache TTL, stop sequences, request timeout, their `formData` state and the system-settings read | `orchestrator-llm-section.tsx`, `use-orchestrator-settings.ts`, `orchestrator-settings-config.ts` | 1 |
| Unused file | `CredentialTypesTab.tsx` | 1 |
| Six frontend functions and two types | `lib/api/system-settings.ts` | 1 |
| Backend routes: `GET /categories`, `GET /{id}`, `DELETE /{id}` and `GET /stats` (maintainer's yes, §6) | `api/system_settings.py` | 1 |
| Backend routes `POST /` and `PUT /{id}`, once `proactive.mode` is seeded and has its row (US-413) | `api/system_settings.py` | 4 |
| The duplicate Notifications page | `app/settings/notifications/page.tsx` | 1 |
| Seven driverless channel cards and the second list (D15) | `ChannelsSettingsTab.tsx:27-139`, `api/channels.py:57, 163` | 1 |
| Credential audit sub-tab, its route if nothing else reads it (D17) | `CredentialAuditTab.tsx`, `api/credentials.py:771` | 1 |
| Change Password, Two-Factor, Delete Account buttons (D7) | `app/settings/profile/page.tsx:459-481` | 4 |
| The tab shell | `SettingsPanel.tsx`, `SystemSettingsTab.tsx`, `use-settings-tab.ts` | 4 |

**Repair** (useful but broken).

| Item | Today | Repaired | Wave |
|---|---|---|---|
| Save after a failed load | defaults saved over real settings (§2.5) | failed state, Retry, no Save | 1 |
| Heartbeat | applies at restart | applies within about a minute (D13); the tick reads the saved config | 1 |
| Run now and history | super admin only; history never shown | gate and shape (D28) | 1 |
| Reset | one click, no record | "Reset this section": a confirm that lists every row that changes, a box to tick, an `AuditService` record per row | 1 |
| Secrets | handled differently per screen | §4.7 | 1 |
| Daily spend limit | a $20 stop on every install, named "alert", no screen | no stop by default (D27). "Daily spend limit" is a row on Limits, Off until an operator sets it, with today's spend beside it. `daily_budget_alert_usd` is retired by a migration: a value that differs from the seeded 20.00 is copied to `spend_ceiling_usd` (somebody chose it); the seeded value is not | 1 |
| Reranking | screen writes `embeddings`, reader reads `rag` | one place (D14); the key in the install key store | 1 |
| Channels | 11 cards, 5 work | drawn from `GET /api/channels/platforms` (D15) | 1 |
| Notifications | 9 events; silent loss when no channel | D16 | 1 |
| Audit | route answers 500 | one audit place (D17) | 1 |
| Buttons the server refuses | live for every role | read-only (§4.10) on today's tabs | 1 |
| Auto's product facts and readiness | name tabs that do not exist | true lists, then the new addresses (Wave 3) | 1 |
| Limits | change nothing | real limits, applied without a restart (D25) | 2 |
| Logging | changes nothing | level applies within about a minute (D12) | 2 |
| Thinking level | read by nothing | a real reasoning-effort dial (D5, D26) | 2 |
| Hosted profile | three dead buttons | the account panel (D7) | 4 |
| Webhooks | no way to replace the key | "Replace address" with a confirm: the old address stops working. An address that has been shared can be replaced | 4 |

**Show** (real, no screen).

| Item | Where it is read | Shown on |
|---|---|---|
| Daily spend limit | `services/daily_spend_guard.py` | Limits |
| Reranking key | `core/llm/rerank_manager.py:58-63` | Models, install card |
| Edition and version | `app/settings/profile/install-version.tsx` | About |
| A channel's default agent and trigger mode | `api/channels.py` `PUT /{id}`, returned and never shown | Channels, the channel's form |
| The other live keys with no screen (39 in all, §2.3) | the register | Each in its section's folded "Advanced" card (D30) |

**The owner's call:** the open questions of §7.

---

## 5. User stories and waves

Each story is one pull request of about 400 changed lines, with its tests. Every story leaves the product working. **(A)** marks a story with an Alembic revision: one head, chained onto the current head, the two head pins moved (`orchestrator/tests/test_prd209_alembic_single_head.py`, `test_prd236_w1_routes.py`), safe on a `create_all` database.

### Wave 1 — Remove and repair (no design; built first)

US-105, US-115 and US-116 are built once, in each section as Wave 4 rebuilds it, not on today's tabs (D34). By the same rule, the new screen parts of US-108 (the confirm) and US-110 (the row) are drawn in their sections; a repair's server side, and whatever today's tabs need to keep working with it, is built in this wave.

| Story | Done when |
|---|---|
| US-101 Dead rows (A) | 50 of the 56 rows of §4.11 are gone from the seed and from the database (the six Top P and penalty rows go with US-117); the config property is deleted. A test holds each touched category to its kept keys. |
| US-102 Dead screens | The General sub-tab, the dead fields, the head badges and "Reset All" are gone; System Settings opens on its first remaining sub-tab. |
| US-103 Dead code | The unused frontend functions and the four backend routes with no caller are gone; `route-manifest.json` regenerated. `POST /` and `PUT /{id}` stay until US-413. |
| US-104 Auto's dead fields | §4.11's Auto row is gone; a non-admin opening the tab gets no error. `CredentialTypesTab.tsx` deleted. |
| US-105 Failed loads | Auto, System Settings, Credentials, Channels and Session mode show a failed state with Retry; no Save is drawn after a failed load. Tests per tab. |
| US-106 Heartbeat | `reconcile_orchestrator_heartbeats` runs in `run_reconcile_once`; a change, a switch-off included, applies on the leader within one tick; the tick reads the saved config. |
| US-107 Run now and history | Both for managers, Run now limited to 3 runs every 300 seconds per workspace (`heartbeat_run_now`, D28); history returns `{results, total}`; the tab shows the last result. The pinned gate test moves to the new rule. |
| US-108 Reset with a record | Each sub-tab's Reset asks, lists the rows it changes, needs the tick, writes one audit record per row, and never clears a secret. |
| US-109 One rule for a secret (A) | `set_at` and `set_by` exist (§4.6); the system-settings routes return `is_set` and never a sensitive value; Voice saves empty as keep and has Replace and Remove. |
| US-110 Daily spend limit (A) | The guard reads `spend_ceiling_usd` and the environment only; the legacy row and the fallback to it are gone; a legacy value other than the seeded 20.00 is carried over; no install is stopped by a limit nobody set. The server returns today's spend as a number (`GET /api/kpi/daily-spend`); the row itself is drawn once, in the new Limits section (D34, US-410): Off or its value, today's spend, and what a limit does when reached (no new Task, Playbook run or check-in starts until the next spend day, whether Auto or a person starts it; a Mission a person approves still runs; running work and chat are not stopped). The alerts are unchanged. |
| US-111 Reranking (A) | One place for the switch (D14); the reranking key is read from the install key store, moved there from `backend_api_keys.cohere_api_key`, and re-read after a save. |
| US-112 Channels | The tab draws from `GET /api/channels/platforms`; `_REQUIRED_CONFIG` and `_SUPPORTED_PLATFORMS` give way to the drivers; a stored row for a removed platform still lists. |
| US-113 Notifications | One address; the events and the bell fallback of D16; a destination with no connected channel is shown as not delivering. An event for the whole workspace is set by an owner or admin and saved as the workspace's row (D36); others read it. Pause suggestions moves here. |
| US-114 One audit place | D17; Settings' audit link opens Command Center → Governance. |
| US-115 Read-only on today's tabs | Auto, Credentials, Channels, API keys, Widget SDK, Session mode and Automatos Cloud draw no control the server refuses for the person's role; one helper replaces the three owner-and-admin copies. |
| US-116 True words | `product_facts.py` lists the tabs each edition shows (the test that holds it to the page is updated); the stale prose names of §2.9 are fixed. |
| US-117 Top P and the penalties (A) | D18: the fields leave Auto's screen and the two tier cards; their six seeded rows go; nothing saves them. |

### Wave 2 — The dials made real

| Story | Done when |
|---|---|
| US-201 Value source | The resolver of §4.6, its cache and Reset; the register marks each setting's environment twin; the install's lock makes an environment-set row read-only on the screen and refused on the server (D24). |
| US-202 Limits (A) | The three limits of D25 read the resolver per request, without a restart; the requests-a-minute limit applies once set on the screen or while the policy plane is on, and not otherwise; the two per-minute keys are renamed to what they limit; Limits rows show their source. A floor stops a value that locks everyone out. |
| US-203 Logging | `apply_log_level` sets every handler; each process applies a saved level within about a minute; the format shown as set by the environment (D12). |
| US-204 Thinking, the request | `LLMConfig.reasoning_effort`, set from Auto's saved level; one function maps it per provider for OpenRouter, OpenAI and the install's own model server; a model not marked `supports_reasoning` gets nothing; a 400 naming the parameter retries once without it. |
| US-206 Thinking on Anthropic direct and Bedrock | The same level on both routes (D26): the request carries the provider's thinking setting, and the thinking blocks of an answer are replayed on each tool round as the provider requires; a test runs a two-round tool turn with thinking on. |
| US-205 Thinking, the screen (A: the seeded default becomes Off, D23) | The dial shows Off, Low, Medium, High; locked with "This model does not support it." when the model has none. |

### Wave 2b — What the design draws and the server could not say (D33)

| Story | Done when |
|---|---|
| US-207 Auto's stored values | The read of a workspace's Auto settings says which values are stored and what each default is, so a row can show "Changed" and Reset; Reset removes the stored value. |
| US-208 What needs attention | One read says, for the sections the person has, which hold something relied on that cannot work (no model key, a channel that is not connected), with the word to show. |
| US-209 A channel's facts | The channels read carries, per channel: the account it is connected as, its state in words (an error's text included), when it was connected, its last message time, its connection mode, the last test's result, and what uses it. `GET /api/channels/platforms` says which platforms are connected. |
| US-210 Who set a key, and when (A) | A workspace's model keys and channel tokens record when they were set and by whom, as install-wide secrets do (US-109); a credential's creator is returned as a person's name. |
| US-211 Voice in one read | The Voice read carries the install's switch, so the workspace's row can lock, and set or not set for each of the provider's secrets. |
| US-212 What Auto needs, complete | The checklist includes whether a channel is chosen for Auto's questions; the Weekly review card has the date of the last review and its address. |
| US-213 What the edition has | One read tells the web app what `editions.current()` offers (billing, session mode, an editable profile, more than one person), in place of edition tests in the browser. |
| US-214 Reading as an editor or a viewer | The reads D29's read-only view needs answer for editors and viewers (Auto's limits on acting on its own among them), without any secret; writes are unchanged. |
| US-215 A person's own profile | On an install, every member can edit their own profile. |
| US-216 Why a control is locked | The model policy read carries the reason for each locked control, and says when a workspace's keys are kept to the install. |

### Wave 3 — The shell (from the design handoff)

| Story | Done when |
|---|---|
| US-301 Addresses | §4.3's route and section model; `/settings` opens the first section the person has. |
| US-302 Redirects | Every old address of §4.3 lands on its section with its parameters; tests for each. |
| US-303 The section list | Groups and sections by role and edition (§4.1), at 1440, 1024 and 390. |
| US-304 The menu | §4.4 in Studio's menu, the classic rail and the phone menu; menu tests and the served menu's pins. |
| US-305 Inbound links | Every link of §2.9 uses the new form, backend ones included. |
| US-306 The register | §4.8's module, dump script and the two CI tests. |
| US-307 Search | Finds a section and a setting, only among the person's own. |

### Wave 4 — The sections (from the design handoff)

Build order, from the handoff: the shell (Wave 3); the shared parts (US-401, US-402); Auto and Channels; Voice, Limits and Models; Prompts; then the other sections, and the old shell deleted. Until a section is rebuilt, today's tab is drawn inside the new shell as that section's body.

| Story | Done when |
|---|---|
| US-401 Shared parts | Columns, Save bar, leave question, head, loading, failed and read-only, in one shared folder; the agent page uses them from there. |
| US-402 Special rows | The source row, the secret field (set, replacing, not set), the locked row, the install card, the reset block. |
| US-403 You | Profile (the account panel, D7), Notifications, Phones & devices, Theme. |
| US-404 Auto | The densest form, on the anatomy, with its side column. |
| US-405 Models | Including the install card (§4.2). |
| US-406 Modules, Themes, Billing | |
| US-407 Channels, Credentials | Channels in the list shape: connected, available, an open channel in place. |
| US-408 Voice, Socials | The locked row and the install card. |
| US-409 API keys, Webhooks, Widget | Webhooks gains Replace address. |
| US-410 Limits, Logging, Blocked actions, Icons | Limits with the spend bar. |
| US-411 Prompts, Session mode, Cloud sync, About | Prompts moves today's screen in; PRD-294 owns its inside. |
| US-412 The old shell deleted | `SettingsPanel.tsx`, `SystemSettingsTab.tsx`, the tab model and every unused tab file are gone. |
| US-413 Advanced cards (A) | Each of the 39 live keys has a row in its section's folded "Advanced" card, with its source and Reset (D30); `proactive.mode` is seeded, so it has a row; `POST /api/system-settings/` and `PUT /api/system-settings/{id}` and the operator doc's steps that used them go. Search finds each row. |

### Kit step — after Wave 3 merges (`automatos-design-kit`)
- **KIT-01** The harness's menu entry for Settings drops `requiredRole: 'admin'` and takes core's description; the three `/settings?tab=integrations` fixtures use a real address. No theme release is needed: no theme registers a Settings page (§2.10).

---

## 6. Changes that need the maintainer's yes

| Change | AGENTS.md rule |
|---|---|
| Deleting 56 seeded rows (US-101) and retiring `daily_budget_alert_usd` into `spend_ceiling_usd` (US-110), `cohere_api_key` into the install key store (US-111) | A migration that alters or drops existing data |
| Deleting four system-settings routes (US-103), two more once nothing needs them (US-413), and the credential audit route (US-114) | Removal of a public API route |
| Settings in the menu for every member; sections by role; Run now and history for managers (D28); Prompts, Icons and Limits writes for the operator only | Permissions |
| Removing seven channel platforms from the screen (D15); their stored rows are kept, not deleted | Removal of user data (none is removed) |
| Thinking level (D26), the reranking default (D14), limits set from a screen (D25), no daily spend stop by default (D27), Run now for managers (D28) | Anything that spends money |
| Replacing the webhook key (US-409) | Authentication |
| Clerk's account panel uses the installed `@clerk/nextjs`; no new dependency | — |
| The Composio deny list moves to Blocked actions unchanged | No change to the guardrail |

---

## 7. Decisions

**The owner's, 4 Dec 2026:**

| # | Decision |
|---|---|
| D1 | The structure: three scopes (You, Workspace, Platform) drawn as five groups, an in-page section list, one address per section. |
| D2 | The four-way sort; "useful but broken" is repaired, not deleted. |
| D3 | A small concept round from the design tool for the shell and one standard section page before Waves 3 and 4. Wave 1 needs no design and is built first. |
| D4 | Rate limiting and Logging are made to really work, not made read-only. |
| D5 | Thinking level is built as a real reasoning-effort dial, sized first. |
| D6 | Editing a system prompt, with versions and roll back, stays. The third-party scoring is removed. That, and testing a prompt before it goes live, is PRD-294; this PRD gives Prompts its place. |
| D7 | The hosted Profile shows the sign-in provider's account panel in the page (`<UserProfile routing="hash">`, `@clerk/nextjs` ^6.37.3) in place of the dead buttons; Delete account is removed until it can really erase the person's data. |

**The owner's, 5 Dec 2026:**

| # | Decision |
|---|---|
| D24 | **Environment against screen.** A value set on the screen wins; the row says "Set here"; Reset returns to the environment's value or the default. An install can lock this: with the lock on, a row the environment sets is read-only on the screen. For businesses that deploy their configuration from code. |
| D25 | **Limits.** Limits owns three rows: requests a minute (`APP_RATE_LIMIT_PER_MINUTE`), requests a minute for one server key (`SERVER_KEY_REQUESTS_PER_MINUTE`) and the daily spend limit. The requests-a-minute limit applies on an install once a value is set on the screen, or while the policy plane is on, as today. An install with the plane off and nothing set keeps no limit: nothing changes anywhere on the day this merges. A change applies without a restart. |
| D26 | **Thinking level.** Auto's dial, on every provider from the start: OpenRouter, OpenAI, the install's own model server, Anthropic direct and Bedrock (whose thinking blocks are replayed on each tool round). Off by default (D23). An agent's own dial is not part of this. |
| D26a | **Amended 18 Dec 2026 (the owner): every agent has its own thinking level.** This replaces D26's last sentence. An agent's level is stored as its `configuration.thinking_level` (off, low, medium or high), set on its Model tab or by `platform_update_agent` (a server key's call too), and sent at activation exactly as Auto's is; Settings → Auto still sets Auto's. Off or unset sends nothing (D23), so no agent changes until a level is chosen for it. Why: models are tested as Automatos agents, and whether a level changes their results must be testable there. |
| D27 | **No daily spend stop by default.** People are responsible for their own spend, and the product already tells them: the credits alerts on the hosted edition, the AI credit notice on an install, the Mission budget alert. $20 is minutes of work for a business. The seeded $20 stops acting as a ceiling; an operator who wants a daily limit sets one on Limits; a limit somebody chose before is kept. |
| D28 | **Run now and heartbeat history** are for workspace owners and admins (`workspace:manage`); Run now is limited to 3 runs every 300 seconds per workspace (`heartbeat_run_now`): its own allowance, because each run spends model budget. |
| D29 | **Editors and viewers** see the You group, and Workspace and Connections read-only, except Credentials and Billing, which stay with managers, as the Developer group does. They keep sight of what they can read today. |
| D30 | **The 39 live settings with no screen** each get a row in their section, in an "Advanced" card that is folded shut until opened; search finds them. |

**The owner's, 5 Dec 2026, on the design handoff:**

| # | Decision |
|---|---|
| D31 | **Heartbeat reports go to one place.** D19 stands: the design's "Reports to" picker on the heartbeat is not built; the card says where Notifications sends "Heartbeat complete", with a link. |
| D32 | **A secret is saved on its own,** as the design draws it: Replace opens a field with its own Save key (§4.7). It replaces "the secret travels with the section's Save". |
| D33 | **The facts the design draws are built.** Where the server could not supply a fact a frame shows, the server gains it: US-207 to US-216. |
| D34 | **Repairs land once.** The repairs to screens that Wave 4 replaces (US-105, US-115, US-116, and the screen parts of US-108 and US-110) are built in the new sections, not on today's tabs. |

**The author's, standing unless the owner changes them:**

| # | Decision | Reason |
|---|---|---|
| D8 | Addresses are path segments, one catch-all route. | As Command Center (PRD-292 D12, D13). |
| D9 | System & Embeddings and the install provider keys go to Models' install card. | One page per subject. |
| D10 | "Set here" is `set_at`, not a null value. | Several readers treat an empty value as missing and need a value (`config.py` `_required_int_setting`). |
| D11 | The register is the seed list, extended. | Reuse over new; a seeded key cannot skip it. |
| D12 | Logging: the level applies within about a minute in every API process; the format is shown as "Set by the environment". The supervisor process keeps the environment's level. | The format is chosen when a process starts; changing it live means rebuilding every handler. |
| D13 | A heartbeat change applies within about a minute, through the reconcile loop. | At once needs a new signal between processes, for a setting changed a few times a year. |
| D14 | Reranking is read from one place, `embeddings.rerank_enabled`, seeded `true`, which is what installs do today; the reranking key moves to the install key store with its stored value. RAG's other bare-name reads read by category. | Fixing only the read would switch reranking off on every install. |
| D15 | The seven channel cards with no driver go; the screen draws the server's list; the Webhook URL channel gets a card. Stored rows are kept. | A card that cannot connect is a dead control. |
| D16 | Notifications offers the dispatcher's events in groups, from one server list; a failed send to an outside channel also posts in the bell; an event with no row keeps today's behaviour, which is one notice in the bell, and is shown as that: "Not set: it goes to the bell." | 9 of 38 are offered today, and a lost notice says nothing. Found at build: with no row the dispatcher posts in the bell, so "Off" would have been untrue. |
| D17 | One audit place, Command Center → Governance: credential changes, tests and refusals are written to `audit_logs`; the old sub-tab and its route go. Old rows are not copied. | The old route cannot answer once a row exists (§2.6). |
| D18 | Top P and the two penalties leave Auto's screen; temperature and max output stay. | They never reach Auto's turn (§2.5), and several current models refuse them. |
| D19 | The heartbeat's "Notification Channel" field goes; the row says reports go where Notifications sends "Heartbeat complete", with a link. | Nothing reads the field. |
| D20 | Billing is shown by the `billing` capability (hosted). The Developer group is shown on the hosted and enterprise editions, not the local one. | Server keys are made on API keys, and an enterprise install uses them. |
| D21 | Prompts moves into its section as PRD-294 leaves it; this PRD adds no interim labels to it. | PRD-294's first wave removes or wires every stored prompt before Wave 4 here. |
| D22 | Replacing the webhook key re-registers each connected channel's webhook where its driver can; the confirm lists any channel that must be reconnected. | The alternative, refusing while a channel is connected, makes Replace unusable for most workspaces. |
| D23 | The thinking level's default is Off on every install. | The seeded `medium` would switch thinking on everywhere and raise spend with nobody choosing it. |
| D35 | The design handoff is the page's layout and interaction (§4.5). Where a frame differs from D24 to D30, the decision holds: the list for an editor or viewer (D29), groups by edition (D20), the dial's Off (D26), the environment's lock (D24), no spend limit by default (D27), the Advanced card (D30). | The frames were drawn before those decisions were made. |
| D36 | **Events for the whole workspace are set by an owner or admin.** Most events (heartbeat, Task, approval, report, Playbook, billing, credits, socials) are sent for the workspace, not to one person, and delivery reads only the workspace's row for them. So Notifications saves an owner's or admin's choice for such an event as the workspace's row; editors and viewers see it read-only, marked "For the whole workspace". Events sent to one person stay that person's own choice. | Found at build: a person's own row for a workspace event changed nothing that was delivered, so the screen saved a choice that did nothing, and D31 (heartbeat reports go where Notifications sends them) could not be true. |
| D37 | **API keys is on every edition** (the maintainer, 22 Dec 2026). D20 still holds for Webhooks and Widget; the API keys section no longer waits on the `developer` fact, so a local install's owner or admin sees the Developer group with API keys alone. | A self-hosted install's CLI, MCP client or product server signs in with a server key, and until now one could be made only from the command line. The key routes were never gated by edition. |

---

## 8. How we will know it worked

- The register's CI test passes, and fails when a key is seeded with no reader.
- Every address in §4.1 opens its section; every old address of §2.9 lands on its section.
- A member, a hosted owner and a local operator each see the groups §4.1 gives them; none sees a control the server refuses.
- A Limits or Logging value saved on the screen applies without a restart; Reset restores the environment's value.
- A heartbeat switched off stops within a minute; Run now shows its result.
- No system-settings answer carries a secret's value.
- Reset this section lists what will change and leaves a record.

---

## 9. Not checked

- Whether every Auto chat turn builds its config through `_tier_llm_config` (§2.5 read the activation path only).
- Whether the install provider keys card lists Cohere today.
- Whether the reranking and per-key rate limit change spend on a real install.
- What each channel driver does when the workspace's webhook key changes (D22).
- Where Socials' `series_approval` and `media_monthly_cap_usd` are edited.
- Whether slowapi 0.1.10 accepts a callable limit (D25).
- What the dispatcher does for an event with no preference row (D16); whether billing events honour preferences.
- Each of the 59 live keys' readers one by one: the totals in §2.3 are the inventory's; the dead keys were re-read.
- The enterprise edition's Settings in a browser; the page in a browser at all.
