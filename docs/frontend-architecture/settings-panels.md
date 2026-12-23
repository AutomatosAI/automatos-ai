# Settings Panels

This page lists what each Settings section draws and which API routes it reads and writes. The shell, the groups, the addresses and who sees what are in [Settings UI](settings-ui.md).

`frontend/components/settings/shell/section-bodies.tsx` maps each section to its component. A section rebuilt on the Settings parts lives in its own folder, `frontend/components/settings/sections/<section>/`, and exports one `<Name>Section`. Each section draws its own cards "For the whole install" for the operator. All calls go through `apiClient` or a hook that uses it.

## Sections

| Section | Component | API |
|---|---|---|
| Profile | `ProfileSection` (`sections/profile/`) | Local edition: `GET` and `PUT /api/profile` (only the fields that changed). Hosted edition: the sign-in provider's account panel, on hash routing, with no API call of ours. Enterprise: the session's who-am-I, read-only. Every edition: `GET /api/system/health` for the version, and the workspace from the app's workspace read. |
| Notifications | `NotificationsSection` (`sections/notifications/`) | `GET /api/notification-preferences`; `GET /api/notification-preferences/events`; `PUT /api/notification-preferences` (Save: one request for every changed event); `GET` and `PUT /api/proactive/me` (Pause suggestions, saved at once). |
| Phones & devices | `PhonesDevicesSection` (`sections/phones-devices/`) | `GET /api/v1/mobile/devices`; `DELETE` and `PATCH /api/v1/mobile/devices/{id}`; `POST /api/v1/mobile/pairing-codes`; `GET /.well-known/automatos.json` (local, enterprise); `GET` and `PUT /api/v1/mobile/push-consent` (local, enterprise). |
| Theme | `ThemeSection` (`sections/theme/`) | `GET /api/themes/installed`, `GET /api/themes/active`, `GET /api/themes/settings`; `PUT /api/themes/choice`; `POST /api/themes/installs/{id}/opt-in`. |
| Auto | `AutoSection` (`sections/auto/`) | `GET` and `PUT /api/workspaces/current/orchestrator` (Save sends only the changed fields); `POST /api/workspaces/current/orchestrator/reset` (`{path}`, one field at a time); `GET /api/marketplace/llm/catalog` (whether Auto's model takes a thinking level); `GET /api/workspaces/current/integrations` and `GET /api/channels` (the approvals list, managers); `GET` and `PUT /api/proactive/settings` (acting on its own and its limits); `GET /api/heartbeat/orchestrator/history?limit=1` and `POST /api/heartbeat/orchestrator/run` (owners and admins); `GET /api/readiness` and `POST /api/readiness/check` (What Auto depends on). |
| Models | `ModelsSection` (`sections/models/`) | See "Models" below. |
| Modules | `ModulesSection` (`sections/modules/`) | `GET /api/modules`; `POST /api/modules/{id}/on`, `/off`, `/install-request`, `/defaults/{kind}/{key}/replace`; `PUT /api/modules/{id}/package` (operator); `GET /api/modules/{id}/records`; `POST /api/modules/{id}/records-export`; `DELETE /api/modules/{id}/records` (owner). |
| Themes | `ThemesSection` (`sections/themes/`) | `GET /api/themes/installed`, `GET /api/themes/settings`, `PUT /api/themes/settings`, `POST /api/themes/import`, `PUT /api/themes/default`, `GET /api/themes/installs/{id}/compare/{packageId}`, `POST /api/themes/installs/{id}/update`, `POST /api/themes/installs/{id}/rollback`, `DELETE /api/themes/installs/{id}`. |
| Billing | `BillingSection` (`sections/billing/`) | `GET /api/v1/billing/plans`, `/summary`, `/ledger?page=&page_size=`, `/payment-method`, `/invoices`, `/invoices/{id}/pdf`; `POST /api/v1/billing/checkout`, `/plan-change/preview`, `/plan-change`, `/plan-change/cancel`, `/subscription/cancel`, `/subscription/resume`, `/payment-method/setup`, `/payment-method`. `/settings/billing#plans` opens at the plans. |
| Channels | `ChannelsSection` (`sections/channels/`), with `ChannelsHeadAction` in the head | `GET /api/channels/platforms`, `GET /api/channels`; `POST /api/channels`, `POST /api/channels/{id}/test`, `DELETE /api/channels/{id}`. |
| Credentials | `CredentialStoreSection` (`sections/credential-store/`), with `CredentialStoreHeadAction` ("Add a credential") in the head | `GET /api/credentials/` (read 100 at a time until the total), `GET /api/credentials/types`, `GET /api/credentials/types/{id}`, `GET /api/credentials/{id}` (when one is opened; its secrets are never drawn, and their values are dropped from the answer before anything keeps it: a secret is a field the type list marks as a password by its `type`, its `format` or `typeOptions.password`); `POST /api/credentials/`, `PUT /api/credentials/{id}`, `DELETE /api/credentials/{id}`, `POST /api/credentials/{id}/test`. `?open=new` opens the add form, `?open=<id>` opens one credential. The side column links to the workspace's audit log in Command Center › Governance (`shell/audit-log-link.tsx`). |
| Voice | `VoiceSection` (`sections/voice/`) | `GET /api/voice/live-status`; `PUT /api/workspaces/current/voice-live`. Operator: `GET /api/system-settings/by-category`, `POST /api/system-settings/bulk-update` (the switch, the agent id, a secret saved or removed on its own), `POST /api/system-settings/reset-to-defaults?category=voice`. |
| Socials | `SocialsSection` (`sections/socials/`) | `GET /api/workspaces/current`; `PUT /api/workspaces/current/socials`. Operator: `GET /api/system-settings/by-category`, `POST /api/system-settings/bulk-update` (one row), `POST /api/system-settings/reset-to-defaults?category=socials`. |
| API keys | `ApiKeysSection` (`sections/api-keys/`), with `ApiKeysHeadAction` in the head | `GET /api/api-keys`; `POST /api/api-keys` (step-up); `PATCH /api/api-keys/{id}` (allowed models, step-up); `DELETE /api/api-keys/{id}`. |
| Webhooks | `WebhooksSection` (`sections/webhooks/`) | Reads `webhook_url` from `GET /api/workspaces/current` through the workspace provider (sent to managers only). Replace address (owners and admins): `GET /api/workspaces/current/webhook-address/replace-preview` when the confirm opens, then `POST /api/workspaces/current/webhook-address/replace` (step-up; 429 with Retry-After after 5 an hour), through `frontend/lib/settings/webhook-address.ts`. |
| Widget | `WidgetSection` (`sections/widget/`) | `GET /api/sites`; `PATCH /api/sites/{id}/settings`; `POST /api/sites/{id}/callback/test`; `GET /api/channels`; `GET /api/shopify/sync/status`; `POST /api/shopify/sync/products/start`; `GET /api/shopify/sync/orders/status`; `POST /api/shopify/sync/orders/start`. A workspace with one site opens it at once; `?sites=all` shows the list. |
| Prompts | `PromptsSection` (`sections/prompts/`), operators only | Through `frontend/lib/api/system-prompts.ts`: `GET /api/admin/prompts` (the list), `GET /api/admin/prompts/categories`; for an opened prompt `GET /api/admin/prompts/{id}/versions`, `/changes`, `/compare`, `/cases`, `/runs`, `/runs/{runId}`, `/runs/estimate`; `POST /api/admin/prompts/{id}/versions` (Save: a new draft, never live), `POST .../versions/{versionId}/activate`, `POST .../rollback` and `POST .../reset` (each with a reason), `DELETE .../versions/{versionId}` (a draft); `POST .../runs` (a test run); `POST`, `PUT` and `DELETE .../cases[/{caseId}]`. `?prompt=<slug>` opens a prompt and `&run=<id>` one of its test runs. |
| Limits | `LimitsSection` (`sections/limits/`) | Everyone: `GET /api/workspaces/current/budget` (the workspace's limits and what is spent); owners and admins: `PUT /api/workspaces/current/budget` (Save, with a fresh sign-in; both limits null removes the limit). The operator also has: `GET /api/system-settings/by-category` (`llm_cost_audit.spend_ceiling_usd`, `api_rate_limiting.requests_per_minute`, `api_rate_limiting.server_key_requests_per_minute`); `GET /api/kpi/daily-spend` (the spend bar); `POST /api/system-settings/bulk-update` (Save: the changed rows only, each marked `set_here`); `POST /api/system-settings/reset-to-defaults?category&key` (one row; Reset this section resets the rows set here one at a time). |
| Logging | `LoggingSection` (`sections/logging/`) | `GET /api/system-settings/by-category` (`system_logging.log_level`, `system_logging.log_format`); `POST /api/system-settings/bulk-update` (the level, when changed, marked `set_here`); `POST /api/system-settings/reset-to-defaults?category&key` (the level). The format is read-only: only the environment sets it. |
| Blocked actions | `BlockedActionsSection` (`sections/blocked-actions/`) | `GET /api/system-settings/by-category`; `POST /api/system-settings/bulk-update` (one row); `POST /api/system-settings/reset-to-defaults?category=composio`. The side column says who last saved the list and when (`set_at`, `set_by_name`). |
| Icons | `IconsSection` (`sections/icons/`) | `GET` and `PUT /api/system/config/{key}` (`active_icon_style`, `system_icon_mappings`). |
| Session mode | `SessionModeSection` (`sections/session-mode/`) | `GET /health`; `GET /api/v1/cli-hosts`; `GET` and `PUT /api/v1/cli-hosts/settings`; `POST /api/v1/cli-hosts/pairing-codes`. |
| Cloud sync | `CloudSyncSection` (`sections/cloud-sync/`) | `GET /api/marketplace/cloud-sync/status`; `POST /api/marketplace/cloud-sync`. |
| About | `AboutSection` (`sections/about/`) | `GET /api/system/health`; the page shows its `version`. |

Components in `frontend/components/settings/` unless a path is given; `sections/` is `frontend/components/settings/sections/`.

## Models

`ModelsSection` draws, top to bottom:

- "Agents that cannot run", only when there are some (`/api/models/agents/cannot-run`, `/api/models/agents/move`);
- the default model, the model Auto runs on (`GET` and `PUT /api/workspaces/current/orchestrator`, `GET /api/models/platform-default`);
- the providers, one card each: the workspace's own under "Your providers", and the ones it does not use yet inside one card, "Add a provider". A provider's card holds the workspace's key, saved on its own (`GET`, `POST` and `DELETE /api/keys`, `POST /api/keys/{id}/test`), "Use my key" (`GET` and `PUT /api/workspaces/current/byok-preferences`), your own model server's models (`/api/marketplace/llm/own-server/...`) and Azure's deployments (`/api/models/azure/deployments`);
- the limit to chosen models (`/api/models/limit/models`, `/api/models/limit/models/remove`, `/api/models/limit/switch`);
- every model the popup lists, to read and search (`GET /api/marketplace/llm/catalog`, read the first time the card is opened).

The first two stay open. Every other card starts closed, with its state in one line, and the browser remembers which ones a person opened (PRD-315; see [Page Rules](page-rules.md)).

The section's first read is the keys, the "use my key" switches and the model policy (`GET /api/models/policy`). The side column has the models summary (`GET /api/marketplace/llm/catalog`) and "Where model calls go". Owners and admins change the workspace's part; editors and viewers read every row with who can change it.

For the operator, the section adds one closed card, "For the whole install", with a card inside it for each part below. They are the install's, so an operator who only reads this workspace still uses them:

- the three tiers, `orchestrator_llm`, `system_llm` and `embeddings` (`GET /api/system-settings/by-category`; Save sends the edited rows only, each marked `set_here`, through `POST /api/system-settings/bulk-update`; a row's Reset is `POST /api/system-settings/reset-to-defaults?category&key`);
- reranking: the switch `embeddings.rerank_enabled`, saved at once, and the Cohere key (`PUT /api/keys/platform` with `provider: "cohere"`);
- the install's provider keys (`GET /api/keys/platform-status`, `PUT /api/keys/platform`, `DELETE /api/keys/platform/{provider}`);
- the model lists (`POST /api/marketplace/llm/sync/{provider}`) and the install's Azure deployments.

The side column's "Reset the install’s model settings" resets the three categories (`POST /api/system-settings/reset-to-defaults?category=…`).

`/settings/models?model=<key>` opens the section with that model's details in view, except for a person who reads the section only. `/settings/models#model-default` scrolls to the default model, `#model-limit` to the limit and `#model-provider-<name>` to that provider's card, once they are drawn. A closed card the link names, or one around it, opens first.

## Install-wide settings

The client for `/api/system-settings` is `frontend/lib/api/system-settings.ts`. Each section that draws install rows reads them and writes only the rows a person changed, each marked `set_here` so that a value typed on a row not yet set here (even the value it shows) becomes "Set here". A secret row is saved on its own, never by a section's Save. An item sent with `set_here: true` says the person chose that value on the screen: a row not yet set here, and not locked, is then saved and marked set here even when the value equals the one it shows, so it answers `here` and wins over the environment. An item without the flag changes a row only when its value differs from the one shown.

**Where a value comes from (PRD-293 §4.6, D24).** One order for every install-wide setting: a value set here (on a screen or through Auto's settings tool, so `set_at` is not null) wins; then the environment, where the setting's register entry names an environment variable and it holds a value; then the default. A seeded row carries its default as its value, so a stored value with no `set_at` never wins over the environment. Every row answered carries `source` (`here`, `environment` or `default`) and `locked`; a row whose source is the environment shows the environment's value, never a secret's. The server reads through `setting_value` in `orchestrator/core/settings_register/resolver.py`, cached for about 30 seconds: a save or a reset applies in the process that made it at once and everywhere within the cache time, without a restart. A read that fails is logged once and remembered for 5 seconds: meanwhile the setting takes the environment's value or the default without the database being asked again. The two request limits are read from memory on every request; each API process reads their rows every 10 seconds, so a save applies to them within about 10 seconds. A setting whose entry names no environment variable keeps its read: the stored row, then the reader's own environment fallback, then the default.

**The install's lock.** With `SETTINGS_ENVIRONMENT_LOCK` on, every setting the environment sets is read-only: the environment's value applies, and a write from these routes or from Auto's settings tool, or a reset of the row, is refused with 409 and "Set by the environment. Locked for this install." A setting only the environment sets (register `changed_by` `environment`) is always locked and refused with "Set by the environment." A save that sends back the value a locked row shows changes nothing and is not refused, so a screen that sends its whole snapshot still saves its other rows. `resetSetting(category, key)` resets one row [orchestrator/api/system_settings.py](), [frontend/lib/api/system-settings.ts]().

**Reset (PRD-293 US-108, US-201).** `POST /api/system-settings/reset-to-defaults?category=` returns to its default every row of the category that has a default and is set here or off it, never a secret and never a row the environment holds (skipped). With `&key=`, it resets that one row of the category (the Reset beside "Set here"): the setting then takes the environment's value or the default; a `key` without a `category` is refused with 422, and a reset of a locked row with 409. Each row it changes loses `set_at` and `set_by` and gets one record in `audit_logs` (action `system_setting.reset`, the key, its value before and after; read in Command Center → Governance). It answers the rows it changed. `GET /api/system-settings/reset-preview?category=` (and `&key=`) lists the same rows, each with its value and its default, and changes nothing; who may reset may ask [orchestrator/api/system_settings.py]().

**Limits and Logging (PRD-293 US-202, US-203).** Limits holds the two request limits, each in requests a minute: `api_rate_limiting.requests_per_minute` (from one address) and `server_key_requests_per_minute` (for one server key). Each is a whole number, 30 or more; the server refuses less with 422, and the section shows its sentence. Logging holds the level, which reaches every API process within about a minute, and the format, `text` (the default) or `json`, which only the environment sets (`LOG_FORMAT`) and which the section shows read-only with the server's reason. A row the install's lock holds is read-only in both sections [frontend/components/settings/sections/limits/](), [frontend/components/settings/sections/logging/](). Limits' Advanced card also holds `agent_runs.input_max_chars` (PRD-274 §8-8): the longest input, in characters, `POST /api/agents/{id}/execute` takes for one run, 20,000 unless set here or by `AGENT_RUN_INPUT_MAX_CHARS`; a whole number from 1,000 to 100,000 (the server refuses others with 422, and holds an environment value to that range). A longer input is refused, never cut, with a 422 whose error has the type, message, location and context FastAPI gives a body field over its `max_length`; the published API schema shows the ceiling, 100,000, as the field's `maxLength`, not the install's cap (`orchestrator/core/agent_run_input.py`, `orchestrator/api/agent_execute.py`).

- Limits and Logging read their rows through `sections/limits/install-rows.ts` (one query per section). A row's Reset is the one-row reset route; Reset this section resets the rows set here one at a time.
- Models' operator cards, Voice's and Socials' operator cards and Blocked actions read the rows through `shell/use-system-settings.ts`, which only reads (`GET /api/system-settings/by-category`) and offers the rows by category. Each writes for itself.
- Prompts and Icons read for themselves.

What each Limits row means while nobody has set it here follows the server: the daily spend limit is no limit; the per-address limit applies only while the policy plane enforces, not while it only watches (the row says so, in the server's sentence where the row carries one); a server key's ceiling always applies, so the row shows the value in force.

## Notes

- Who may change a section is set in `frontend/lib/settings/sections.ts`. A body receives `isOperator` and `readOnly`, and draws its own read-only rows for a person who may only read: the shell disables nothing for it.
- A save made at once (a switch, a secret, a revoke) uses the parts' `useInstantSave`: it says the server's sentence for a 4xx or for a coded refusal (`{code, detail}`, at any status), the section's own words when it gave some, and a line of its own otherwise.
- Webhooks, API keys and Widget are in the Developer group, which the edition read's `developer` fact gives (hosted and Enterprise today).
- The folded Advanced card under a section is the shell's, not the section's (`shell/advanced/`): `GET /api/system-settings/by-category` when first opened, `POST /api/system-settings/bulk-update` (the edited rows, each marked `set_here`), `POST /api/system-settings/reset-to-defaults?category&key` (one row).
- The shell reads `GET /api/settings/edition` (which sections the edition has) and `GET /api/settings/attention` (the marks in the list), through `frontend/lib/settings/overview.ts`.

## Files

- `frontend/components/settings/shell/section-bodies.tsx`
- `frontend/components/settings/shell/use-system-settings.ts`
- `frontend/lib/api/system-settings.ts`
- `frontend/lib/settings/sections.ts`
- `frontend/components/settings/parts/use-instant-save.ts`
- `frontend/components/settings/sections/` (one folder per rebuilt section)
- `frontend/lib/settings/install-version.ts`
- `frontend/lib/settings/overview.ts`
- `frontend/components/settings/shell/advanced/`
