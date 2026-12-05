# Settings Panels

This page lists what each Settings section draws and which API routes it reads and writes. The shell, the groups, the addresses and who sees what are in [Settings UI](settings-ui.md).

`frontend/components/settings/shell/section-bodies.tsx` maps each section to its component. `frontend/components/settings/shell/install-bodies.tsx` holds the Platform bodies that read install-wide settings and the operator's cards "For the whole install". All calls go through `apiClient` or a hook that uses it.

## Sections

| Section | Component | API |
|---|---|---|
| Profile | `ProfileSection` (`frontend/app/settings/profile/profile-section.tsx`) | Local edition: `GET` and `PUT /api/profile`. Hosted edition: the Clerk profile. Enterprise: the organisation-managed profile, read-only. |
| Notifications | `NotificationsSettingsTab` | `GET /api/notification-preferences` and `/api/notification-preferences/events`. Auto's "Pause suggestions" switch on this tab uses `/api/proactive/me`. |
| Phones & devices | `PhonesDevicesTab` | `/api/v1/mobile/devices` (list, revoke, push on or off), `/api/v1/mobile/pairing-codes`, `/api/v1/mobile/pair`, `/api/v1/mobile/push-consent`. |
| Theme | `ThemeBody`, which mounts `InstalledList` with changing turned off | `GET /api/themes/installed`, `GET /api/themes/active`, `PUT /api/themes/choice`. |
| Auto | `AutoBody`: `WhatAutoDependsOn`, `ProactiveAutoSection`, `SystemLLMSettingsTab` | Readiness: `GET /api/readiness`. Proactive Auto: `/api/proactive/settings` and `/api/proactive/me`. Auto's model and heartbeat: `/api/workspaces/current/orchestrator`, `/api/heartbeat/orchestrator/history`, `/api/heartbeat/orchestrator/run`, `/api/workspaces/current/integrations`, `/api/channels`. |
| Models | `ModelsBody`: `ModelsTab`; for an operator, `ModelsInstallCard` beside it | See "Models" below. |
| Modules | `ModulesTab`; for an operator, `ModulesInstallCard` beside it (Add a module) | `GET /api/modules`, `/api/modules/{id}/on`, `/api/modules/{id}/off`, `/api/modules/{id}/install-request`, `PUT /api/modules/{id}/package` (operator, from the install card), `/api/modules/{id}/records` and `records-export` for a module's data. |
| Themes | `AppearanceTab` | `/api/themes/installed`, `/api/themes/settings`, `/api/themes/import`, `/api/themes/default`, `/api/themes/installs/{id}` with `opt-in`, `update`, `rollback` and `compare/{packageId}`. |
| Billing | `BillingTab` | `/api/v1/billing/summary`, `/plans`, `/checkout`, `/payment-method`, `/ledger`, `/plan-change/preview`. |
| Channels | `ChannelsSettingsTab` | `GET /api/channels/platforms`, `/api/channels`. |
| Credentials | `CredentialsBody`: `CredentialsTab`, then a link to the workspace's audit log in Command Center › Governance (`shell/audit-log-link.tsx`) | `/api/credentials/` and `/api/credentials/{id}` (with `/test`), `/api/credentials/types`, `/api/credentials/stats`. |
| Voice | `WorkspaceVoiceLiveCard`; for an operator, `VoiceInstallCard` beside it | `PUT /api/workspaces/current/voice-live`. The install card uses `/api/system-settings`. |
| Socials | `WorkspaceSocialsCard`; for an operator, `SocialsInstallCard` beside it | `PUT /api/workspaces/current/socials`. The install card uses `/api/system-settings`. |
| API keys | `ApiKeyManager` | `/api/api-keys` (list, create) and `/api/api-keys/{id}` (edit models, revoke). |
| Webhooks | `WebhooksSettingsTab` | No call of its own. It shows the workspace's webhook address from the workspace record, to managers only. |
| Widget | `WidgetSdkTab` | `GET /api/sites`, plus the callback, cart-idle, Shopify and sync panels of `components/sites`. |
| Prompts | `SystemPromptsTab` | `/api/admin/prompts`, `/api/admin/prompts/categories`, `/api/admin/prompts/{id}/versions`, `.../rollback`, `.../versions/{versionId}/activate`. |
| Limits | `LimitsBody`: `APIRateLimitingSettingsTab` | `/api/system-settings`, category `api_rate_limiting`. |
| Logging | `LoggingBody`: `SystemLoggingSettingsTab` | `/api/system-settings`, category `system_logging`. |
| Blocked actions | `BlockedActionsBody`: `ComposioDenyListTab` | `/api/system-settings`, category `composio`. |
| Icons | `SystemIconsSettingsTab` | `GET` and `PUT /api/system/config/{key}` (`active_icon_style`, `system_icon_mappings`). |
| Session mode | `SessionModeTab` | `GET /api/v1/cli-hosts`, `GET` and `PUT /api/v1/cli-hosts/settings`, `/api/v1/cli-hosts/pairing-codes`. |
| Cloud sync | `AutomatosCloudPanel` | `GET /api/marketplace/cloud-sync/status`, `POST /api/marketplace/cloud-sync`. |
| About | `AboutBody`: `InstallVersion` | `GET /api/system/health`; the page shows its `version`. |

Components in `frontend/components/settings/` unless a path is given.

## Models

`ModelsTab` stacks these parts:

- the header and summary, from the model catalogue (`GET /api/marketplace/llm/catalog`) and the catalogue sync (`/api/marketplace/llm/sync`);
- "Agents that cannot run" (`/api/models/agents/cannot-run`, `/api/models/agents/move`);
- the default model card (`/api/models/platform-default`, `/api/workspaces/current/orchestrator`);
- provider keys (`/api/keys`, `/api/keys/platform-status`, `/api/workspaces/current/byok-preferences`), Azure deployments (`/api/models/azure/deployments`) and your own model server (`/api/marketplace/llm/own-server/...`);
- the model limit (`/api/models/limit/models`, `/api/models/limit/models/remove`, `/api/models/limit/switch`);
- the list of all models.

`/settings/models?model=<key>` opens the section with that model's details in view, except for a person who reads the section only. `/settings/models#model-limit` scrolls to the limit and `#model-provider-<name>` to that provider's block, once they are drawn.

For an operator, `ModelsInstallCard` adds "For the whole install", drawn outside the section's read-only part: the `system_llm` and `embeddings` rows (`LLMModelsSettingsTab`) and the install's provider keys (`BackendAPIKeysSettingsTab`, which uses `/api/keys/platform` and `/api/keys/platform-status`).

## Install-wide settings

`use-system-settings.ts` reads `GET /api/system-settings/by-category` once per mount. It writes with `POST /api/system-settings/bulk-update` and resets with `POST /api/system-settings/reset-to-defaults`. Secret rows are never sent by a section's Save. An item sent with `set_here: true` says the person chose that value on the screen: a row not yet set here, and not locked, is then saved and marked set here even when the value equals the one it shows, so it answers `here` and wins over the environment. An item without the flag changes a row only when its value differs from the one shown, so a section that sends back every row marks nothing as set here. The client for these routes is `frontend/lib/api/system-settings.ts`.

**Where a value comes from (PRD-293 §4.6, D24).** One order for every install-wide setting: a value set here (on a screen or through Auto's settings tool, so `set_at` is not null) wins; then the environment, where the setting's register entry names an environment variable and it holds a value; then the default. A seeded row carries its default as its value, so a stored value with no `set_at` never wins over the environment. Every row answered carries `source` (`here`, `environment` or `default`) and `locked`; a row whose source is the environment shows the environment's value, never a secret's. The server reads through `setting_value` in `orchestrator/core/settings_register/resolver.py`, cached for about 30 seconds: a save or a reset applies in the process that made it at once and everywhere within the cache time, without a restart. A read that fails is logged once and remembered for 5 seconds: meanwhile the setting takes the environment's value or the default without the database being asked again. The two request limits are read from memory on every request; each API process reads their rows every 10 seconds, so a save applies to them within about 10 seconds. A setting whose entry names no environment variable keeps its read: the stored row, then the reader's own environment fallback, then the default.

**The install's lock.** With `SETTINGS_ENVIRONMENT_LOCK` on, every setting the environment sets is read-only: the environment's value applies, and a write from these routes or from Auto's settings tool, or a reset of the row, is refused with 409 and "Set by the environment. Locked for this install." A setting only the environment sets (register `changed_by` `environment`) is always locked and refused with "Set by the environment." A save that sends back the value a locked row shows changes nothing and is not refused, so a screen that sends its whole snapshot still saves its other rows. `resetSetting(category, key)` resets one row [orchestrator/api/system_settings.py](), [frontend/lib/api/system-settings.ts]().

**Reset (PRD-293 US-108, US-201).** `POST /api/system-settings/reset-to-defaults?category=` returns to its default every row of the category that has a default and is set here or off it, never a secret and never a row the environment holds (skipped). With `&key=`, it resets that one row of the category (the Reset beside "Set here"): the setting then takes the environment's value or the default; a `key` without a `category` is refused with 422, and a reset of a locked row with 409. Each row it changes loses `set_at` and `set_by` and gets one record in `audit_logs` (action `system_setting.reset`, the key, its value before and after; read in Command Center → Governance). It answers the rows it changed. `GET /api/system-settings/reset-preview?category=` (and `&key=`) lists the same rows, each with its value and its default, and changes nothing; who may reset may ask [orchestrator/api/system_settings.py]().

**Limits and Logging (PRD-293 US-202, US-203).** Limits holds the two request limits, each in requests a minute: `api_rate_limiting.requests_per_minute` (from one address) and `server_key_requests_per_minute` (for one server key). Each is a whole number, 30 or more; the server refuses less with 422, and the section shows its sentence. Logging holds the level, which reaches every API process within about a minute, and the format, `text` (the default) or `json`, which only the environment sets (`LOG_FORMAT`) and which the section shows read-only with the server's reason. A row the install's lock holds is read-only in both sections [frontend/components/settings/APIRateLimitingSettingsTab.tsx](), [frontend/components/settings/SystemLoggingSettingsTab.tsx]().

Limits, Logging, Blocked actions and the install cards on Models, Voice and Socials each mount alone and read the rows for their own category. Prompts and Icons read for themselves.

## Notes

- Who may change a section is set in `frontend/lib/settings/sections.ts`. A body receives `isOperator` and `readOnly`. A person who may only read gets the body inside a disabled `fieldset`.
- Webhooks, API keys and Widget are in the Developer group, which only hosted and Enterprise editions have.

## Files

- `frontend/components/settings/shell/section-bodies.tsx`
- `frontend/components/settings/shell/install-bodies.tsx`
- `frontend/components/settings/shell/use-system-settings.ts`
- `frontend/lib/api/system-settings.ts`
- `frontend/lib/settings/sections.ts`
- `frontend/components/settings/models/models-tab.tsx`
- `frontend/components/settings/use-orchestrator-settings.ts`
- `frontend/app/settings/profile/profile-section.tsx`
