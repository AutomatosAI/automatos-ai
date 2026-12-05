# Settings Panels

This page lists what each Settings section draws and which API routes it reads and writes. The shell, the groups, the addresses and who sees what are in [Settings UI](settings-ui.md).

`frontend/components/settings/shell/section-bodies.tsx` maps each section to its component. A section rebuilt on the Settings parts lives in its own folder, `frontend/components/settings/sections/<section>/`, and exports one `<Name>Section`. `frontend/components/settings/shell/install-bodies.tsx` holds the Platform bodies not yet rebuilt that read install-wide settings, and the operator's cards "For the whole install" on Models and Voice. All calls go through `apiClient` or a hook that uses it.

## Sections

| Section | Component | API |
|---|---|---|
| Profile | `ProfileSection` (`sections/profile/`) | Local edition: `GET` and `PUT /api/profile` (only the fields that changed). Hosted edition: the sign-in provider's account panel, on hash routing, with no API call of ours. Enterprise: the session's who-am-I, read-only. Every edition: `GET /api/system/health` for the version, and the workspace from the app's workspace read. |
| Notifications | `NotificationsSection` (`sections/notifications/`) | `GET /api/notification-preferences`; `GET /api/notification-preferences/events`; `PUT /api/notification-preferences` (Save: one request for every changed event); `GET` and `PUT /api/proactive/me` (Pause suggestions, saved at once). |
| Phones & devices | `PhonesDevicesSection` (`sections/phones-devices/`) | `GET /api/v1/mobile/devices`; `DELETE` and `PATCH /api/v1/mobile/devices/{id}`; `POST /api/v1/mobile/pairing-codes`; `GET /.well-known/automatos.json` (local, enterprise); `GET` and `PUT /api/v1/mobile/push-consent` (local, enterprise). |
| Theme | `ThemeSection` (`sections/theme/`) | `GET /api/themes/installed`, `GET /api/themes/active`, `GET /api/themes/settings`; `PUT /api/themes/choice`; `POST /api/themes/installs/{id}/opt-in`. |
| Auto | `AutoSection` (`sections/auto/`) | `GET` and `PUT /api/workspaces/current/orchestrator` (Save sends only the changed fields); `POST /api/workspaces/current/orchestrator/reset` (`{path}`, one field at a time); `GET /api/marketplace/llm/catalog` (whether Auto's model takes a thinking level); `GET /api/workspaces/current/integrations` and `GET /api/channels` (the approvals list, managers); `GET` and `PUT /api/proactive/settings` (acting on its own and its limits); `GET /api/heartbeat/orchestrator/history?limit=1` and `POST /api/heartbeat/orchestrator/run` (owners and admins); `GET /api/readiness` and `POST /api/readiness/check` (What Auto depends on). |
| Models | `ModelsBody`: `ModelsTab`; for an operator, `ModelsInstallCard` beside it | See "Models" below. |
| Modules | `ModulesSection` (`sections/modules/`) | `GET /api/modules`; `POST /api/modules/{id}/on`, `/off`, `/install-request`, `/defaults/{kind}/{key}/replace`; `PUT /api/modules/{id}/package` (operator); `GET /api/modules/{id}/records`; `POST /api/modules/{id}/records-export`; `DELETE /api/modules/{id}/records` (owner). |
| Themes | `ThemesSection` (`sections/themes/`) | `GET /api/themes/installed`, `GET /api/themes/settings`, `PUT /api/themes/settings`, `POST /api/themes/import`, `PUT /api/themes/default`, `GET /api/themes/installs/{id}/compare/{packageId}`, `POST /api/themes/installs/{id}/update`, `POST /api/themes/installs/{id}/rollback`, `DELETE /api/themes/installs/{id}`. |
| Billing | `BillingSection` (`sections/billing/`) | `GET /api/v1/billing/plans`, `/summary`, `/ledger?page=&page_size=`, `/payment-method`, `/invoices`, `/invoices/{id}/pdf`; `POST /api/v1/billing/checkout`, `/plan-change/preview`, `/plan-change`, `/plan-change/cancel`, `/subscription/cancel`, `/subscription/resume`, `/payment-method/setup`, `/payment-method`. `/settings/billing#plans` opens at the plans. |
| Channels | `ChannelsSection` (`sections/channels/`), with `ChannelsHeadAction` in the head | `GET /api/channels/platforms`, `GET /api/channels`; `POST /api/channels`, `POST /api/channels/{id}/test`, `DELETE /api/channels/{id}`. |
| Credentials | `CredentialStoreSection` (`sections/credential-store/`), with `CredentialStoreHeadAction` ("Add a credential") in the head | `GET /api/credentials/` (read 100 at a time until the total), `GET /api/credentials/types`, `GET /api/credentials/types/{id}`, `GET /api/credentials/{id}` (when one is opened; its secrets are never drawn); `POST /api/credentials/`, `PUT /api/credentials/{id}`, `DELETE /api/credentials/{id}`, `POST /api/credentials/{id}/test`. `?open=new` opens the add form, `?open=<id>` opens one credential. The side column links to the workspace's audit log in Command Center › Governance (`shell/audit-log-link.tsx`). |
| Voice | `VoiceSection` (`sections/voice/`) | `GET /api/voice/live-status`; `PUT /api/workspaces/current/voice-live`. Operator: `GET /api/system-settings/by-category`, `POST /api/system-settings/bulk-update` (the switch, the agent id, a secret saved or removed on its own), `POST /api/system-settings/reset-to-defaults?category=voice`. |
| Socials | `SocialsSection` (`sections/socials/`) | `GET /api/workspaces/current`; `PUT /api/workspaces/current/socials`. Operator: `GET /api/system-settings/by-category`, `POST /api/system-settings/bulk-update` (one row), `POST /api/system-settings/reset-to-defaults?category=socials`. |
| API keys | `ApiKeysSection` (`sections/api-keys/`), with `ApiKeysHeadAction` in the head | `GET /api/api-keys`; `POST /api/api-keys` (step-up); `PATCH /api/api-keys/{id}` (allowed models, step-up); `DELETE /api/api-keys/{id}`. |
| Webhooks | `WebhooksSection` (`sections/webhooks/`) | No call of its own: it reads `webhook_url` from `GET /api/workspaces/current` through the workspace provider (sent to managers only). No writes. |
| Widget | `WidgetSection` (`sections/widget/`) | `GET /api/sites`; `PATCH /api/sites/{id}/settings`; `POST /api/sites/{id}/callback/test`; `GET /api/channels`; `GET /api/shopify/sync/status`; `POST /api/shopify/sync/products/start`; `GET /api/shopify/sync/orders/status`; `POST /api/shopify/sync/orders/start`. A workspace with one site opens it at once; `?sites=all` shows the list. |
| Prompts | `SystemPromptsTab` | `/api/admin/prompts`, `/api/admin/prompts/categories`, `/api/admin/prompts/{id}/versions`, `.../rollback`, `.../versions/{versionId}/activate`. |
| Limits | `LimitsBody`: `APIRateLimitingSettingsTab` | `/api/system-settings`, category `api_rate_limiting`. |
| Logging | `LoggingBody`: `SystemLoggingSettingsTab` | `/api/system-settings`, category `system_logging`. |
| Blocked actions | `BlockedActionsSection` (`sections/blocked-actions/`) | `GET /api/system-settings/by-category`; `POST /api/system-settings/bulk-update` (one row); `POST /api/system-settings/reset-to-defaults?category=composio`. The side column says who last saved the list and when (`set_at`, `set_by_name`). |
| Icons | `IconsSection` (`sections/icons/`) | `GET` and `PUT /api/system/config/{key}` (`active_icon_style`, `system_icon_mappings`). |
| Session mode | `SessionModeSection` (`sections/session-mode/`) | `GET /health`; `GET /api/v1/cli-hosts`; `GET` and `PUT /api/v1/cli-hosts/settings`; `POST /api/v1/cli-hosts/pairing-codes`. |
| Cloud sync | `CloudSyncSection` (`sections/cloud-sync/`) | `GET /api/marketplace/cloud-sync/status`; `POST /api/marketplace/cloud-sync`. |
| About | `AboutSection` (`sections/about/`) | `GET /api/system/health`; the page shows its `version`. |

Components in `frontend/components/settings/` unless a path is given; `sections/` is `frontend/components/settings/sections/`.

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

`use-system-settings.ts` reads `GET /api/system-settings/by-category` once per mount. It writes with `POST /api/system-settings/bulk-update` and resets with `POST /api/system-settings/reset-to-defaults`. Secret rows are never sent by a section's Save. The client for these routes is `frontend/lib/api/system-settings.ts`.

Limits, Logging and the Models install card each mount alone and read the rows for their own category. Blocked actions and the Socials section's operator card read the same rows through `use-system-settings.ts` and save or reset only their own category. Voice's operator card reads for itself (`sections/voice/use-install-voice.ts`). Prompts and Icons read for themselves.

## Notes

- Who may change a section is set in `frontend/lib/settings/sections.ts`. A body receives `isOperator` and `readOnly`. A rebuilt section (listed in `REBUILT_SECTIONS`) draws its own read-only rows; any other section is drawn inside a disabled `fieldset` for a person who may only read.
- A save made at once (a switch, a secret, a revoke) uses the parts' `useInstantSave`: it says the server's sentence for a 4xx or for a coded refusal (`{code, detail}`, at any status), the section's own words when it gave some, and a line of its own otherwise.
- Webhooks, API keys and Widget are in the Developer group, which only hosted and Enterprise editions have.

## Files

- `frontend/components/settings/shell/section-bodies.tsx`
- `frontend/components/settings/shell/install-bodies.tsx`
- `frontend/components/settings/shell/use-system-settings.ts`
- `frontend/lib/api/system-settings.ts`
- `frontend/lib/settings/sections.ts`
- `frontend/components/settings/parts/use-instant-save.ts`
- `frontend/components/settings/sections/` (one folder per rebuilt section)
- `frontend/components/settings/models/models-tab.tsx`
- `frontend/lib/settings/install-version.ts`
