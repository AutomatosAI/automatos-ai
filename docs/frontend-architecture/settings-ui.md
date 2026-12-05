# Settings UI

Settings is a page with a side menu of sections. Each section has its own address, `/settings/<section>`. This page describes the shell: which sections exist, who sees them, how addresses work and what the shell shows around a section. What each section draws and which APIs it calls is in [Settings panels](settings-panels.md).

## Layout

The shell is `SettingsPage`. It reads the person, reads the address, and draws the menu beside the open section.

| Width | What is drawn |
|---|---|
| 1280 px and wider | The menu in a fixed column on the left, the open section beside it. |
| 768 to 1279 px | The menu folds into a switcher at the top of the section, labelled "Group / Section". |
| Below 768 px | `/settings` is the menu itself. A section shows a back arrow to the menu. |

On a wider screen, `/settings` opens the first section the person has. Every person has the You group, so there is always one.

The menu lists only the sections the person has, in five groups: You, Workspace, Connections, Developer and Platform. A group with no sections for that person is left out. A section the person may read but not change shows "View only" in its row. The open section's row is marked as the current page.

Above the list is "Search settings". It matches section names only, and only sections the person has. A name that contains the whole query ranks first. After that, any word of three letters or more from the query is tried. Results are listed under "Sections". Enter opens the selected result and Esc clears the search.

The menu draws no attention marks or counts.

## Sections

| Section | Group | Address | Who sees it | Editions |
|---|---|---|---|---|
| Profile | You | `/settings/profile` | Everyone | All |
| Notifications | You | `/settings/notifications` | Everyone | All |
| Phones & devices | You | `/settings/phones-devices` | Everyone | All |
| Theme | You | `/settings/theme` | Everyone | All |
| Auto | Workspace | `/settings/auto` | Everyone reads, managers change | All |
| Models | Workspace | `/settings/models` | Everyone reads, managers change | All |
| Modules | Workspace | `/settings/modules` | Everyone reads, managers change | All |
| Themes | Workspace | `/settings/themes` | Everyone reads, managers change | All |
| Billing | Workspace | `/settings/billing` | Managers | Hosted (SaaS) |
| Channels | Connections | `/settings/channels` | Everyone reads, managers change | All |
| Credentials | Connections | `/settings/credentials` | Managers | All |
| Voice | Connections | `/settings/voice` | Everyone reads, managers change | All |
| Socials | Connections | `/settings/socials` | Everyone reads, managers change | All |
| API keys | Developer | `/settings/api-keys` | Managers | Hosted and Enterprise |
| Webhooks | Developer | `/settings/webhooks` | Managers | Hosted and Enterprise |
| Widget | Developer | `/settings/widget` | Managers | Hosted and Enterprise |
| Prompts | Platform | `/settings/prompts` | Operator | All |
| Limits | Platform | `/settings/limits` | Operator | All |
| Logging | Platform | `/settings/logging` | Operator | All |
| Blocked actions | Platform | `/settings/blocked-actions` | Operator | All |
| Icons | Platform | `/settings/icons` | Operator | All |
| Session mode | Platform | `/settings/session-mode` | Operator | Local |
| Cloud sync | Platform | `/settings/cloud-sync` | Operator | Installs that sync with Automatos Cloud, with Sync on |
| About | Platform | `/settings/about` | Operator | All |

"Managers" are a workspace's owner and admins, the roles that hold `workspace:manage`. The edition test lives in one function, `editionAllows`, in `frontend/lib/settings/sections.ts`.

Cloud sync has one more condition. The person must be an operator and a manager of the open workspace, the install must offer the hosted `cloudSync` service, and the Sync status read must say it is enabled.

## Who can read and who can change

Each section names two audiences: who may change it and who may open it.

- **Your own sections** (You group): everyone opens and changes them.
- **Managers change, everyone reads** (Auto, Models, Modules, Themes, Channels, Voice, Socials): owners and admins change. Editors and viewers open the section read-only.
- **Managers only** (Billing, Credentials and the Developer group): other roles do not see the section in the menu and cannot open it.
- **Operator only** (Platform group): the operator is a system admin of the install.

A person who may only read a section sees the line "You have read-only access." under the section head. The section's body then sits in a disabled `fieldset`. The browser disables every native control and button inside it, so switches, selects and menus cannot be used, while everything stays visible. A select or a menu opens on a pointer press, which a disabled control still receives, and draws its list outside the `fieldset`; the `fieldset` stops a press on a control inside it, so no such list opens. A `?model=` link on Models opens no model's details for a person who reads the section only.

A section that draws its own read-only rows is marked in `REBUILT_SECTIONS`, in `shell/section-bodies.tsx`. For those the shell shows the line and leaves the body enabled. A section that is not in the set goes through the disabled `fieldset`.

These sections are rebuilt on the Settings parts, each in its own folder under `frontend/components/settings/sections/`: Profile, Notifications, Phones & devices, Theme, Modules, Themes, Billing, Socials, API keys, Webhooks, Widget, Blocked actions, Icons, Session mode, Cloud sync and About. Auto, Models, Channels, Credentials, Voice, Prompts, Limits and Logging still draw their old tab inside the disabled `fieldset`. API keys is the one section with an action in its head (`ApiKeysHeadAction`).

## The card "For the whole install"

An operator sees an extra card at the bottom of Models, Modules, Voice and Socials. It is badged "For the whole install" and says: "Only the operator of this install sees this. What is set here applies to every workspace."

| On | The card holds |
|---|---|
| Models | The system models and embeddings rows, then the install's provider keys. |
| Modules | Add a module: a module package reaches every workspace. |
| Voice | The install's voice arming settings. |
| Socials | The install's Socials switch, saved at once, and a reset of the category that lists every row it changes. |

Each card reads its rows from `/api/system-settings/by-category`. On Models a save sends the category's non-secret rows and a reset returns the category to its defaults; the page draws that card (`SectionInstallCard`, `shell/install-bodies.tsx`), always outside the read-only `fieldset`. Voice, Socials and Modules draw their own card inside the rebuilt section: on Voice the switch is saved at once, the agent id with the section's Save and each secret on its own; on Socials the switch sends its one row. A card is drawn only when the person is the operator. What the operator may do follows from being the operator, so an operator who is an editor or a viewer in the open workspace reads the workspace part and still changes Models' and Voice's card. Other people see the workspace part of the section alone.

## Credentials and the audit log

Settings has no audit log of its own. The Credentials section ends with a link to the workspace's audit log in Command Center › Governance (`shell/audit-log-link.tsx`).

## Addresses

- `/settings/<section>` opens that section if the person has it.
- An unknown section, a section the person does not have, or a deeper path is replaced with `/settings`. It never reaches a 404 page. The route is one catch-all, `app/settings/[...section]/page.tsx`, so these addresses reach the shell and it replaces them.
- The replace is `router.replace`, so Back does not return to the old address.
- Nothing is judged until the person is known: the workspace, the system role and, for an operator who manages the open workspace, whether the install syncs with Automatos Cloud (on the enterprise edition, the answer of `GET /api/hosted-services`) and then the Sync status. Until then the page shows "Loading settings…". A read that fails ends the wait, with Cloud sync off.
- A hash in the address (`#model-limit`, `#model-provider-<name>`) is scrolled to once the section has mounted: at once if its target is drawn, or as soon as it appears (`shell/use-scroll-to-hash.ts`).

### Old `?tab=` links

An old `/settings?tab=<name>` link is replaced with its section's address. Every other query parameter and the hash are kept, so a link such as `?tab=models&model=<key>#model-limit` arrives as `/settings/models?model=<key>#model-limit`.

| Old tab | Goes to |
|---|---|
| `profile`, `notifications`, `phones-devices`, `voice`, `socials`, `modules`, `models`, `billing`, `credentials`, `channels`, `webhooks`, `api-keys`, `session-mode` | The section of the same name |
| `orchestrator` | Auto |
| `model-keys` | Models |
| `automatos-cloud` | Cloud sync |
| `widget-sdk` | Widget |
| `appearance` | Themes for a manager, Theme for anyone else |
| `system-settings` | The first Platform section the person has |
| A section's own name | That section |
| Anything else | `/settings` |

When the person is known and does not have the target section, the link goes to `/settings` instead.

## Auto's thinking level

In Settings → Auto (PRD-293 US-205): Off, Low, Medium or High, Off by default for every workspace. The dial asks the model catalogue about Auto's model; the answer carries `takes_thinking_level`, decided on the server by the rule the call itself follows (`reasoning_request.level_reaches`): OpenRouter, OpenAI, Azure and your own model server for a model the catalogue marks as reasoning, Anthropic and Bedrock for such a Claude model, no other provider. The dial is open only once that answer says yes. While the answer is read it is locked; when the read fails it is locked, says so, and offers Retry; when the model's provider takes no level it is locked with "This model's provider does not take a thinking level."; with no model chosen it is locked with "Choose a model first. The thinking level depends on the model." A locked dial shows Off. Both saves send Off only when the answer says the model takes no level, so a stored level never switches itself on with a later model; while the answer is unknown (being read, its read failed, or no model chosen) they send no level and the stored one stays as it is.

The level applies to Auto only: activation puts it on Auto's model call (off the event loop), and `core/llm/reasoning_request.py` sends it in each provider's request shape. Setting a level enlarges Auto's output budget only where the level is sent: on Anthropic and Bedrock a fixed thinking budget is added on top (it is taken from inside `max_tokens`), elsewhere the reasoning allowance; on Anthropic it never exceeds what the SDK accepts for a call that is not streamed. A provider that refuses the level is asked once more as the request would be with the level off (the saved budget), and the refusal is remembered for a few minutes. Spoken turns (the quick ask, Auto Live) answer with the level Off, always, on the spoken model's own budget; a failover model, or a model a request names, has its budget derived again for that model [frontend/components/settings/orchestrator-settings-config.ts](), [orchestrator/core/llm/reasoning_request.py](), [orchestrator/consumers/chatbot/spoken_model.py]().

The read of Auto's settings, `GET /api/workspaces/current/orchestrator`, answers the values with their defaults filled in and, beside them: `defaults` (each setting's value when nothing is stored, in the values' shape; `defaults.llm` is the install's default model with the model settings' defaults, or null when it could not be read), `stored` (the path of each setting a value is stored for, such as `heartbeat.interval_minutes` or `llm.temperature`; a value equal to its default is still stored), `reset_paths` (the settings Reset can take back) and `weekly_review` (`{ last_at, href }` of the last weekly review, both null before the first; null when it could not be read; `href` opens it in Deliverables). `POST /api/workspaces/current/orchestrator/reset` with `{ path }` removes the stored value, so the default applies again, and answers the read; owners and admins only, as a save; a path not in `reset_paths` is refused with 400. The typed client is `frontend/lib/settings/auto-settings.ts` [orchestrator/services/auto_settings_values.py](), [orchestrator/services/harness_last_review.py]().

## Leaving with unsaved changes

The shared parts in `frontend/components/shared/page/draft/` hold the leave question: "Leave with unsaved changes?" with Save, Discard and Stay. Focus starts on Save and Esc means Stay. It asks once, for in-app links, moves made from code and the browser's Back button. The browser asks for itself when the tab is closed or reloaded.

A rebuilt section is drawn in the section frame (`frontend/components/settings/parts/section-frame.tsx`), which mounts the guard for that section: leaving the section, or Settings, with an unsaved change asks. A change of query or hash within the same section does not ask. A section still drawn by its old tab registers no draft, so it does not ask.

## What a failed load shows

- The shell shows "Loading settings…" until the person is known.
- Limits, Logging and the "For the whole install" cards on Models and Voice read `/api/system-settings/by-category`. While it loads they show "Loading system settings...". If it fails they show a destructive alert with the error message and a Retry button, never an empty form. A toast also reports the failure.
- Channels shows its own failed card with Retry.
- A rebuilt section shows the frame's loading shape, and on a failed first read the frame's failed card with Retry: no form and no Save bar are drawn, so a failed load is never saved over real settings.
- Every other section handles its own loading and failure inside its body.

## Files

- `frontend/app/settings/page.tsx`
- `frontend/app/settings/[...section]/page.tsx`
- `frontend/lib/settings/sections.ts`
- `frontend/components/settings/shell/settings-page.tsx`
- `frontend/components/settings/shell/settings-nav.tsx`
- `frontend/components/settings/shell/section-list.tsx`
- `frontend/components/settings/shell/section-switcher.tsx`
- `frontend/components/settings/shell/section-view.tsx`
- `frontend/components/settings/shell/section-bodies.tsx`
- `frontend/components/settings/shell/install-bodies.tsx`
- `frontend/components/settings/shell/audit-log-link.tsx`
- `frontend/components/settings/shell/use-scroll-to-hash.ts`
- `frontend/components/settings/shell/settings-search.ts`
- `frontend/components/settings/shell/use-settings-address.ts`
- `frontend/components/settings/shell/use-settings-person.ts`
- `frontend/components/settings/shell/use-system-settings.ts`
- `frontend/components/settings/shell/settings-copy.ts`
- `frontend/components/settings/parts/section-frame.tsx`
- `frontend/components/settings/parts/section-read.ts`
- `frontend/components/settings/sections/` (one folder per rebuilt section)
- `frontend/components/shared/page/manager-rule.ts`
- `frontend/components/shared/page/read-only-line.tsx`
- `frontend/components/shared/page/section-head.tsx`
- `frontend/components/shared/page/draft/leave-guard.tsx`
