# Settings UI

Settings is a page with a list of sections beside the open one. Each section has its own address, `/settings/<section>`. This page describes the shell: which sections exist, who sees them, how addresses work and what the shell draws around a section. What each section draws and which routes it calls is in [Settings panels](settings-panels.md).

## Layout

The shell is `SettingsPage`. It reads the person, reads the address, and draws the list beside the open section.

| Width | What is drawn |
|---|---|
| 1280 px and wider | The list in a fixed column on the left, the open section beside it. |
| 768 to 1279 px | The list folds into a switcher at the top of the section, labelled "Group / Section". |
| Below 768 px | `/settings` is the list itself. A section shows a back arrow to the list. |

On a wider screen, `/settings` opens the first section the person has. Every person has the You group, so there is always one.

The list shows only the sections the person has, in five groups: **You**, **Workspace**, **Connections**, **Developer** and **Platform**. A group with no section for that person is left out. A section the person may read but not change shows "View only" in its row. The open section's row is marked as the current page.

### Attention marks

A section that holds something relied on that cannot work gets a mark beside its name: a small red dot and the server's short word, such as "No key" or "Not connected". The server's sentence is the mark's title, and the row's description for a screen reader. The marks come from `GET /api/settings/attention`, read once per workspace and used again for 30 seconds; the server leaves out every section the person may not see. A failed read draws no marks and changes nothing else (`shell/use-settings-attention.ts`, `shell/attention-mark.tsx`).

### Search

"Search settings" sits above the list. It searches two kinds of entry, both built from the sections the person has: sections by name, and settings by their label (the register in `shell/settings-register.ts`). Results are listed under "Sections" and "Settings". A label that contains the whole query ranks first; after that, any word of three letters or more from the query is tried, so "rate limit" finds Limits. After that, a section is found by the other words people look for it by (`words` in `lib/settings/sections.ts`): "theme" finds both Appearance pages, "invoices" finds Billing. The app's own search (⌘K) lists the same entries, built by the same functions. Enter opens the selected result and Esc clears the search. A setting's result opens its section with that row in view; a row in the Advanced card opens the card (`shell/settings-search.ts`).

## Sections

| Section | Group | Address | Who sees it | Edition fact |
|---|---|---|---|---|
| Profile | You | `/settings/profile` | Everyone | All |
| Notifications | You | `/settings/notifications` | Everyone | All |
| Phones & devices | You | `/settings/phones-devices` | Everyone | All |
| Appearance | You | `/settings/appearance` | Everyone | All |
| Auto | Workspace | `/settings/auto` | Everyone reads, managers change | All |
| Models | Workspace | `/settings/models` | Everyone reads, managers change | All |
| Modules | Workspace | `/settings/modules` | Everyone reads, managers change | All |
| Appearance | Workspace | `/settings/workspace-appearance` | Everyone reads, managers change | All |
| Limits | Workspace | `/settings/limits` | Everyone reads, managers change | All |
| Billing | Workspace | `/settings/billing` | Managers | `billing` |
| Channels | Connections | `/settings/channels` | Everyone reads, managers change | All |
| Credentials | Connections | `/settings/credentials` | Managers | All |
| Voice | Connections | `/settings/voice` | Everyone reads, managers change | All |
| Socials | Connections | `/settings/socials` | Everyone reads, managers change | All |
| API keys | Developer | `/settings/api-keys` | Managers | `developer` |
| Webhooks | Developer | `/settings/webhooks` | Managers | `developer` |
| Widget | Developer | `/settings/widget` | Managers | `developer` |
| Prompts | Platform | `/settings/prompts` | Operator | All |
| Logging | Platform | `/settings/logging` | Operator | All |
| Blocked actions | Platform | `/settings/blocked-actions` | Operator | All |
| Icons | Platform | `/settings/icons` | Operator | All |
| Session mode | Platform | `/settings/session-mode` | Operator | `session_mode` |
| Cloud sync | Platform | `/settings/cloud-sync` | Operator who manages the open workspace | `cloud_sync`, and the Sync is on |
| About | Platform | `/settings/about` | Operator | All |

"Managers" are a workspace's owner and admins, the roles that hold `workspace:manage`. The operator is a system admin of the install; on the local edition every person is the operator. The list of sections, their groups and their audiences is one file, `frontend/lib/settings/sections.ts`.

### The two Appearance pages

How Automatos looks is on two pages, both called Appearance (PRD-315 8.3):

| Group | What it holds | Files |
|---|---|---|
| You | **Your theme** (a choice among the installed themes) and **Your look** (Studio's colours, fonts, shape and density for this person). Under an installed theme, a link to *Make it yours* (`/looks`) stands in place of the look. | `sections/appearance/appearance-section.tsx` |
| Workspace | **Themes in this workspace**, **Add a theme**, **Theme settings** and **Pinned versions**, then the **Workspace look** every member starts from, with its locks. | `sections/appearance/workspace-appearance-section.tsx` |

Each is one page of closed cards that come back as they were left. The theme part and the look part read for themselves, so one that failed shows its own Retry and leaves the other in use (`parts/part-state.tsx`). A change to a theme is stored at once; the page's one Save is the look's.

### Edition gates

What an edition offers comes from the server, never from a test of the build in the browser: `GET /api/settings/edition` answers `billing`, `session_mode`, `cloud_sync`, `developer`, `multi_person` and `profile_editable` (`lib/settings/overview.ts`). Each gated section follows one of those facts, in one function, `editionAllows`. Today that gives Billing on the hosted edition, Webhooks and Widget on the hosted and enterprise editions, API keys on every edition (PRD-293 D37), and Session mode on the local edition. Cloud sync needs both the edition's `cloud_sync` and the Sync status saying the Sync is on.

The edition read is made once and kept for the page's life. Until it answers, the page shows "Loading settings…". If it fails, the page shows "Settings did not load" with Retry in place of the list and the section, so a list is never drawn from a guess (`shell/settings-edition-gate.tsx`). The edition route asks for a member of the open workspace, so it waits on the workspace's read: when the workspace's first read fails, the same card says the workspace could not be read, and Retry reads the workspace again.

## Who can read and who can change

Each section names who may change it and who may open it.

- **Your own sections** (You group): everyone opens and changes them.
- **Managers change, everyone reads** (Auto, Models, Modules, the workspace's Appearance, Limits, Channels, Voice, Socials): owners and admins change them. Editors and viewers open them read-only.
- **Managers only** (Billing, Credentials and the Developer group): other roles do not see them in the list and cannot open them.
- **Operator only** (Platform group).

A person who may only read a section sees "You have read-only access." under the section head. Every section is drawn on the Settings parts, each in its own folder under `frontend/components/settings/sections/`, and draws its own rows read-only: each row shows its value as text and who can change it, and the section draws no Save bar. Cards a reader may open stay openable, so a reader can read what is inside them.

Channels, Credentials and API keys each have one action in the section head ("Connect a channel", "Add a credential", "Create API key").

## The cards "For the whole install"

An operator sees cards badged "For the whole install" inside Models, Modules, Limits, Phones & devices, Voice and Socials. What is set there applies to every workspace. They are the install's, not the workspace's, so an operator who only reads the open workspace still uses them.

| On | The cards hold |
|---|---|
| Models | The three tiers (the platform default for Auto, the system model, embeddings), reranking and its Cohere key, the install's provider keys, the model lists, and the install's Azure deployments. |
| Modules | Add a module: a module package reaches every workspace. |
| Phones & devices | Whether a phone asks before it receives push (local and enterprise). |
| Voice | Auto Live on this install, the agent id and the voice keys. |
| Socials | The install's Socials switch, and a reset of the category that lists every row it changes. |

Every install row says where its value comes from ("Default", "Set here" or "Set by the environment") with Reset on "Set here". A row the environment holds is locked with that reason.

## The Advanced card

Under a section whose rows the register marks advanced (today Auto, Models, Limits and Socials), the shell draws a folded "Advanced" card: the live keys a person rarely changes, such as Socials' list of posting actions. Only the operator gets it; an operator who does not manage the open workspace sees its rows read-only. It reads nothing until it is first opened, and it opens itself when the address names one of its rows (a search result). It has its own Save bar and leave question: Save sends the edited rows only; Reset, and a secret's save or removal, happen at once. A failed read shows the failed card with Retry inside the card only (`shell/advanced/`).

## Credentials and the audit log

Settings has no audit log of its own. The Credentials section links to the workspace's audit log in Command Center › Governance (`shell/audit-log-link.tsx`).

## Addresses

- `/settings/<section>` opens that section if the person has it.
- An unknown section, a section the person does not have, or a deeper path is replaced with `/settings`. It never reaches a 404 page. The route is one catch-all, `app/settings/[...section]/page.tsx`, so these addresses reach the shell and it replaces them.
- The replace is `router.replace`, so Back does not return to the old address.
- Nothing is judged until the person is known: the workspace, the system role, the edition read and, for an operator who manages the open workspace on an edition that calls the Sync, the Sync status. Until then the page shows "Loading settings…". A failed Sync status read ends the wait, with Cloud sync off. Only the workspace's first read is waited on: when a save makes the page read the workspace again, the page stays as it is, so what a person has typed elsewhere on it is kept.
- A section opens an item in place under its own address: `?open=<id>` on Channels and Credentials (`?open=new` adds a credential), `?prompt=<slug>` and `&run=<id>` on Prompts, `?model=<key>` on Models (not for a person who reads the section only). Widget opens a workspace's only site at once; `?sites=all` shows the list.
- A hash in the address (`#plans`, `#model-limit`, `#model-provider-<name>`, a setting's row) is scrolled to once the section has mounted: at once if its target is drawn, or as soon as it appears (`shell/use-scroll-to-hash.ts`). A search result opened on the section a person is already on does the same: the result says which hash it goes to (`shell/use-address-hash.ts`), the Advanced card opens when the hash names one of its rows, and the row is scrolled to.

### Old `?tab=` links

An old `/settings?tab=<name>` link is replaced with its section's address. Every other query parameter and the hash are kept, so `?tab=models&model=<key>#model-limit` arrives as `/settings/models?model=<key>#model-limit`.

| Old tab | Goes to |
|---|---|
| `profile`, `notifications`, `phones-devices`, `voice`, `socials`, `modules`, `models`, `billing`, `credentials`, `channels`, `webhooks`, `api-keys`, `session-mode` | The section of the same name |
| `orchestrator` | Auto |
| `model-keys` | Models |
| `automatos-cloud` | Cloud sync |
| `widget-sdk` | Widget |
| `appearance` | The workspace's Appearance for a manager, the person's own for anyone else |
| `theme`, `look`, `themes`, `workspace-look` | The card it is now, as below |
| `system-settings` | The first Platform section the person has |
| A section's own name | That section |
| Anything else | `/settings` |

When the person is known and does not have the target section, the link goes to `/settings` instead.

### Sections that moved

The two Appearance pages took in four sections. Their old addresses are replaced with the card that has their place, keeping every query parameter, and the hash when the address had one (`MOVED_SECTIONS`, `lib/settings/sections.ts`).

| Old address | Goes to |
|---|---|
| `/settings/theme` | `/settings/appearance#theme` |
| `/settings/look` | `/settings/appearance#look` |
| `/settings/themes` | `/settings/workspace-appearance#themes` |
| `/settings/workspace-look` | `/settings/workspace-appearance#look` |

## Auto's thinking level

In Settings → Auto (PRD-293 US-205): Off, Low, Medium or High, Off by default for every workspace. The dial asks the model catalogue about Auto's model; the answer carries `takes_thinking_level`, decided on the server by the rule the call itself follows (`reasoning_request.level_reaches`): OpenRouter, OpenAI, Azure and your own model server for a model the catalogue marks as reasoning, Anthropic and Bedrock for such a Claude model, no other provider. The dial is open only once that answer says yes. While the answer is read it is locked; when the read fails it is locked, says so, and offers Retry; when the model's provider takes no level it is locked with "This model's provider does not take a thinking level."; with no model chosen it is locked with "Choose a model first. The thinking level depends on the model." A locked dial shows Off. Both saves send Off only when the answer says the model takes no level, so a stored level never switches itself on with a later model; while the answer is unknown (being read, its read failed, or no model chosen) they send no level and the stored one stays as it is.

The level applies to Auto only: activation puts it on Auto's model call (off the event loop), and `core/llm/reasoning_request.py` sends it in each provider's request shape. Setting a level enlarges Auto's output budget only where the level is sent: on Anthropic and Bedrock a fixed thinking budget is added on top (it is taken from inside `max_tokens`), elsewhere the reasoning allowance; on Anthropic it never exceeds what the SDK accepts for a call that is not streamed. A provider that refuses the level is asked once more as the request would be with the level off (the saved budget), and the refusal is remembered for a few minutes. Spoken turns (the quick ask, Auto Live) answer with the level Off, always, on the spoken model's own budget; a failover model, or a model a request names, has its budget derived again for that model [frontend/components/settings/orchestrator-settings-config.ts](), [frontend/components/settings/sections/auto/thinking-card.tsx](), [orchestrator/core/llm/reasoning_request.py](), [orchestrator/consumers/chatbot/spoken_model.py]().

The read of Auto's settings, `GET /api/workspaces/current/orchestrator`, answers the values with their defaults filled in and, beside them: `defaults` (each setting's value when nothing is stored, in the values' shape; `defaults.llm` is the install's default model with the model settings' defaults, or null when it could not be read), `stored` (the path of each setting a value is stored for, such as `heartbeat.interval_minutes` or `llm.temperature`; a value equal to its default is still stored), `reset_paths` (the settings Reset can take back) and `weekly_review` (`{ last_at, href }` of the last weekly review, both null before the first; null when it could not be read; `href` opens it in Deliverables). `POST /api/workspaces/current/orchestrator/reset` with `{ path }` removes the stored value, so the default applies again, and answers the read; owners and admins only, as a save; a path not in `reset_paths` is refused with 400. The typed client is `frontend/lib/settings/auto-settings.ts` [orchestrator/services/auto_settings_values.py](), [orchestrator/services/harness_last_review.py]().

Under Auto's model, "Model for dashboards" (PRD-300): "Same as Auto" by default, or a model chosen with the same field and list as Auto's model. The read carries it as `dashboards_model` (`{provider, model_id}` or null; `defaults.dashboards_model` is null); once one is saved `stored` names `dashboards_model.provider` and `dashboards_model.model_id`, both are in `reset_paths`, and a reset of either takes it back to "Same as Auto". A save sends the pair, held to the checks a save of Auto's model runs, or null. What is asked on the Dashboards page by an owner or admin runs on it; each call is charged on the model that answers [orchestrator/services/dashboards_model_setting.py](), [frontend/components/settings/sections/auto/dashboards-model-row.tsx]().

## Leaving with unsaved changes

Every section is drawn in the section frame (`frontend/components/settings/parts/section-frame.tsx`), which holds the section's draft, its one Save bar and its leave question. The question is the shared one in `frontend/components/shared/page/draft/`: "Leave with unsaved changes?", naming the section and the cards that hold unsaved changes, with Save, Discard and Stay. Focus starts on Save and Esc means Stay. It asks once, for in-app links, moves made from code and the browser's Back button; the browser asks for itself when the tab is closed or reloaded. Save saves every card and then goes; a Save the server refuses keeps the changes and stays. A move within the same section (a query parameter, a hash, an item opened in place) does not ask.

The inputs stay usable while a save is out. When the save lands, a section clears only what it sent, as it was sent: what the person typed since stays, and stays unsaved (`frontend/components/settings/parts/edits-since-save.ts`).

A page asks one question however many drafts it holds (`frontend/components/shared/page/draft/leave-scope.tsx`). The Advanced card has its own draft and Save bar; with unsaved changes in both the section and its Advanced card, the one question names every area: Save saves each draft and leaves only when all of them saved, Discard puts every one back, Stay keeps them all.

Three moves that stay on one address still ask:

- On Prompts, an open prompt with unsaved text: the list, another prompt and Back all ask. A test run of the same prompt does not.
- At `/settings`, where Profile is drawn without its own address: a click on the highlighted Profile row asks like any other link.
- At `/settings` on a window narrowed to a phone's width: a section with something unsaved stays drawn in place of the list.

## What a failed load shows

- Until the person is known the page shows "Loading settings…"; a failed first read of the workspace, or a failed edition read, shows "Settings did not load", saying which, with Retry.
- While a section's first read is out, the frame shows the section's loading shape. When it fails, the frame shows "<Section> did not load" and "Nothing was changed.", then the section's own sentence (some sections give the server's sentence meant for the person, such as a refusal), with one Retry button. No form and no Save bar are drawn, so a failed load is never saved over real settings.
- Where a section's install cards read separately (Models), a failed install read shows its failure and Retry in those cards only; the workspace's cards stay.
- A read made again after a save can fail too. Blocked actions then says the list could not be read again and refuses a save until it has been, so a stale list is never saved over the guardrail. A prompt's saved draft stays on screen until the versions read has it, and a failed re-read offers Retry.
- A failed attention read draws no marks.

## Files

- `frontend/app/settings/page.tsx`
- `frontend/app/settings/[...section]/page.tsx`
- `frontend/lib/settings/sections.ts`
- `frontend/lib/settings/overview.ts`
- `frontend/components/settings/shell/settings-page.tsx`
- `frontend/components/settings/shell/settings-nav.tsx`
- `frontend/components/settings/shell/section-list.tsx`
- `frontend/components/settings/shell/section-switcher.tsx`
- `frontend/components/settings/shell/section-view.tsx`
- `frontend/components/settings/shell/section-bodies.tsx`
- `frontend/components/settings/shell/settings-edition-gate.tsx`
- `frontend/components/settings/shell/use-settings-edition.ts`
- `frontend/components/settings/shell/use-settings-attention.ts`
- `frontend/components/settings/shell/attention-mark.tsx`
- `frontend/components/settings/shell/settings-search.ts`
- `frontend/components/settings/shell/settings-register.ts`
- `frontend/components/settings/shell/advanced/advanced-card.tsx`
- `frontend/components/settings/shell/audit-log-link.tsx`
- `frontend/components/settings/shell/use-scroll-to-hash.ts`
- `frontend/components/settings/shell/use-address-hash.ts`
- `frontend/components/settings/shell/use-settings-address.ts`
- `frontend/components/settings/shell/use-settings-person.ts`
- `frontend/components/settings/shell/use-system-settings.ts`
- `frontend/components/settings/shell/settings-copy.ts`
- `frontend/components/settings/parts/section-frame.tsx`
- `frontend/components/settings/parts/section-read.ts`
- `frontend/components/settings/parts/edits-since-save.ts`
- `frontend/components/settings/sections/` (one folder per section)
- `frontend/components/shared/page/manager-rule.ts`
- `frontend/components/shared/page/read-only-line.tsx`
- `frontend/components/shared/page/section-head.tsx`
- `frontend/components/shared/page/draft/leave-guard.tsx`
- `frontend/components/shared/page/draft/leave-scope.tsx`
- `frontend/components/shared/page/draft/leave-listeners.ts`
