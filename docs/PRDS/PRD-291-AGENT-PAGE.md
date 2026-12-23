# PRD-291: The agent page — one page for an agent, sub-menus in the sidebar, plain heads

**Status:** In build. Waves 1 to 3 merged on 3 Dec 2026 (§4.12 to §4.14). Wave 4, the agent page on a wide screen (§4.9a, §4.15), is in its pull request. The kit's step of Wave 2 (US-208) is not built. The build started when the owner said `PRD-287` was finished (D16). Decisions D1 to D8, D16 and D17 are the owner's. D9 to D15 and D18 to D20 are the author's and stand unless the owner changes them. O1, O2 and O4 are built on their recommendations (§7). O3 and O5 are decided (D23, D24). D21 to D32 are the owner's, 3 Dec 2026.
**Owner:** Gerard
**Grounded on:** `automatos-ai` `main @ cd79dc915`, read on 2 Dec 2026, after `PRD-288` Wave 1 (the served menu) merged. Read again at `main @ 3fd579905` on 3 Dec 2026, after `PRD-287` Waves 3 to 5, `PRD-288` Wave 3 and `PRD-289` Wave 2 merged.
**Labels:** **[T]** read in code; **[I]** intended, to be confirmed during build.
**Relates to:** `PRD-244` (the two styles and the Studio pages), `PRD-261` (themes, the theme SDK and its page slots), `PRD-286` (the agent Tools picker), `PRD-287` (the model picker and the fallback control, which this page hosts), `PRD-288` (the module host and the served menu, §9.4), `PRD-289` (rooms; what an agent does in a room belongs on the Activity tab, §4.3).
**Type:** Rehouse and consolidation. One page replaces three popups and a tab that all edit the same agent. Tabs that sat inside pages become sub-entries of the menu. Controls that nothing reads are deleted with their code.
**Build order:** after `PRD-287`, which replaces the model control on the agent screens, deletes the fallback control and adds the read that says why an agent cannot run (D16). This PRD is built on those, not beside them.
**Design:** the owner's design canvas of 2 Dec 2026, 26 frames. Its sizes and states are written into §4, so this PRD can be built from without it.

Paths are under `frontend/` unless they start with `orchestrator/` or `docs/`.

---

## 1. Introduction

An agent can be opened in four places today, and three of them are popups:

1. **Details**, a popup: facts, performance, workload, reports, and Share to Marketplace.
2. **Configure**, a popup: seven tabs of settings.
3. **Create agent**, a popup: a five-step wizard over the same settings.
4. **Configuration**, a tab of Agent Management: the same settings a fourth time, plus two controls found nowhere else.

The same form is written three times (3,832 lines), and each copy has drifted. Agent Management, Tools & Integrations and Knowledge Base each open with a row of four number cards that take the top of the page.

This PRD makes three changes:

- **One agent page.** The agents are a scrolling list on the left. The open agent is on the right, with seven tabs. It serves looking, editing and creating, and it has an address.
- **Sub-menus.** Agent Management and Knowledge Base lose their in-page tab rows; the sidebar entry gains sub-entries.
- **Plain heads.** The three pages lose their number cards.

The rule for the whole PRD is the owner's: **nothing that works is lost, and what nothing reads is removed together with its code** (D6).

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| The Agents page | Two implementations, chosen by style. Tabs Roster, Org Chart, Configuration, Skills, read from `?tab=`. | `app/agents/page.tsx`, `components/agents/agent-management.tsx` (317), `components/agents/studio/agent-management-studio.tsx` (243), `lib/agents/tabs.ts` **[T]** |
| The roster | Grid or list. A card opens Details; its "⋮" menu holds View Details, Configure, Pin to Chat, Pause Agent, Delete. Six agents can be pinned. | `components/agents/agent-roster.tsx` (674), `hooks/use-pinned-agents.ts:6` **[T]** |
| Details popup | Tabs Overview, Performance, Workload, Capabilities, Reports. Holds Share to Marketplace and the copyable agent id, which are nowhere else. | `components/agents/agent-details-modal.tsx` (709) **[T]** |
| Configure popup | Tabs General, Persona, Resources, Capabilities, Model, Tools, Heartbeat, in one component. It has no read-only handling. | `components/agents/agent-configuration-modal.tsx` (1,869), `configured-agent-modal.tsx`, `configured-agent-context.ts` **[T]** |
| Saving in Configure | Four behaviours: a main Save; Persona's own button; Heartbeat's own save; Capabilities and Skills save on each tick. | `agent-configuration-modal.tsx:476-628` **[T]** |
| Create popup | Five steps: Configuration (category first), Persona, Model, Tools, Capabilities. The session tool picker does not render, because no agent exists yet. | `components/agents/create-agent-modal.tsx` (1,018), `configured-agent-context.ts` **[T]** |
| Configuration tab | The settings again, plus Priority Level and Auto Start. | `components/agents/agent-configuration.tsx` (945) **[T]** |
| Status popup | Four statuses, a shutdown type and impact warnings. The warnings are fixed text written in the browser. | `components/agents/agent-status-control-modal.tsx` (598) **[T]** |
| What status does | Run paths test `status == 'active'` and nothing else. When this was read, no code set an agent to error, failed, paused or maintenance; since PRD-290 a module sets `paused` on its agents while it is off (D9). | `orchestrator/modules/agents/registry/agent_registry.py:245-278`, and the same test in the discovery handlers and the context service **[T]** |
| Why an agent cannot run | Said beside the status, from the database: the AI credit is out, or no CLI host is online. | `orchestrator/services/agent_availability.py` **[T]** |
| Links to one agent | Nine places link to `/agents?agent=<id>`, some with `panel=reports`. Global search sends `agent_id`, which the page does not read. The run detail sends `tab=heartbeat`, which lands on Details' overview. | `lib/ticket-links.ts:102`, `lib/proactive/evidence.ts:58`, `components/notifications/notification-bell.tsx:69`, `components/activity/activity-feed-item.tsx:119`, `routine-card.tsx:78`, `execution-detail.tsx:327`, `components/command-center/calendar-actions.ts:45`, `hooks/use-global-search.ts:132`, `orchestrator/consumers/chatbot/receipts.py:108` **[T]** |
| Performance numbers | Success rate, task counts, tokens and cost are real: chat and Playbook runs write them. Uptime is never written; the route answers a fixed 99.8%. Memory and CPU are fixed zeros. | `orchestrator/api/agent_endpoints.py:118-190`, `orchestrator/consumers/chatbot/service.py:1238-1262` **[T]** |
| Recent activity | Reads workflow-execution rows and looks for `subtasks[].selected_agent`, which nothing writes. | `orchestrator/api/agent_endpoints.py:194-260` **[T]** |
| The run feed | Chats, routines, Playbook runs and tickets for the workspace, by type, status and period. No filter by agent. A routine, a Playbook step and a ticket each record their agent. A chat does not: the feed reads `chats.last_context['agent_id']`, which nothing writes. | `orchestrator/api/activity.py:38-74`, `orchestrator/services/activity_service.py` **[T]** |
| Controls nothing reads | Memory, CPU and network limits and the logging level; Priority Level and Auto Start; the heartbeat's Slack channel id. | saved in `agent-configuration-modal.tsx:650-672`; no reader in `orchestrator/` **[T]** |
| Priority and Auto Start in the database | The `agents` table has both columns from an early migration. The model does not map them, so the API always answers the defaults, and the list's priority filter would raise if used. | `orchestrator/alembic/versions/208275450a15_*.py:33-35`, `orchestrator/core/models/core.py:281`, `orchestrator/api/agents.py:682` **[T]** |
| Number cards | Agents: four cells, in both styles. Tools: four, in both styles. Knowledge Base: four, on the Documents section. The agents' total comes from the backend's count and can differ from the list. | `lib/agents/stats.ts`, `components/tools/tools-header.tsx:97-129`, `components/documents/document-management.tsx:431-480` **[T]** |
| Knowledge Base sections | Documents, Database, CodeGraph, Knowledge Graph, Memory, held in component state, not in the address. Documents and Database each have six tabs of their own. | `components/documents/document-management.tsx:337-362` **[T]** |
| The menu | One document served by core (`GET /api/menu`, schema `automatos-menu/v1`). An entry has no sub-entries. A module contributes one section. | `orchestrator/services/core_menu/entries.py`, `document.py`, `lib/menu/types.ts` **[T]** |
| Who draws the menu | Studio's sidebar, the classic rail, the classic phone menu, and every theme's own frame through the SDK's `useCoreNav()`, a flat list. | `components/layout/studio-sidebar.tsx`, `sidebar.tsx`, `mobile-sidebar.tsx`, `lib/theme-sdk/internal/core-nav.ts` **[T]** |
| Theme pages | A theme may register its own `/agents` or `/documents` page. The slot matches the exact route, and `tab`, `agent` and `panel` in the query keep the core page. A clone copies the files in `PAGE_SOURCES`. | `app/agents/layout.tsx`, `components/theme-host/theme-slot.tsx:75-82`, `lib/theme-host/package-manifest.ts:48-58` **[T]** |

---

## 3. Goals and non-goals

### Goals

1. One page shows, edits and creates an agent. No popup does any of the three.
2. Everything the three popups and the Configuration tab did that works is on that page.
3. Every link to an agent opens that agent, on the right tab.
4. A viewer can read every setting and change none.
5. Agent Management and Knowledge Base are reached through sub-entries of the menu, in Studio, in Classic, on a phone and in an installed theme.
6. The three pages open with their content, not with number cards.
7. Controls and fields that nothing reads are gone from the screens, the API and the seeds.

### Non-goals

- The model popup and its closed field. `PRD-287` builds them; this page gives the field a place (§4.4).
- A redesign of Org Chart, Skills, or anything under the heads of Tools & Integrations and Knowledge Base.
- New agent features. Nothing is added to what an agent can be set to do.
- Automatos Go. Its screens and its menu are its own.

---

## 4. Design

### 4.1 Addresses (Wave 1)

| Address | Shows |
|---|---|
| `/agents` | The Roster. |
| `/agents/new` | The New agent form. |
| `/agents/<id>` | The agent, on General. |
| `/agents/<id>/<tab>` | The agent on `general`, `persona`, `capabilities`, `model`, `tools`, `heartbeat` or `activity`. An unknown tab shows General. |

`<id>` is the agent's number (D10). `/agents?agent=<id>` redirects to `/agents/<id>`, and with `panel=reports` to `/agents/<id>/activity`. The nine callers in §2 are changed to the new addresses in the same wave; the redirect stays for links already sent in notifications and chat.

One page serves both styles and every width (D12). It is built on tokens only, so an installed theme recolours it.

### 4.2 The page (Wave 1)

Three columns at 1440: the sidebar (248, or the 56 rail), the agent list (296), the open agent (the rest; fields at most 720 wide).

**The agent list.** A link back to the Roster; a search box that matches name, job title, category and capabilities as the person types; the count; **New agent**. One row per agent: icon, name, job title, a pin mark when pinned, and the status as a dot with its word. Agents that need attention come first, then A to Z. The open agent's row is marked and scrolled into view. The list folds to a 48 strip, and the choice is remembered for the person. Only the rows scroll.

**The head** (132 high). Icon, name, job title and category, and the model line in mono. Then:

- **The status control.** It shows the status and offers Active and Paused (D9). Changing an agent that has tasks in progress asks once. An agent with none changes at once.
- **Chat**, which opens `/chat?agent=<id>`.
- **Pin to Chat** or **Unpin from Chat**, disabled with "Max 6 agents" when six are pinned.
- **Save**, enabled when something has changed.
- **The cannot-run band,** under the head on every tab, with the reason and, where there is one, the fix. The reasons come from two reads: today's (the AI credit is out, no CLI host is online) and `PRD-287` §4.7's (no key, a refused key, a retired model, a model outside the limit). Such an agent reads "Error" in the head, the list and the Roster.

**The tab row** (44 high): General, Persona, Capabilities, Model, Tools, Heartbeat, Activity. A tab with unsaved changes carries a mark.

### 4.3 The tabs (Wave 1)

Each tab is its own component in its own file, moved from the Configure popup and using the same reads and saves.

| Tab | Holds |
|---|---|
| General | Agent name (required), Job title, Description, Category, Tags. Facts, read-only: Type, Created, Last updated, and the agent id with Copy. Share to Marketplace, which asks once in place. Delete agent, in a block of its own at the foot, with today's confirm (a box to tick before Delete works). |
| Persona | No persona, Predefined (filter by category; each opens to show its system prompt; the chosen one reads "Selected"), or Custom (a text field with a character count). |
| Capabilities | Two lists of switches: Capabilities and Skills. Empty: "No Capabilities Available", with a link to the Marketplace. |
| Model | Runtime, where the install has session mode: an API model, or a session on the person's own machine. The tab then has one of two shapes (§4.4). Under either, for a saved agent: Runtime profile (Full or Lean), a Lean agent's allowed models (`PRD-287` US-408) and Memory profile. |
| Tools | The `PRD-286` picker, unchanged. |
| Heartbeat | Enable, Interval, Active hours, Heartbeat prompt, Auto-act on findings, Report to (the workspace's notifications, Auto, Webhook URL; D20), Run now, and the last result. When the settings did not load, the tab says so and saves nothing. |
| Activity | Summary (success rate, tasks done, average response), Tasks (completed, failed), Usage (tokens, cost, average tokens per task, requests), Recent activity, Reports, and, once rooms exist, Asks (D17). |

**Rooms (`PRD-289`).** A room's members are managed from the room, so the page needs no new tab. Three things belong here once rooms exist. `PRD-289` merged first, so this PRD carries them, in Wave 1, and each is shown only on an install where rooms are switched on:

- **Asks, on Activity (D17).** What this agent asked other agents and what they asked it, read-only: the other agent, the room (a link), the time, and whether the ask is waiting, answered, refused or timed out. It reads `PRD-289`'s read (its US-205), which answers only from rooms the reader is a member of. Empty: "No asks yet".
- **General** lists the rooms the agent is a member of, read-only, each a link to the room. No read gave this, so Wave 1 adds a filter to the rooms list, `GET /api/rooms?agent_id=`. It answers only from the caller's own rooms, as the list does today.
- **The agent's replies in rooms** are not in Recent activity. The run feed leaves rooms out on purpose (`PRD-289` §5.11), and in Waves 1 and 2 no read listed an agent's replies in the rooms a reader is a member of. Wave 3 adds that read and a list of its own on the Activity tab (§4.11, D24).

**What Recent activity lists.** The agent's routines, Playbook runs and tickets, from the run feed. In Waves 1 and 2 chats are not listed, because nothing recorded which agent a chat ran (§2). Wave 3 records it and lists them (§4.11, D24).

Left out, because nothing reads them (D6): the Resources tab, Priority Level, Auto Start, Uptime, the "Current workload" card (it repeats the summary) and the heartbeat's Slack channel id. The fallback model is left out too: `PRD-287` deletes it (its D17).

### 4.4 The Model tab: two runtimes, three editions

**The model field.** The Model tab mounts `PRD-287`'s closed field, which opens its popup. This PRD does not change either. `PRD-287` puts the field into the three agent screens that exist today; Wave 1 here moves it to the Model tab and deletes those three.

**Two runtimes.** Runtime decides which of two shapes the tab has. Both are on the canvas (frames `Agent-Model-API` and `Agent-Model-Session`). The parts are today's, moved from `components/agents/runtime-section.tsx` and `agent-model-field.tsx` **[T]**.

| | API model | Session |
|---|---|---|
| Beside Runtime | The note "What the choice changes" | The same note |
| The model | The closed field | The line "This agent runs as a session on your machine. Its model is set there.", then CLI (the list comes from the host registry and says which CLI no online host runs) and Model (optional), the CLI's own word for a model |
| Its settings | Temperature, Max output tokens, Top P, Frequency penalty, Presence penalty | Workspace folder, with what the host says of that folder; "Run each ticket in its own git worktree"; the permission mode |
| Tools | The Tools tab | Session tools: the always-on list, a tick for each group, and one line for each skill of this agent that a session works differently on |

- **A session agent does not show the five API settings (D18).** Today they are drawn under a session agent beside a sentence saying they do not apply **[T]**. The stored values are kept and come back if the agent returns to an API model.
- **Runtime and every session field are saved by Save** (§4.5), as today: they ride the agent's configuration.
- **The Tools tab** is unchanged for both runtimes.

**Three editions.** There is one page. What differs comes from two things the server already answers, not from branches written for each edition.

| Edition | Runtime choice | Whose key the closed field shows |
|---|---|---|
| Local (self-hosted, no accounts) | Drawn while session mode is on | The workspace's own ("Your key") or the install's ("Install's key"). Nothing is billed. |
| Hosted | Not drawn. Every agent runs on an API model. | The workspace's own, or Automatos's ("Paid with credits"). A workspace that cannot pay sees those providers closed, with "Top up, or add your own key". |
| Enterprise (self-hosted, the organisation's sign-in) | Not drawn. Session mode is off in this edition. | The install's, most often Bedrock or Azure ("Install's key"), or the workspace's own where it saved one and switched "use my key" on. Under an install lock the popup lists the lock's models and offers no key to add. An Azure deployment is chosen only on the key it belongs to. |

Read in `orchestrator/core/editions.py` (`session_mode`, `billing`) and `PRD-287` §4.1 to §4.3 **[T]**.

- **The Runtime choice follows the server, not the edition's name (D19).** Today the browser draws it on every local install (`runtime-section.tsx:557`), while a save of a session agent also needs `CLI_RUNTIME_ENABLED` (`orchestrator/core/cli_runtime.py:143`). So on a local install with session mode off the choice is drawn and Save is refused **[T]**. The page draws it only while `GET /health` answers `cli_runtime_enabled`, which Settings → Session mode already reads **[T]**.
- **An agent stored as a session where session mode is off** shows the line, says that session mode is off on this install, and offers the one change that works: move the agent to an API model **[I]**.
- **Nothing else on the page differs by edition.** The three checks in `runtime-section.tsx` are the only edition checks under `components/agents/`, `app/agents/` and `lib/agents/` today **[T]**. The credit reason in the cannot-run band comes from the server, which gives it only where the edition bills.

### 4.5 Saving (Wave 1)

- Fields, choices and sliders on General, Persona, Model and Heartbeat, and the ticks on Tools, are saved by **Save**. One press saves every changed tab, each through its own existing call, and reports which part failed if one does.
- When anything has changed, a bar (64 high) sits at the foot of the open agent: "Unsaved changes", **Discard**, **Save**.
- Leaving with unsaved changes asks once: **Save**, **Discard** or **Stay**. That covers another agent in the list, a menu entry, the Back button and closing the tab.
- **Changed by PRD-315 7.5: the switches on Capabilities are now part of the page's one Save.** As first built: switches on Capabilities save at once, as today, and show "Saved" beside the one that changed. The ticks on Tools ride the main save today **[T]** (`agent-configuration-modal.tsx`, `tool_ids`), and still do.

### 4.6 New agent (Wave 1)

`/agents/new` shows a short form in place of the tabs: Category (required), Agent name (required), Description, Tags, then **Create agent**. Wave 1 drew the category first; since Wave 4 the name comes first and the category is in the side column (§4.9a). The agent is created on the model `PRD-287` gives a new agent (the one Auto runs on in that workspace) and opens on General with every tab available. Sharing to the Marketplace, which the wizard offered as a tick, is the Share action on General.

The wizard's Model step offered the Runtime choice **[T]** (`create-agent-modal.tsx:747`). The short form creates an API agent, and Runtime is then changed on the Model tab. Whether the form carries the Runtime choice where session mode is on is open (O4).

### 4.7 Read-only and other states (Wave 1)

- **A viewer** gets the same page and tabs. Fields read as text, switches read On or Off, and there is no Save, status control, Pin, Share or Delete. One line at the top says "You have read-only access." Copy and Chat still work.
- **Loading** holds the shape of the list and the head.
- **An agent that no longer exists** says so, with a link to the Roster.
- **A failed load** says nothing was changed, with Retry.

### 4.8 The Roster (Wave 1)

- The head keeps its title, one line of text, Refresh and **New agent**.
- The number cards, the tab row's Configuration tab and the "⋮" menu are removed.
- The toolbar keeps search, the status pills and Grid or List, and gains **Needs attention**, shown only when its count is above zero. It counts agents that cannot run, for any of the reasons in §4.2.
- A card opens the agent page. A pinned agent carries a pin mark.
- Both style wrappers stay, each trimmed the same way.

### 4.9 Narrower screens (Wave 1)

- **At 1024** the sidebar is the rail and the agent list becomes a switcher above the head: a button with the open agent's name that opens the list.
- **At 390** the Roster leads to the agent page, which has a back arrow. The tab row scrolls sideways, and the Save bar is fixed at the foot.

### 4.9a Wide screens (Wave 4)

Waves 1 to 3 drew every tab as one column 720 pixels wide, as the design frames had it. On a wide screen that leaves half the page empty, and more with the sidebar closed. From Wave 4 a tab uses the room it has (D30).

- **One rule for every tab: a main column and a side column.** What the person edits is in the main column. What they read or do once (facts, the last result, Share, Delete) is in the side column, at a fixed comfortable width. Lists and grids of tiles fill the width they are given.
- **The room that counts is the tab's own,** not the window's: the sidebar may be open or closed and the agent list shown or hidden. So the two columns sit side by side when the tab is wide enough for both and stack, in reading order, when it is not: the main first, except on Capabilities, where the side is on the left and so comes first. Nothing in a tab asks how wide the window is.
- **A line of text stays readable.** A paragraph or a hint is never wider than a comfortable measure, however wide the tab is.
- **Narrow screens are as §4.9 has them:** one column, in today's order.

| Tab | Main | Side |
|---|---|---|
| General | Name, job title, description, category, tags | Facts; Share to Marketplace; Rooms; Delete |
| Persona | The way of choosing across the top; the personas as a grid of tiles; a custom persona's text at a readable width | none |
| Capabilities | Skills, in columns, with a filter (D31) | Capabilities from the Marketplace, on the left |
| Model | Where it runs, the model, the profile | The sliders |
| Tools | The apps as tiles that fill the width | none |
| Heartbeat | The schedule, where it reports, what it is asked | The last result and Run now |
| Activity | The numbers in one row; Recent activity beside Reports; Asks beside Replies in rooms | none |
| New agent | The fields | The category and, where session mode is on, the runtime |

Every field, switch and action of Waves 1 to 3 is kept (D6). Only where they sit changes.

### 4.10 Sub-entries in the menu (Wave 2)

`automatos-menu/v1` gains one optional field on an entry: `children`, a list of sub-entries, each with `id`, `label`, `href` and `match`. One level only. An entry without sub-entries carries no `children` key, so every entry served today is unchanged. A reader that does not know the field ignores it: the web app's own parser builds each entry from the fields it names (`frontend/lib/menu/parse.ts`) **[T]**, so it has to be taught the field.

**Which sub-entry is active.** The one whose `match` is the longest prefix of the address. So `/agents/org-chart` marks Org Chart, and `/agents`, `/agents/new` and an agent's page (`/agents/<id>`) mark Roster. The parent is marked as holding the active page, not as the active page itself.

| Entry | Sub-entries |
|---|---|
| Agent Management | Roster `/agents`, Org Chart `/agents/org-chart`, Skills `/agents/skills` |
| Tools & Integrations | none |
| Knowledge Base | Documents `/documents`, Database `/documents/database`, CodeGraph `/documents/codegraph`, Knowledge Graph `/documents/knowledge-graph`, Memory `/documents/memory` |

- **Studio's sidebar:** an entry with sub-entries shows a chevron. Pressing its name opens it and goes to its first sub-entry; the chevron only opens or closes. It opens by itself on one of its pages. The active sub-entry gets the fill; the parent gets none.
- **The rail** (60 wide as built, `globals.css`; the canvas says 56): such an icon carries a small corner mark. Pressing it, or Enter, or the right arrow, opens a small menu of its sub-entries beside the rail. Esc closes it and returns focus.
- **The classic rail and the phone menu** draw the same list, indented.
- **Org Chart, Skills and the Knowledge Base sections become addresses.** `?tab=` on `/agents` redirects. Documents and Database keep their own tab rows inside the page.
- **The theme SDK:** `CoreNavItem` gains `children` (each with `id`, `label`, `href`), and the SDK also says which sub-entry is active. The SDK's version rises from 1.7.0 to 1.8.0. A theme that asks for an earlier range still loads.
- **A theme that does not draw them yet** (O2): the core page keeps its tab row while such a theme's frame is drawn, so no page becomes unreachable. The host cannot see what a frame draws **[T]** (no manifest field says), so the rule is by the SDK range the theme asks for: a theme whose range starts at 1.8.0 or later is taken to draw sub-entries, and the SDK's docs say a frame built for 1.8.0 must. Under any other theme's frame the tab row stays. Where the core's own chrome is drawn (no theme, or a theme below its minimum width), the sub-entries are drawn and the tab row is not.
- **The kit's four themes** draw sub-entries in a kit change that follows the core merge.

### 4.11 Plain heads and clean-up (Wave 3)

- **Tools & Integrations:** the number cards are removed in both styles. "Last synced" and **Sync** stay in the head. "Needs connecting" is already its own section.
- **Knowledge Base:** the number cards are removed. The Documents section's Processing tab, which exists today, carries one count on its label: the documents that are not finished, that is still being processed or failed. The tab's own page already lists the two apart. A tab label holds one number **[T]** (`components/shared/filter-tabs.tsx`), so the two are not shown as two numbers on the label. One rule says which statuses count, and it includes `uploaded`, which the cards' rule missed although the backend writes it **[T]**.
- **Recent activity.** Wave 1 gives the run feed its `agent_id` filter and the Activity tab reads it, so the new tab does not open on a list that is always empty. Wave 3 deletes the old logs route and its client call.
- **Deleted with their code:** the resource limits and logging level; Priority Level and Auto Start, in the API's answers, the list filter and the seeds; the fixed uptime, memory and CPU values; the heartbeat's Slack channel id; the two statuses nothing sets apart from Paused, in the screens.
- **Auto's ops skill, the API description and the docs** are brought in line with the new places.
- **Chats in Recent activity (D24).** Nothing recorded which agent answered a chat, so the run feed could not list an agent's chats. From this wave a chat records every agent that has answered in it, in the field the feed already reads (`chats.last_context`). The feed's agent filter then includes a chat when the agent is one of them. A chat from before this change carries no such record and is not listed; nothing is filled in after the fact.
- **Replies in rooms (D24).** The run feed leaves rooms out on purpose (`PRD-289` §5.11), so replies are a list of their own on the Activity tab, beside Asks, where rooms are on. One new read in the rooms API gives an agent's replies, newest first. It follows the rule of the asks read beside it: it answers only from rooms the reader is a member of, whatever their role.
- **The Processing page's buttons (D25).** Start processing and Refresh called a function that was never defined. They read the documents again.
- **Whose chats the run feed lists (D27).** A chat in the app belongs to one person, and only that person can open it. The run feed lists the reader's own chats, and the workspace's visitor conversations, which belong to no member. The agent page's Recent activity reads the same feed, so it follows the same rule. A chat row is a link only for the person who can open it.
- **Widget conversations and phone calls (D28).** They run the same reply code as a chat in the app, so they record the agent that answered in the same way and appear in that agent's Recent activity.
- **Agent-creation code nothing calls (D29).** `AgentFactory.create_agent` and `AgentService.create_agent` are deleted with what only they used. An agent is created through `POST /api/agents` and Auto's platform tool, as before.

### 4.12 As built in Wave 1

Where the build differs from the sections above, or settles something they left open. The page's contract for anyone adding a tab is `frontend/components/agents/page/README.md`.

**The page**
- The page is drawn by the layout of the agent's segment (`app/agents/[agentId]/layout.tsx`), and the tab's own page draws nothing. So a tab that was opened stays mounted, hidden, while another is open, and keeps its unsaved changes.
- Old links are redirected before the Roster draws: `?agent=<id>`, with `panel=reports` to Activity, with `tab=heartbeat` to Heartbeat, and `?agent_id=<id>` from global search.
- The agent list becomes a switcher below 1280 wide and a back arrow below 768. Those are the two widths the canvas's 1024 and 390 frames were built to.
- Leaving with unsaved changes is asked for every in-app link, the Back button, closing or reloading the tab, and the page's own moves. A move started by code outside the page (the command palette, a toast's button) is not asked.

**Saving**
- A save sends only what changed. The popup sent the category, description, tags and tools with every save, so saving one field could rewrite the stored type of an agent with an old-style category, or overwrite a tool assignment made elsewhere in the meantime.
- The agent's update carries `configuration` only when the category or a Runtime field changed. The route checks the merged configuration, so a rename would otherwise be refused for a session agent on an install where session mode is off.
- After a save or a status change the agent list and the Roster are read again.
- The form waits for the stored model before it is built. The popup did not, and could save the default model over a stored one.
- `skill_assignments` is not sent. The update route has no such field; the popup's list was dropped by the server.

**The head**
- Paused is stored as `inactive` (D9).
- Pausing asks only when the board says the agent has tickets in progress, and names how many. When the board does not answer, it asks and says so.

**New agent**
- The form sends no model. The create route gives a new agent the model Auto runs on and refuses, with the limit's sentence, when that model is outside the workspace's limit.

**The tabs**
- General: tags are a list of chips. Share sends the agent's saved category, as the wizard's tick did; the Details popup sent the stored type.
- Persona: the list of personas carries no system prompt, so the popup's "show the prompt" and "start Custom from a persona" showed nothing. The tab reads the one persona when it is needed. Predefined with no persona chosen is refused; the popup cleared the stored persona.
- Capabilities: after a Capabilities switch saves, the Skills list is read again, because the server attaches that plugin's skills. A list that did not load says so, with Retry; the popup showed "No Capabilities Available".
- Model: the Runtime choice is two cards, as the canvas draws it. Session mode is read from the health answer Settings → Session mode already reads, so the page adds no request.
- Heartbeat: Run now runs the saved settings, and says so while the tab has unsaved changes. Interval offers only what the route accepts, 5 minutes to one day; the popup's "Weekly" could never be saved. A stored interval that is not on the list is offered as itself.
- Activity: Recent activity covers 30 days, 20 rows at a time. The Details popup's progress bars are not carried over (their scales were fixed numbers), nor its Reports "View all" link (it opened the whole board). A report's grade reads "4/5".

**The Roster**
- The status pills are All, Active, Paused and Needs attention. Classic's pill filtered on a stored status of exactly `idle` and Studio's counted every agent that was not active; both now follow the word on the card.
- Search uses the agent list's rule: name, job title, category, skills, plugins and tools.
- The Roster also reads `PRD-287`'s cannot-run answer, for Needs attention and the Error word.

**Deleted**
- The Details, Configure and Create popups, the Configuration tab, the status popup, the popup's context wrapper, the agent reports card that only Details used, and two hooks only they used.
- Kept for Wave 3: the old logs route's client call.
- The delete confirm read a field of a later version of the query library, so its button never locked while a delete ran. It does now.

### 4.13 As built in Wave 2

Where the build differs from §4.10, or settles something it left open. The menu's contract for any reader is `frontend/lib/menu/README.md`.

**The served menu**
- A sub-entry's id is `<entry id>/<slug>`: `agents/roster`, `agents/org-chart`, `agents/skills`, `kb/documents`, `kb/database`, `kb/codegraph`, `kb/knowledge-graph` and `kb/memory`. Each one's `match` is its own address.
- An entry without sub-entries is served with no `children` key, never an empty list. The web app's parser reads an empty list as none, and one bad sub-entry refuses the whole document, as one bad entry does.
- On an agent's own page (`/agents/<id>`, and `/agents/new`) Roster is the active sub-entry.
- Modules get no sub-entries (US-207, O1). Nothing is built for them.

**The menus**
- The classic rail, folded to its icons (64 wide, its default), opens the same small menu of sub-entries as Studio's rail. §4.10 named it only for Studio's rail, but the pages drop their own tab rows wherever the core's chrome is drawn, so a folded classic rail would otherwise give no way to Org Chart, Skills or a Knowledge Base section.
- On a folded rail, in both styles, the icon of an entry holding the page keeps the fill, because its sub-entries are not on screen to carry it. Expanded, the entry has no fill and the sub-entry has it, as §4.10 says.
- The phone menu's chevron is a 44-pixel button and each sub-entry a 48-pixel row. The chevron only opens or closes the group and leaves the sheet open. Following a link closes the sheet.
- A group the person closed stays closed while they move between that entry's own pages: close Agent Management on the Roster, open an agent, and it stays closed. It opens by itself again only when the person comes back to the entry from another one's pages. This is the same in all three menus.
- On the folded classic rail, an icon's hover label is not drawn while that icon's small menu is open.

**When the sub-entries count as drawn**
- A page drops its own tab row only where the chrome on screen draws sub-entries. The rule is the one the chrome itself is drawn by (`frontend/lib/theme-host/chrome-on-screen.ts`), so the two cannot disagree.
- A theme's frame is on screen when the theme is running and has a frame, and either the window is at least the theme's minimum width or the window is 1024 pixels or wider. Studio's desktop shell, which every installed theme has, draws the theme's frame from 1024 pixels. So a theme with a minimum width of 1280 has its frame on screen in a window of 1100. Under a frame, the row is dropped only if the theme asks for SDK 1.8.0 or later.
- The core's own chrome is on screen with no theme, below 1024 pixels when that is also below the theme's minimum width, and when the theme failed or the app is in safe mode. There the row is always dropped.

**The pages**
- Studio's Org Chart and Skills pages show no agent count: neither reads the agents, so the head reads "Workforce · Org Chart". The Roster keeps its count.
- The Knowledge Base's four other sections are one catch-all route, `app/documents/[...section]/page.tsx`, beside `/documents` (Documents). An address under `/documents` that names no section (`/documents/nowhere`, `/documents/database/extra`) shows Documents and is replaced with `/documents`. It never reaches the 404.
- The section the page called `businessgraph` is named `knowledge-graph` inside the app, as its address is. Its panel keeps its file name.
- Each section is its own address, so the page mounts again on every move between sections. Four choices do not reset on a move: the team filter, the open tab inside Documents, the open tab inside Database and the chosen database source. They are kept per workspace, in memory, for as long as the app is open (`components/documents/sections/use-kept-choice.ts`). A reload starts from the defaults, as it did before, and a choice made in one workspace never shows in another. A kept source that no longer exists falls back to the first source, and a kept tab that is not one of the tabs falls back to the first tab. These reset on a move, on purpose: the storage provider opened from the Library, the search result picked and any open dialog. Classic shows the team filter on every section, as before. Studio shows it inside Documents only, as before.
- The entrance animation (the Knowledge Base's sections, and Classic's Roster; Studio's agent pages have none) plays when the person arrives in Agent Management or the Knowledge Base from another page, or on a load. It does not play again on a move between the area's own pages (Roster, Org Chart and Skills; the five sections). The app remembers in memory which area was last on screen (`frontend/hooks/use-area-entrance.ts`). The animation itself is unchanged.

**The theme SDK**
- SDK 1.8.0 adds two things. `CoreNavItem` gains an optional `children` (`CoreNavChild`: `id`, `label`, `href`, no `match`), and `navigation` gains `resolveActiveNavChildId(pathname)`. The roster agent's optional `priority_level` leaves the SDK's types in the same version.
- The SDK's CDN workflow (`.github/workflows/theme-sdk-cdn.yml`) publishes the package for 1.8.0 when this change reaches `main`. It does so only if its five deploy secrets are set; without them it prints a notice and ends.

### 4.14 As built in Wave 3

Wave 3 is two pull requests. The first holds what needed no further decision. The second holds what the owner decided on 3 Dec 2026 (D21 to D29).

**The first pull request**
- Tools & Integrations has no number cards, in either style. Nothing else read the numbers that fed them. "Last synced", Sync, the no-key card and the "Needs connecting" section are as they were.
- The Knowledge Base has no number cards, in either style. The team filter stays where it was.
- The Processing tab's label carries one count: the documents that are not finished. One rule decides it (`components/documents/sections/document-status.ts`): `processed` and `completed` are finished; everything else counts, including a status the rule does not know, so a status added later cannot drop out of the count unseen.
- The Processing tab's own page sorts documents by the same rule. Before, it looked for statuses the backend never writes, so a document waiting to be processed appeared in none of its lists and a `processed` one was missing from Completed. While its live queue has entries the page shows the live queue's count for "processing", so for that time the label and the page can differ.
- The web app's own code for the old logs call is deleted: the hook, the client method, and a performance component that nothing mounted. The route itself is in the second pull request.
- Words: the four agent docs are rewritten around the agent page; ten other docs, the design-system examples and the tooltips are corrected; Auto's platform skill names the new pages and addresses. The skill is written in the skills repository and seeded from a copy in core, so the same three lines change in both, with their versions.

**The second pull request**

*Removed*
- `GET /api/agents/{id}/logs`, a route nothing calls, is deleted with its entry in the route list.
- The agents API's answers carry no `priority_level`, `auto_start` or `max_concurrent_tasks`, and the list takes no `priority_level` filter. The status answers, the templates, the factory and both seed scripts carry none of them either. The registry's availability arithmetic uses one constant, five tasks, which is the number every agent had.
- The performance answer carries no uptime, memory or CPU key. The heartbeat's API carries no `channel_id`.
- One migration drops the three columns, each `IF EXISTS`, waiting at most ten seconds for the table. It chains onto PRD-290 Wave 1's revision. Its downgrade puts back three empty columns; no value is restored, and none was ever read. An older SQL script that is run by hand no longer adds them.
- The two seed scripts are fingerprinted, so each runs once more at the next start. On an install that already has its items neither changes any data.
- `AgentFactory.create_agent`, `AgentService.create_agent` and the two helpers only they used are deleted (D29). `AgentService` itself, which nothing constructs, and three factory helpers that only tests call are left: they were not part of the decision.

*Chats in Recent activity*
- A chat records the agents that answered in it in `chats.last_context`: `agent_id` and `agent_name` for the one that answered last, and `answered_by`, a list with no repeats. It is one `UPDATE` that works the new value out from the row itself, so two turns ending together lose neither agent. The statement names the workspace of the chat and of the agent, and never touches a room.
- The record is written after the last frame has gone out, on the best-effort threads, and the turn does not wait for it. A turn that failed, was stopped or raised records nothing. When the write fails, or is dropped because the connection pool had no room in time, a line is logged and that turn has no record.
- The writes of two turns are not ordered. When two different agents answer back-to-back turns of one chat and the first write is slow, `agent_id` can name the earlier agent until the next turn. `answered_by`, which the filter reads, is not affected.
- Widget conversations and phone calls record in the same way (D28). An opening line the agent sends unasked is not an answer and records nothing. A call the caller talks over mid-answer records nothing for that turn.
- The feed's agent filter tests `answered_by` with a containment test. No index was added for it: the feed's chat read is bounded by its period and its page, as it was.
- A chat from before this change has no record and is in no agent's Recent activity.

*Whose chats the run feed lists (D27)*
- The feed lists the reader's own chats and the workspace's visitor conversations: a widget conversation, a server key's conversation, and a call on the phone lane that arrived with no account. The rule is one module, `orchestrator/services/activity_chat_reader.py`, ANDed with the workspace rule, the room rule and the agent filter.
- A chat row carries its link only for the person whose chat it is. The web app draws a row with no link as plain text.
- A caller that is no person, and a job that acts for no one, gets the visitor conversations alone. So the workspace digest, which is built once and shown to every member, names no member's own chats. Auto's activity tool reads the feed for the person who asked.
- A call from before calls were bound to a thread, and a widget conversation from before conversations recorded their key, cannot be told apart from what they resemble: the first reads as a phone-lane call, the second as its owner's own chat. A deleted server key's conversations with no end user are in no one's feed.
- The phone-lane test reads the workspace's `voice_calls` rows, and the rows that hold no workspace, once for each feed read. That table has no index on the two columns it tests; none was added.

*Replies in rooms*
- `GET /api/rooms/replies?agent_id=&before=&limit=` answers `{"replies": [{"id", "room": {"id", "title"}, "createdAt", "excerpt"}], "hasMore", "nextBefore"}`, newest first. It answers only from rooms the reader is a member of, in one query. `before` is a message id; `limit` is at most 100; the excerpt is the reply's own text, cut at 140 characters.
- The Activity tab lists them under "Replies in rooms", where rooms are on, with "Show more".
- No index was added. The read costs in proportion to the agent's own messages in rooms, not to the size of the messages table. An index on `(author_agent_id, created_at, id)` is worth adding once one agent has about ten thousand of them.

*The Processing page*
- Start processing and Refresh read the documents again, through a function the page is handed. Neither throws.

**Not checked in Wave 3:** nothing here was run or seen in a browser while it was built; CI on each pull request is its first run.

**Not in this PRD's repositories:** the public docs site is its own repository. Its pages are rewritten in a pull request there, to be merged once this wave is deployed (D26).

### 4.15 As built in Wave 4

*The shared parts* (`components/shared/page/columns.tsx` since PRD-293 US-401; the page's README, "Laying out a tab", is the contract)
- **`TabColumns`** draws a tab's main and side columns by wrapping, with no question about the window. The side has a fixed starting width: 22rem on every tab but one, and 28rem for a session agent's tools on Model. The main takes the rest and never less than 55% of the tab. When the main could not keep that share, the side moves to a row of its own, under the main.
  - So the two stand side by side from a tab about 870 pixels wide with the narrower side and about 1,085 with the wider one, and stack below that.
  - Given no side, it draws the main alone, at most 48rem wide, in the same place in the page. A tab whose side comes and goes (Heartbeat when it is switched on, Model when the runtime changes) therefore keeps its main column as it is: what was typed, and the keyboard's focus, stay.
- **`TabPair`** puts two areas of equal weight side by side when each can be 26rem wide, or 15rem for two fields of one form. **`TileGrid`** fills the width with tiles of at least 10, 15, 20 or 24rem.
- A tab's body is at most 1,600 pixels wide. A paragraph or a hint is at most 65 characters wide.
- Document order is reading order everywhere: nothing is moved with CSS alone, so the keyboard and a screen reader follow what is seen.

*The tabs*
- **General.** About is the main. Facts, Share to Marketplace, Rooms and Delete are the side. Facts read as rows, and the agent's id wraps inside its column.
- **New agent.** The fields are the main; the category and, where session mode is on, the runtime are the side. The sixteen categories stand two across in the side column and more across when the form stacks. Create, Cancel and a refusal line come after both columns, so they are last at every width. On a narrow screen the category now comes after the name and description, not before them.
- **Model.** The main card holds where it runs, the model and the profile. The side card holds the five sliders for an API model, or a session agent's tools. The model and the sliders are now in two cards and still one draft and one Save.
  - A session agent's side says it is loading while its two reads are out, says so plainly when the read failed, and is not drawn when there is nothing to show. The two notices (session mode off, session mode not known) have no side.
- **Heartbeat.** The main card holds the switch and the fields. The side holds Run now, while the heartbeat is on, and the last result. With neither, there is no side.
- **Capabilities.** The Marketplace capabilities are the side, on the left and first in reading order. The skills are the main, as tiles: two across in a tab 1,040 pixels wide, three in one of 1,300. A skill's tile keeps one shape: its name, its description, and a foot row with the save's outcome and the switch.
  - The filter box matches a skill's name or description, whatever the case. "On only" shows the skills switched on. Neither is saved, and neither changes which skills are on. While one is in use the heading's count reads "12 of 117".
  - With "On only" in use, a skill the person switches off stays in the list, reading Off, until the filter changes. So its "Saved" is seen, and the row the person was on does not vanish under them.
- **Persona.** The three ways of choosing and the personas are tiles. An opened persona takes a full row, so its text has room. A custom persona's text is at most 60rem wide.
- **Tools.** The apps are tiles that fill the width. A tile's source badge moves under the name when the two cannot share a line.
- **Activity.** Summary, Tasks and Usage are one row from a tab about 1,180 pixels wide. In a narrower tab Usage takes a second row, so a long number is not broken in two. Recent activity stands beside Reports, and, where rooms are on, Asks beside Replies in rooms.

*The three defects (US-406)*
- **The badge** left its tile because the name could not shrink and the row could not wrap. Both are fixed.
- **The magnifier.** Read, not seen: the shared text input blurs what is behind it, which makes the browser paint it over an icon placed before it. The icon in the two boxes of this page is now drawn above the input. About thirty other places in the app put a magnifier before the same input; those built the same way would show the same square, and none is changed here.
- **The ring on a clicked tab.** The tabs had no focus style of their own, so the ring was the browser's. A tab now draws its own ring for keyboard focus only, and a tab opened with a mouse or a pen gives up focus after the click; a touch, the keyboard and assistive technology keep it. Why the browser drew its ring after a click was not found, so this removes what was seen and may not remove its cause.

*Limits*
- Under the Classic style the whole app is held to 1,720 pixels by the main layout, so there a tab is at most about 1,340 pixels wide. That limit is every page's and is not changed.
- An installed theme draws its own frame; how wide it lets a page be is the theme's.

**Not checked in Wave 4:** nothing was run or seen in a browser while it was built. The arrangement, the widths at which columns stack, and two of the three defect fixes are from reading the code.

---

## 5. User stories and waves

Each wave is one pull request, with its tests. Every wave leaves `main` working on its own.

### Wave 1 — The agent page

| Story | Done when |
|---|---|
| US-101 Addresses | The four addresses of §4.1 work. An old `?agent=` link lands on the right agent and tab. |
| US-102 The shell | The list, the head, the tab row and the cannot-run band are drawn as §4.2 says, on tokens only. |
| US-103 Six setting tabs | General, Persona, Capabilities, Model, Tools and Heartbeat hold every field in §4.3, each in its own file under 400 lines, with the popup's reads and saves. |
| US-104 Activity | The tab shows the summary, tasks, usage, recent activity and reports that Details showed. The run feed takes `agent_id`, scoped to the caller's workspace, and Recent activity reads it. Where rooms are on, Asks is shown (D17). |
| US-105 Saving | One Save, the bar, the marks and the leave question work as §4.5 says. A failed part is named. |
| US-106 Status, pin, share, delete | Each works from the page. Delete keeps today's confirm. |
| US-107 New agent | `/agents/new` creates an agent and opens it on General. |
| US-108 Read-only | A viewer can open every tab and change nothing. |
| US-109 States | Loading, not found, failed and cannot-run are drawn. |
| US-110 The Roster | §4.8, in both styles. |
| US-111 Callers | The nine callers of §2 use the new addresses. Global search opens the agent. The run detail's edit opens Heartbeat. |
| US-112 Narrower screens | §4.9. |
| US-114 Runtimes and editions | §4.4. The Model tab has its two shapes. A session agent shows no API setting, and a change to API and back keeps the stored values. With session mode off the Runtime choice is not drawn, tested for each of the three editions. An agent stored as a session where session mode is off can be moved to an API model. |
| US-113 Deleted | The three popups, the Configuration tab, the status popup and the popup's context wrapper are deleted, with their tests moved or removed. The theme slot's kept parameters and the clone's source list are updated. |

### Wave 2 — Sub-menus

| Story | Done when |
|---|---|
| US-201 The contract | `GET /api/menu` carries `children` for the two entries. A reader without the field still parses the document. |
| US-202 Studio's sidebar and rail | §4.10's states, by mouse and by keyboard. |
| US-203 Classic rail and phone menu | The same list, indented. |
| US-204 Addresses | Org Chart, Skills and the five Knowledge Base sections have addresses. `?tab=` redirects. The in-page tab rows are removed where the sidebar draws sub-entries. |
| US-205 The SDK | `useCoreNav()` carries `children`; the SDK's version rises by a minor step, so a theme that asks for the current range still loads; its types and docs say so. The roster agent's optional `priority_level` leaves the SDK's types in the same step, so the SDK changes once for this PRD. |
| US-206 Themes that do not draw them | With such a theme installed, the page's tab row is shown (O2). |
| US-207 Modules | Not built; with the owner (O1). A module already has its own section in the menu with one entry for each of its pages **[T]** (`orchestrator/services/core_menu/document.py`), which is what the canvas draws. Sub-entries under one module entry would add a field to the `automatos-module/v1` manifest, which is strict and signed: an install on an earlier core would refuse a manifest that carries it. |
| US-208 The kit | Play, HUD, Arcade and Candy draw sub-entries. A kit change, after the core merge and after any kit release already waiting, since both raise the same theme versions. |

### Wave 3 — Plain heads and clean-up

| Story | Done when |
|---|---|
| US-301 Tools & Integrations | No number cards, in both styles. |
| US-302 Knowledge Base | No number cards. The Processing tab's label carries one count, the documents that are not finished, and the tab's own page lists them by the same rule (§4.11). |
| US-303 The old logs route | `GET /api/agents/{id}/logs` and its client call are deleted. Nothing reads them after Wave 1. |
| US-304 Dead fields | §4.11's list, and `max_concurrent_tasks` with it (D22), is gone from the screens, the API, the schemas and the seeds. A list request with `?priority_level=` no longer fails: the parameter is gone. The three columns are dropped by one migration that is safe on a database that never had them (D23). |
| US-305 Words | Auto's ops skill, the API description and the docs name the new places. |
| US-306 Chats in Recent activity | A chat records the agents that answered in it. The run feed's agent filter includes those chats, in the caller's workspace only. Recent activity lists them, each a link to the chat. A chat from before this change is not listed. |
| US-307 Replies in rooms | One read lists an agent's replies in the rooms the reader is a member of, newest first. Where rooms are on, the Activity tab shows them, each a link to the room. |
| US-308 The Processing page's buttons | Start processing and Refresh read the documents again. Neither throws. |
| US-309 Whose chats the run feed lists | The feed, with or without `agent_id`, lists the reader's own chats and the workspace's visitor conversations, and counts no other chat. A caller that is no person gets visitor conversations only. A chat row carries its link only for the person whose chat it is. |
| US-310 Widget conversations and phone calls | A widget conversation and a phone call record the agent that answered. Neither reply waits for the record. An opening line the agent sends unasked is not an answer and records nothing. |
| US-311 Agent-creation code nothing calls | The two methods and what only they used are deleted. Nothing live changes. |

### Wave 4 — Wide screens

| Story | Done when |
|---|---|
| US-401 The two columns | One shared part draws a tab's main and side columns from the tab's own width, with no question about the window. The tab body is no longer held to 720 pixels. Its README says how a tab uses it. |
| US-402 General and New agent | §4.9a's rows for both. Facts read as rows at any width. |
| US-403 Model and Heartbeat | §4.9a's rows for both, for an API model and for a session agent, and for a viewer. |
| US-404 Capabilities and Persona | §4.9a's rows for both. Skills have a filter box and an "on only" switch, and the count says how many are shown of how many (D31). |
| US-405 Tools and Activity | The app tiles fill the width, and a tile's source badge stays inside its tile. Activity is §4.9a's row. |
| US-406 Three defects | The magnifier shows in the list's and the apps' search boxes. A tab clicked with the mouse shows no focus ring; a tab reached with the keyboard does. |

---

## 6. Changes that need the maintainer's yes

| Change | Why it is listed |
|---|---|
| Deleting `GET /api/agents/{id}/logs` (US-303) | Removal of an API route. Yes given, 3 Dec 2026 (D21). |
| Removing `priority_level` from the list's filters and the dead fields from the API's answers (US-304) | A public route's shape changes. Yes given, 3 Dec 2026 (D22). |
| Dropping the `priority_level`, `auto_start` and `max_concurrent_tasks` columns (O3) | A migration that drops columns. Yes given, 3 Dec 2026 (D23). |
| A new read in the rooms API for an agent's replies (US-307) | `PRD-289`'s API gains a route. Asked for by the owner, 3 Dec 2026 (D24). |
| Which chats `GET /api/activity/feed` lists (US-309) | A public route's answer changes. Yes given, 3 Dec 2026 (D27). |
| `children` in `automatos-menu/v1` (US-201) | `PRD-288` §9.4's contract changes, additively. |
| `children` in the theme SDK (US-205) | The SDK's version rises, and the kit must follow. |

---

## 7. Decisions

**The owner's, 2 Dec 2026:**

| # | Decision |
|---|---|
| D1 | The number cards are removed from Agent Management, Tools & Integrations and Knowledge Base. |
| D2 | The Configuration tab of Agent Management is removed. |
| D3 | In-page tabs become sub-entries of the menu: Agent Management has Roster, Org Chart, Skills; Tools & Integrations has none; Knowledge Base has Documents, Database, CodeGraph, Knowledge Graph, Memory. |
| D4 | The Details, Configure and Create popups become one page: agents in a scrolling list on the left, tabs on the right. Grid and List stay on the Roster. |
| D5 | The card's "⋮" menu is removed. Pin to Chat, pause and delete move to the page. |
| D6 | Nothing that works is lost. What is not required or serves no purpose is removed, and its code with it. |
| D7 | What only Details held (performance, activity, reports, the agent id, Share to Marketplace) moves to the page. |
| D8 | The look comes from the design canvas of 2 Dec 2026. |
| D16 | This PRD starts after `PRD-287` is finished. |
| D17 | An agent's asks to and from other agents are shown on its Activity tab, read-only, from the rooms the reader is a member of (3 Dec 2026). |
| D21 | The old logs route is deleted, in the wave's normal pull request (3 Dec 2026). |
| D22 | `priority_level`, `auto_start` and `max_concurrent_tasks` leave the agents API's answers, its list filter, the templates and the seeds. The three placeholder numbers leave the performance answer, and the heartbeat's `channel_id` leaves its API (3 Dec 2026). `max_concurrent_tasks` was not on §4.11's list: it is unread in the same way, always 5. |
| D23 | The three columns nothing maps are dropped from the agents table (3 Dec 2026). Closes O3. |
| D24 | Recent activity gains the chats an agent answered, and the Activity tab gains the agent's replies in rooms (3 Dec 2026). Closes O5. |
| D25 | The two buttons on the Knowledge Base's Processing page that call a function which does not exist are fixed in this PRD (3 Dec 2026). |
| D26 | The public docs site is brought in line, in its own repository (3 Dec 2026). |
| D27 | The run feed lists the reader's own chats and the workspace's visitor conversations. A chat row links to the chat only for the person whose chat it is (3 Dec 2026). |
| D28 | Widget conversations and phone calls record the agent that answered, as chats in the app do, so they are in that agent's Recent activity (3 Dec 2026). |
| D29 | `AgentFactory.create_agent` and `AgentService.create_agent`, which nothing calls, are deleted with what only they used (3 Dec 2026). |
| D30 | On a wide screen a tab has a main column and a side column (§4.9a), chosen by the owner over a grid of cards and over one wider column, after seeing Waves 1 to 3 on a wide screen (3 Dec 2026). Built from this plan, with no new design frames. |
| D31 | The Skills list on the Capabilities tab gains a filter box and an "on only" switch (3 Dec 2026). |
| D32 | The New agent form gets the same arrangement, and three defects seen on the built page are fixed in the same wave (3 Dec 2026). |

**The author's, standing unless the owner changes them:**

| # | Decision | Reason |
|---|---|---|
| D9 | The status control offers Active and Paused. A stored status that is neither reads as Paused. No data is changed. Paused is stored as `inactive`, as today's Pause stores it (`orchestrator/core/models/core.py`, `AgentStatus`) **[T]**. Since `PRD-290` the backend also stores `paused`: a module sets it on its agents while it is off, and the update route refuses it from a person on any other agent, so the control never writes it. An agent stored `paused` reads as Paused like any other status that is not active. | The backend tests only for active (§2). |
| D10 | The address carries the agent's number. | Names change and repeat. |
| D11 | Knowledge Base stays under `/documents`. | No address in use changes. |
| D12 | One agent page for both styles and all widths. | It is new, and built on tokens. |
| D13 | Recent activity reads the run feed. | Its present source is never written (§2). |
| D14 | Uptime, the Slack channel id and the fallback model, all drawn on the canvas, are left out. | D6, and `PRD-287` D17 for the fallback. |
| D15 | New agent is a short form, then the page. | Heartbeat, Activity and the session tool picker need a saved agent. |
| D18 | A session agent does not show Temperature, Max output tokens or the three Advanced values. The stored values are kept. | The page's own sentence says they do not apply to a session (§4.4), and D6. |
| D19 | The Runtime choice is drawn while the server says session mode is on, not by the edition's name. | A local install with session mode off draws the choice today and refuses the save (§4.4). |
| D20 | The heartbeat's Report to offers three choices: the workspace's notifications, Auto, and a webhook. The popup's extra choice per connected platform (Slack, Telegram) is removed. A stored value of that kind is shown as the workspace's notifications and is not changed. | Only `auto` and `webhook` pick a route. Every other value goes to the workspace's own notification channels, and the agent's value is not passed on (`orchestrator/services/heartbeat_service.py`, `services/heartbeats/notification.py`) **[T]**. D6. |

**Open:**

| # | Question | Recommendation |
|---|---|---|
| O1 | May a module's entry have sub-entries too? | No, changed on 3 Dec after reading the code. A module already gets its own section with an entry per page. Sub-entries would change the signed module manifest format, which installs on an earlier core would refuse. Nothing is built for it. |
| O2 | What does an installed theme show until its frame draws sub-entries? | The page keeps its tab row while such a theme is installed. |
| O3 | Are the two unused columns dropped from the database? | Decided: yes, three of them (D23). |
| O4 | Does the New agent form carry the Runtime choice where session mode is on? | Yes: one choice, drawn only there. A session agent saved with no other session field runs on the CLI's default model and the host's default folder, so the form needs nothing more. |
| O5 | Recent activity has no chats and no replies in rooms, because neither records its agent in a way a read can use. Does this PRD build the two links? | Decided: both are built (D24). |

---

## 8. How we will know it worked

- No file under `components/agents/` is over 800 lines, and the three popups and the Configuration tab are gone.
- Every field in §4.3 can be changed and saved from the page, and reads back after a reload.
- Each of the nine callers opens the right agent on the right tab.
- A viewer's page has no control that changes anything.
- With Studio, Classic and one kit theme, every sub-entry's page can be reached.
- A search of `orchestrator/` and `frontend/` for the names in §4.11 finds nothing.

---

## 9. Not checked

- Wave 1 in a browser. Nothing was run while it was built: its tests ran in CI only, and the page, the Back-button guard and the two narrower layouts were not looked at on a screen.
- Wave 2 in a browser. Nothing was run while it was built. Not looked at on a screen: where the rail's small menu opens beside the rail, the corner mark on a rail icon, the 44-pixel chevron and 48-pixel sub-entry rows of the phone menu, and Back and Forward between the Knowledge Base's sections and between Agent Management's pages.
- Agents beyond the cap of `PRD-287`'s cannot-run answer. One past the cap is not marked Error.
- The browser's Forward button with unsaved changes. The guard cannot tell Forward from Back, so Forward, then "Stay", leaves the history one entry out: the next Back lands on the page Forward was going to. Back, a link and closing the tab behave as §4.5 says.
- The designer's hand-off note. Only the canvas's frames were read.
- Live data. Whether any install still has workflow-execution rows that the old Recent activity would show was not looked at.
- Automatos Go's reader of `GET /api/menu`. It is expected to ignore a field it does not know **[I]**.
- Whether a client outside this repository sends the list's priority filter or the two removed status values.
- Where "Add AI credit" in the cannot-run band should lead on each edition. `PRD-287`'s read gives the fix for its four reasons; the credit reason has none yet.
- `PRD-287` Waves 3 to 5 as built, apart from the Model tab. §4.4 was read against `main @ 3fd579905` on 3 Dec 2026, after those waves merged. The rest of §2 and §4 was written from that PRD's text and is read again against `main` before the build starts.
- Whether any hosted or enterprise workspace holds an agent stored as a session. Before `PRD-287`, installing a template marked as a session agent copied it as one on any edition.
- Whether a session reads any of the five API settings. The three session files read (`core/cli_runtime.py`, `core/cli_presets.py`, `services/cli_host_service.py`) name none of them; the path from a ticket to the host was not traced end to end.
- The enterprise edition in a browser. Its rows in §4.4 come from the capability table and `PRD-287`'s text.
- What a mention does when the agent is Paused or cannot run. `PRD-289` does not say; the page's pause question should name it once that is settled.
- The look in a browser. Nothing was run.
- Wave 4 in a browser. The owner saw Waves 1 to 3 on the hosted product on 3 Dec 2026 and asked for the wide-screen arrangement (D30). Wave 4 itself was built without running anything: where each tab's columns stack, how the tiles fill, and whether the magnifier and the tab's ring are right were not looked at on a screen.
