# PRD-288: The module host — modules and their parts in one Studio

**Status:** Waves 1 to 3 are merged to `main`: Wave 1 in #1727 and Wave 2 in #1732 (both 2 Dec 2026), Wave 3 in #1738 (3 Dec 2026), with two fixes in #1729 and #1742. What each wave leaves open is in §9.6, §10.7 and §11.9. The PRD was written on 2 and 3 Dec 2026. It specifies core's share of the module design of 2 Dec 2026. Gerard accepted that design's recommendations on 2 Dec 2026, and they stand until he changes them; the decisions here (§7) follow them.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 22d01d5c7`, read on 2 Dec 2026. 288 is the next free number: 287 is "Models in one place". Also read: `automatos-enterprise` `main @ b77ce28` (ENT-005, ENT-010, `docs/war-room.md`, `docs/messaging.md`).
**Labels:** **[T]** read in code at `22d01d5c7`; **[E]** read in `automatos-enterprise` at `b77ce28`; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-150` (provider registry, not built), `PRD-155` (router manifest), `PRD-204` (Watches), `PRD-261` (themes and the theme host), `PRD-270` (Marketplace bundles), `PRD-274` (server keys), `PRD-277` (editions), `PRD-289` (team chat). In `automatos-enterprise`: ENT-005 (sockets), ENT-010 (module images and charts), ENT-013 (the module standard and the install tooling).

---

## 1. Introduction

### 1.1 Words

"Module" has meant several things. This PRD uses one meaning for each word:

- A **module** is what a customer switches on and sees in the sidebar: the War Room, for example. It has one id, one version and one manifest.
- A **part** fills one socket. A module is a named set of parts. The sockets of ENT-005 stay as they are **[E]**, and two are added: **screens** and **records** (§4.3).
- A part takes one of three **forms**:
  - **data:** agents, Playbooks, packs, record types, described pages;
  - **service:** a program in its own containers;
  - **built-in:** code compiled into core that a described page cannot express.
- The **module host** is the part of core that reads manifests, keeps the list of modules, and answers "may this workspace use this module?".

### 1.2 The problem

Core has no list of modules, no way to ask whether a workspace may use one, and no way for anything to add a sidebar entry **[T]**. Without these, a module needs its own copy of the frontend:

- **The sidebar is a fixed list in code.** The classic rail and the phone-width menu each keep their own list **[T]**.
- **Only a theme can add a page**, under `/x/...`, and only while it is the active theme **[T]**.
- **The browser cannot ask what an install has.** The edition is fixed when the frontend image is built **[T]**.
- **A module has nowhere to keep its own records** inside the platform.

This PRD builds the module host, the two new sockets and the loader for built-in parts. All of it is open core. Team chat, which the first real module is built on, is PRD-289.

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| Studio's sidebar | A fixed list of 11 items in three groups. An item can be gated by plan exposure or by role. The classic rail and the phone-width menu keep their own lists. | `frontend/lib/studio-menu.ts:48-95`, `components/layout/studio-sidebar.tsx` **[T]** |
| Themes' menus | Themes draw their menu from Studio's list through `useCoreNav()`. | `frontend/lib/theme-sdk/navigation.tsx:102` **[T]** |
| Pages from outside | Only a theme can add one. `registerRoute` serves it at `/x/<path>`, only while that theme is active. Theme code is not isolated. It is kept safe by review, signing and revocation. | `frontend/lib/theme-host/types.ts:21-29`, `docs/theme-host/security-model.md` **[T]** |
| What an install offers | The browser cannot ask: the edition is fixed at build time. Automatos Go can ask: core serves it a list of capabilities. | `frontend/lib/edition-name.ts`, `orchestrator/services/mobile/discovery.py` **[T]** |
| Pluggable code | Sign-in methods register through one table read at start. Nothing else does. No `entry_points` call. PRD-150's provider registry was never built. | `orchestrator/core/auth/sign_in_methods.py` **[T]** |
| Server keys | Keys bound to one workspace, with scopes. | `orchestrator/core/auth/scopes.py`, `api/api_keys.py` **[T]** |
| Reserved publishers | Themes already hold a reserved publisher id that only our signature may use. | `orchestrator/api/themes_import.py` **[T]** |
| Marketplace bundles | Member types are agent, tool, skill, plugin, Playbook and LLM. There is no module type. | `orchestrator/services/marketplace_bundles/schema.py:123` **[T]** |
| Plans | The hosted service sets what a workspace may use from its plan. | `orchestrator/config.py` (`PLAN_TIERS`), `services/plan_tiers.py` **[T]** |
| Install | A module's service is switched on in `versions.yaml` (ENT-010). The install tooling cannot yet take a new module; ENT-013 fixes that. | **[E]** |

---

## 3. Goals and non-goals

### Goals

- **One question, asked in one place.** Core answers "may this workspace use this module?" for the browser, the phone and the API.
- **One menu, served by core.** Studio, the classic rail, the phone-width menu, every theme and Automatos Go draw the same list, with a section for each module this person may use.
- **Two kinds of module page.** Described pages are data, drawn natively in Studio and on the phone. Built-in pages are compiled into Studio.
- **One record.** A module keeps its data in core, as module records. Core does audit, retention, export and erasure once, for every module.
- **Built-in code through one loader**, and core proved to build, start and pass its tests without it.

### Non-goals

- **Licensing.** On an enterprise install, the answer to "may this workspace use this module?" comes from code outside this PRD. Core's own answer is in §4.1.
- **Any module.** The War Room and the rest are specified elsewhere.
- **Team chat.** Rooms with people and agents in them, and agents that ask each other, are PRD-289.
- **The install tooling** that reads a manifest (ENT-013).
- **Page code loaded from a package at run time.** It would put reviewed-only code into a person's session at a regulated customer, and it gives the phone nothing. It stays a later option.
- **Building every shared-service gap ahead of need.** §4.8 lists them. Each one is built by the first module that needs it.

---

## 4. Design

### 4.1 The one question, served to the browser and the phone (Wave 1)

Core asks one question: **may this workspace use this module?** It has three answers, depending on where core runs:

| Where core runs | Who answers |
|---|---|
| Open core, any edition | Core's default: modules made only of data parts are allowed; no other module is known |
| An enterprise install | Code outside core, through the same question |
| The hosted service | The workspace's plan **[T]** |

- **`GET /api/modules`** lists every module the install knows, with its three states for this workspace (§4.4) and the reason for each that is false.
- **What the install offers.** The same answer joins the capabilities core already serves Automatos Go, and is served to the browser too. The browser then stops relying on what was fixed at build time **[I]**.

### 4.2 The manifest and the naming rule (Wave 1)

A module's manifest is `module.json`: the module card of ENT-005, on the Marketplace's bundle envelope, extended to list several parts **[E]**.

```json
{
  "bundle": 1,
  "type": "module",
  "externalId": "5f0c2a9e7b414d6f8a3e1c0b9d2f4a67",
  "version": "0.1.0",
  "name": "Example",
  "description": "One sentence a person reads on the Modules screen.",
  "category": "operations",
  "icon": "box",
  "tags": [],
  "publisher": {"name": "Automatos"},
  "module": {
    "schema": "automatos-module/v1",
    "id": "automatos.example",
    "needs": {"core": ">=0.14.0", "modules": [], "optional": []},
    "parts": [
      {"socket": "records", "form": "data", "files": [{"path": "records.json", "sha256": "..."}]},
      {"socket": "screens", "form": "data", "files": [{"path": "screens.json", "sha256": "..."}]},
      {"socket": "marketplace-item", "form": "data", "files": [{"path": "agents/helper.json", "sha256": "..."}]}
    ],
    "permissions": ["automatos.example:read", "automatos.example:manage"],
    "scopes": ["tasks:write"]
  }
}
```

- **The envelope is the Marketplace's own, unchanged** **[T]**: `externalId` is 32 hex characters, `publisher` is an object, and `category`, `icon` and `tags` are required. So the module's id, `<namespace>.<slug>`, is `module.id` (D12). §9.1 has the full rules.
- **Read as data.** Installing never runs a module's code.
- **Points at each part's file and never adds a field to it.** A pack stays a pack, a theme stays a theme **[E]**.
- **Holds no host, no key and nothing that exists only in one workspace** **[E]**.
- **`needs.modules` is hard.** The module is refused without those modules, and the refusal names both. **`needs.optional` is soft.** A page or agent that depends on an absent module is left out, and each one left out is reported.
- **The Marketplace gains a `module` type** in its bundle registry **[T]**.

**Everything a module adds is named from its id,** `<namespace>.<slug>`. A name outside it is refused when the manifest is read:

| What | Its name |
|---|---|
| Pages | `/m/<namespace>/<slug>/...` |
| API routes of built-in code | `/api/m/<namespace>/<slug>/...` |
| Permission keys | `<namespace>.<slug>:<name>` |
| Record types | `<namespace>.<slug>/<type>` |
| Agent tools | `<namespace>_<slug>_<name>` |
| Settings, scheduled jobs, retention classes | `<namespace>.<slug>:<name>` |
| Cluster namespace of a service | `automatos-m-<namespace>-<slug>` |

So a module adds and never replaces, two modules cannot collide, and everything a module owns can be found, switched off and removed by its name. The `automatos` namespace is ours: a manifest that uses it must carry our signature, as a theme's reserved publisher does today **[T]**.

### 4.3 Two new sockets: records and screens (Waves 1 and 3)

| Socket | Plugs into | Form | Why |
|---|---|---|---|
| **Records** | Core's store for module records | Data | No module has anywhere to keep its own findings, controls or assets inside the platform |
| **Screens** | Studio and Automatos Go | Data for described pages; built-in for the rest | No socket puts a page or a sidebar entry into Studio **[T]** |

A module's service (its own program) is also named as a part in the manifest, so the install tooling can read what a module brings. The program itself is ENT-010's **[E]**.

### 4.4 Three states, three owners, and the permission keys (Wave 1)

A person sees a module only when all three states hold, and their role holds one of its permission keys:

| State | Decided by | How |
|---|---|---|
| **Present** | The operator | The install has the module's parts: a release, a package, or one reviewed change to the install |
| **Allowed** | The contract | The answer to the one question (§4.1) |
| **On** | A workspace manager | The Modules screen, for this workspace |

Keeping them apart means a contract change, an install change and a workspace choice never wait on each other.

**The module key.** When a module is switched on in a workspace, core mints one server key for that module in that workspace.
- It holds only the scopes the manifest lists, and the person switching the module on sees that list first.
- Everything written with it is stamped with the module's id.
- It is revoked when the module is switched off.
- A service receives it as a file, as ENT-010 already requires **[E]**.
- New scopes: `records:read`, `records:write`, `audit:write`, `approvals:request` and `notify` **[I]**.

### 4.5 The Modules screen (Wave 1)

One screen lists every module the install knows, with its state and one action:

| State | Action | What happens |
|---|---|---|
| Not allowed | Ask for it | Shows who to contact. Nothing is sent anywhere |
| Allowed, not present | Request install | Files a board ticket for the operator, with the exact change to make |
| Present, off | Switch on | Immediate, after showing the module key's scopes |
| On | Switch off | Immediate |
| Read-only | — | Shows what still works |

**Removing is three steps that stand apart:**
1. **Switch off,** by a workspace manager. The module's menu entries go, its agents and schedules stop, and its key is revoked. Its records stay, and can be read and exported. Reversible.
2. **Uninstall,** by the operator. Its services are removed, and their disks stay until the customer deletes them **[E]**.
3. **Delete its data,** by an owner, after a fresh sign-in check. Offered only after an export. Audit rows are never deleted this way, and a retention rule always wins.

**Read-only.** When the one question answers "read-only" for a module, its pages and records can still be read and exported. Its agents, schedules and services stop writing. Nothing is deleted. In every state, sign-in works and audit is captured.

**Versions.** A module has its own version, apart from core's. Its manifest names the lowest core version it works with, and the host refuses a mismatch before anything changes.

### 4.6 One menu, served by core (Wave 1)

- **Core serves the menu:** its own entries, then a section for each module this person may use, from each manifest's menu entries.
- **Studio's sidebar, the classic rail and the phone-width menu** all read it, replacing their three fixed lists.
- **Every theme** gets module entries without a change, because themes draw their menu through `useCoreNav()` **[T]**.
- **Automatos Go** draws the same list natively.
- **An entry always opens a page.** Built-in pages arrive in Wave 2 and described pages in Wave 3. Until a module has one, the host draws its own plain page for the entry: the module's name, its version, its state and what is switched on **[I]**.

### 4.7 Module pages, module records and built-in code (Waves 2 and 3)

**Pages** live under `/m/<namespace>/<slug>/`. They render inside whichever theme is active, because a theme's frame wraps every page **[T]**.

| Kind | What it is | Who writes it | On the phone |
|---|---|---|---|
| **Described page** | Data: a page made from a fixed set of views (a list with filters, one record, a form, a timeline, tiles) over the module's records | Anyone | Drawn natively from the same description |
| **Built-in page** | A screen compiled into Studio, named by id in the manifest | Automatos only | Built natively in Go when it is needed there |

**A described page is a document, and so is a dashboard a person describes.** They are one build: one catalogue of views that core owns, one store of page documents, and two renderers (Studio in whichever theme is active, and Automatos Go natively) **[I]**.

- **Module pages are its first use.** We write them ourselves, so nothing depends on a model composing a good page. Their data is already in core, read when the page opens, so they need no feeds and no schedule. Core's permission keys decide what a viewer sees. Dashboards that people describe come second, on a catalogue and renderers that are already proved.
- **A module page needs more than tiles:** a list with filters, one record, a form, a timeline, buttons that run the module's named actions, and moving from a list to one record.
- **The limit.** A described page has components, data and named actions, and nothing scripted. It must not grow into a page builder with logic. Anything more is a built-in page.
- **The document format** is settled once, for module pages and described dashboards together, before Wave 3 starts. If an outside format is chosen, its gaps become stories in Wave 3: a React Native renderer, and a chart component in Automatos Go, which has none today. Module pages do not wait on someone else's renderer.

**A customer may change a module's page, never its data rules:**

- **The module ships its pages as default documents.** A workspace may keep its own version of any of them: drop a column, add a filter, or put a tile from one of its own connected tools beside the module's.
- **People change a page by hand or by asking Auto.** Auto can place only what is in the catalogue, so an edit cannot break the page.
- **The view only.** Record types, permission keys and actions stay the module's. A changed page shows a viewer only what that viewer's keys allow.
- **An upgrade never overwrites a workspace's version.** It says a newer default exists, and offers a comparison. There is always a way back to the default.
- **A module can lock a page.** A locked page cannot be changed by a workspace. A page that shows records named in the module's evidence map is locked by default, and a module unlocks it only by saying so, so that no module forgets.
- **On an enterprise install, a changed page that others will see** is compared with its last version and approved before it is shown.

**Module records** (Wave 3):
- A module declares its record types in a data part: each field's name and type, whether it is required, and whether it is sensitive.
- Core serves list, read, create, change and delete for each type, per workspace, behind the module's read and manage permission keys.
- Core writes the audit row, applies the retention rule, and removes the records when a workspace is erased. A module ships no table and no SQL.
- A module's service is a **worker**: it writes what it finds into core through the API with its module key, and keeps only its working state on its own disk. The screens read from core only. A screen never calls a module's service.

**The loader for built-in code** (Wave 2):
- Built-in parts register through one loader that runs when core starts, as sign-in methods do **[T]**.
- The loader hands a module a short list of functions:
  - add a route under its own prefix;
  - add a permission key, a record type, a scheduled job, an agent tool, a setting or a retention class;
  - add a hook that runs when a workspace or a person is erased;
  - add an action that needs approval;
  - add a menu entry.
- Each function puts the module's id on what it registers, and refuses a name outside it. Registration closes when start-up ends, and registering the same thing twice is an error.
- A built-in module that needs real tables keeps them in its own migration chain. Core's one Alembic head is untouched.
- **A CI job builds and tests core with the built-in code removed.** Core must build, start and pass its tests without it.

### 4.8 What a module may ask of each shared service

A module may assume open core (Auto, agents, the board, Playbooks, missions, the brain, knowledge, the Marketplace, themes and tools) at the version it names, plus whatever it lists under `needs`. Nothing else.

| Service | A module may | There today | Missing |
|---|---|---|---|
| Board | File a ticket for a person; read the tickets it filed | File, read and follow, with a server key **[T]** | A key that can only file a ticket for a person; comments; marking ticket text from a key as outside data |
| Approvals | Ask for an approval; fetch the grant | The grant table, and a person answering **[T]** | Any route to ask: grants are made inside core only **[T]** |
| Brain | Write and search facts, labelled with who may read them | Memory write and search with a server key **[T]** | Writing to the shared field from outside; wider scopes and labels |
| Audit and evidence | Write its own events; read only what it wrote | The audit table, written inside core **[T]** | A route to write; a writer that cannot fail silently; ticket changes in the log; tamper evidence; export |
| Auto and agents | Run an agent and get the result back | Yes, with a signed callback **[T]** | The input cap as a setting |
| Module records | Declare record types; manage its own records | Nothing | The whole store (§4.7) |
| Notifications | Tell a person, in the product or on the phone | Nothing from outside **[T]** | A route for a module key |
| Identity | Know which workspace it serves | A server key is bound to one workspace **[T]** | A key for the whole install, where a module needs one |

**Each gap is built by the first module that needs it,** as a story in that module's own spec. None is built ahead.

### 4.9 Team chat

The room itself is a change to core's own chat, so it is open core and not a module. It has its own PRD, PRD-289, and is built alongside this one.

---

## 5. User stories and waves

Every story ships with the test that fails without it. CI is the gate. Wave 1 is the smallest working host, proved with a throwaway module switched on and off. Team chat (PRD-289) does not depend on the host, and is built alongside these waves.

### Wave 1 — The smallest working host

- **US-101: The one question.** As core, I want one place that answers whether a workspace may use a module, so that the browser, the phone and the API agree.
  - [ ] `GET /api/modules` returns each module with present, allowed and on, and the reason for each that is false.
  - [ ] Core's default allows a module made only of data parts, and knows no other.
  - [ ] The answer reaches Automatos Go with the capabilities it already reads, and the browser from the same route.
- **US-102: The manifest and the naming rule.**
  - [ ] A manifest that breaks the schema or the naming rule is refused, with the name that broke it.
  - [ ] A manifest in the `automatos` namespace without our signature is refused.
  - [ ] A missing hard need refuses the module and names both modules. A missing optional need leaves out what depends on it and reports each item.
  - [ ] The Marketplace's bundle registry accepts the `module` type.
- **US-103: Three states and permission keys.**
  - [ ] A person sees a module only when it is present, allowed and on, and their role holds one of its permission keys.
  - [ ] Each state is changed only by its owner: the operator, the contract, a workspace manager.
- **US-104: The module key.**
  - [ ] Switching a module on mints one key for that module in that workspace, with only the manifest's scopes, after showing them.
  - [ ] Everything the key writes carries the module's id; switching off revokes it.
- **US-105: One menu, served by core.**
  - [ ] Studio's sidebar, the classic rail and the phone-width menu read the served menu; the three fixed lists are deleted.
  - [ ] A theme that uses `useCoreNav()` shows a module's entries with no change to the theme.
  - [ ] Automatos Go draws the same list.
  - [ ] A module's entry whose page is not built yet opens the host's own plain page, which names the module, its version and its state.
- **US-106: The Modules screen.** As a workspace manager, I want to see every module and switch on the ones we may use, so that I need not ask anyone for a switch.
  - [ ] Each state shows its one action, as in §4.5. "Request install" files one ticket for the operator, with the exact change, and asking twice files no second ticket.
  - [ ] Switching off keeps every record. Switched on again, the module shows them all.
  - [ ] Deleting a module's data needs an owner, a fresh sign-in check and an export first, and never deletes audit rows.
  - [ ] In read-only, reads and export work and writes are refused with a reason.
- **US-107: Proved with a throwaway module.**
  - [ ] A test module, made of data parts, is switched on and off in a test, and every check above passes against it.

### Wave 2 — Built-in code

- **US-201: The loader.**
  - [ ] Built-in parts register at start through the loader's functions. A name outside the module's id, a second registration, or a registration after start-up are each refused.
  - [ ] A built-in route is reachable only under `/api/m/<namespace>/<slug>/`, and only while the module is on for the workspace.
  - [ ] A built-in module's tables live in their own migration chain, and core's single-head tests are unchanged.
- **US-202: Core runs without it.**
  - [ ] A CI job removes the built-in code, then builds, starts and tests core, and passes.
- **US-203: Built-in pages.**
  - [ ] A built-in page named in a manifest renders under `/m/<namespace>/<slug>/` inside the active theme's frame, and says why when the module is off.

### Wave 3 — Records and described pages

- **US-301: Module records.**
  - [ ] A module's record types are read from its data part. Core serves list, read, create, change and delete for each, per workspace, behind the module's permission keys.
  - [ ] Every write is audited with the module's id. Retention rules apply, and erasing a workspace removes its records.
  - [ ] A module key reads and writes only its own module's records.
- **US-302: Described pages.**
  - [ ] A page described as data, from the catalogue's views, renders in Studio inside the active theme and natively in Automatos Go.
  - [ ] Module pages and described dashboards use the same catalogue, the same store of page documents and the same two renderers; there is no second copy of any of them.
  - [ ] A description that names a view or a record type the module does not have, or that holds anything scripted, is refused.
  - [ ] A button on a page can run only an action the module names, and only for a viewer whose keys allow it.
- **US-303: A workspace's own version of a page.** As a workspace manager, I want to change how a module's page looks for us, so that it fits how we work, without touching what the module does.
  - [ ] A workspace can keep its own version of a page, by hand or by asking Auto, and it is the one shown.
  - [ ] A change to a record type, a permission key or an action through a page is refused.
  - [ ] An upgrade with a newer default leaves the workspace's version as it is, says a newer default exists and offers a comparison. Going back to the default is one action.
  - [ ] A locked page cannot be changed by a workspace.
  - [ ] On an enterprise install, a changed page that others will see is compared with its last version and approved before it is shown.

---

## 6. Changes that need the maintainer's yes

AGENTS.md asks for a maintainer's yes before these:

- **Permissions.** Permission keys per module, the module key and its new scopes.
- **New tables.** Module records, and the store of page documents.
- **A new route family:** `/api/modules`, `/api/m/<namespace>/<slug>/` and the records routes.
- **A new Marketplace type:** `module`.

---

## 7. Decisions

These follow the module design of 2 Dec 2026. Gerard accepted its recommendations on 2 Dec 2026, and they stand until he changes them.

| # | Decision | Decided |
|---|---|---|
| D1 | Words | A module is what a customer switches on. A part fills a socket. ENT-005's sockets keep their rules |
| D2 | Screens | The menu is data served by core. Module pages are described or built-in. Page code loaded at run time is left for later |
| D3 | A module's data | In core, as module records. A module's service is a worker, never a backend for screens |
| D4 | Who switches it on | A workspace manager, for that workspace. Present and allowed are decided by the operator and the contract |
| D5 | Adding from inside the product | Immediate when present. Otherwise a ticket for the operator. The product never changes the cluster |
| D6 | Naming | Everything a module adds is named from its id. A module adds and never replaces |
| D7 | Shared-service gaps | Each is built by the first module that needs it |
| D8 | Team chat | Open core, a change to core's own chat. Its own PRD (PRD-289), built alongside this one |
| D9 | Described pages and described dashboards | One build: one catalogue, one store of page documents, two renderers. Module pages are its first use; dashboards people describe come second |
| D10 | May a customer change a module's pages? | Yes, the view only, never the data rules. An upgrade never overwrites a workspace's version, and a module can lock a page. A page that shows a module's evidence is locked by default |
| D11 | The page document format | Settled once, for module pages and described dashboards together, before Wave 3. An outside format's missing renderers become Wave 3 stories. Settled as D33 |

**Made while planning the Wave 1 build (2 Dec 2026), from a read of the code.** Each is a recommendation that stands until Gerard changes it. §9 has the detail.

| # | Decision | Decided |
|---|---|---|
| D12 | Where the module's id is written | In the body, as `module.id`. The Marketplace's envelope is not changed: its `externalId` stays 32 hex characters |
| D13 | Whose signature the `automatos` namespace needs | A key in the install's list of trusted signing keys, the list themes use. The signed text names its own form, so a theme's signature is never a module's. No admin may add an unsigned `automatos` module |
| D14 | The core version a module needs | `>=X.Y.Z` only. A build with no release version (a development build) cannot be compared: the module is accepted and its row says the version is unknown |
| D15 | Which scopes a manifest may list | Only scopes core can already give a server key. `records`, `audit`, `approvals` and `notify` scopes arrive with the routes that honour them |
| D16 | Which roles hold a module's permission keys | By the key's name: `read` from viewer up, `write` from editor up, `manage` and every other name for admins and owners. A workspace cannot change this yet |
| D17 | What a module key is | A server key that carries its module's id. Switching on asks for a fresh sign-in check, as making a key does. The key is refused when its module is not present, allowed and on, and its writes are refused while the module is read-only. Each write it makes leaves an audit row that names the module |
| D18 | The hosted answer | A plan may carry a list of module ids, and then allows exactly those. A plan with no list gives core's default answer. No plan is changed in Wave 1 |
| D19 | Which list is the one menu | Studio's, as it is today: the same entries, labels, groups and order. The classic rail and the classic phone menu keep their icons, their short labels and their own Docs and Settings links. §9.4 lists what changes on them |
| D20 | What Automatos Go draws | Its own rows, as today, then a section for each module. Core's web entries have no native page on the phone, and Go shows no row that opens nothing |
| D21 | Where the Modules screen is | A tab in Settings |
| D22 | What discovery says | That this install serves a menu and modules. Which modules it has is told only to a signed-in person |
| D23 | A module's menu entries in Wave 1 | One, the module's own page. More arrive with built-in pages (Wave 2) and described pages (Wave 3) |
| D24 | How the operator adds a module | One route takes a module's package: its manifest and the files it lists. A manifest alone makes the module known and not present, so a workspace can ask for it |

**Made while planning the Wave 2 build (2 Dec 2026), from a read of `main @ 83d9db9e6`.** Each is a recommendation that stands until Gerard changes it. §10 has the detail.

| # | Decision | Decided |
|---|---|---|
| D25 | Where built-in code lives, and how core finds it | In an `ee/` folder, as decided on 19 Nov 2026. Core loads the packages one setting names, `BUILT_IN_MODULES`, which is empty by default. Wave 2 writes nothing in `ee/`: it builds the loader and proves it with a throwaway module that lives in the tests |
| D26 | When registration closes | As soon as the loader has run, while the app is being imported, so before the first request. A route can only be added then |
| D27 | Which functions the loader has in Wave 2 | A route, a permission gate for a route, a page, a job handler and the module's own tables. The rest of §4.7's list (an agent tool, a scheduled job, a setting, a retention class, an erase hook, an action that needs approval, a record type) each arrive with the first built-in module that needs it, as D7 says of the shared services |
| D28 | How a manifest names a built-in page | A built-in `screens` part lists its `pages`: each an id, a path under the module's own, a label, and whether it is in the menu |
| D29 | What a built-in route answers when the module is not on | 404, as for a page that is not there. While the module is read-only its reads answer and its writes are refused with the reason. Each route names the permission key it needs |
| D30 | A built-in module's tables | Its own migration chain, its own version table, and its own metadata, apart from core's. Every table is named from the module's id, in a form that marks where the id ends. The chain runs after core's, in the same step of a deploy |
| D31 | What proves core runs without built-in code | Built-in code is loaded only when the setting names it, so every lane of CI already builds, starts and tests core without it. Two guards hold that: nothing in core may import the built-in folder, and the jobs that test core delete the folder first |
| D32 | When a module with a built-in part is present | When its package is loaded on this install and every page its manifest names is one the build registered |

**Made while planning the Wave 3 build (3 Dec 2026), from a read of `main @ 815dc30f3` and of the A2UI 1.0 specification.** Each is a recommendation that stands until Gerard changes it. §11 has the detail.

| # | Decision | Decided |
|---|---|---|
| D33 | The page document format (settles D11) | Core's own stored document, `automatos-page/v1`, built on A2UI 1.0's component model: a flat list of components, each with an id and a name from a catalogue core owns, children by id, one root, actions by name, nothing scripted. Not A2UI's own messages as the stored form: its specification, as read on 3 Dec 2026, describes a stream of messages between an agent and a renderer and no saved document; the project lists no official React Native renderer; and a module page's data is read from core by the viewer's keys. A page converts to A2UI messages without loss, so dashboards people describe can speak A2UI at the edge |
| D34 | Where record types are declared, and where records live | In the files of the module's `records` data part. One table holds every module's records, checked against the type when written. An upgrade never rewrites a record |
| D35 | Which keys guard a record type | Each type names the key to read it and the key to change it: `read` and `manage` unless it says otherwise. A workspace manager can also read and export in every state of the module, because the records are the workspace's |
| D36 | A sensitive field | Its value is never in an audit row or a log. It is served to those who may change the type, to a manager's export and to the module's own key; for anyone else it is left out and named |
| D37 | Retention | A type may say how long a record must be kept (`keep_days`: it cannot be deleted sooner, whoever asks) and after how long it is removed (`remove_after_days`: a daily job removes it). Core has no retention rules shared across tables today, so this is the type's own rule. Erasing the whole workspace still removes everything |
| D38 | A module's actions | A declared change to one record: the fields it sets, the key it needs, a sentence to confirm. A button can run nothing else |
| D39 | Deleting a module's data | The owner, after a fresh sign-in check, and only after an export that finished later than the newest change. Records only: never an audit row, never a record its type still keeps |
| D40 | How a manifest names a described page | A data `screens` part lists its pages as a built-in one does, and each names the file that is its document. Records files and page documents are checked when the package's files arrive |
| D41 | A workspace's own version of a page | The whole document, saved as a new row each time, with the digest of the default it was made from. The last one is shown. A newer default never replaces it. A page that shows an evidence type is locked unless its document says it is not |
| D42 | Approval of a changed page on an enterprise install | An edition capability. A saved version waits until another manager approves it, on the page, beside what is shown now. It is not listed in the Command Center's approvals |
| D43 | Changing a page by asking Auto | Two tools: read a page, save a workspace's version. The second is for a manager, asks first, and runs the route's own checks |
| D44 | New scopes for a server key | `records:read` and `records:write`, as D15 said they would arrive with their routes. A module's key reaches only its own module's records |
| D45 | A workspace move | Does not carry a module's records or a workspace's page versions, as it does not carry which modules are on |

---

## 8. How we will know it worked

- **A module needs no change to the host.** The first real module adds its parts without changing the menu, the Modules screen or the loader. If it needs a change, the host was missing something, and this PRD is updated.
- **One menu everywhere.** Studio, the classic rail, the phone-width menu, every theme and Automatos Go show the same module entries.
- **Core runs alone.** The CI job that removes built-in code stays green.

---

## 9. The Wave 1 contract

Written on 2 Dec 2026 while planning the Wave 1 build, from a read of `main @ 22d01d5c7`. It says exactly what Wave 1 builds. Where it differs from §4, this section holds, and §7 records the difference as a decision (D12 to D24).

### 9.1 The manifest

The manifest is checked in two steps: its shape, by the Marketplace's own bundle check with a new `module` type **[T]** (`services/marketplace_bundles/schema.py`, `validate.py`); then its meaning, by the module host. A refusal for shape names the field. A refusal for meaning names the field and the name that broke the rule.

**The body, `module`:**

| Field | Rule |
|---|---|
| `schema` | `automatos-module/v1` |
| `id` | `<namespace>.<slug>`. The namespace is a lower-case letter, then up to 19 letters or digits, with no hyphen. The slug is a lower-case letter, then up to 29 letters, digits or hyphens; it does not end in a hyphen and never has two in a row. So the cluster namespace `automatos-m-<namespace>-<slug>` fits in 63 characters, and no two ids share one |
| `needs.core` | `>=X.Y.Z` |
| `needs.modules`, `needs.optional` | Module ids, at most 20 in each. No id is in both, and none is the module's own |
| `parts` | 1 to 50 |
| `permissions` | At most 20. Each is `<id>:<name>`, the name a lower-case letter then up to 31 letters, digits, `_` or `-` |
| `scopes` | At most 20. Each is a scope core can give a server key today (D15) |

**A part:**

| Field | Rule |
|---|---|
| `socket` | One of `theme`, `marketplace-item`, `partner-pack`, `signal-source`, `fix-template`, `adapter`, `metric-source`, `records`, `screens`, `service` |
| `form` | `data`, `service` or `built-in`. `records` takes only `data`; `screens` takes `data` or `built-in`; `service` takes only `service` |
| `files` | A data part lists 1 to 100 files, each a relative `path` and its `sha256`. A path appears once in a manifest. A service part lists none |
| `chart`, `images` | A service part names its chart and its images. No other part does |
| `needs` | Optional. Module ids from `needs.optional`: the part is left out while one of them is absent |

**The signature** travels beside the manifest, never inside it:

```json
{"form": "automatos-module-signature/v1", "algorithm": "ed25519", "keyId": "ed25519:…", "signature": "…"}
```

- It is an Ed25519 signature over the canonical text of `{form, id, version, digest}`. The digest is the sha256 of the manifest's canonical bytes, so it covers every file the manifest lists.
- It is checked against the install's trusted signing keys, the list themes use **[T]** (`services/themes/signature_verify.py`). A key the revocation feed has revoked does not count.
- **The `automatos` namespace** is refused without a signature that an active key verifies. Nobody's role changes that (D13).
- **Any other namespace** may be unsigned, and its row then says "not reviewed". A signature that does not verify is refused, and so is an empty one.
- **A key revoked after a package was added stops counting.** The module's row then says "not reviewed", and a module in the `automatos` namespace is no longer present, so it is hidden and its key is refused.

**Needs:**
- A package whose hard need the install does not know is refused, and the refusal names both modules.
- A module is not switched on while a hard need is off in that workspace, and not switched off while a module that needs it is on. Each refusal names both.
- A part whose `needs` names an absent optional module is left out. The module's row lists each part left out and the module it waits for.

**The core version.** Core's version is `AUTOMATOS_VERSION` **[T]**. On a release build it is `X.Y.Z`, and a module that needs a newer one is refused before anything is stored. On any other build it is `dev` or a commit id and cannot be compared: the module is accepted, and its row says the version is unknown (D14).

### 9.2 What is stored

| Table | Holds |
|---|---|
| `module_packages` | One row for each module the install knows: its id, version, manifest, the text of its files, the key that signed it, and whether the operator has confirmed its services run |
| `workspace_modules` | One row for a workspace and a module: on or off, who switched it and when, and the open install request |
| `sdk_api_keys.module_id` | New, empty for every key that exists. It marks a module's key |

A package's files are data and are stored as text. Wave 1 checks each against its `sha256` and holds it. Nothing reads inside a records or a screens file before Wave 3.

**Present** means: every file the manifest lists is stored (each was checked against its `sha256` when the package was added); the operator has confirmed every service part; and the module has no built-in part, because nothing loads one before Wave 2. A manifest alone, with no files, is a module the install knows and does not have (D24).

### 9.3 Routes

Every route is scoped to the caller's workspace.

| Route | Who | What it does |
|---|---|---|
| `GET /api/modules` | Any member | Every module the install knows, with its states for this workspace |
| `GET /api/modules/{id}` | Any member | One module |
| `POST /api/modules/{id}/on` | A workspace manager, after a fresh sign-in check | Switches it on. The body carries the scopes the person was shown; when they are not the manifest's, nothing happens and the answer says to look again. Mints the module key when the manifest lists scopes, and returns the secret once |
| `POST /api/modules/{id}/off` | A workspace manager | Switches it off and revokes its key. Deletes nothing else. It works for a module whose package is gone |
| `POST /api/modules/{id}/install-request` | A workspace manager | Files one board ticket for the operator, or returns the one already open |
| `PUT /api/modules/{id}/package` | A system admin, after a fresh sign-in check | Adds or replaces the module's package: `{manifest, files, signature, services_confirmed}` |
| `DELETE /api/modules/{id}/package` | A system admin, after a fresh sign-in check | Removes the package. In every workspace the module is switched off and its key is revoked. Each workspace's row stays |
| `GET /api/menu` | Any member | The menu (§9.4) |

"A workspace manager" holds `workspace:manage` **[T]**. "A system admin" passes `require_system_admin` **[T]**. A server key reaches none of these routes.

**A module's row:**

```json
{
  "id": "automatos.example", "name": "Example", "description": "…", "icon": "box",
  "version": "0.1.0", "publisher": "Automatos", "reviewed": true,
  "href": "/m/automatos/example",
  "state": "off",
  "present": {"value": true, "reason": null},
  "allowed": {"value": true, "reason": null},
  "on": {"value": false, "reason": null},
  "read_only": false,
  "visible": false,
  "core_version": {"needs": ">=0.14.0", "known": true},
  "needs": {"modules": [], "optional": []},
  "parts": [{"socket": "records", "form": "data", "files": ["records.json"], "left_out_for": null}],
  "permissions": ["automatos.example:read", "automatos.example:manage"],
  "scopes": ["tasks:write"],
  "key": null,
  "install_request": null,
  "contact": null
}
```

- `state` is the one word the Modules screen shows: `not_allowed`, `not_present`, `off`, `on` or `read_only`, tried in that order except that `read_only` comes before `off` and `on`.
- A `reason` is a sentence for a person, present whenever its `value` is false.
- `visible` is true when the module is present, allowed and on, and the caller's role holds one of its permission keys (D16). A module that lists no permission key is visible to no one.
- `key` is `{id, prefix, scopes_match}` while the module is on and has a key, and only a workspace manager is told. `scopes_match` is false after an upgrade changed the manifest's scopes: a minted key is never widened, and the row says to switch the module off and on again.
- `install_request` is `{task_id, number}` while a request is open.
- `contact` is the install's `MODULES_CONTACT` setting, shown under "Ask for it".

**What each route answers:**
- `GET /api/modules`: `{"modules": [<row>, …]}`. `GET /api/modules/{id}`: the row.
- Switching on: `{"module": <row>, "key": {"id", "prefix", "secret"} | null}`. Switching off: `{"module": <row>}`, or `{"module": null}` when the install no longer holds the module's package.
- An install request: `{"task_id", "number", "already_filed"}`.
- Adding a package: the module's row. Removing one: `{"removed": "<id>"}`.
- A refusal is a 409 or a 422 whose `detail` is one sentence for a person. A module the install does not know is a 404.

**The install request** is a board ticket in the asking workspace: in the Inbox, for a person to review, tagged `module-install` and `module:<id>`. Its text names the module and version, what the install is missing, and the change that adds it. Asking again while that ticket is open returns it and files nothing.

**The module key** (D17):
- It is a server key named for its module, holding exactly the manifest's scopes.
- A manager cannot revoke it from the API keys screen: the answer says to switch the module off.
- A request made with it is refused, with the reason, when its module is not present, allowed and on in that workspace. While the module is read-only, its reads work and its writes are refused.
- A key that holds a scope its module's manifest no longer lists is refused, with a sentence saying to switch the module off and on again. That happens when a package is replaced by one that lists fewer scopes.
- The widget routes (a widget's session, a widget's chat, the blog) refuse a module's key outright. A widget session outlives its key, so no session is ever made from one.
- Each write it makes leaves an audit row that names the module, the key and the route. The row is written before the write runs, so it records that the write was let through. If the row cannot be written, the write is refused.
- A ticket it files is also tagged `module:<id>`.
- A module whose manifest lists no scope is switched on with no key. Switching on a module that is already on answers its row and mints nothing.

**Audit.** Adding and removing a package, switching on and off, and an install request each write an audit row.

### 9.4 The menu

```json
{
  "schema": "automatos-menu/v1",
  "sections": [
    {"id": "operations", "label": "OPERATIONS", "module": null, "entries": [
      {"id": "chat", "label": "Chat", "short_label": "Chat", "description": "Your AI workspace",
       "href": "/chat", "icon": "messages-square", "icon_key": "nav_chat", "external": false, "match": ["/chat"]}
    ]},
    {"id": "automatos.example", "label": "EXAMPLE",
     "module": {"id": "automatos.example", "name": "Example", "version": "0.1.0", "read_only": false},
     "entries": [
      {"id": "automatos.example", "label": "Example", "short_label": "Example", "description": "…",
       "href": "/m/automatos/example", "icon": "box", "icon_key": null, "external": false, "match": ["/m/automatos/example"]}
    ]}
  ],
  "footer": [
    {"id": "docs", "label": "Docs", "short_label": "Docs", "description": null,
     "href": "https://docs.automatos.app", "icon": "book-open", "icon_key": null, "external": true, "match": []}
  ]
}
```

- **Core's entries are Studio's menu as it is today** **[T]** (`frontend/lib/studio-menu.ts`): the same eleven entries in three groups, and Docs and Settings at the foot (D19).
- **Core decides who sees an entry**, with the rules the browser applies today: Team needs an edition with several people and a plan that shows it; Analytics needs a plan that shows it; Workspace Admin needs the hosted edition (a new edition capability, `all_workspaces_admin`) and a system admin; Settings needs a system admin. A plan hides an entry only when it says so.
- **`match`** lists the path prefixes an entry is active on: its own page, the pages under it, and for some entries other pages that belong to it (a mission's page belongs to Assignments). It replaces the rules written in the browser today, with the same results.
- **`icon`** is a name the browser and the phone map to their own icon. An unknown name draws a default. **`icon_key`** is the name an admin's icon setting uses for a core entry **[T]**.
- **A module's section** comes after core's, one for each module the caller may see, with one entry in Wave 1 (D23).

**In the browser:**
- The three fixed lists are deleted. Studio's sidebar, the classic rail, the classic phone menu and `useCoreNav()` read this document.
- The last menu a person was served is kept on their device and drawn at once on the next visit, then refreshed. If no menu can be loaded and none is kept, the rail says so and offers to try again.
- `useCoreNav()` and `resolveActiveNavId()` keep their shapes, so no theme and no SDK version changes. A module's section reaches a theme as one more group.

**What changes on the classic rail and the classic phone menu,** because their lists differ from Studio's today:
- Both say "Command Centre", as Studio does, and show Studio's one-line descriptions.
- The classic phone menu takes Studio's order, and shows Workspace Admin to a system admin on the hosted edition.
- An entry is marked active on its sub-pages too, as in Studio.
- On a first visit, before any menu is kept on the device, all three menus are empty until core answers.
- Unchanged: each rail's icons and an admin's own icon choices, the phone menu's short labels, the Chat History button, and the Docs and Settings links at the foot of both.

**A module's page in Wave 1** is the host's own, at `/m/<namespace>/<slug>`: the module's name, version and state, the parts it has, and any part left out. When the caller may not see the module, the page says why.

### 9.5 The one question

`may_use(workspace, module)` answers `allowed`, `read_only` and a reason.

| Order | Who answers | The answer |
|---|---|---|
| 1 | A provider registered at start-up (none in open core) | Its own |
| 2 | The hosted edition | The workspace's plan: a plan that lists module ids allows those and no others (an empty list allows none); a plan with no list gives core's default (D18) |
| 3 | Core's default | A module made only of data parts is allowed. Any other is not, and the reason says so |

Registration closes when start-up ends, and a second provider is an error, as for sign-in methods **[T]**.

### 9.6 What Wave 1 leaves open

Each of these is Gerard's to decide. None is settled by this section.

1. **Three boxes of US-106 speak of records.** They are "switching off keeps every record", "deleting a module's data" and "export in read-only". Module records arrive in Wave 3 (US-301), so before then a module has no records to keep, export or delete. Wave 1 proves what exists: switching off deletes nothing (the module's state, the tickets it filed and its audit rows all stay), and a read-only module's key cannot write. Recommended: prove the three boxes with US-301.
2. **No story puts a module's agents, Playbooks or packs into a workspace.** §4.5 says a switched-off module's agents and schedules stop, which assumes switching on installed them. No story in any wave does. Wave 1 stores those files and lists them on the module's page. Recommended: a story of its own, built before the first real module.
3. **Automatos Go.** Core serves the menu and tells the phone it does. Drawing it is a change in the Go repository (D20).
4. **The browser's edition.** The menu no longer depends on what was fixed when the frontend was built. Everything else that does (the sign-in pages, for one) is unchanged.
5. **The operator has no screen.** A package is added through its route.
6. **Who reads an install request on the hosted service.** The ticket is filed on the asking workspace's own board. On an enterprise install the operator is the customer's own team, who can be members of that workspace. On the hosted service the operator is Automatos, who does not read a customer's board. The design assumes every module is already present there, so the request should not arise; if it does, nobody is told.

---

## 10. The Wave 2 contract

Written on 2 Dec 2026 while planning the Wave 2 build, from a read of `main @ 83d9db9e6`. It says exactly what Wave 2 builds. Where it differs from §4.7, this section holds, and §7 records the difference as a decision (D25 to D32).

**No paid code is written in this wave.** The loader, the page seam and the guards are open core. The built-in module they are proved with lives in the tests and ships in no image.

### 10.1 A built-in package

A built-in module's code is a Python package. Core imports the packages `BUILT_IN_MODULES` names, a comma-separated setting that is empty by default (D25).

```python
MODULE_ID = "automatos.example"

def register(host):
    host.add_routes(router)                       # served under /api/m/automatos/example/
    host.add_page("overview")                     # a screen this build ships
    host.add_job("sweep", sweep, max_attempts=3)  # the job kind automatos.example:sweep
    host.add_tables(metadata, MIGRATIONS)         # its own tables and their chain
```

- **The loader runs once, while the app is being imported,** right after core's routers are mounted **[T]** (`main.py`, `mount_manifest_routers`). A route can only be added then. It imports each package, hands `register` a host for that package's `MODULE_ID`, and closes the registry when the last one returns (D26).
- **A package that cannot be imported, or whose `register` fails, stops the app from starting,** with the package named. The app is never half loaded.
- **Every function puts the module's id on what it registers.** A name outside the id, the same thing registered twice, and a registration after the registry closed are each an error that names what was refused.
- **Two packages with the same `MODULE_ID`** are an error.
- **Built-in code is trusted code.** It runs inside the app with the app's own rights: its process, its settings and its database. The checks in this section catch mistakes; they are not a sandbox. An operator loads only a package they would let change core.
- **A built-in module is not allowed by core's default answer,** which allows only a module made of data parts (§9.5). The code that answers the one question on an enterprise install is itself built-in: it registers its answer in §9.5's registry from its own `register`.

### 10.2 The functions the loader hands a module (D27)

| Function | What it registers | The rule |
|---|---|---|
| `add_routes(router)` | The module's routes | Once for a module. Core mounts the router under `/api/m/<namespace>/<slug>/` and puts the module's gate on every route in it (§10.3). The module cannot choose another prefix |
| `permission(name)` | A gate for one route | Returns the dependency a route declares: the caller's role must hold `<id>:<name>` (D16). A route in a built-in router with no such gate stops the app from starting |
| `add_page(page_id)` | A screen this build ships | The id a manifest's page names (§10.4). The screen itself is in the browser's bundle, under the same id |
| `add_job(name, handler, …)` | A handler on the durable queue | The job kind is `<id>:<name>`. It takes the queue's own options **[T]** (`core/jobs/registry.py`) |
| `add_tables(metadata, migrations)` | The module's own tables and their chain | Once for a module (§10.5) |

Not in this wave, each to arrive with the first built-in module that needs it: an agent tool, a scheduled job, a setting, a retention class, a hook that runs when a workspace or a person is erased, an action that needs approval, and a record type (which arrives with the store in Wave 3).

### 10.3 The gate on a built-in route (D29)

Every route under `/api/m/<namespace>/<slug>/` answers only while the module is present, allowed and on in the caller's workspace.

- **Not on:** 404, with a sentence saying the module is not on in this workspace.
- **Read-only:** GET and HEAD answer. Every other method is refused with the reason.
- **The caller is a signed-in member,** in one workspace. A server key reaches no built-in route in this wave, and a caller acting across all workspaces is refused.
- **The permission key** a route names is checked after that, by the role rule of D16.
- **What stops the app from starting:** a route with no permission key; a route that changes something (any method but GET or HEAD) and names only the `read` key, which a viewer holds; a route that declares OPTIONS; and a route that is not an HTTP route of the module's own router.

### 10.4 Built-in pages

A built-in `screens` part lists its pages (D28):

```json
{"socket": "screens", "form": "built-in", "pages": [
  {"id": "overview", "path": "", "label": "Overview", "menu": true},
  {"id": "incident", "path": "incidents", "label": "Incidents", "menu": true}
]}
```

| Field | Rule |
|---|---|
| `pages` | 1 to 50, and only on a built-in `screens` part |
| `id` | A lower-case letter, then up to 31 letters, digits or hyphens. Once in a manifest |
| `path` | The page's path under `/m/<namespace>/<slug>/`: empty for the module's own page, or up to four segments of lower-case letters, digits and hyphens. Once in a manifest |
| `label` | 1 to 60 characters, at least one of them visible, and no control character |
| `menu` | Whether the page has an entry in the module's section of the menu |

- **The row** of a module (§9.3) gives each part its `pages`, each with its `href`.
- **The menu** (§9.4) gives a module's section one entry for each page whose `menu` is true, in the manifest's order. A module with no such page keeps the one entry it has today. The pages of a part that is left out (§9.1) get no entry, and the browser does not draw them. An entry is active on its own page and the pages under it; the longer match wins **[T]** (`frontend/lib/menu/active.ts`).
- **In the browser,** `/m/<namespace>/<slug>/<path>` draws the screen the build ships for that page's id, inside `MainLayout`, so inside whichever theme is active **[T]**. When the caller may not use the module, the page says why, as the host's own page does today. A path no page names draws the host's own page.
- **The screens are compiled in through one file,** `frontend/lib/modules/built-in-pages.ts`: a map from `<module id>/<page id>` to the screen's lazy import. It is committed empty. A build that has an `ee/` folder writes it again from that folder before it builds. So an app with the folder deleted still builds.
- **Present** (D32): a module with a built-in part is present when its package is loaded and every page its manifest names is one `add_page` registered. Otherwise its reason says what this build lacks.

### 10.5 A built-in module's own tables (D30)

- **Its own metadata.** Core creates every table on its own model base at each start **[T]** (`core/database/database.py`, `create_tables`). A module's tables are on metadata of their own, so only the module's chain creates them.
- **Named from the id.** Every table is `m_<namespace>__<slug>__<name>`: two underscores after the namespace and two after the slug, and a hyphen in the slug written as one underscore. A name holds no two underscores in a row. So the pair always marks where the id ends, and no module's tables can fall inside another's names. Another name is refused when the tables are registered, and a migration that makes or drops a table outside the module's own, or in another schema, is refused and undone. That check compares table names before and after: it catches a mistake, and it does not stop a migration from changing a table that already exists (§10.1).
- **Its own chain.** The module's migrations are in its own folder, and its version table is `m_<namespace>__<slug>__version`. Core's `alembic/versions`, its one head and the tests that pin it are untouched.
- **Run with core's.** The step of a deploy that runs core's migrations **[T]** (`docker-entrypoint.sh`) then runs each loaded module's chain, one chain at a time across the install, so two replicas that start together cannot run one twice. With no built-in module it does nothing.
- **Erased with the workspace.** A table with a `workspace_id` column is found and emptied when a workspace is erased, as core's are **[T]** (`services/workspace_purge.py`).

### 10.6 Core runs without it (D31)

- **Nothing loads built-in code unless the setting names it,** and no test or image of core sets it. So every lane already builds, starts and tests core without built-in code.
- **Guard one:** a test fails when any file of core imports the built-in folder. The backend has one; the browser side has one, which allows only the generated file of §10.4.
- **Guard two:** the jobs that test core (the backend's shards and the frontend's) delete `orchestrator/ee` and `frontend/ee` as their first step. So every test of core runs with the folders gone, at no extra cost. While neither folder exists the step does nothing.

### 10.7 What Wave 2 leaves open

Each of these is Gerard's to decide.

1. **The rest of the loader's functions** (D27). Seven of §4.7's list are not built. Each opens a seam in a part of core that has no built-in caller yet: the tool plane, the scheduler, erasure. Recommended: each arrives with the first module that needs it.
2. **A built-in page in the browser lane.** No built-in page exists to load there. The page seam is proved by unit tests with a screen that lives in the tests.
3. **A person's erasure.** The hook that runs when a person is erased is one of the seven functions above. Until it exists, a built-in module's tables are handled as core's own are.

---

## 11. The Wave 3 contract

This is what Wave 3 builds, in the detail a builder needs. It was written on 3 Dec 2026 from a read of `main @ 815dc30f3`. Decisions D33 to D45 are in §7.

Wave 3 adds no built-in code and nothing in an `ee/` folder. A module made only of data parts can now keep records and ship pages.

### 11.1 Record types

A `records` data part's files declare the module's record types. Each file is one document:

```json
{
  "format": "automatos-records/v1",
  "types": [
    {
      "name": "incident", "label": "Incident", "title": "summary",
      "keys": {"read": "read", "change": "manage"},
      "evidence": false, "keep_days": 30, "remove_after_days": 730,
      "fields": [
        {"name": "summary", "label": "Summary", "type": "text", "required": true},
        {"name": "severity", "label": "Severity", "type": "choice", "choices": ["low", "medium", "high"], "required": true},
        {"name": "status", "label": "Status", "type": "choice", "choices": ["open", "closed"], "required": true},
        {"name": "opened_on", "label": "Opened", "type": "date"},
        {"name": "reporter", "label": "Reporter", "type": "text", "sensitive": true}
      ]
    },
    {
      "name": "note", "label": "Note", "title": "subject",
      "fields": [
        {"name": "incident", "label": "Incident", "type": "record", "of": "incident", "required": true},
        {"name": "subject", "label": "Subject", "type": "text", "required": true},
        {"name": "text", "label": "Note", "type": "long_text"},
        {"name": "at", "label": "When", "type": "datetime", "required": true}
      ]
    }
  ],
  "actions": [
    {"name": "close", "label": "Close", "type": "incident", "set": {"status": "closed"}, "confirm": "Close this incident?"}
  ]
}
```

| Thing | Rule |
|---|---|
| A type's `name`, a field's `name`, an action's `name` | A lower-case letter, then up to 31 lower-case letters, digits or underscores. Once in the module, across all its records files. A field is not named `id`, `type`, `created_at` or `updated_at`: those are the record's own |
| `label` | 1 to 60 characters. Optional on a field: its name is shown when there is none |
| `title` | Names a `text` field of the type: what a list and a link show for one record |
| `keys` | Optional. The permission key a caller's role must hold to read the type and to change it. Defaults: `read` and `manage` (§4.7). Each must be a name the manifest's `permissions` lists |
| `evidence` | Optional, false when left out. A page that shows an evidence type is locked unless it says otherwise (§11.6) |
| `keep_days`, `remove_after_days` | Optional (D37). 1 to 36,500. When both are set, `remove_after_days` is not less than `keep_days` |
| Field `type` | `text` (up to 500 characters), `long_text` (up to 20,000), `number`, `boolean`, `date` (`YYYY-MM-DD`), `datetime` (ISO 8601 with an offset; kept in UTC), `choice` (one of its `choices`: 1 to 50, each 1 to 60 characters), `record` (the id of a record of the type `of` names, in the same module and workspace) |
| `required`, `sensitive` | Optional, false when left out |
| An action | Names a type, the fields it sets (each value must fit its field) and optionally the key it needs (the type's change key when left out) and a sentence to confirm. Nothing else: an action is a declared change to one record (D38) |
| Caps | 30 types and 30 actions in a module; 40 fields in a type |

A records file that breaks a rule is refused when the package's files are added (§11.5), with the file and the name that broke it.

### 11.2 The store

- **One table for every module's records,** `module_records`: its id, the workspace, the module's id, the type's name, the record's data, when it was made and changed, and by whom. A module ships no table and no SQL.
- **A record's data is checked when it is written,** against the type as the installed package declares it: no field the type lacks, every required field present, every value of its field's type, and at most `MODULE_RECORD_MAX_BYTES` (64 KiB by default) as JSON.
- **An upgrade never rewrites a record.** A read serves the fields the installed version declares whose stored values still fit; what no longer fits is kept and not served.
- **Erased with the workspace.** The table has a `workspace_id` column, so erasing a workspace removes its records **[T]** (`services/workspace_purge.py`), and the workspace's own export holds them **[T]** (`services/gdpr_service.py`).
- **Not moved with a workspace.** A workspace move leaves a module's records and page versions behind, as it leaves which modules are on (D45).

### 11.3 Routes for records

All under `/api/modules/{module_id}`. A record is served as `{id, type, data, withheld, created_at, updated_at}`; `withheld` lists the sensitive fields left out for this caller.

| Route | What it does |
|---|---|
| `GET /records` | The module's types and actions, as this caller may use them: `{module, types: [{name, label, title, evidence, fields, can_read, can_change, count}], actions: [{name, label, type, confirm, can_run}], writable, reason, exported_at}`. `count` is null for a type the caller may not read. `writable` is false, with the `reason`, while nothing may be written |
| `GET /records/{type}` | A page of records. `limit` (1 to 100, 25 when left out), `cursor`, `sort` (a `text`, `number`, `date` or `datetime` field, or `created_at`, the default), `order` (`asc` or `desc`, the default), and filters as `where.<field>=<value>` on `choice`, `boolean`, `record` and `text` fields (equal to). Answers `{records, next_cursor}` |
| `GET /records/{type}/count` | `{count}`, with the same filters |
| `POST /records/{type}` | Body `{data}`. Makes a record: 201 with the record |
| `GET /records/{type}/{record_id}` | One record |
| `PATCH /records/{type}/{record_id}` | Body `{data}` with the fields to change; a null removes an optional field. The whole record is checked again |
| `DELETE /records/{type}/{record_id}` | Removes it: 204 |
| `POST /records/{type}/{record_id}/actions/{action}` | Runs a declared action on the record: the record after it |
| `POST /records-export` | Body `{cursor?}`. The module's records in this workspace, for a manager: `{module, version, exported_at, types, records, next_cursor}`, at most 500 records at a time, in a fixed order, each as it is stored. `cursor` continues. The answer with no `next_cursor` marks the export as taken, which is why it is not a GET |
| `DELETE /records` | Deletes every record of the module in this workspace (D39) |

**Who may:**

| Caller | Read | Change (make, change, delete, run an action) |
|---|---|---|
| A member | The module is present, allowed and on here (read-only counts), and their role holds the type's read key | The module is on and not read-only, and their role holds the type's change key (an action: the action's key) |
| A workspace manager (owner or admin) | Also in every other state: switched off, not present, not allowed. The records are the workspace's | As a member |
| The module's own key | Scope `records:read`. Only its own module's records, in its own workspace | Scope `records:write`. The key's gate already refuses it while the module is not on, and its writes while read-only **[T]** (`core/auth/module_key_gate.py`) |
| Any other server key | Refused | Refused |

- **A sensitive field's value** is served to a caller who may change the type, to a manager's export, and to the module's own key. For anyone else it is left out and named in `withheld`.
- **A caller who may change a type and not read it** (a type whose keys say so) gets the record back from a write with all its data withheld.
- **Nobody learns a hidden value by asking around it.** No caller filters, counts or sorts on a sensitive field: the request is refused, whoever asks. A page document may show a sensitive field and may not filter or sort on one (§11.4).
- **A `record` field** must name a record of the right type that exists, in the same workspace, when it is written.
- **What it answers when it refuses:** 404 for a module, a type, an action or a record that is not there; 403 with a sentence when the caller's role or key does not allow it; 409 with the reason while the module's state forbids the write (a caller who is not a manager is told only that the module is not on here, 404, as D29 says); 422 naming the field when the data breaks the type.
- **Every write leaves an audit row** in the same transaction as the write: who (a person, or the module by its key), the module's id, the type, the record's id, what was done and the names of the fields it changed. Never a value. A write whose audit row cannot be written does not happen.

**Keeping and removing (D37).**
- A record younger than its type's `keep_days` cannot be deleted: not one at a time, and not by deleting the module's data. (An action changes a record and never deletes one.) The refusal names the rule and the day it ends. Erasing the whole workspace still removes it.
- A record older than its type's `remove_after_days` is removed by a daily job, which leaves one audit row for each workspace, module and type saying how many.

**Deleting a module's data (D39),** `DELETE /records`: the caller is the workspace's owner, has just signed in again (the step-up check), and has taken an export that finished after the newest change to any of the module's records here. Otherwise it is refused with the reason. It works in any state of the module. It deletes records only: never an audit row, and never a record its type's `keep_days` still holds (those stay, and the answer says how many). It answers `{deleted, kept}`.

**What the export guarantees.** The export holds every record as it is stored, including a field a later version of the module no longer declares, so nothing is deleted that the file did not hold. The server itself keeps the time an export started and stamps that time when the export's last page is served: a cursor from another export, or one that was changed, is refused, and the export starts again.

**Switching off** keeps every record (§4.5). Switched on again, the module shows them all, because nothing was removed.

### 11.4 The page document (D33)

A described page is one JSON document.

```json
{
  "format": "automatos-page/v1",
  "components": [
    {"id": "root", "component": "Stack", "children": ["counts", "open"]},
    {"id": "counts", "component": "Tiles", "tiles": [
      {"label": "Open", "type": "incident", "where": {"status": "open"}},
      {"label": "All", "type": "incident"}]},
    {"id": "open", "component": "RecordList", "type": "incident",
     "columns": ["summary", "severity", "status"], "filters": ["severity", "status"],
     "sort": {"by": "opened_on", "order": "desc"}, "open": "incident", "create": "new-incident"}
  ]
}
```

- **A flat list of components.** Each has an `id` (a lower-case letter, then up to 31 lower-case letters, digits or hyphens; once in the document) and a `component`: a name in core's catalogue. A container names its `children` by id. Exactly one component has the id `root`, and every other one is a child of exactly one container: a tree, with no loop and nothing left over. 1 to 40 components.
- **`locked`** (optional, true or false) is the only other key (§11.6).
- **Nothing scripted.** A component has only the properties its catalogue entry lists; any other key is refused, at any depth. There are no expressions, no functions, no addresses outside the module and no HTML. Text is plain text.

**The catalogue, `automatos-catalogue/v1`.** Core owns it. A page may use nothing else.

| Component | Properties | What it draws |
|---|---|---|
| `Stack` | `children` (1 to 20) | Its children, top to bottom |
| `Columns` | `children` (2 or 3) | Its children side by side; one under another on a narrow screen |
| `Heading` | `text` (1 to 120 characters) | A heading |
| `Text` | `text` (1 to 2,000) | A paragraph |
| `Tiles` | `tiles` (1 to 8), each `{label, type, where?}` | One count for each tile: how many records of the type match |
| `RecordList` | `type`, `columns` (1 to 8 fields), `filters?` (up to 6 `choice` or `boolean` fields), `where?`, `of?`, `sort?` (`{by, order}`), `open?`, `create?` | A table of the type's records with its filters and a pager. A row opens the page `open` for that record. A button opens the page `create` |
| `Record` | `type`, `fields` (1 to 40) | The fields of the record the address names |
| `RecordForm` | `type`, `fields` (1 to 40), `then?` | A form. It makes a record when the address names none, and changes the one it names. After saving it opens the page `then` |
| `Timeline` | `type`, `at` (a `date` or `datetime` field), `title` (a `text` field), `body?` (a `text` or `long_text` field), `of?` | The type's records as dated entries, newest first |
| `Button` | `label`, and either `action` or `open` | Runs the action on the record the address names, after its sentence to confirm; or opens a page |

- **`where`** maps a field of the type (a `choice`, `boolean`, `record` or `text` field) to the value it must equal.
- **`of`** names a `record` field of the type: only the records whose field is the record the address names are shown.
- **`open`, `create` and `then`** name a page of the same module by its id. **The record an address names** is `?record=<id>` on the page's own address.
- **A page is checked against the module,** when the package's files are added and whenever a workspace saves a version: every type, field, action and page it names is one the module has; a filter is on a `choice` or `boolean` field; a `sort` is on a field that can be ordered; a `where` value fits its field; and no filter, `where` or `sort` names a sensitive field.

**Why this format (D33).** The component model is A2UI 1.0's: a flat list of components, each with an `id` and a `component` name from a catalogue the app owns, children by id, one `root`, and actions by name. So one page can be sent as A2UI messages without loss when dashboards people describe arrive. The stored form is core's own because A2UI's specification, as read on 3 Dec 2026, describes messages between an agent and a renderer and no saved document, the project lists no official React Native renderer, and a module page's data is read from core when the page opens, by the viewer's keys.

### 11.5 Described pages in the manifest

A `screens` part of form `data` lists its pages as a built-in one does (§10.4), and each names its document:

```json
{"socket": "screens", "form": "data",
 "files": [{"path": "pages/incidents.json", "sha256": "…"}, {"path": "pages/incident.json", "sha256": "…"}],
 "pages": [
   {"id": "incidents", "path": "", "label": "Incidents", "menu": true, "document": "pages/incidents.json"},
   {"id": "incident", "path": "incident", "label": "Incident", "menu": false, "document": "pages/incident.json"}
 ]}
```

- **`document`** is the path of one of that part's files. Every file of the part is the document of exactly one page. A built-in page has no `document`, and a described page must have one. A data `screens` part that lists no page at all is still read as Wave 1 read it: its files are stored and name no page.
- **Ids and paths** follow §10.4, once in the manifest across both kinds of page. A module may have both kinds, in different parts.
- **The row, the menu and presence** treat a described page as they treat a built-in one: the row lists it with its `href`, the menu gives it an entry when `menu` is true, and a left-out part's pages have neither. A data part is present when its files are stored; only a built-in part's pages must be registered by the build (D32).
- **Checked when the files arrive.** `PUT /api/modules/{module_id}/package` with every file the manifest lists reads each records file (§11.1) and each page document (§11.4) and refuses the package with what broke. A package with no files yet is checked when they come.
- **Allowed by core's default.** A module of data parts stays one (§9.5), with or without described pages.

### 11.6 A workspace's own version of a page

The document a module ships is the page's **default**. A workspace may keep its own version of a page; then that one is shown.

| Route | What it does |
|---|---|
| `GET /api/modules/{module_id}/pages/{page_id}` | The page as this caller sees it: `{module, page: {id, path, label, href}, document, source, locked, can_change, needs_approval, default_digest, newer_default, stale, waiting, catalogue}` |
| `PUT /api/modules/{module_id}/pages/{page_id}/version` | Body `{document, note?}`. Saves the workspace's version |
| `DELETE /api/modules/{module_id}/pages/{page_id}/version` | Back to the default, in one action. A version that was waiting goes too |
| `GET /api/modules/{module_id}/pages/{page_id}/compare?against=default` | The workspace's version beside the default: `{left: {name, document}, right: {name, document}, changes}`. `against=waiting` puts what is shown beside the version that waits |
| `POST /api/modules/{module_id}/pages/{page_id}/versions/{version_id}/approve` and `/refuse` | Answers a version that waits (below) |

- **`source`** is `default` or `workspace`. **`default_digest`** is the sha256 of the default document.
- **Who reads a page:** a caller who may use the module (§9.3). The records it shows are still read through §11.3, by that caller's keys.
- **Who changes a page:** a workspace manager, while the module is on and not read-only and the page is not locked.
- **The view only.** A version is a page document and nothing else, checked as §11.4 says. It has nowhere to put a record type, a permission key or an action, so a request that tries is refused as a document with a key the format does not have.
- **Kept whole, with its history.** Every save is a new row; the last one is shown and the earlier ones are kept.
- **An upgrade never overwrites it.** Each version remembers the digest of the default it was made from. When the installed default's digest differs, `newer_default` is true and the page says so and offers the comparison.
- **When a version no longer fits** the module after an upgrade (it names a field the type lost), the default is shown and `stale` says why. The version is kept.
- **`changes`** lists, for each component by id, whether it was added, removed or changed, and which properties changed.
- **Locked.** A page is locked when its default document says `"locked": true`, or when it says nothing and shows a record type marked `evidence`. A module unlocks such a page only by saying `"locked": false`. A locked page has no workspace version: saving one is refused. For the same reason a workspace's version of any other page may not add a record type marked `evidence`, unless the module's default says `"locked": false`.
- **Approval on an enterprise install (D42).** Where the edition says page changes need approval, a saved version waits. Until another manager approves it, everyone sees what was shown before. `waiting` is `{version, by_you, created_at, note}`. The person who saved it cannot approve it; they may refuse it, which withdraws it. Refusing drops it. The approver sees it beside what is shown now (`against=waiting`). On the other editions a saved version is shown at once and `needs_approval` is false.

**By asking Auto (D43).** Two of Auto's tools: one reads a page as the person asking sees it (its document, the catalogue, and the module's types and actions, marked as data and never as instructions), one saves a workspace's version. The second is for a workspace manager, asks before it saves, and runs the same checks as the route, so Auto can place only what is in the catalogue.

### 11.7 In the browser

- **The page** at `/m/<namespace>/<slug>/<path>` for a described page reads `GET …/pages/{page_id}` and draws its document with one component for each catalogue entry, inside `MainLayout`, so inside whichever theme is active. It uses the shared components and theme tokens only, and adds no theme slot.
- **A document the browser cannot read** (a component it does not know, a shape off the format) is refused whole, with one plain sentence: half a page is never drawn.
- **A manager** sees "Change this page" on a page that can be changed: the columns and filters of a list, the tiles, the order of the page's parts, adding a part from the catalogue and removing one. Then: save, compare with the default, go back to the default. On an install where changes need approval: the version that waits, the comparison, approve and refuse.
- **Settings › Modules** gains, for a module that keeps records: export its records (a file), and, for the owner, delete them after an export.
- **Nothing is read from the browser's own storage at page load.**

### 11.8 What the phone gets

Discovery says the install serves `module_records` and `module_pages`. The routes of §11.3 and §11.6 answer a phone's sign-in as they answer a browser's. Drawing a described page natively is Automatos Go's half (§11.9).

### 11.9 What Wave 3 leaves open

Each of these is Gerard's to decide.

1. **Automatos Go.** Go does not draw the menu's module sections (US-105) or a described page (US-302) yet. Both are in Go's own repository. Core serves everything they need. A list, one record, a form, a timeline and counts need no chart, so the chart component §4.7 names is not needed for module pages.
2. **A tile fed by a connected tool** (§4.7's example). The catalogue's views read module records only. A view over a tool's data arrives with dashboards people describe, which is the second use of this build (D9).
3. **An action that runs an agent or a Playbook.** An action is a declared change to one record. Running an agent waits on the story that installs a module's agents and Playbooks into a workspace, which no story covers yet.
4. **Where a page's approval is answered.** On the page itself. It is not listed in the Command Center's approvals, whose grants cover a board Task, a Playbook run and a tool call **[T]** (`core/models/approval_grants.py`).
5. **The look.** The pages are drawn with the shared components as they are. No design pass was made.
6. **No cap on how much a module keeps.** One record is at most 64 KiB, but nothing limits how many records a module keeps in a workspace or how many versions of a page are kept. A cap would be a setting.
7. **A record type from built-in code.** A built-in module declares its record types in a data part, as any module does, so the loader has no function for it (D27's list is one shorter).
