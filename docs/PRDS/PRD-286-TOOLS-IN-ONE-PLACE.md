# PRD-286: Tools in one place — the app catalogue moves to Tools & Integrations

**Status:** Reviewed by the owner on 1 Dec 2026. Decisions D1 to D5 are settled (§7); D4 and D5 added Wave 5. All five waves were merged on 2 Dec 2026, with Auto's skill at v2.3.9. Still open: Automatos Go's half of the expiry alert (US-505), the four "seen in a browser on a local install" checks, and the connect card in themes that draw their own chat page. Core now exports `cards.ReplyExtras` (theme SDK 1.6.0) for this, and a theme shows the cards once it places it. The boxes in §5 are not ticked one by one.
**Owner:** Gerard
**Grounded on:** `automatos-ai` `main @ 0d1eab968`, read on 1 Dec 2026. 286 is the next free number (`PRD-285` is in review).
**Labels:** **[T]** read in code at `0d1eab968`; **[I]** intended, to be confirmed during build; **[?]** open for decision. Line numbers in §2 are those of `0d1eab968`, before Wave 1 moved code.
**Relates to:** `PRD-36` (Composio integration), `PRD-222 US-019` (inline connect card), `PRD-233 S2` (integrations status), `PRD-266` (push to Automatos Go), `PRD-270` (public Marketplace), `F257` / `F258` (pending sign-ins).

---

## 1. Introduction

Three words are used the same way throughout:

- An **app** is a third-party service an agent can use, such as Gmail or GitHub.
- A **tool** is one action an app gives an agent, such as "send an email".
- **Connected** means Composio holds a live sign-in for this workspace and this app.

Today a person finds an app on Marketplace → Applications, presses **Add to Workspace**, goes to Tools & Integrations, and presses **Connect** there. That flow has three problems:

1. **Two pages and a state in between.** "In the workspace but not connected" is a state the person has to understand and manage, and nothing an agent can use.
2. **Part of the catalogue cannot be found.** The Marketplace tab loads at most 1,000 apps and searches those in the browser **[T]**. A synced install has about 1,700, so the rest never appear in All Apps or in search.
3. **The in-between status means four different things.** The status `added` is written by Add to Workspace, by installing a Marketplace agent, by Disconnect, and by a sign-in that expired **[T]**.

This PRD puts everything about apps on Tools & Integrations. A person searches the whole catalogue there and presses Connect; a connected app can be disconnected; nothing else. The same search and Connect are offered inside an agent's Tools tab, and Auto gets actions and skill text that match.

---

## 2. What exists today

| Area | Today | Where |
|---|---|---|
| Catalogue read | `GET /api/tools/marketplace` takes `search`, `category`, `limit` (up to 1,000) and `offset`, returns `total_apps`, ordered by action count. Reads the local cache only. | `orchestrator/api/tools.py:226` **[T]** |
| Marketplace tab, member | Fetches `limit=1000` once per category, searches in the browser, 40 a page. **Add to Workspace** calls `POST /api/tools/add-to-workspace`. Holds the **Sync** button. | `frontend/components/marketplace/marketplace-tools-tab.tsx:110, 249, 379` **[T]** |
| Marketplace tab, signed-out visitor (hosted edition) | A second component over the public read `applications`. Share links `/marketplace?tab=tools&item=<slug>&add=1` survive sign-in and then call add-to-workspace. | `marketplace/public/public-tools-tab.tsx`, `marketplace/deep-link/`, `orchestrator/services/marketplace_public/applications.py` **[T]** |
| Tools page | One 1,118-line component in two styles (classic, studio). It already runs the paged catalogue query and defines a sync mutation it never draws; it draws only the workspace's apps. Its details modal has **Disconnect OAuth** and **Remove from Workspace**. | `frontend/components/tools/tools-dashboard.tsx:171, 188`, `tool-details-modal.tsx:342-379`, `app/tools/page.tsx` **[T]** |
| Connect | `POST /api/composio/connect/{app}`. An app that needs no sign-in is active at once. Otherwise it makes a Composio hosted sign-in link and writes the row as `pending`, creating the row when there is none. It also sets an `active` row back to `pending`. | `orchestrator/api/composio.py:344`, `core/composio/entity_manager.py:154` **[T]** |
| Who writes `active` | Four places: the callback route, which records the status the redirect carried and reads a missing status as connected; `settle_pending`, which asks Composio; `get_connected_apps`, which promotes a pending row that has a connection id; and the no-sign-in activation. | `api/composio.py:438`, `frontend/app/tools/callback/page.tsx:27`, `core/composio/pending_connections.py`, `entity_manager.py:121` **[T]** |
| Ended sign-in | Composio marks an unfinished sign-in EXPIRED after 10 minutes. `settle_pending` then sets the row to `added`. | `core/composio/pending_connections.py` **[T]** |
| Disconnect | `DELETE /api/composio/connections/{app}` revokes at Composio and sets the row to `added`. It carries on when the Composio call fails. | `api/composio.py:489` **[T]** |
| Remove from Workspace | `DELETE /api/tools/remove-from-workspace/{app}` deletes the row. The cloud sync records (`CloudSyncConfig`, `CloudDocument`, `CloudSyncJob`) reference the row with `ON DELETE CASCADE`, so they go with it. | `api/tools.py:789`, `core/models/cloud_sync.py:31, 65, 116` **[T]** |
| Install cascade | Installing a Marketplace agent, Playbook or package assigns each app the agent needs and writes an `added` row for it. | `modules/tools/discovery/cascade_installer.py:460` **[T]** |
| Readers that list `added` and `pending` | `GET /api/tools/connected`, `GET /api/tools/workspace`, `GET /api/composio/connections`, the agent save, Auto's connection list, and the onboarding connect cards (every row that is not active). | `api/tools.py:424, 626`, `api/composio.py:252`, `api/agents.py:169`, `discovery/handlers_workspace.py:23`, `onboarding/onboarding-connect-cards.tsx` **[T]** |
| Agent Tools tab | Three copies of the same list, each reading `GET /api/tools/connected`, so an app that is not connected is tickable. Saving an agent switches off any assignment whose app has no workspace row. | `agents/create-agent-modal.tsx:102` (1,071 lines), `agent-configuration-modal.tsx:125` (1,916), `agent-configuration.tsx:85` (995), `api/agents.py:468` **[T]** |
| Permissions | Connect, disconnect, add, remove and sync need `workspace:manage`, held by owner and admin. An editor holds `agents:update`. | `modules/policy/roles.py:121-143` **[T]** |
| Sync | `POST /api/tools/sync` refreshes the catalogue cache for the whole install. The button is drawn for system admins only: the operator on a local install, platform staff on the hosted edition, the install role on enterprise. A first boot with a key syncs itself. | `contexts/role-context.tsx:75`, `core/composio/bootstrap.py` **[T]** |
| Auto | `platform_list_tools` searches the catalogue; `platform_list_connected_apps` lists active, pending and added rows; `platform_assign_tool_to_agent` reports whether the app is connected. No action connects or disconnects. | `modules/tools/discovery/actions_tools_llms.py`, `actions_workspace.py:122`, `handlers_assignments.py` **[T]** |
| Auto's skill | Authored in the `automatos-skills` repo (`team/auto/SKILL.md`, v2.4.7); the seed here is v2.3.7. The two version lines move together; the last seed update was #1411. The text sends people to "Settings → Integrations" to connect. | `orchestrator/core/seeds/platform-management-skill.md`, `scripts/sync-skills.py` **[T]** |
| Inline connect card | Opens the sign-in window, listens for the callback's message, shows connecting, connected or failed. Used by onboarding in chat. | `frontend/components/onboarding/connect-app-card.tsx` **[T]** |
| Unused code | `composio-apps-section.tsx` is imported by the dashboard and never drawn; `my-tools-dashboard.tsx` has no importer; `POST /api/tools/connect` has no caller in the frontend and duplicates the Composio connect route; `GET /api/tools/workspace` is reached only by a client method nothing calls. | `frontend/components/tools/`, `api/tools.py:540, 609` **[T]** |

---

## 3. Goals and non-goals

### Goals

- **One page.** Every app in the catalogue can be found, connected and disconnected on Tools & Integrations.
- **Two actions.** Connect and Disconnect. No "add to workspace", no "remove from workspace".
- **Connected means connected.** An app is shown as connected only when Composio reports a live account for it.
- **Connect while building an agent.** The agent Tools tab can search the catalogue and connect an app without leaving the form.
- **Auto matches.** Auto can hand over a connection and disconnect an app, and its skill describes the new flow.
- **A dead connection is said to be dead.** When a provider ends a sign-in, the app shows under Needs connecting with Reconnect, instead of looking connected while every call fails.
- **Both editions.** Local, hosted and enterprise behave the same; only the Sync button differs, as it does today.

### Non-goals

- **Who may connect.** Owner and admin, as today. Everyone else can browse and search.
- **Who may sync, and what Sync does.** Unchanged; the button only moves.
- **How agents call tools.** The tool router, per-agent action switches, the destructive-action gate and the Composio deny list are untouched.
- **The catalogue route's path.** `GET /api/tools/marketplace` keeps its path; a rename would break API callers and change no behaviour.
- **The Socials connect button.** `deliverables/socials/connect-toolkit.tsx` uses the same connect route and keeps working as it is.
- **The product website.** Saying how many apps Automatos connects to on the public site is separate, later work.

---

## 4. Design

### 4.1 Connection states: one rule (Wave 1 and Wave 2)

The table `composio_connections` keeps one row per workspace per app. After this PRD its status has three values:

| Status | Meaning | What a person sees |
|---|---|---|
| `active` | Composio holds a live account for this workspace and app. | The app is under **Your apps**. |
| `pending` | A sign-in was started and has not been settled. | Nothing. A card shows "Connecting…" only while its own sign-in window is open. |
| `disconnected` | Connected or attempted before, not connected now. | Nothing. The app is in the catalogue with **Connect**. |
| `expired` (Wave 5) | Was connected; the provider ended the sign-in. | The app is under **Needs connecting** with **Reconnect**. |

`added` is retired. The rules:

- **R1. One writer of `active`.** Only the settle function in `core/composio/pending_connections.py` (Composio reports an ACTIVE account) and the no-sign-in activation write `active`. The callback route calls the settle function and no longer records the status the redirect carried; the callback page reports the route's answer to the window that opened it.
  - The Shopify credential bridge (`core/credentials/integration_bridges/shopify.py`) mirrors the result of its own connect call into the row. It is left as it is. For a store connected by sign-in it records `pending` with an account id and gives Composio no callback, so after Wave 2 that store is settled by the next listing or at start-up, not at once. Two small changes in the bridge close that (the same callback Connect uses; a pending row with no account id). They are separate work.
  - `get_connected_apps` also promotes a pending row that has a connection id. After Wave 1 nothing writes such a row. That read runs on every turn, so it must not start calling Composio. A row like that may also be a sign-in that never finished, so a migration must not promote it blindly. Wave 2 settles each of those rows from Composio once at start-up, then deletes the promotion with its twin in `integration_categories.py` **[I]**.
- **R2. An ended sign-in becomes `disconnected`.** Today it becomes `added`.
- **R3. Connect never downgrades.** Connect on an `active` row whose account Composio still reports ACTIVE answers "already connected" and leaves the row alone. When Composio no longer has a live account, Connect starts a new sign-in, which is how a person reconnects.
- **R4. A Connect that cannot start writes nothing** (as today) and answers with a message that names the app and says to try again. The detail goes to the server log.
- **R5. Disconnect.** It removes every connected account the workspace holds for the app at Composio, then sets the row to `disconnected` and clears its connection id.
  - If Composio cannot be reached, the row is left as it was and the person is told it was not disconnected.
  - It switches off the workspace's trigger subscriptions for the app, at Composio and here (D3).
  - It keeps the agents' assignments, their action switches and the cloud sync records.
- **R6. Rows are never deleted by a product flow.** Cloud sync records cascade with the row, so a status change is the only safe way to end a connection.
- **R7. Every listing lists `active` only.** This covers `GET /api/tools/connected`, `GET /api/composio/connections`, `GET /api/tools`, the agent save and Auto's connection list. `GET /api/tools/connected` still settles pending rows first, so a sign-in whose callback was missed shows as connected on the next load.
- **R8. What happens on becoming connected happens once, in one place.** The first-integration event and the Shopify catalogue sync fire from the settle function, not from a route and a listing separately **[I]**.

**Routes.**

| Route | Change |
|---|---|
| `POST /api/composio/connect/{app}` | R3 and R4. |
| `POST /api/composio/connect/{app}/callback` | R1. |
| `DELETE /api/composio/connections/{app}` | R5. |
| `GET /api/tools/connected` | R7; gains `needs_connecting` (§4.2). |
| `GET /api/tools/marketplace` | Gains `exclude_connected` (§4.3). |
| `POST /api/tools/sync`, `GET /api/tools/integrations/status`, `GET /api/tools/stats`, the per-app actions and triggers routes | Unchanged. |
| `POST /api/tools/add-to-workspace` | Deleted. |
| `DELETE /api/tools/remove-from-workspace/{app}` | Deleted. |
| `POST /api/tools/connect` | Deleted (unused duplicate). |
| `GET /api/tools/workspace` | Deleted (unused), with the client method `getWorkspaceTools`. |

The route manifest (`orchestrator/reports/route-manifest.json`) is regenerated in the same pull request as each change.

**Migration.** One revision sets `status = 'disconnected'` where `status = 'added'`. It deletes nothing, is safe to run twice, and its downgrade sets the value back. It chains onto the current head and moves the two head pins.

### 4.2 "Needs connecting", worked out from agents (Wave 2)

Without `added`, the product still has to tell a person that an agent they installed needs Gmail. That is worked out, not stored:

> An app **needs connecting** when at least one agent in the workspace has it assigned and switched on, and the workspace has no `active` connection for it.

Only an agent that can run counts. An agent that is inactive, disabled, paused, archived or suspended (the statuses the agent factory refuses to run) does not put its apps under Needs connecting, and is not named on a connected app.

- **Read.** `GET /api/tools/connected` gains `needs_connecting`: each app with its display name, logo and the agents that need it.
- **Install cascade.** It keeps assigning apps to the agent and stops writing a connection row.
- **Agent save.** The save accepts an app when the workspace has it connected, or when this agent already has it assigned. An installed agent keeps its apps when it is saved before they are connected.
- **Agent read.** Each assigned app is marked connected or not, for the Tools tab.
- **Onboarding connect cards.** They read `needs_connecting`. Today they read every row that is not active.

### 4.3 The Tools & Integrations page (Wave 2)

Top to bottom, in both styles:

1. **Header.** The title as today. The small line above it gives the catalogue's size as "N apps". On the right, for system admins only, "Last synced …" and the **Sync** button, with the same route and behaviour as today.
2. **No-key card.** The existing card; its text says to press Sync on this page.
3. **Stats.** Connected apps, Needs connecting, Tools available, Triggers. "In workspace" goes.
4. **Search.** One box. It searches the catalogue on the server and filters Your apps in the browser.
5. **Needs connecting.** Drawn only when there is something in it: each app, the agents that need it, and Connect.
6. **Your apps.** The connected apps, each with View and Manage as today. The details modal's button reads **Disconnect**; **Remove from Workspace** goes.
7. **All apps.** The catalogue:
   - category pills (the top 15 by count, as today) and the grid or list switch;
   - 60 apps at a time, more loaded as the person scrolls, most actions first;
   - connected apps left out by the server (`exclude_connected=true`), so pages stay full;
   - each card shows logo, name, first category, tool and trigger counts, and how the app signs in (the catalogue's `auth_schemes`);
   - an owner or admin gets **Connect**; anyone else reads "Ask an owner or admin to connect".

**App details.** Clicking an app anywhere on the page opens its details popup. People will want to see what an app can do before they sign in to it.

- **One popup, two modes.** The Tools page's popup (`tool-details-modal.tsx`) is kept and the Marketplace's (`marketplace-app-details-modal.tsx`) is deleted.
- **Not connected:** everything the Marketplace popup shows today, read-only: the description, the counts of tools and triggers, the sign-in methods, and the Features and Triggers tabs, each with its search. **Connect** is at the bottom for an owner or admin.
- **Connected:** the same lists with the on and off switches the Tools popup has today, and **Disconnect** at the bottom.
- **One read.** Both modes read the app's tools from `GET /api/tools/{app}/actions`, which the Tools popup already uses.
- **Two ways to connect.** The Connect button on a card connects at once and does not open the popup; its click must not reach the card. Connect inside the popup does the same thing.

**Connect.** One shared hook, taken from the inline connect card, opens the sign-in window and listens for the result.

- On success the app moves to Your apps without a reload.
- If the window closes without success, the card returns to Connect and says the sign-in did not finish.
- If the browser blocks the window, this page falls back to the same-window redirect it uses today.

**Disconnect.** A confirmation names the agents that use the app and says they keep it assigned but cannot use it until it is connected again. Afterwards the app leaves Your apps and is back in the catalogue; if agents still have it assigned it also shows under Needs connecting.

**Links.** `/tools?app=<slug>` opens that app's details.

**Files.** `tools-dashboard.tsx` is over the 800-line limit, so this work splits it into small files by section; it does not grow. `composio-apps-section.tsx` and `my-tools-dashboard.tsx` are deleted. `tool-config-modal.tsx` has a Connect button that calls the connect route and never opens the sign-in link it gets back; this wave either deletes that modal, if nothing opens it for an app any more, or moves its Connect onto the shared hook.

### 4.4 The Marketplace loses Applications (Wave 2, same pull request as §4.3)

The Applications tab is removed for members and for signed-out visitors. Apps are for people who have signed in, or who run a local install.

- **Frontend, deleted:** the `tools` entries in `category-tabs.ts` and `marketplace-tab-set.ts`, the tab's mount in `marketplace-homepage.tsx`, `marketplace-tools-tab.tsx`, `public/public-tools-tab.tsx`, `marketplace-app-details-modal.tsx`, the application opener and loaders in `deep-link/`, `applications` in `lib/marketplace/public-items.ts` and `access/public-capability-shapes.ts`, and the Marketplace `applications` entry in `lib/tooltips.json`.
- **Backend, deleted:** the public read `applications` (`services/marketplace_public/applications.py`, its entries in `reads.py` and `fields.py`).
- **Copy:** the share card's default text no longer lists applications.
- **Old links:** `/marketplace?tab=tools` goes to `/tools`, carrying `item` as `app` **[?]** (§7, D1).

### 4.5 Search and connect in the agent Tools tab (Wave 3)

One component replaces the three copies in the create modal, the configuration modal and the configuration page. Each of those files gets shorter.

- **Connected apps** are listed with tick boxes, as today, by display name.
- **This agent's apps that are not connected** are listed ticked, marked "Not connected", each with Connect.
- **A search box** queries the catalogue once two characters are typed and lists up to eight matches that are not connected, each with Connect.
- **After a connect** the app joins the connected list, ticked for this agent, and a line says it is now connected for the whole workspace.
- **An editor** sees the matches with "Ask an owner or admin to connect" and no button.
- **A blocked sign-in window** shows a message asking to allow pop-ups. The form never navigates away, so an unsaved agent is not lost.

### 4.6 Auto (Wave 4)

| Action | Change |
|---|---|
| `platform_list_connected_apps` | Answers the connected apps and `needs_connecting` with agent names. Its note no longer mentions `added`. (Wave 2, with R7.) |
| `platform_connect_app` (new, write) | Takes `app_name`. Answers "connected" for an app that needs no sign-in or is connected already; otherwise a sign-in link that lasts 10 minutes. Refused with a plain message when the person is not an owner or admin. Web chat draws the existing connect card under the reply, from a typed reply part (`connect_app@1`) that never carries the link. A chat page a theme draws itself, Automatos Go and channels do not draw the card: there the link is in Auto's own words. |
| `platform_disconnect_app` (new, destructive) | Takes `app_name`. Goes through the approval destructive actions already use, then does R5. |
| `platform_assign_tool_to_agent` | May assign an app that is not connected. Its answer says so, and the skill tells Auto to offer the connection in the same reply. It is made under the catalogue's name for the app. Web chat draws the connect card from this answer too, for an app the catalogue holds, so the card does not depend on Auto making the second call. |

Both new actions follow the three-file tool pattern in `orchestrator/modules/tools/README.md` and call the same service the routes call.

**Checking before claiming.** A link opened outside the signed-in browser leaves the row `pending` until a listing settles it. Auto calls `platform_list_connected_apps` before saying an app is connected.

**Skill text.** It is authored in `automatos-skills` and reaches this repo the way #1411 brought v2.3.7; the doctrine checks in `scripts/sync-skills.py` must still pass. The parts that change:

- the tool list in the frontmatter;
- the Marketplace and Workspace layers, and the concept table's Marketplace row (no applications);
- "Cascading installs" and "After installing": connect on Tools & Integrations or through `platform_connect_app`, not "Settings → Integrations";
- the tools discovery and agent assignment sections;
- the workspace setup pattern and the public Marketplace section.

### 4.7 A connection that died at the provider (Wave 5)

A sign-in can end without anyone pressing Disconnect: the provider revokes the grant, a refresh token expires, a password changes. Today the row stays `active`, every call to the app fails, and the fix a person finds by trial is to disconnect and connect again. Nothing in the code handles Composio's expiry event or reads a failed call as a dead account **[T]**.

**The status.** `expired` means the app was connected and the provider ended it. The column is a plain string, so it needs no migration.

- The app leaves Your apps and shows under **Needs connecting** with the reason "Sign-in expired" and **Reconnect**, whether or not an agent has it assigned.
- Reconnect is the ordinary Connect flow. On success the row is `active` again.
- Disconnect on an expired app sets it to `disconnected`, as for any other.
- No listing counts it as connected (R7), so an agent's call is refused with a message that says to reconnect.

**Three ways the platform learns of it.** Each asks Composio for the app's accounts before writing, so one odd error never ends a working connection. An app that needs no sign-in, and a row with no account id, is never marked expired: there is no sign-in that could have ended.

1. **Composio says so.** The webhook route (`POST /api/composio/webhook`) handles Composio's `composio.connected_account.expired` event: it finds the row by its connection id and, when Composio has no ACTIVE account left for the app, sets `expired`. This needs the install's webhook to be reachable, which a local install often is not.
2. **A call fails.** When an agent's call fails and Composio's error says the account cannot be used, the executor checks the app's accounts once and sets `expired` when none is ACTIVE. The agent's answer says the sign-in has expired and where to reconnect **[I]**.
3. **A daily check.** The existing daily Composio job (`services/composio_sync_scheduler.py`) lists each workspace's accounts in one call per workspace and sets `expired` on an `active` row with no ACTIVE account. This is the one that covers a local install.

**Reads.** `needs_connecting` (§4.2) gains a `reason` on each app: an agent needs it, or its sign-in expired. The Tools page's Needs connecting section and stat, the agent Tools tab and Auto's `platform_list_connected_apps` all show it.

**Telling the owner (D5).** One notification per expiry, in the web app and on Automatos Go.

- **One per expiry.** Only the change from `active` to `expired` sends it, so the three ways above never send three.
- **One mechanism.** It goes out through the platform's `NotificationDispatcher` (`core/services/notification_dispatcher.py`) as a new event type, the way a social post waiting for approval does **[T]**.
- **In the web app.** A bell entry that names the app, marked as needing action, which opens `/tools?app=<slug>`.
- **On the phone.** The event joins the existing "needs you" push type (`needs_answer` in `services/push/payload.py`), so each person's existing switch for that type governs it and no new setting is added. Its line follows the generic lines there.
- **Who gets it.** The notification system cannot address a role, and no new targeting is built for this. The bell entry is one row for the workspace, which every member sees. The push goes to the people the "needs you" type already reaches: owners, admins and editors. Only an owner or admin can reconnect the app; an editor or viewer who opens it is told to ask one.
- **A courtesy, never part of the write.** It is sent after the status is saved; a failure to notify is logged and never undoes the status.

*The other half is in the Automatos Go repo.* Go validates each push against its own payload schema and maps a notification to a screen (`src/push/schemas/payload.ts`, `src/push/links/targets.ts`). It needs the new event and link type, and a place for the tap to land. Go has no Tools page, so reconnecting from the phone goes through Auto, whose connect action (§4.6) hands over the sign-in link in chat. That change is made in the Go repo and kept in step with this one.

**What does not change.** Opening the Tools page still makes no Composio call for a connected app; the check is the daily job's, not the page's.

### 4.8 Docs (ride with the wave that changes the behaviour)

`docs/tools-integrations/` (`_index.md`, `connecting-apps.md`, `tool-router-execution.md`), `docs/community-marketplace/` (`_index.md`, `open-marketplace.md`), `docs/getting-started/quick-start-tutorial.md`, `docs/agents/agent-configuration.md`, `docs/overview/key-concepts.md`, `docs/frontend-architecture/navigation-layout.md` and `docs/README.md`.

---

## 5. User stories and waves

Every story ships with the test that fails without it. CI is the gate.

### Wave 1 — Connected means connected (backend, safe on its own)

- **US-101: One writer of `active`.** As a workspace owner, I want an app shown as connected only when it is, so that an agent's call does not fail on an app the page called connected.
  - [ ] The callback route settles from Composio's record; a redirect with no status no longer marks the row active (R1).
  - [ ] The first-integration event and the Shopify sync fire once per connection, from the settle function (R8).
  - [ ] A test covers: ACTIVE at Composio gives `active`; INITIATED leaves `pending`; a callback with no status and no Composio account leaves `pending`.
- **US-102: Connect never downgrades, and says why it failed.**
  - [ ] Connect on an active app with a live Composio account answers "already connected" and the row is unchanged; with no live account it starts a new sign-in (R3).
  - [ ] A Connect that cannot start writes no row and answers with a message naming the app (R4).
- **US-103: Disconnect is honest.**
  - [ ] Every connected account the workspace holds for the app is removed at Composio (R5).
  - [ ] When Composio cannot be reached, the row is unchanged and the route answers with an error.
  - [ ] Agent assignments, action switches and cloud sync records are still there afterwards.
  - [ ] The workspace's trigger subscriptions for the app are switched off (D3); another app's, and another workspace's, are untouched.

- **US-104: Triggers use calls the SDK has.** Found while building US-103: the client called `triggers.subscribe` and `triggers.unsubscribe`, and the pinned SDK (`composio==0.12.0`) has neither in that form, so no trigger could be created or removed.
  - [ ] Subscribing creates a trigger instance with the SDK's `create`, attached to the workspace's live account for the trigger's app when there is one.
  - [ ] Unsubscribing deletes that instance with the SDK's `delete`; the id stored at creation is the id deleted.
  - [ ] The tests use a fake SDK that has only the real method names.

### Wave 2 — The move (one pull request: the page replaces the tab)

- **US-201: `added` is retired.**
  - [ ] The migration sets `added` rows to `disconnected`, deletes nothing, runs twice safely, and the single-head tests pass with the new head.
  - [ ] A `pending` row that has a connection id is settled from Composio once at start-up: ACTIVE gives `active`, an ended sign-in gives `disconnected`. The migration does not promote it. The promotion in `get_connected_apps` and its twin in `integration_categories.py` are deleted.
  - [ ] An ended sign-in becomes `disconnected` (R2); the `F258` test is updated to that outcome.
  - [ ] Every listing in R7 lists `active` only.
  - [ ] The install cascade writes no connection row.
- **US-202: Needs connecting.**
  - [ ] `GET /api/tools/connected` returns `needs_connecting` with the agents that need each app.
  - [ ] Saving an installed agent before its apps are connected keeps their assignments.
  - [ ] Onboarding's connect cards read `needs_connecting`.
- **US-203: The catalogue on the Tools page.** As anyone in the workspace, I want to search every app on Tools & Integrations.
  - [ ] Search and category run on the server; an app outside the 1,000 with the most actions is found by name.
  - [ ] 60 apps load at a time as the person scrolls; connected apps are not in the catalogue.
  - [ ] Clicking a catalogue app opens the details popup with its description, counts, sign-in methods and searchable Features and Triggers tabs, read-only.
  - [ ] The page is drawn in both styles from files under 800 lines; `tools-dashboard.tsx` is split.
  - [ ] Seen in a browser on a local install, with screenshots of both styles in the pull request.
- **US-204: Connect and Disconnect on the page.**
  - [ ] An owner or admin connects from a catalogue card; the app moves to Your apps without a reload.
  - [ ] Connect on a card does not open the details popup; Connect inside the popup connects the same way.
  - [ ] A connected app's popup has the action switches and Disconnect, as the Tools popup has today.
  - [ ] Closing the sign-in window returns the card to Connect with the "did not finish" message.
  - [ ] An editor sees "Ask an owner or admin to connect" and no button.
  - [ ] Disconnect names the agents that use the app before it acts; "Remove from Workspace" is gone.
  - [ ] Seen in a browser on a local install.
- **US-205: Sync moves.**
  - [ ] The button is on the Tools page for system admins only and behaves as before; the no-key card points at this page.
- **US-206: The Marketplace loses Applications.**
  - [ ] No Applications tab for a member or a signed-out visitor; the files and reads in §4.4 are deleted.
  - [ ] The four routes in §4.1 are deleted and the route manifest is regenerated.
  - [ ] The Marketplace's remaining tabs, deep links and share cards pass their existing tests.

### Wave 3 — Connect while building an agent

Between Wave 2 and this wave the agent Tools tab lists connected apps only. An agent keeps an app that is not connected, but the tab does not show it, so it cannot be unticked there. This wave's picker shows it again. The two waves are best merged together.

- **US-301: One Tools tab component, in three places.**
  - [ ] The create modal, the configuration modal and the configuration page draw the same component, and each file is shorter than before.
- **US-302: Search and connect in the tab.**
  - [ ] Typing two characters lists matching apps that are not connected.
  - [ ] Connecting one ticks it for this agent and keeps the unsaved form.
  - [ ] The agent's own apps that are not connected are listed, ticked, with Connect.
  - [ ] A blocked window shows the pop-up message and the form stays.
  - [ ] An editor sees no Connect button.
  - [ ] Seen in a browser on a local install, on a new agent and an existing one.

### Wave 4 — Auto and docs

The two actions and the connect card land first. Auto's skill text (US-402) is written once, after Wave 5, so that it also covers an expired sign-in. Until it lands, Auto has the actions with little guidance on them.

- **US-401: `platform_connect_app` and `platform_disconnect_app`.**
  - [ ] Both exist in the three-file pattern, call the routes' service, and refuse a person who is not an owner or admin.
  - [ ] Web chat draws the connect card for a connect answer.
  - [ ] Disconnect asks for approval first.
- **US-402: Auto's skill.**
  - [ ] The skill text in `automatos-skills` and the seed here describe the flow in §4.6; neither mentions "Settings → Integrations" or Marketplace applications.
  - [ ] The doctrine checks pass.
- **US-403: Docs.**
  - [ ] The pages in §4.8 describe one page, Connect and Disconnect.

### Wave 5 — A dead connection says so

- **US-501: Composio's expiry event.** As a workspace owner, I want to be shown that an app's sign-in has ended, so that I reconnect it instead of finding out from failed work.
  - [ ] The webhook route sets the row `expired` on `composio.connected_account.expired` when Composio has no ACTIVE account left for the app.
  - [ ] An event for an app that still has an ACTIVE account changes nothing; an event for an unknown connection id is acknowledged and ignored.
  - [ ] The event passes the same signature and replay checks as every other webhook.
- **US-502: A failed call.**
  - [ ] A call that fails because the account cannot be used sets the row `expired` after one check of the app's accounts.
  - [ ] The agent's answer names the app and says to reconnect it; a failure for any other reason leaves the row `active`.
- **US-503: The daily check.**
  - [ ] The daily job sets `expired` on an `active` row whose workspace has no ACTIVE Composio account for the app, with one Composio call per workspace.
  - [ ] When Composio cannot be reached, no row changes.
- **US-504: Shown and fixable.**
  - [ ] An expired app is under Needs connecting with "Sign-in expired" and Reconnect, and is counted in the stat.
  - [ ] Reconnecting it puts it back in Your apps; its agents' assignments and action switches are as they were.
  - [ ] Auto's connection list reports it as expired.
  - [ ] Seen in a browser on a local install, by ending a test app's sign-in at the provider.
- **US-505: The owner is told once (D5).**
  - [ ] The change to `expired` sends one notification through `NotificationDispatcher`; a second detection of the same expiry sends none.
  - [ ] The bell entry names the app and opens `/tools?app=<slug>`.
  - [ ] The event is in the `needs_answer` push type; a person who has that type switched off gets no push.
  - [ ] A failure to notify leaves the row `expired` and is logged.
  - [ ] Automatos Go accepts the new event and link type and shows the alert (a change in the Go repo, merged in step with this one).

---

## 6. Changes that need the maintainer's yes

Approving this PRD is that yes; each pull request links here.

1. **A migration that alters existing data:** `added` becomes `disconnected`. No row is deleted.
2. **Public API routes removed:** `POST /api/tools/add-to-workspace`, `DELETE /api/tools/remove-from-workspace/{app}`, `POST /api/tools/connect`, `GET /api/tools/workspace`, and the public read `applications`.
3. **Permissions:** none change.

What people will notice after Wave 2: an app that was "in the workspace" and never connected is no longer listed under their apps. It is in the catalogue, and under Needs connecting if an agent uses it. No connected app changes.

Automatos Go and the companion app keep a copy of this repo's route manifest. They call none of the removed routes; the copy picks the change up at its next refresh.

---

## 7. Decisions

| # | Decision | Outcome |
|---|---|---|
| D1 | Should old `/marketplace?tab=tools…` links go to `/tools`? It is a redirect for links that already exist in public. | **Yes** (owner, 1 Dec 2026): one redirect, no other compatibility code. Wave 2. |
| D2 | When an installed agent needs an app that has no sign-in (for example Composio Search), should the install connect it at once? | **Yes** (owner, 1 Dec 2026). Otherwise it sits under Needs connecting for a click that decides nothing. Wave 2. |
| D3 | On Disconnect, should the workspace's trigger subscriptions for that app be switched off? Today they are left as they are. | **Yes** (owner, 1 Dec 2026). Composio ties a trigger to one connected account and its docs do not say it removes the trigger with the account, so Disconnect switches them off itself. Wave 1. |
| D4 | A connection that dies at the provider (the grant is revoked outside Automatos) stays `active` until an agent's call fails. Should this PRD add a check that moves it to Needs connecting, as a fifth wave? | **Yes** (owner, 1 Dec 2026): it has happened, and disconnecting then connecting again was the fix found by trial. Wave 5, §4.7. |
| D5 | When a sign-in expires, should the owner also get a notification, or is Needs connecting enough? | **Yes** (owner, 1 Dec 2026): one notification per expiry, in the web app and on Automatos Go. Wave 5, §4.7. |

---

## 8. How we will know it worked

- Any app in the catalogue is found by typing its name on Tools & Integrations.
- Connecting an app is one press and the sign-in. It was three presses across two pages.
- No row is `active` unless Composio reports a live account.
- No row is `added` after the migration.
- An agent that needs Gmail can be created and given Gmail without leaving the agent form.
- An app whose sign-in the provider ended is under Needs connecting within a day, or at the first failed call, and one Reconnect fixes it.
