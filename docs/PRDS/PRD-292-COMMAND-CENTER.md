# PRD-292: Command Center — sections in the menu, a strip that folds, lists that scroll, and numbers that tell the truth

**Status:** Written 4 Dec 2026. Not built. Every decision in §7 is the owner's, given on 4 Dec 2026 as answers to multiple-choice questions.

**Follows:** `PRD-291` (the agent page). It uses what that PRD built: the menu's sub-entries (`children`, §4.10 there), theme SDK 1.8.0's `CoreNavItem.children`, the host's rule for when a page drops its own tab row (`frontend/lib/theme-host/sub-entries.ts`), and its owner's rule: **nothing that works is lost, and what nothing reads is removed together with its code.**

---

## 1. Introduction

Command Center opens with a head, then two boxed rows of number cards (6 and 9), the setup checklist, a row of seven tabs with counts, and the tab's body. On a wide screen the number cards take most of the first screen. The Summary tab's Needs you list has no height limit, so a long list pushes everything under it out of sight. A read of the page's code found defects (a Refresh that refreshes nothing, links that land on the wrong tab, a lede that counts the wrong number) and words meant for engineers.

This PRD makes five changes:

- **Sections in the menu.** The seven tabs become sub-entries of Command Centre in the menu, each with its own address. The page's own tab row goes where the menu draws them, as Agent Management's did.
- **A strip that folds.** Both rows of number cards fold into one line.
- **Lists that scroll.** Every Summary widget has one maximum height and scrolls inside it.
- **Defects fixed.** Refresh, four wrong-place links, the lede, raw ids and internal words.
- **Four improvements.** A viewer's controls are read-only; a number card opens its list; the period says where it applies; Summary opens with fewer widgets.

---

## 2. What exists today

All paths are under `frontend/` unless they start with `orchestrator/`. **[T]** marks what was read in the code at core `f367db013`.

**The page.** `app/command-center/page.tsx` draws Studio's `components/command-center/command-center-shell.tsx` when the style is Studio and Classic's `components/activity/activity-page.tsx` otherwise **[T]**. Its comment says both use the Classic page below 1024 px; no width check exists **[T]**. `app/command-center/layout.tsx` wraps it in `ThemeSlot` with `keepCorePage` `['tab', 'openExecution', 'recipeId', 'task_id']` and `themeServes` `{ tab: ['summary'] }` **[T]**. No kit theme registers a `/command-center` page **[T]** (kit main `23ced86`).

**The tabs.**
- Studio: Summary, Board, Calendar, Activity, Watchlist, Questions, Governance, read from `?tab=` and written with `router.push` **[T]**. An unknown value shows Summary **[T]**.
- Classic: Summary, Board, Calendar, Feed, History, Watchlist, Questions, Governance, held in `useState`, not the address **[T]**. Studio's Activity merges Classic's Feed and History into one stream (`activity-tab.tsx` header) **[T]**.
- Counts on Studio's tabs: Board shows the Needs-you total, not Board's tickets; Calendar counts the next 7 days' scheduled items that are not paused; Activity shows the feed's total with no period; Watchlist the live watches; Questions the open question grants (0 for a member without workspace admin); Summary and Governance none **[T]**.

**Links into a tab.** Frontend: `lib/ticket-links.ts` (`BOARD_HREF`, `QUESTIONS_HREF`, `SUGGESTED_HREF`), `components/chatbot/auto-now-rail.tsx` (`AUTO_NOW_LINKS`), `components/notifications/notification-bell.tsx` (`?tab=feed`, `?tab=feed&report=`, `?tab=governance`, `?tab=watchlist`), `lib/proactive/evidence.ts` (`?tab=feed`, `?tab=watchlist`, `?tab=governance`, `?tab=calendar`), `hooks/use-global-search.ts` (`?tab=activity|board|calendar|feed|history`), `components/activity/board/create-task-submit.ts`, `components/activity/board/session-plan.tsx`, `components/command-center/calendar-actions.ts`, `components/activity/execution-detail.tsx` and `components/activity/widgets/agent-reports-widget.tsx` (`?tab=board&agent_id=`, which nothing reads, `layout.tsx` says so), `next.config.js` (`/activity/board` → `?tab=board`) **[T]**. Backend: `orchestrator/consumers/chatbot/receipts.py` `CARD_LINK` and `orchestrator/services/activity_service.py` `source_url`, both `/command-center?tab=board&task_id={id}`; `source_url` is stored on rows **[T]**. On Studio, every `?tab=feed` and `?tab=history` link shows Summary, because Studio has no such tab **[T]**.

**Automatos Go** opens `/command-center` links from the web through its link rules (`automatos-go/src/navigation/link-rules`, tests in `__tests__/link-rules.test.ts` and `system-links.test.ts`), which read `?tab=` and `task_id` **[T]**. The universal-link association covers `/command-center` and `/command-center/*` (`lib/universal-links.ts`, Go's `docs/release/association.json`) **[T]**.

**The menu.** Command Centre is the entry `cmd` in `orchestrator/services/core_menu/entries.py`, matching `/command-center` and `/activity`, with no `children` **[T]**. Sub-entries are drawn by `components/layout/nav-sub-entries/` in Studio's sidebar, the classic rail, its folded rail menu and the phone menu (`studio-sidebar.tsx`, `sidebar.tsx`, `rail-sub-menu.tsx`, `mobile-sidebar.tsx`) **[T]**. A sub-entry has no count **[T]**. The four kit themes at SDK 1.8.0 draw any item's `children` **[T]** (kit #71).

**The number strips.** `stats-strip.tsx` (WORKING, AGENTS, QUEUE, ATTENTION, CACHE-HIT, $/REQ) reads `useActivityStats('1d')`, `useNeedsYou()`, `useCostAnalyticsUnified(7)` and `useHeartbeats()` **[T]**: it ignores the page's period. `is-it-working-strip.tsx` (ACTIVATION, MISSIONS, ERRORS, SLOS, DELIVERABLES, WIDGET, PRIMITIVES, RETRIEVAL, POLICY PLANE, and COMMERCE where a workspace has a commerce sync) reads the analytics hooks at fixed windows **[T]**. No cell links anywhere **[T]**. A failed read shows 0, toned as healthy **[T]**.

**Summary.** `summary-tab.tsx` draws Auto's read and `components/activity/widgets/command-centre-dashboard.tsx`: six widgets by default (Needs you, Activity, Board at a glance, Schedule, Agent Reports, Cost Tracker), three behind Customize, each `min-h-[320px]` with no maximum **[T]**. Board at a glance's "View all" is wired to the Activity tab (`command-centre-dashboard.tsx` `WidgetBody`) **[T]**. Customize stores `{order, hidden, sizes}` in `localStorage['automatos:command-centre-v5']`, not per workspace **[T]**.

**The head.** The quiet lede ("A quiet hour. N agents working") uses `agents_active`; the other lede uses `working_now` **[T]**. "Streaming live; switch tabs to drill in" is said always; only the board is pushed live (`hooks/use-board-event-stream.ts`), the rest polls **[T]**. Studio's Refresh calls `router.refresh()`, which re-renders server parts and refetches none of the page's numbers (they are react-query reads) **[T]**. Classic's Refresh has no click handler **[T]**.

**A viewer.** Nothing in `components/command-center/` reads the workspace role **[T]**: Board drag, Cancel on a watch, the answer box on Questions, the grant buttons and the Governance tab are drawn for everyone. What the server refuses was not checked **[I]**.

---

## 3. Goals and non-goals

### Goals
1. Each Command Center section has an address, and the menu reaches it, in Studio, Classic, the phone menu and an installed theme. The page draws no tab row where the menu draws the sections.
2. Every link into a section, old or new, stored or live, web or phone, opens that section and the thing it names.
3. The number strip can be folded to one line, and stays as the person left it.
4. No Summary widget pushes another out of sight.
5. Every number says what it counts, over which window, and opens the list behind it. A number that failed to load says so.
6. A viewer sees every section and changes nothing.

### Non-goals
- A redesign of the Board, Calendar, Activity, Watchlist, Questions or Governance bodies beyond §4.7 to §4.10.
- Moving the platform-health cards to Analytics (a question for later; §9).
- Storing Customize on the server.
- Automatos Go's own Command Centre screens. Only its link rules change (§4.2).

---

## 4. Design

### 4.1 Addresses (Wave 1)

| Address | Shows |
|---|---|
| `/command-center` | Summary |
| `/command-center/board` | Board. `?task_id=<n>` opens that ticket, as `?tab=board&task_id=` does today. |
| `/command-center/calendar` | Calendar |
| `/command-center/activity` | Activity. `?report=<id>`, `openExecution`, `recipeId` keep their meaning. |
| `/command-center/watchlist` | Watchlist |
| `/command-center/questions` | Questions |
| `/command-center/governance` | Governance |

- One catch-all route, `app/command-center/[...section]/page.tsx`, beside `page.tsx`, as `/documents` has (PRD-291 §4.13). An unknown section shows Summary and is replaced with `/command-center`, never the 404.
- **Old links redirect, in place, forever** (rows store them): `?tab=<section>` → `/command-center/<section>`, keeping every other parameter; `?tab=summary` → `/command-center`; `?tab=feed` and `?tab=history` → `/command-center/activity`; an unknown `tab` → `/command-center`. `next.config.js`'s `/activity/board` points at `/command-center/board`. `agent_id` is dropped (nothing reads it).
- **Both styles read the section from the address.** Classic's page loses its `useState` tab and its Feed and History tabs; its Activity section draws Studio's merged stream (D1). What Classic's Feed and History did that Studio's Activity does not do is listed by the build and kept (D6 of PRD-291), or brought to the owner.
- `layout.tsx` keeps `tab` in `keepCorePage` while old links need replacing, and `themeServes` `{ tab: ['summary'] }`. A section's address has more segments than `/command-center`, so it is always the core page, drawn inside a theme's frame (`theme-slot.tsx` `routeMatches`).
- **Every link moves to the new form now** (D5), frontend and backend: the frontend list in §2, `receipts.py` `CARD_LINK`, `activity_service.py` `source_url`, Go-facing links included. The order this needs is §4.2.

### 4.2 Automatos Go first (Wave 0, in `automatos-go`)

Go's link rules learn `/command-center/<section>` and `/command-center/board?task_id=<n>` (and `&question=`), mapping each to the screen today's `?tab=` form maps to. The old form keeps working. **Core's backend may write new-form links only once a Go build that reads them is on phones** (the build and the store release are the owner's). Until then, Wave 1 merges with the backend links on the old form and a one-line follow-up switches them; the web redirects either way.

### 4.3 Sections in the menu (Wave 1)

- `cmd` gains `children` in `entries.py`, ids `cmd/<slug>`: Summary `/command-center`, Board, Calendar, Activity, Watchlist, Questions, Governance, each matching its own address (D1). The entry's own `match` keeps `/activity`.
- **Which is active:** the longest match, as for Agent Management: `/command-center` and an unknown address mark Summary.
- **The page drops its tab row** where `useSubEntriesDrawn()` is true (core chrome, or a theme frame asking SDK 1.8.0+), in Studio's shell and Classic's page. Under an older theme's frame the row stays, as PRD-291 O2 settled.
- **No new contract, no SDK change.** `automatos-menu/v1` already carries `children`; the four kit themes draw them from their next load.

### 4.4 Counts beside sub-entries (Wave 1)

- Core's own menus show a count beside three sub-entries: **Summary** (the Needs-you total, the number the Needs you list counts; D3), **Questions** (open questions) and **Watchlist** (live watches) (D2). A zero shows nothing.
- Calendar's and Activity's counts are removed: they count volume, never ask for action (D2).
- The counts are a core decoration keyed by sub-entry id, read by the same hooks the page uses, so a number in the menu and on the page cannot differ. They are drawn in the open sidebar, the folded rail's small menu and the phone menu. Themes show none (no SDK field; D2).
- The Board sub-entry carries no count. The Needs-you total is not Board's (§2).

### 4.5 The strip folds (Wave 2)

- One control folds both strips into one line: the four workforce numbers (working, agents, queue, needs you), each still a link (§4.8). Unfolded, both strips show as today, less what §4.8 and §4.9 change.
- Open by default. The person's choice is kept for this browser (D4), under a key that names the workspace.
- The control is a real button with `aria-expanded` and a name that says what pressing does ("Hide the numbers" / "Show the numbers").

### 4.6 Summary widgets scroll (Wave 2)

- Every Summary widget has the same maximum height (about 480 px) and scrolls inside it; its header stays put (D6). The minimum height stays.
- A widget shorter than the maximum is as tall as today.
- Board at a glance and Cost Tracker move behind Customize (D10): Summary opens with Auto's read, Needs you, Activity, Schedule and Agent Reports. A layout a person saved is kept; only the default changes.

### 4.7 Defects (Wave 2)

- **Refresh refetches** every read the page shows (react-query invalidation of the page's keys), in both styles, shows that it is working, and says "Updated <time>" (D7).
- **Wrong-place links:** Board at a glance's "View all" opens Board; the `feed`/`history` links open Activity (§4.1); Agent Reports' fallback opens the agent's report on Activity, with `push`, so Back returns (D7).
- **The lede** uses one number for "working" in both branches (`working_now`), drops "Streaming live; switch tabs to drill in" and Classic's "replay any window", and does not say "A quiet hour" while its reads are loading or failed (D7).
- **A failed read** shows a dash in a muted tone, never a 0 or a healthy colour (D7).
- **Raw ids and internal words** become plain words: a grant names its ticket by number and title, never `subject_type:id`; "Grant 12 granted" becomes what was allowed; a question with no ticket title never shows `board_task:<n>`; feed types read Playbook, Routine, Chat; the "Tool calls" filter, the Watchlist's `watch_type` and "unscored", the Policy pane's ticket code ("F014") and the Self-Learning widget's section names get plain words (D7). The build lists every string it changes.

### 4.8 A number card opens its list (Wave 2)

Each card is a link (D9): Needs you → Summary's Needs you; Working and Queue → Board; Agents → Agent Management; Errors → Activity with errors only; Missions → Assignments; Deliverables → Deliverables; Cache-hit and $/req → Analytics (admins); the platform-health cards → their own page where one exists, else no link. A card with no destination is not drawn as a link.

### 4.9 The period says where it applies (Wave 2)

- The period goes in the address (`?period=1d|7d|30d|90d`) and survives a reload (D8).
- Each card says its own window under its number (24h, 7d, or the period's) when it is not the period's.
- The select is shown only on sections it changes (Summary, Activity); elsewhere it is not drawn.

### 4.10 A viewer (Wave 2)

- A viewer gets every section. Board cards do not drag; Cancel, the answer box and the grant buttons are not drawn; one line says "You have read-only access." (the agent page's words, PRD-291 §4.7) (D11).
- Governance's admin panes say they are for workspace admins instead of failing.
- The build reads each action's server check and lists any that lets a viewer through: that goes to the owner privately, not in this PRD's pull request (the workspace's security rule).

---

## 5. User stories and waves

### Wave 0 — Go reads the new addresses (`automatos-go`)
- **GO-01** Go's link rules map `/command-center/<section>` (+ `task_id`, `question`) to the same screens as `?tab=`; old links unchanged; tests for both forms.

### Wave 1 — Sections in the menu (core)
- **US-101** The catch-all route and the address model (`lib/command-center/sections.ts`): section from path, unknown → Summary, replace.
- **US-102** Old `?tab=` links redirect (both styles), `next.config.js`, `agent_id` dropped.
- **US-103** Both styles read the section from the address; Classic's Feed and History give way to Activity (what only they did is listed and kept or asked).
- **US-104** `cmd` gains its seven sub-entries; menu tests and the served menu's pins.
- **US-105** The tab row goes where sub-entries are drawn.
- **US-106** Counts beside Summary, Questions and Watchlist in core's menus; Calendar and Activity counts removed.
- **US-107** Every frontend link to the new form; backend links to the new form behind §4.2's order.

### Wave 2 — The page
- **US-201** The strip folds (§4.5). **US-202** Widgets scroll; Summary defaults (§4.6). **US-203** Refresh (§4.7). **US-204** Wrong-place links and the lede (§4.7). **US-205** Failed reads and plain words (§4.7). **US-206** Cards link (§4.8). **US-207** The period (§4.9). **US-208** A viewer (§4.10).

### Kit step — after Wave 1 merges (`automatos-design-kit`)
- **KIT-01** The harness's menu (`packages/theme-harness/src/internal/core-menu.ts`) gains `cmd`'s children, so a theme's tests see core's menu. No theme release is needed.

---

## 6. Changes that need the maintainer's yes

None. No migration, no change to auth, plans or billing, no new dependency. Removed: Classic's Feed and History tabs (their stream lives on in Activity) and the Calendar and Activity tab counts, both decided by the owner (D1, D2).

---

## 7. Decisions

**The owner's, 4 Dec 2026:**

| # | Decision |
|---|---|
| D1 | Studio's seven sections, for both styles: Summary, Board, Calendar, Activity, Watchlist, Questions, Governance. Classic's Feed and History links land on Activity. |
| D2 | Counts in core's menu only for sections that ask for action: the Needs-you total, Questions, Watchlist. Calendar and Activity counts are dropped. Themes show no counts. |
| D3 | The Needs-you count sits on Summary, where its list is, not on Board. |
| D4 | Both strips fold to one line of the four workforce numbers; open by default; remembered in this browser. |
| D5 | Every link moves to the new form now, backend-stored links included. |
| D6 | Every Summary widget gets one maximum height and scrolls inside. |
| D7 | The four defects are fixed in this PRD: Refresh, wrong-place links, the lede and failed reads, raw ids and internal words. |
| D8 | The period applies honestly: per-card windows, in the address, shown only where it changes something. |
| D9 | Number cards link to their list. |
| D10 | Board at a glance and Cost Tracker move behind Customize. |
| D11 | A viewer's controls are read-only. |

**The author's, standing unless the owner changes them:**

| # | Decision | Reason |
|---|---|---|
| D12 | Addresses are path segments (`/command-center/board`), not `?tab=`. | The menu matches by path, as Agent Management and Knowledge Base do. |
| D13 | One catch-all route, not seven folders. | An unknown section reaches the page, never the 404 (PRD-291 §4.13). |
| D14 | Backend links switch only after a Go build reads them (§4.2). | D5 without phones opening the wrong screen. |
| D15 | The fold key is per workspace. | One person, two workspaces, two different pages. |

---

## 8. How we will know it worked

- Every address in §4.1 opens its section in both styles; every old link in §2 lands on the section and thing it names.
- With Studio, Classic and one kit theme, every section is reachable from the menu, and no tab row shows where the menu draws them.
- The counts in the menu equal the counts on the page.
- With 50 Needs-you rows, Summary's other widgets are on the first screen.
- Folded, the strip is one line and stays folded after a reload.
- Refresh changes a number that changed on the server without a reload.
- A viewer's page has no control that changes anything.

---

## 9. Not checked

- What the server refuses a viewer on each action (§4.10 asks the build to read it).
- How many of Calendar's 78 are routines the Calendar hides; whether paging the Calendar away from now shows data (`calendar-tab.tsx` reads a fixed 7d or 30d range).
- Whether the platform-health cards belong on Analytics instead (a later question).
- Go's other readers of Command Center links, beyond its link rules.
- The page in a browser.
