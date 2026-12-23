# PRD-315: A smoother, simpler app

**Status:** Approved to build (22 December 2026)
**Owner:** Gerard Kavanagh
**Type:** Rehouse and refactor. The components, hooks and routes exist. This PRD moves, folds, relabels and corrects them.
**Repo:** `automatos-ai`, mostly `frontend/`
**Builds on:** PRD-293 (Settings, one section at a time), PRD-292 (Command Center sections), PRD-291 (Knowledge sections), PRD-286 (Tools in one place), PRD-261 (themes)

---

## 1. The problem

`/settings/auto` is easy to use. Every card folds, and a closed card says its value in one line. `/settings/models` is the opposite: 12 provider cards, a full model catalogue and the install's own cards, all open, on a page 19 screens long.

A review of the whole app on 22 December 2026 read the code for every page and then opened about 80 pages and tabs in a workspace in daily use. It found 102 things to fix. They have four causes:

1. **Nothing folds outside five settings sections.** The fold already exists as a shared part (`SettingsCard`, `OpenCloseAll`, `useCardState`). 22 settings sections do not use it, and no page outside Settings does.
2. **The main job is not first.** On Tools, Marketplace, Assignments, Command Center and Knowledge, what people came for sits under numbers, promotions or developer tools.
3. **The same figure differs from page to page.** Missions, documents, approvals and errors each have two or three counts.
4. **Small faults.** Labels, links and buttons that do not do what they say.

Measured lengths, in screens of scrolling at 1440 × 900: Governance 53.9, Models 19.2, LLM & Costs 11.3, Marketplace agents 11.2, Skills 10.6, an agent's Capabilities 9.3, Tools 7.2, Brand kit 6.6. Auto is 1.7.

## 2. Goals

- A person reaches the main job of any page without scrolling.
- No page is long because of cards nobody asked to see.
- A figure reads the same on every page that shows it.
- Every link, button and label does what it says.
- **Nothing a person can do today is lost.** This PRD changes where things are and how they read. A control that moves is still there, and a test says so.

## 3. Five rules

These are the acceptance test for every page here, and for new pages after it. They go into `docs/frontend-architecture/` with Wave 1.

| Rule | What it means |
|---|---|
| **Fold** | A page with three or more cards, or a card over six rows, folds. Cards start closed, say their state in one line, have Open all and Close all, and remember what you opened. A card that raises an alarm, or holds the answer most people came for, stays open. |
| **Main job first** | What people came for starts in the top half of the first screen. Numbers, promotions and developer tools come after it. |
| **One row of tabs** | Sub-pages live in the sidebar. A page has at most one row of tabs, right above what they change. |
| **One name** | The menu label, page title, browser tab and search result use the same words. So do buttons that do the same thing. |
| **One number** | A figure is counted in one place and every page reads it from there. If two pages count different things, their labels say so. |

## 4. Decisions

Each was put to the owner with a recommendation. The recommendation stands.

| # | Question | Decision |
|---|---|---|
| D1 | Where do the install-wide cards on Models go? | One folded group at the foot of Models, shown only to whoever runs the install. |
| D2 | Theme, Look, Themes and Workspace look | Two entries, both called Appearance: one under You, one under Workspace. Old addresses still open the right one. |
| D3 | Words for approvals | Approve and Reject, everywhere. |
| D4 | Where sub-pages live | In the sidebar, with at most one row of tabs on a page. |
| D5 | Agent capability switches | They wait for Save, like the rest of that page. |
| D6 | Five pages with no way in | Workspace Admin links to the theme and plugin review queues. The three widget pages stay as they are. |
| D7 | Money figures | Analytics holds them. Command Center shows one and links there. |
| D8 | 33 files no page uses | A separate clean-up, after the owner confirms the list. Not in this PRD's pull requests. |

## 5. Work

Eight packages in three waves, one pull request per wave. Each wave is useful without the next.

| Wave | Packages | Fixes |
|---|---|---|
| 1. Fold and fix | 1 Settings that fold · 2 Small faults you can see · 3 Numbers you can trust | 16 + 35 + 8 |
| 2. Main job first | 4 The main job comes first · 5 A calmer chat | 16 + 7 |
| 3. Same everywhere | 6 The same fold outside Settings · 7 One way to approve · 8 One name for each thing | 10 + 5 + 5 |

File paths start at `frontend/components/` unless they start with `frontend/` or `orchestrator/`. *Check first* marks a finding read in the code and not yet confirmed: confirm it before changing anything, and drop it with a note in section 10 if it is wrong.

### Wave 1, package 1: Settings that fold

**US-101.** As someone changing a setting, I want each section to show its cards closed with their current values, so that I can find the one I need without scrolling.

| # | Where | Today | Done when | File to start from |
|---|---|---|---|---|
| 1.1 | Models | About 40 blocks and none of them folds. | Fold every card but Default model, with a one-line summary. Links into a card open it. | `settings/sections/models/*.tsx` |
| 1.2 | Models | All 12 providers are drawn with an open key box, used or not. | Your providers first. The rest go under Add a provider. | `settings/sections/models/provider-cards.tsx:58` |
| 1.3 | Models | The full model list sits in the middle of the page. | Fold it. A link to one model still opens it. | `settings/models/all-models-section.tsx:41` |
| 1.4 | Models | "Where model calls go" tells you to edit "orchestrator_llm" and "SPOKEN_MODE_PROVIDER". | Link to the card that changes it, one line per caller. | `settings/WhereCallsGoCard.tsx:43` |
| 1.5 | Models | The same choice appears as Default model, Auto's model, Auto and the heartbeat, and Platform default for Auto. | Keep Default model as the one place to change it on this page. The other three become one line each that says the value and links to it. On an install, Platform default stays in the install group, because it sets a different value. | `settings/sections/models/copy.ts` |
| 1.6 | Models | "No key for this provider. Add one in Settings." shows in Settings, right above the key box. | Say "No key yet" here. | `orchestrator/services/provider_access.py:78` |
| 1.7 | Models | In the model list, a provider with no key shows its box even when its arrow is closed. | Draw it only when open. | `models/provider-group.tsx` |
| 1.8 | Models | Three card styles on one page. The Azure card says its title twice. *(check first)* | Use the settings card for all of them. | `settings/sections/models/model-lists-card.tsx:79` |
| 1.9 | Auto | "What Auto depends on" takes over half a screen even when everything is ready. | Fold it to "All ready", and open it when something is not. | `proactive/readiness-list.tsx` |
| 1.10 | All sections | Nothing remembers what you opened. Leave the section and it closes again. | Keep it per section in the browser. All folding sections gain it at once. | `settings/parts/use-card-state.ts:38` |
| 1.11 | Settings search | Pick a setting in search and you land at the top of its section, not on the setting. | Give every row an anchor and open its card. | `settings/shell/settings-search.ts:76` |
| 1.12 | All sections | The summary line on a closed card uses the heading typeface. | Move it out of the heading so it reads like other text. | `settings/parts/settings-card.tsx` |
| 1.13 | Icons, Look | Both have folds but start with them open. Icons is 3.7 screens, Workspace look 3.1, Look 2.9. | Start closed. | `settings/sections/icons/copy.ts, settings/sections/look/look-editor-frame.tsx:54` |
| 1.14 | Billing | Plans, card, every invoice, the ledger and usage in one stack. 1.5 screens today, and it grows. | Fold Plans, Payment and Ledger. Page the invoices. | `settings/sections/billing/payment-section.tsx:15` |
| 1.15 | Themes, Session mode, Prompts | Several cards each, all fixed open. Themes is 2.2 screens. | Same fold and summary. | `settings/sections/` |
| 1.16 | Credentials, Prompts, API keys | Prompts is 4.1 screens and API keys 2.3. Each key takes about six lines. | Show more, and one line per key. | `settings/sections/api-keys/key-list-card.tsx:32` |

Acceptance:
- Models, with four usable providers and 500 models, is at most 2 screens at 1440 × 900 with everything closed.
- Every control on Models today is still reachable, and a test lists them.
- `#model-provider-<name>`, `#model-limit` and `?model=` open the card they point into and scroll to it. So does a settings search result.
- What a person opened is still open after leaving the section and after a reload. A browser that refuses storage still folds.
- A card with an unsaved edit says "Unsaved" while it is closed, and closing it keeps the edit.

### Wave 1, package 2: Small faults you can see

**US-102.** As anyone using the app, I want what I see and click to be true, so that I can trust the page.

| # | Where | Today | Done when | File to start from |
|---|---|---|---|---|
| 2.1 | Governance | Approvals that have expired still show as pending, with live Grant buttons. Command Center leaves them out of its count. In a busy workspace this alone makes the page 54 screens long. | Put expired ones in their own folded group, with no buttons. | `command-center/governance/approvals-inbox.tsx:307` |
| 2.2 | Command Center | Agent Reports cards are drawn over each other. | Fit the columns to the box, not to the window. | `activity/widgets/agent-reports-widget.tsx:330` |
| 2.3 | Command Center | An agent report shows raw text: "tool_call_begin". | Strip tool-call markup before a report is saved, and hide it in reports already saved. | `activity/widgets/agent-reports-widget.tsx` |
| 2.4 | Command Center | "Upcoming" in Schedule is not in time order, and leaves out what runs next. | Sort by time and drop what has passed, as the Calendar does. | `activity/widgets/schedule-widget.tsx:115` |
| 2.5 | Missions | Owner shows raw user and agent IDs, printed over the next column. | Show the person or agent by name. | `assignments/studio/missions-body.tsx:410` |
| 2.6 | Missions | "Running" includes paused missions, however old. | Give Paused its own group. | `assignments/studio/missions-body.tsx:32` |
| 2.7 | Analytics | Heartbeat Activity names agents and the workspace by ID. | Show names. | `analytics/analytics-overview.tsx:188` |
| 2.8 | Org chart | With about 30 agents the chart is drawn too small to read, with white controls on the dark page. | Start zoomed on the top of the chart, and use the theme colours. | `agents/org-chart-canvas.tsx` |
| 2.9 | Skills | The count on the chosen filter is blue on blue. | Use the matching text colour. | `agents/skills/workspace-skills-tab.tsx:214` |
| 2.10 | Dashboards, Database | Dates print as raw timestamps with microseconds. | Say them as "21 Dec, 09:00". | `documents/sections/database-sources-card.tsx:87, dashboards/` |
| 2.11 | Calendar | Heartbeat names at 09:00 are cut in half. | Give a shared slot the height it needs. | `command-center/calendar-week-grid.tsx` |
| 2.12 | Every page | Each page load sends one request before sign-in is ready, and it is refused. On a slow connection that can bring up "Your session ended" while you are still signed in. | Wait for sign-in before asking. | `frontend/lib/llm-defaults.ts` |
| 2.13 | Chat | A chat opens at its oldest message. | Open at the latest message. | `chatbot/chat.tsx:728` |
| 2.14 | Chat | The scroll-down arrow sits on top of the message box. | Place it just above the box. | `chatbot/chat.tsx:1516` |
| 2.15 | Rooms | On the chosen room, the last message and its time cannot be read. | Use the matching text colour. | `rooms/room-list-item.tsx:65` |
| 2.16 | Knowledge | The Processing tab shows a count, then opens on an empty queue that says everything is processed. The count is of unfinished and failed documents. | Open on the list that holds them, and say how many failed. | `documents/document-processing.tsx` |
| 2.17 | Mission page | A finished mission still warns "Budget exceeded, mission may be paused". | When it is finished, only say what it used. | `missions/mission-budget-bar.tsx:58` |
| 2.18 | Everywhere | The magnifier in search boxes is a smudge. | Lift the icon above the box. | `shared/search-input.tsx:22` |
| 2.19 | Header | The notification count cannot be read in the light tone: black on a dark dot. | Use the matching text colour. | `notifications/notification-bell.tsx:290` |
| 2.20 | Agents | A missing model shows as "GPT-4", and real ones show as "CLAUDE" or "ANTHROPIC/CLAUDE". | Show the real name, or "Default model". | `agents/roster/roster-icon.tsx:79` |
| 2.21 | Playbooks | Schedules show as raw codes. | Say them in words. | `assignments/studio/playbook-card.tsx:45` |
| 2.22 | Playbooks | Clicking a Featured playbook runs it at once. Other cards ask first. | Open the same run dialog. | `assignments/studio/playbooks-body.tsx:350` |
| 2.23 | Tickets | A failed ticket shows its error twice and Run Now. What it was asked to do is missing. | Show the description, result and notes, as a done ticket does. | `activity/board/board-task-viewer.tsx:748` |
| 2.24 | Tickets | "Duration" is the time since the start, not start to finish. "Created" shows the start date. | Use the end time and the created date. | `activity/board/board-task-viewer.tsx:226` |
| 2.25 | Watchlist | Links to a mission or a run land on the list, not the item. | Use the link helpers that already exist. | `command-center/watchlist-tab.tsx:69` |
| 2.26 | Chat | The side panel says to open Mission Mode from the composer. No button does that. | Say what the Mission button does. | `chatbot/studio-chat-shell.tsx:447` |
| 2.27 | Chat | Launch as Mission is missing from the everyday view. | Pass the action to that view too. | `chatbot/chat.tsx:1458` |
| 2.28 | Chat | A large gap between "Recent" and its list. | Let the open list take only the room it needs. | `frontend/app/globals.css:1350` |
| 2.29 | Org chart | Clicking an agent does nothing. | Open the agent. | `agents/org-chart-tab.tsx:128` |
| 2.30 | Missions | The tab count stops at 30 while the list holds more. | Use the real total. | `assignments/studio/assignments-hub.tsx:58` |
| 2.31 | Missions | Cards show Resume, Re-plan and Approve, but they only open the mission. | Label them Open. | `assignments/studio/mission-card.tsx:40` |
| 2.32 | Playbook run | Two headers, and text that offers replay and branch, which do not exist. | Keep one header and true text. | `frontend/app/activity/execution/page.tsx:28` |
| 2.33 | Analytics | Savings can read "$6.8500000000000005/month". The tab you are on is lost on refresh. | Round it, and keep the tab in the address. | `frontend/hooks/use-unified-analytics.ts:551` |
| 2.34 | Explorer | Escape anywhere throws you back to Deliverables. | Only when nothing is being edited. | `frontend/app/deliverables/explorer/page.tsx:32` |
| 2.35 | Skills in Marketplace | Two search boxes. The lower one does nothing while the upper has text. | Keep the page search. | `marketplace/marketplace-skills-tab.tsx:155` |

Acceptance:
- Each fix has a test that fails without it.
- An expired approval has no button that would act on it. The server still refuses one, as today.
- Opening a chat shows its latest message without a visible jump. Scrolling up to read is not interrupted when a new message arrives.

### Wave 1, package 3: Numbers you can trust

**US-103.** As an owner, I want one answer to "how many", so that I do not have to work out which page is right.

| # | Where | Today | Done when | File to start from |
|---|---|---|---|---|
| 3.1 | Errors | The Errors tile can say 0 while Activity, the page it opens, lists failures. | The tile counts the same failures Activity lists for the same period. | `command-center/is-it-working-cells.ts:102` |
| 3.2 | Missions | Assignments, Analytics and Command Center each show a different mission count and success rate. | One count and one rate, from one place on the server. Playbook runs are counted and named apart from missions. A figure for a period says the period. | `analytics/analytics-overview.tsx:98` |
| 3.3 | Documents | Library, Analytics and the team filter each show a different document count. | One total, from the server. Where a page shows part of it, the label says which part. | `documents/provider-cards.tsx:141` |
| 3.4 | Notifications | One agent report can raise two notices, and there is no way to see more than the last 20. | One notice per event. Add See all. | `notifications/notification-bell.tsx` |
| 3.5 | Analytics | A failed read shows as 0 and $0.00. | A dash, a plain message and Retry. | `frontend/hooks/use-unified-analytics.ts:28` |
| 3.6 | Notifications, Team | A failed load says "You're all caught up", or "No members found using that search". | The shared error message with Retry. | `notifications/notification-bell.tsx:334, team/members-table.tsx:44` |
| 3.7 | Empty pages | Walls of zeros, or a line of text with no next step. *(check first)* | One card with the button that fills it. | `analytics/, documents/, assignments/` |
| 3.8 | Long lists | Marketplace stops at 100 or 50 and finished documents at 10, without saying so. *(check first)* | Show more, with the total. | `marketplace/marketplace-agents-tab.tsx:99` |

Acceptance:
- A test reads the mission, document, approval and error figures for one seeded workspace through every route that serves them, and they agree.
- With the API answering 500, no page shows 0, $0.00, "You're all caught up" or "No members found". It says the read failed and offers Retry.

### Wave 2, package 4: The main job comes first

**US-201.** As someone opening a page, I want what I came for at the top.

| # | Where | Today | Done when | File to start from |
|---|---|---|---|---|
| 4.1 | Activity | A routine that runs every few minutes fills the list with identical rows. | Group repeats into one row with a count. | `command-center/activity-tab.tsx` |
| 4.2 | Deliverables | A large "Nothing shipped today" box sits above your real work. | Show it as one line. | `deliverables/today-hero.tsx:140` |
| 4.3 | Tools | Your apps start about 1.5 screens down and All apps about 3. Apps whose sign-in expired come first, as full cards. | Your apps, then All apps. Expired sign-ins become one row, and the developer blocks fold below. | `tools/tools-dashboard.tsx:93` |
| 4.4 | Tools | Four separate ways to add something, each with its own form and words. | One Add button with a short menu to the same forms. | `tools/custom-connectors-section.tsx:52` |
| 4.5 | Tools | "Streamable HTTP MCP-Out connectors with DNS pinning, icon stripping..." | Say what it is for in plain words. | `tools/mcp-connectors-section.tsx:27` |
| 4.6 | Marketplace | Featured and Recommended fill the first screen on every tab, and search filters results you cannot see. | Search and tabs first. Hide Featured while searching. | `marketplace/marketplace-homepage.tsx:405` |
| 4.7 | Marketplace | Plugins has a second title and a second featured row. | Keep one of each. | `marketplace/marketplace-plugins-tab.tsx:371` |
| 4.8 | Assignments | "Start something" sits between the tabs and the list they change. | Put it above the tabs as one slim row. | `assignments/studio/assignments-hub.tsx:111` |
| 4.9 | Command Center | 15 number tiles come before the work, on every section. On Watchlist and Questions they sit above a single line of text. | Start them folded to one line, and leave out tiles with no data. | `command-center/numbers-fold.tsx` |
| 4.10 | Board | No way to make a ticket. | Add New ticket. The dialog exists. | `command-center/board-tab.tsx` |
| 4.11 | Knowledge | Library shows storage boxes. Your documents are a click further in. | Show documents, with storage as a filter. | `documents/provider-cards.tsx:68` |
| 4.12 | Knowledge | Up to three rows of tabs, and Upload is both a tab and a button. | Library, Search and Processing. The test tool moves under Advanced. | `documents/sections/document-tabs.tsx:25` |
| 4.13 | Knowledge | The same two header buttons on all five sections, neither of them main. | One main button per section: Upload, Add database, Index repo. | `documents/sections/knowledge-head-actions.tsx:26` |
| 4.14 | Agents | Each card is 330 px tall even with nothing to show. | Name, model, state and last run. Leave out what is empty. | `agents/roster/` |
| 4.15 | Mission page | A settings switch sits above the page's own title. | Move it into the approval bar. | `frontend/app/missions/[id]/page.tsx:37` |
| 4.16 | Everywhere | The Ask Auto button covers the bottom right corner of the page. | Leave room for it at the foot of each page. | `layout/main-layout.tsx:147` |

Acceptance:
- On each page above, the first item of the main list is visible at 1440 × 900 without scrolling.
- On a 390 px phone, the main list starts within the first two screens.
- Every form and button that moved is reachable from its new place, and a test says so.

### Wave 2, package 5: A calmer chat

**US-202.** As someone talking to Auto, I want a quiet message box and a thread list I can manage.

| # | Where | Today | Done when | File to start from |
|---|---|---|---|---|
| 5.1 | Threads | No search, no delete, no rename, and only the last 20. | Bring back search and delete from Classic, and add Show more and rename. | `chatbot/studio-chat-shell.tsx:145` |
| 5.2 | Message box | Usually 9 controls, up to 19. | Attach, agent, voice and Send. The modes go in one menu, pinned agents in the agent picker. | `chatbot/chat-mode-bar.tsx` |
| 5.3 | Modes | Live, Code, Plan and Mission look alike and behave four different ways. | One line under each saying what happens. | `chatbot/chat-mode-bar.tsx` |
| 5.4 | Side panel | The count of what needs you shows four times. | Show it once, in Needs you. | `chatbot/auto-now-rail.tsx` |
| 5.5 | Header | An internal chat ID sits beside the title. | Move it to a menu. | `chatbot/studio-chat-shell.tsx:381` |
| 5.6 | First run | Setup, key and credit cards float over the conversation. *(check first)* | Place one at a time above the message box. | `chatbot/chat.tsx:1010` |
| 5.7 | Replies | Labels such as RAG, CODEGRAPH and "platform create task". *(check first)* | Plain words. Detail stays behind the arrow. | `chatbot/message.tsx:327` |

Acceptance:
- The message box shows four controls before anything is opened: attach, agent, voice and Send. Live, Code, Plan, Mission and pinned agents are at most two clicks away.
- Search finds a chat that is not in the first 20. Delete asks first. Rename is kept after a reload.
- The installed theme lane stays green: themes draw chat through the same contract.

### Wave 3, package 6: The same fold outside Settings

**US-301.** As someone reading a long page, I want its parts closed with a one-line answer.

| # | Where | Today | Done when | File to start from |
|---|---|---|---|---|
| 6.1 | Skills | Every skill is a full card. 117 skills are 10.6 screens. | Rows with a switch to cards, and Show more. | `agents/skills/workspace-skills-tab.tsx:266` |
| 6.2 | Marketplace | Agents is 11.2 screens of full cards. | Show 24, then Show more. | `marketplace/marketplace-agents-tab.tsx:99` |
| 6.3 | Analytics, Documents | Every document is listed inside a box 500 px high. | Page the table and drop the inner scroll. | `analytics/analytics-documents.tsx` |
| 6.4 | Agent page | Persona, Capabilities and Tools list everything, on or off. Capabilities is 9.3 screens and Persona 4.1. | Fold with a summary, and show what is on first. | `agents/page/tabs/` |
| 6.5 | Agent page | Model puts seven choices in one card, and "Advanced" is only a heading. | Keep Model and Thinking open. Fold the rest. | `agents/page/tabs/model-tab.tsx:99` |
| 6.6 | LLM & Costs | 11.3 screens. The comparison card prints the whole model catalogue, and three blocks ignore the time range at the top. | One range for the page. Fold each block with its total. Pick models to compare in a pop-up. | `analytics/analytics-costs.tsx:157` |
| 6.7 | Brand kit | 6.6 screens of settings, all open, with three Save buttons. | Same fold. | `deliverables/brand/brand-kit-tab.tsx:33` |
| 6.8 | Missions | Completed and Cancelled never fold. | Start both closed, with a count. | `assignments/studio/missions-body.tsx:465` |
| 6.9 | Governance | Up to 200 decided approvals as full cards. *(check first)* | Fold Decided and page it. | `command-center/governance/approvals-inbox.tsx:348` |
| 6.10 | Knowledge | Rows of number tiles above the content. *(check first)* | One slim line of figures. | `documents/document-processing.tsx:138` |

Acceptance:
- No page listed here is over 3 screens at 1440 × 900 when it opens, with the sample data in section 6.
- A list that stops early says how many there are and offers Show more.

### Wave 3, package 7: One way to approve

**US-302.** As the person who approves, I want the decision in view and in the same words wherever I meet it.

| # | Where | Today | Done when | File to start from |
|---|---|---|---|---|
| 7.1 | Governance | Every approval is titled "An action", risk "unknown". | Lead with the ticket or tool it is about. | `command-center/governance/grant-words.ts:31` |
| 7.2 | Tickets | Approve and Reject are at the foot of the ticket, below what fits on screen. | Pin them to its foot. Fold the original task and the session details. | `activity/board/board-task-viewer.tsx:478` |
| 7.3 | Approvals | Grant, Approve, Approve & run, Deny and Reject for the same act. One blocked ticket offers Approve, Move to In Progress and Run Now, and all three approve it. | Approve and Reject everywhere. | `command-center/governance/approvals-inbox.tsx:141` |
| 7.4 | Tickets, missions | Cancel acts at once. Cancelling a watch asks first. | Ask first on all three. | `missions/mission-detail-page.tsx:435` |
| 7.5 | Agent page | Capability switches save at once. Tool ticks wait for Save. *(check first)* | One way to save on the page. | `agents/page/tabs/capabilities-tab.tsx:34` |

Acceptance:
- Approve and Reject are visible when a ticket in review opens, at 1440 × 900 and at 390 px.
- No screen uses Grant or Deny as a button. The API and its stored values do not change.
- Who may approve does not change.

### Wave 3, package 8: One name for each thing

**US-303.** As anyone, I want a thing to have one name.

| # | Where | Today | Done when | File to start from |
|---|---|---|---|---|
| 8.1 | Titles | Every browser tab says "Automatos AI Platform", and 15 sub-pages share 3 titles. | Title and tab take the menu label. | `frontend/app/layout.tsx:25` |
| 8.2 | Search | Cmd+K does not find Tools, Rooms, Dashboards, Knowledge, Team or any settings page. Memory results go nowhere. | Build its list from the menu, and link memory results to Memory. | `frontend/hooks/use-global-search.ts:39` |
| 8.3 | Appearance | Five names in four places. *(check first)* | Two: yours and the workspace's. | `frontend/lib/settings/sections.ts:83` |
| 8.4 | Wording | Add, Enable and Install. Chat, Threads and Conversations. Playbook, recipe and routine. Task and ticket. *(check first)* | One word each, everywhere. | `marketplace/, chatbot/, workflows/` |
| 8.5 | Deleting | Confirmed five different ways, some with the browser's own box. | Use the shared delete dialog. | `shared/delete-confirmation.tsx` |

Acceptance:
- A test walks the menu: for each entry, the label, page title and browser tab agree, and Cmd+K finds it.
- No page uses the browser's own confirm or alert box. A lint rule keeps it so.
- Old addresses for Theme, Look, Themes and Workspace look still open the right place.

## 6. How we know it worked

A new spec in the browser lane, `e2e/browser/specs/page-lengths.spec.ts`, opens each page with rich sample data, measures its length and saves a screenshot. It fails when a page is over its limit. CI keeps the screenshots, so a person can look at every page of a pull request without running it.

| Page | Before | Limit | Wave |
|---|---|---|---|
| Settings, Models | 19.2 | 2.0 | 1 |
| Governance, 2 live and 180 expired approvals | 53.9 | 2.0 | 1 |
| Settings: Look, Workspace look, Icons, Themes, Billing | 1.5 to 3.7 | 1.5 | 1 |
| Settings, Auto | 1.7 | 1.5 | 1 |
| Tools, 30 apps connected | 7.2 | 3.0 | 2 |
| LLM & Costs | 11.3 | 3.0 | 3 |
| Marketplace agents, 100 items | 11.2 | 3.0 | 3 |
| Skills, 117 skills | 10.6 | 3.0 | 3 |
| Agent, Capabilities | 9.3 | 3.0 | 3 |
| Brand kit | 6.6 | 3.0 | 3 |

The Before figures are from a real workspace, on the old code. The spec's figures come from sample data made to be as busy, so the two are close but not the same measurement. The spec does not run on the old code: it waits for the new cards before it measures.

## 7. What must not break

- **Both styles.** Studio and Classic are two builds of many pages. Each fix says which it applies to, and a shared part is checked in both.
- **Installed themes.** Themes draw through slots and the contracts in `frontend/packages/theme-sdk/`. No slot, prop or served key is removed. A change to one is additive.
- **Both editions.** Local, hosted and enterprise. The install group on Models follows the same access rule as today.
- **Phones.** Every changed page is checked at 390 px: no sideways scroll, and touch targets of at least 44 px for new controls.
- **Access.** Folds are real buttons with `aria-expanded`. Pinned footers do not cover focused fields. Colour pairs pass AA in both tones.
- **Reduced motion.** Folding has no animation when the person asks for less motion.

## 8. Out of scope

- New features, new pages, new dependencies.
- Changing who may do what, any approval rule, any limit or any price.
- Removing a public API route.
- The 33 unused files (D8).

## 9. Technical notes

- **The fold.** `useCardState` gains a storage key; the five sections that use it gain memory at once. When Wave 2 needs the fold outside Settings, `settings-card.tsx`, `use-card-state.ts` and what they draw with move to `components/shared/fold/` and every importer moves with them, in one commit. No re-export is left behind.
- **Open on a link.** A card's rows stay in the page while it is closed, so a hash can find one that is hidden. Before the page scrolls to it, every closed card around it is asked to open (`shared/fold/open-folds.ts`). A section writes no code for this: it gives the row or the card its `id`.
- **Counts.** Reuse the existing summary routes. A new route is a last resort and goes in the route manifest.
- **File size.** `chat.tsx`, `board-task-viewer.tsx`, `analytics-costs.tsx` and `execution-kitchen.tsx` are over or near the limit. Work in them moves code out before it adds any.
- **Work in flight.** Open pull requests touch Settings > Channels and Limits, the notification bell, Governance > Audit and the dashboard editor. This PRD's branches take main in before each push.

## 10. As built

Filled in with each wave: what was built, what was dropped and why, and the measured lengths.

### Wave 1 (packages 1, 2 and 3)

All 59 fixes are built. Nothing was dropped. Where the result differs from the text above, or a reader would not expect it:

- **1.5, a different link.** Under a caller that has no setting of its own ("Auto's default and the heartbeat"), the line links to the install's platform default card, not to Default model. That card is the one that decides it.
- **1.8, two settings search did not offer.** `socials.media_monthly_cap_usd` and `socials.series_approval` had no row in Settings, so a search result for them led nowhere, and Wave 1 left them out of the search. Their controls were elsewhere: the cap in the Brand kit's AI tools, series approval on Socials' Plans view. Both now also have a row on Settings > Socials, over the same reads and saves, and search offers them. While Socials is off, one line stands in for the two rows.
- **3.1, errors.** The Errors figure is the failed runs and tickets the Activity tab lists for the same period. A failed ticket is now among them, in the figure and in the list. The feed asks each table for its failures, so an old failure is listed even when the newest rows all succeeded.
- **3.2, Missions.** One count, in `services/mission_stats.py`: success is completed out of finished (completed, failed, cancelled). Assignments, Analytics, the Command Center, Classic's second row and `platform_get_success_rate` read it. Legacy workflow runs are in no total.
- **A state the app had no name for.** The server can answer `replanning` for a Mission, and the web app's types and tables lacked it, so its badge could not be drawn. It is added, and grouped with Running. The theme SDK's declared type is corrected the same way, with no change of version: no value or name changed.
- **Governance.** Pending lists approvals only. Questions stay on their own tab, which the page links to. Expired approvals sit in their own closed group with no buttons. One that belongs to a ticket links to it, and can still be granted or denied there; one with no ticket is only listed.
- **Marketplace.** `GET /api/marketplace/items/count` answers the whole number of items and installs for a filter, so a list can say how many there are. The Playbooks' Simple and Complex filter is gone: no Playbook carries the field it read.
- **Dashboards.** Dates on a chart's axis are in the reader's time zone, as its tips already were.

**Lengths.** The browser lane opens each page with a full workspace's worth of data and fails when it is longer than its limit (`e2e/browser/specs/page-lengths.spec.ts`; the limits are in `docs/frontend-architecture/page-rules.md`). It was written with the fix, so it holds no figure for the old code: the Before figures in section 6 are from the review. Billing is not measured, because only the hosted build draws it.

### Wave 2 (packages 4 and 5)

All 23 fixes are built. Nothing was dropped. Where the result differs from the text above, or a reader would not expect it:

- **4.1, what is grouped.** The runs of one routine or one Playbook on one day are one row with a count. Chats, Missions and tickets each keep their own row. A failure is never hidden: the row says how many failed, and its newest failed runs (up to three) are drawn under it while it is closed. When the list was cut in that day the count reads "100+". The feed now says when there is more to read; with one kind chosen it used to give a full page as the whole, so Classic had no second page. Classic's pager says which rows it shows, not a total the feed cannot give.
- **4.3, Tools from the top.** Search, one row for apps whose sign-in expired, Your apps, All apps, then the developer blocks, folded. A link into a developer block opens it.
- **4.9, the folded numbers.** The line says three things, each a link to its list: "3 need you, 2 running, 1 failed in 24h". Only a workspace admin sees the failures, because the server gives that figure to nobody else. A read that failed says so and never shows 0.
- **4.10, New ticket** opens the dialog Classic's board already had.
- **4.11, storage as a filter.** The Library lists every document, those a drive's sync brought included. Choosing a drive shows its own folders with what is synced marked. Drives are still connected on Tools. `GET /api/documents` and its counts take a `synced` filter for this.
- **4.12, removed.** The Library's status filter and its "Sync Error" badge had no control and no data behind them, so they are gone. The search test tool is under Advanced on Search.
- **4.15, the switch** that checks each step sits in the approval bar, just before Approve. On a Mission that is past approval it is under the page's title, never above it.
- **4.16, room for Ask Auto** is given once, by the page frame. An installed theme places the button itself and is not touched; the two dashboard pages that kept room of their own still do there.
- **5.1, a rename holds.** The web app sends the title it works out from the first message each time it opens a chat. The backend now takes that automatic title only while the chat still has the one it started with (first words, the time of a voice call, or a website visitor's words and code). Search is on the backend (`q` on `GET /api/chat/history`), over titles and messages, however old the chat.
- **5.2, Attach is two clicks.** The "+" button holds Attach files and the four modes, so the box keeps four controls: +, agent, voice and Send. A mode that is on shows as a chip above the box; pressing the chip turns it off.
- **5.6, one card at a time.** Six cards could stand over the conversation. Now one stands above the message box, the one that blocks the person most, and the next shows once it is done or closed.
- **5.7, a tool nobody wrote words for** reads as its name's own verb and thing ("Updated the social plan"). The tool's own name is behind the line's arrow.

**How it is checked.** `e2e/browser/specs/main-list-first.spec.ts` opens eight pages with sample data. The first item of the main list must be on the first screen at 1440 x 900, and within two screens at 390 x 844.

### Wave 3 (packages 6, 7 and 8)

All 20 fixes are built. Nothing was dropped. Where the result differs from the text above, or a reader would not expect it:

- **6.1, Skills.** The page keeps its own choice of rows or cards. Only the row view can remove a skill, as before.
- **6.3, Documents.** The table asks for up to 1,000 documents at a time and pages them in the browser. Its usage figures read `90d` as seven days; they now read it as 90.
- **6.4, Agent page.** What is on comes first, and the rest is one closed card with its count. A switched row stays where it is until Save, so it does not jump from under the pointer. Persona is one card, so it has no Open all. The session tools card starts open when it has a warning.
- **6.6, LLM & Costs.** The model comparison showed a fraction as a percentage, which is fixed. The OpenRouter balance is a figure for now, whatever period is chosen, and says so.
- **6.7, Brand kit.** The seven kit cards share one Save bar. AI tools keep their own Save, because they are saved by another route. The board stands beside the cards from 1280 px up, in Studio only.
- **6.9, Approvals.** Decided approvals are one closed group with its count. The filter by answer is inside it.
- **7.1, plain words.** An approval leads with what it would do and who asks. The tool's own name, the risk and the stored reason are under Details, closed. "Needs you" titles a tool's approval with the first line of what its card asks, not with the gate's sentence.
- **7.3, one pair of buttons.** Every approval says Approve and Reject. The stored values (`granted`, `denied`) are unchanged. Rejecting a Mission's plan cancels the Mission, and the card now says so before the press. On a blocked ticket, Move to In Progress and Run Now are under "Other ways".
- **7.4, cancelling asks.** Dropping a ticket on Cancelled asks first, as the button does.
- **7.5, one Save.** The switches on Capabilities are part of the agent page's Save. The plugins save first and the skills are read again before theirs, because the server gives an agent a plugin's skills when the plugin is saved.
- **8.1, titles.** The browser tab takes the page's name from the served menu, or from Settings, and a page about one thing says that thing's name. Each sub-page is headed with its own label, under the name of the whole. `/command-center` is "Summary".
- **8.2, search.** ⌘K lists every page of the menu and every Settings section the person may open, and the pages inside Assignments and Deliverables. A memory it finds opens Memory with that search filled in.
- **8.3, Appearance.** Theme and Look are one page under You; Themes and Workspace look are one page under Workspace. Settings has 25 sections in place of 27. The four old addresses open the card that took their place.
- **8.4, words.** Add and Remove for whatever comes from the Marketplace. Chat for a conversation. Playbook for a recipe or a routine a person made. Ticket for an item on the board. "Task" stays for scheduled work and in the code. The agent page's Capabilities tab keeps its name, because it holds plugins and skills.
- **8.5, deleting.** A delete or a remove asks through the shared dialog, names what goes and says what the server does. The dialog stays open when the server refuses. These acted on the click and now ask: a plugin, a ticket on the Classic board, a Deliverable, a named model, a brand kit file, a voice example, a widget, a room member, a content bank topic, a post in a campaign, a copy in Knowledge, and "Erase subject". Two stricter questions stay as they are: the Settings one that lists what stops and has a box to tick, and the typed name that erases a workspace. ESLint refuses the browser's own boxes on changed lines (`no-alert`).

**How it is checked.** `page-lengths.spec.ts` also opens LLM & Costs, Marketplace agents, Skills, an agent's Capabilities, Brand kit and the two Appearance pages. `one-name.test.tsx` compares each menu row with the browser tab and ⌘K, and `page-headings.test.ts` with the page's heading.
