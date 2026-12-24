# PRD-319: First run, recovery and Playbooks

**Status:** Agreed, ready to build (24 Dec 2026). Every decision in section 5 and every question in section 11 is answered. Every finding was read in the code at `origin/main @ 70bf817bd`, and every line number was compared with `71db51bba` on 24 December. The nine decisions were also checked by running `7add7c410` (section 5.1). The other findings are from reading the code only.
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** Correct what the product says, then join up what already exists. No new product area.
**Repo:** `automatos-ai`
**Builds on:** PRD-222 (onboarding), PRD-252 (Needs you), PRD-265 (credits), PRD-268 (suggestions), PRD-299 (Missions as Playbooks), PRD-304 (trial), PRD-315 (the five page rules), PRD-318 (Connect my X)

---

## 1. The problem

Three moments decide whether a person trusts Automatos: the first hour, the first time something fails, and the first time good work should happen again. In each, the product sometimes says a thing happened when it did not.

- **It says saved, and it is gone.** A Mission saved as a Playbook is not in the library. Opened another way, it has no agents, so it cannot run.
- **It says scheduled, and nothing runs.** A timer that is off, or held after failures, looks like one that is on. A timer in another time zone shows the wrong hour in the Calendar. Work that cannot be paid for is skipped with a line in the server log.
- **It says look here, and there is nothing.** A failed run's notice opens the library, not the run.
- **It says connect this, and the card is missing** until the page is reloaded.

Most of the parts exist: a working run page, a clear sentence for a refused key, a Resume that keeps finished steps, a server that knows when a timer is held. The screens do not use them.

This plan comes from 35 checked findings: 12 about the first run, 11 about recovery, 12 about Playbooks. None is fully fixed on main. Section 7 lists the parts that were dropped.

## 2. The journey today

**First run.** Auto asks about the business, then builds. The card that connects a shop is drawn from a setup stage the page reads once, at load. On a local install Auto talks about plans and a trial that do not exist there.

**Something fails.** The bell rings. The link opens a list. The ticket says "The details are in the server log". "Try again" on a Mission makes a new plan, although Retry on its own page would keep it.

**Do it again.** Save the Mission as a Playbook. It is not in the list. If found, each step asks for an agent. The Playbook asks for inputs nobody is shown a form for. Give it a timer, and only the server knows whether the timer is on.

## 3. Goals

- What a person saves, they can find and run.
- A schedule shows one true state: on, off, or stopped, and why.
- Work that did not happen says so, once, where a person will see it.
- A notice opens the thing it is about.
- Setup never needs a reload, and never promises what this install does not have.
- **Nothing here spends more money or gives anyone more access** without a maintainer's yes (section 5).

## 4. Rules

For whoever builds this. Read `AGENTS.md` first; it wins where the two differ.

| Rule | What it means |
|---|---|
| **One group, one pull request** | Stories that share files go in one pull request, in the groups under "What can run at the same time", to spare the CI runners. Each story has its own commits, named by its number, so it can be read and reverted alone. A story stays at about 400 changed lines or fewer, tests not counted. Branch from main. Sign off commits (`git commit -s`), stage named paths. Review the branch before it is opened; merge only on green, and only with a maintainer's yes. |
| **A failing test first** | Each story names tests that must fail on today's main. Never weaken or skip a test. Where a test holds today's words on purpose, the story says so. |
| **Check the line numbers** | They are right at `71db51bba`. If the code no longer matches "Today", stop and say so. |
| **Do not grow the big files** | A file over 800 lines may not get longer. Put new code in a new file and call it. New functions stay under 50 lines (React components 150). Already over: `api/workflow_recipes.py`, `api/missions.py`, `api/recipe_executor.py`, `api/agents.py`, `api/workspaces.py`, `services/activity_service.py`, `services/heartbeat_service.py`, `services/scheduled_task_service.py`, `services/coordinator_service.py`, `services/onboarding_state.py`, `modules/coordination/dispatcher.py` (all in `orchestrator/`), `workflows/execution-kitchen.tsx` and `frontend/lib/api-client.ts`. Nearly: `notification_dispatcher.py` (777) and `chatbot/chat.tsx` (751). |
| **The server decides, the page draws** | One answer about a schedule, a setup stage or a failure. No second copy of the rule in the browser. |
| **Both styles** | Studio and Classic are both checked. A page an installed theme can draw also goes through `frontend/lib/theme-sdk/`. |
| **The usual seams** | Settings through `config.py`, web calls through `apiClient`, every query limited to the caller's workspace, new routes in `orchestrator/reports/route-manifest.json`. No migration is needed for any story here. |
| **One name** | Playbook, Mission, Ticket, Deliverable, Command Center, Auto. Never "recipe" or "routine" on a screen. |

File paths start at `frontend/components/` unless they start with `frontend/`, `orchestrator/` or `docs/`. *(new)* marks a file that does not exist yet. Sizes: **S** is under about 150 changed lines, **M** under about 400.

## 5. Decisions

All nine were taken as recommended on 24 December 2026, by Dave with Gerard. Where a story says "Maintainer's yes: D1" (or D2, D4, D5, D8), that yes is given, for what the row says and no more.

| # | Question | Decided | Covers |
|---|---|---|---|
| **D1. Maintainer** | An approval that expires leaves Needs you on purpose (F246). Its ticket stays blocked and nothing counts it. Count that ticket as Stuck? | Yes, while the approval can still be given. The expired approval itself stays uncounted. | US-206 |
| **D2. Maintainer: spending** | Resuming a Mission that has spent 80% or more of its ceiling sets the ceiling to twice what was spent, without saying so. Show the new ceiling, let the person change it, and save it where the check reads it? Who may set it? | Yes. The form starts at the figure Resume would set today, so the default does not change. The same people who may resume today (`missions:execute`). | US-301 |
| **D3. Maintainer: spending** | A new workspace may get no trial (daily limit, email rules). May it be offered again later? | Not here. Decide it with PRD-304 D2. US-302 only corrects the words. | Any later grant |
| **D4. Maintainer: spending** | "Try again" on a failed Mission makes a new plan. Should it keep the plan, as Retry does? Retry can also raise a spent ceiling (D2). | Yes. A new plan only when there are no steps to retry. When the ceiling would rise, the row opens the Mission's page instead of raising it in one click. | US-304 |
| **D5. Maintainer** | An agent's regular check-in is called Heartbeat on the agent's page and Routine in Activity, on the Board and in the Calendar. Which word? | Heartbeat, as the agent's page says now. | US-309 |
| D6 | How often does skipped, unpaid work ring the bell? | Once per workspace per outage, not once per schedule. | none |
| D7 | Does a timer need its own on and off switch? | Yes, in the Playbook's editor, under the permission editing has now. | none |
| **D8. Maintainer** | The setup to-do says "Connect an app" with none connected and "Connect a second app" with one, and is done at two. That was chosen (F188). Should one app be enough? | Yes, on every install. | The app line of US-207 |
| D9 | Settings > Billing is for owners and admins. Where does a money notice take a member? | To Settings > Models, which everyone may read. | none |

### 5.1 What a running copy showed

Checked on 24 December 2026 at `7add7c410`, on a throwaway local install with made-up data and a stand-in model. Billing and trials exist only in the hosted edition, which needs a real sign-in, so D3, D6 and D9 were checked by running their real code and not by clicking through the hosted app.

| # | How | Result |
|---|---|---|
| D1 | Browser | **Confirmed, and worse than written.** Two blocked tickets, one with an approval two hours past its time: Needs you counted only the other. The late ticket's page says "Waiting for your approval", with nothing about time. "You can still decide" shows only when the ticket's blocked reason does not name the approval. A late yes worked: the ticket ran and finished. |
| D2 | Browser | **Confirmed.** Paused at $1.70 of $2.00. Resume said only "Mission resumed" and the ceiling became $3.41. The run's event holds both figures; no screen shows them. An extra $10 sent to the route was saved as `max_cost` and the ceiling did not move. With no token estimate, the page does not say why the Mission paused at all. |
| D3 | Hosted code | **Confirmed.** A workspace never given a trial gets the "paused" answer, and the banner reads "Your credits are used up" to owner and viewer alike. |
| D4 | Browser | **Confirmed.** "Try again" in Needs you replaced the failed step with two new ones. Retry on the page of an identical Mission ran the same step again. It also raised a $2.00 ceiling to $3.80, unasked. |
| D5 | Browser | **Confirmed.** "Heartbeat" on the agent's page; "Routine" in the Command Center's schedule, the Calendar and Activity (which also has a "Routines" filter). The Board had no such ticket to show; its label for one is "Routine" in the code (`activity/board/ticket-kind.ts:18`). |
| D6 | Hosted code | **Confirmed.** A due timer was fired twice in a workspace with no credits. Both were skipped with a line in the server log; no notice, run or event was saved. The same rule refuses a workspace whose 500 trial credits are untouched, so this is every new trial, not only one that ran out. |
| D7 | Browser | **Confirmed.** A timer saved as off reads "Every day at 09:00, London time" on the card and in the details, fills the Calendar, and the editor lists its next five runs. There is no switch. |
| D8 | Local server | **Confirmed.** No app: "Connect an app". One: "Connect a second app", not done. Two: done. |
| D9 | Settings code | **Confirmed.** Owner and admin have Billing. Editor and viewer do not, and may read Models. |

None of this changed a decision. It makes D1 and D6 more pressing.

## 6. Work

Listed by harm to a person divided by size, worst first. The number is also the rank.

| Wave | Stories | Needs |
|---|---|---|
| **1. True again** | US-101 to US-109 | US-106 waits for pull request #2140. Nothing else waits. |
| **2. Honest words** | US-201 to US-209 | US-205 after US-106. |
| **3. Join up** | US-301 to US-309 | US-304 after US-301. US-307 after US-101 and US-109. |

### Wave 1: True again

**US-101. A saved Mission is in the library.** As someone who saves a Mission, I want to find it. *Size S. Maintainer's yes: no.*
- **Today:** The Playbook is saved with `is_public=False` (`orchestrator/services/mission_to_playbook.py:118`). The list route shows only public ones unless asked (`orchestrator/api/workflow_recipes.py:241,270`), and no page asks. The "saved" message has no link (`missions/mission-detail-page.tsx:479`).
- **Change:** The list's default becomes "no filter" (`None`), and its docstring says so. It is already limited to the caller's workspace, and anyone there can ask for `is_public=false` now, so no access changes. The list is sorted by popularity and cut at 50 (the pages ask for 100), so a new Playbook can still be missing in a big library: the message's link must work by id, whatever the page holds. The save route's answer gains `playbook_id` (`orchestrator/api/missions.py:1245,1270`; the service already returns it). The message gets **Open Playbook**, to `/assignments?tab=playbooks&id=<id>`. Saving also refreshes the Playbook list: today it refreshes only Missions (`frontend/hooks/use-missions-api.ts:370`), and a list already loaded is kept for five minutes.
- **Done when:** With 100 Playbooks or fewer, the new one is in the list in Studio, in Classic and in an installed theme, also when the list was opened just before saving. The link opens its Run dialog in Studio, and the Playbooks tab in Classic (Classic ignores the id until US-307). `?is_public=true` still filters.
- **Fails first:** a new route test: a saved Mission is in `GET /api/workflow-recipes` with no filter, and another workspace's is not. In `missions/__tests__/mission-detail-page.test.tsx`: the message has the link. One that a save refreshes a list already loaded.
- **Leave alone:** Do not save it as public instead. The row a module brings is not public either (`orchestrator/services/marketplace_bundles/module_items.py:146`). That row has no workspace, so the list never shows it, but a copy made from it may carry the same mark (`orchestrator/services/package_installer.py:308`): check which copies now appear, and say so in the pull request. `workflow_recipes.py` and `missions.py` may not grow: change lines in place.

**US-102. A saved Mission can run again.** As someone who saves a Mission, I want its agents and goal kept. *Size M. Maintainer's yes: no. After US-101.*
- **Today:** Every step is saved with no agent (`orchestrator/services/mission_to_playbook.py:100`), so the run is refused (`orchestrator/services/playbook_run_refusal.py:43`) and the editor will not go on (`workflows/create-playbook-modal.tsx:143`). The goal becomes `{goal}` (`mission_to_playbook.py:37,75`), which the engine never fills: it reads `{{goal}}` (`orchestrator/core/services/playbook_placeholders.py:58`). Steps that a new plan replaced are saved too (`mission_to_playbook.py:129`).
- **Change:** Copy each step's `assigned_agent_id` when that agent is still active in this workspace. Keep only `live_steps` (`orchestrator/modules/coordination/mission_ends.py:108`). Write `{{goal}}`, with the Mission's goal as the default. Name the steps left without an agent in the answer and in the message.
- **Done when:** A finished Mission is saved and its run is accepted with no edit. If an agent was deleted, the message names the step.
- **Fails first:** `orchestrator/tests/test_prd299_w4_missions_playbook.py`: agents kept, a deleted or foreign agent not kept, replaced steps left out, the goal filled in the prompt. The test at `:119` holds `{goal}` today; change it to `{{goal}}`, with the docstrings in `mission_to_playbook.py` and `handlers_mission_playbook.py`.
- **Leave alone:** Auto's tool and server keys use the same service (`orchestrator/modules/tools/discovery/handlers_mission_playbook.py`): keep its arguments and `prompt_limit`. Do not repair old Playbooks.

**US-103. A timer that is off looks off.** As an owner, I want to see that a timer is off, and switch it on. *Size M. Maintainer's yes: no (D7).*
- **Today:** The scheduler skips a timer with `enabled: false` (`orchestrator/services/playbook_scheduler.py:46`). The card (`assignments/studio/playbook-trigger.ts:18`), the details (`workflows/view-playbook-modal.tsx:418`) and the Calendar (`orchestrator/services/activity_service.py:1063`) show it as running. Editing keeps it off without a word (`frontend/hooks/use-playbook-form.ts:175`), and no screen has a switch.
- **Change:** Use `is_live_cron` for the Calendar too. An off timer is left out of the Calendar's runs. The card and details say "Off", then the usual time. Add a "Timer is on" switch to the schedule step (`workflows/playbook-schedule-config.tsx`) that saves `enabled`.
- **Done when:** Auto switches a timer off; the card, details and Calendar say so; the switch turns it on and the scheduler takes it up. Classic, Studio and theme lists agree. Times in the Calendar can still be in the wrong zone until US-306.
- **Fails first:** a new `orchestrator/tests/test_prd319_us103_schedule_state.py` (an off timer is not in the Calendar); a new test beside `assignments/__tests__/` for the card; `workflows/__tests__/playbook-schedule-config.test.tsx` and `frontend/hooks/__tests__/use-playbook-form.test.tsx` for the switch.
- **Leave alone:** Paused scheduled tasks already work (`command-center/calendar-actions.ts:42`). Do not change how Auto switches a timer (`orchestrator/modules/tools/discovery/timer_off.py`). `activity_service.py` may not grow.

**US-104. Scheduled work that cannot be paid for says so.** As an owner on a trial, I want to know my timers are not running. *Size M. Maintainer's yes: no (D6).*
- **Today:** A trial never pays for background work. Playbook timers (`orchestrator/services/playbook_scheduler.py:342`), scheduled tasks (`orchestrator/services/scheduled_task_steps.py:100`) and check-ins (`orchestrator/services/heartbeat_service.py:650`) are skipped with only a log line. The same happens to a workspace whose credits ran out, and to a product's workspace at its monthly limit (`orchestrator/services/credits/caps.py`).
- **Change:** One helper, `orchestrator/services/unpaid_work_notice.py` *(new)*, called from all three, on the refused path and on the allowed one. It sends one notice per workspace when the outage starts, and is ready again once a caller finds `background_allowed` true. It keeps its own memory, one set for the process: `_benched_notified` belongs to the Playbook scheduler, so the other two cannot use it. The three checks are plain functions and the dispatcher is `async`, and it does not commit: the helper does both, in its own session, and a failure to notify never stops or starts a run. Add the event to `orchestrator/core/services/notification_catalogue.py:99` and `notification_dispatcher.py:107`, with link type `model_key`, which opens Settings > Models. Words: "Scheduled work is not running. The trial pays for work you start, not for timers. Add your own AI key in Settings > Models." Two more first sentences: credits used up, and the product's monthly limit reached. "Credits used up" is already a notice of its own (`orchestrator/services/credits/alerts.py`), so this one speaks only of the timers.
- **Done when:** Three schedules skipped in one workspace give one notice. Adding a key starts them again, and a later outage gives a new notice. One limit is accepted: when credit returns and runs out again before any schedule is due, the second outage sends no notice. After US-105 the timer still shows as unpaid, unless it is off or held: those are asked first, and only one state is shown.
- **Fails first:** a new `orchestrator/tests/test_prd319_us104_unpaid_work_says_so.py`: one test per caller, one for "once", one that a local install never sends it, one that the sentence offers no paid credits while `BILLING_OPEN` is false. Two tests hold today's callers and must still pass: `test_prd222_trial_enforcement.py:108` (the line `if skipped_for_credits(db, task, task_id):`) and `test_prd234_s3_local_no_trial_skip.py`.
- **Leave alone:** What may be paid for (`orchestrator/services/credits/routing.py:230`): the trial still never pays for timers. A failed credit check still lets the work run. `heartbeat_service.py` and `scheduled_task_service.py` may not grow. A check-in outside its active hours is checked for credit first (`heartbeat_service.py:688`), so it may be what sends the notice: that is fine. Other quiet skips are not covered; name them in the pull request: `socials_plan_research.py:181`, `socials_results.py:128`, `dashboards/feed_claims.py:283`, `proactive/gates.py:96`.

**US-105. A timer that was stopped shows why.** As an owner, I want to see that a schedule is held after failures. *Size M. Maintainer's yes: no. After US-103 and US-104.*
- **Today:** After the last few runs all fail, the scheduler stops starting the Playbook (`orchestrator/services/playbook_scheduler.py:362`). One notice says "benched". The card, details and Calendar still show the next run.
- **Change:** One function, `orchestrator/services/schedule_state.py` *(new)*, answers `on`, `off`, `held` or `unpaid`, in that order of asking: off first, then held, then unpaid. It uses `is_live_cron`, the breaker (`orchestrator/services/playbook_breaker.py:85`) and `background_allowed`. The list, the details and the Calendar read it. Words: "Held: the last 3 runs failed. Run it now; if it works, the timer starts again." Use the number in the setting (`PLAYBOOK_BREAKER_THRESHOLD`; 0 or less turns holding off), not a fixed 3. In the Calendar, grey a held or unpaid Playbook as a paused task is greyed: `isPausedItem` (`command-center/calendar-actions.ts:42`) looks only at tasks today. The notice says "Schedule held", not "benched".
- **Done when:** The three screens show held and unpaid, and a good run by hand clears held everywhere.
- **Fails first:** a new `orchestrator/tests/test_prd319_us105_schedule_state.py`: the four states, and that a list of 50 Playbooks asks the database once for their runs, not 50 times. Page tests for the words.
- **Leave alone:** The threshold, and when the breaker opens. No new column: the state is worked out from the runs. A run that stopped to ask the owner is not a failure. `workflow_recipes.py` and `activity_service.py` may not grow.

**US-106. A notice opens what it is about.** As someone whose work failed, I want one click to the failure. *Size M; two pull requests are fine. Maintainer's yes: no. After #2140.*
- **Today:** The bell (`notifications/notification-bell.tsx:102-105`) and messages sent outside the app (`orchestrator/core/services/notification_links.py:26-27`) build `?mission=` and `?execution=` addresses that no page reads. The working ones are in `frontend/lib/ticket-links.ts`: `missionHref` and `playbookRunHref`. A run's notice carries only the run's id (`orchestrator/api/recipe_executor.py:115`), but the page needs the Playbook's too. "Held" and "skipped" notices put the Playbook's id under the same link type. The title of a failure is "Playbook failed", with no name (`:2322`).
- **Change:** First, Missions open `/missions/<id>` in both places. Then a new link type, `playbook_run`, holds `<playbook id>:<run id>` and opens the run; `playbook` means the Playbook, at `/assignments?tab=playbooks&id=<id>`. The page tables swap in one id, so the new type needs a few lines of code in both places, each half encoded on its own. An old notice is told apart by its id: a Playbook's is a number, a run's never is (`exec-…`, `webhook-…`), and that one opens the Playbooks tab. Load the Playbook before the failure notice, so the title is "Playbook failed: <name>".
- **Done when:** Each of the notices sent at `recipe_executor.py:1921,1981,2317` and `playbook_scheduler.py:456,518` opens the right page from the bell, Slack and Telegram. (Classic shows the Playbooks tab for a Playbook until US-307.)
- **Fails first:** `notifications/__tests__/notification-bell-links.test.ts` checks the exact address for most types, but for a Mission and a Playbook only that there is one: make it check those too. `orchestrator/tests/test_notification_links.py` compares the two tables: add the new type. A test that the failure title has the name.
- **Leave alone:** The bell's row layout, which #2140 rewrites. `recipe_executor.py` may not grow. Rows already in the database are not changed. The phone app reads a notice's `link_type` and `link_id`, never these addresses (`automatos-go`, `src/push/links/targets.ts`, read 24 December), so it is safe while `mission` keeps its name and the Mission's bare id. It has no Playbook screen: `playbook` opens nothing there today, and `playbook_run` will not either.

**US-107. A webhook Playbook shows its address.** As someone connecting another service, I want the address after I save, and one Playbook. *Size S. Maintainer's yes: no.*
- **Today:** The page reads `result.playbook` (`frontend/hooks/use-playbook-form.ts:274`); the server answers with `recipe` (`orchestrator/api/workflow_recipes.py:469,615`). So the address never shows. The new-Playbook form stays open to show it (`workflows/create-playbook-modal.tsx:177`), and pressing Save again makes a second Playbook.
- **Change:** Read `recipe`. After the first save the form keeps the new id, so the next save updates it. The button becomes "Done". The edit dialog also stays open when the address is new (`workflows/playbook-dialogs.tsx:84`).
- **Done when:** Save once, copy the address, press Done: one Playbook exists and the address starts it.
- **Fails first:** `frontend/hooks/__tests__/use-playbook-form.test.tsx`, using the server's real answer: the address is returned, and a second save is an update.
- **Leave alone:** The server's answer: others may read `recipe`. The address is a secret: never log it or put it in a link.

**US-108. Setup cards appear when they are due.** As a new person, I want the connect card when Auto speaks of it. *Size S. Maintainer's yes: no.*
- **Today:** Auto moves the setup stage on the server during a reply. The page reads it once, at load (`workspace-provider.tsx:375`), and nothing in chat reads it again. So the shop, app and key cards (`onboarding/first-run-card.tsx:34`, `onboarding/onboarding-connect-cards.tsx:65`) stay hidden until a reload.
- **Change:** While setup is not finished, read the workspace again when a reply ends and when the window regains focus. Put it in a small hook *(new)* called from `chatbot/chat.tsx`. It must be a quiet read: `fetchWorkspace` sets "loading" (`workspace-provider.tsx:307`) and errors, which would make the page flicker. It also counts requests, and a newer one cancels an older: the quiet read must never cancel, or overwrite, a switch of workspace in progress.
- **Done when:** With no reload, the connect card shows after the reply that starts building, and the checklist after setup ends. A finished workspace asks nothing extra.
- **Fails first:** a new `chatbot/__tests__/` test: a reply ends, the server answers `building`, the card is drawn, and the chat was never unmounted. One that a finished workspace sends no request, and one that a quiet read during a workspace switch changes nothing.
- **Leave alone:** The stage rules on the server, and switching workspace.

**US-109. A Playbook asks for what it needs.** As someone running a Playbook, I want a form for its inputs. *Size M. Maintainer's yes: no.*
- **Today:** Both the editor (`workflows/playbook-input-builder.tsx:130`) and the library (`playbooks/PlaybooksPanel.tsx:32`) promise a form. There is none. The hook and the web client already accept inputs (`frontend/hooks/use-playbook-api.ts:114`); the screens do not send them. Studio's Run sends an id and "wait for me" (`assignments/studio/run-playbook-dialog.tsx:67`), Classic only the id. The run stops and asks on the board. Run again sends no inputs either (`activity/execution-detail.tsx:314`), although the server has a rerun route that keeps them (`orchestrator/api/workflow_recipes.py:889`).
- **Change:** One form, `workflows/playbook-run-form.tsx` *(new)*, drawn from the Playbook's declared `inputs`, with defaults filled in, used by both styles. Read them as `declared_inputs` does (`orchestrator/core/services/playbook_inputs.py`): they may be stored as text, a name may hold only a sentence or true/false, and the types are text, number and yes/no. Send `input_data`. A required field left empty is named beside it. Run again calls the rerun route, and handles its "waits for approval" answer and its "too many" answer (429).
- **Done when:** A Playbook with a declared required input runs from both styles without stopping. One with no inputs runs with the same clicks as today. Run again uses the same details.
- **Fails first:** `assignments/__tests__/run-playbook-dialog.test.tsx` (the form is shown and `input_data` sent) and a new test for Run again.
- **Leave alone:** A run that lacks an input still asks on the board, as does one whose prompts use a name nobody declared. Timers send no inputs: the form says that a timer uses the defaults, and stops to ask when a required input has none. Say in the pull request that Run again now follows the workspace's approval rule, so some will wait for a yes. `api-client.ts` may not grow.

### Wave 2: Honest words

**US-201. Auto's setup script fits the install.** As a new person, I want Auto to offer only what is here. *Size M. Maintainer's yes: no.*
- **Today:** `orchestrator/modules/context/sections/onboarding.py` always speaks of a plan and trial (`:93,94,154,156,180,189,194`), also where there is no billing. It tells Auto to offer the connect card (`:85,166`) even when no app key is set. When site scanning is off it says to skip the website (`:138`), though Auto can read one page. The tools it names are not all kept at hand (`orchestrator/modules/tools/discovery/actions_onboarding.py:21`). The ready-made "Two-minute brief" on a local install (`orchestrator/core/seeds/seed_local_first_run.py:195`) is never mentioned.
- **Change:** Use `editions.current().billing` for plan and trial lines, and `composio_configured` (`orchestrator/services/capability_report.py:68`) with `editions.current().calls_composio` for app lines. With no scanner, read their home page with `platform_web_fetch` if that tool is on. Keep `platform_connect_app`, `platform_show_key_card`, `platform_web_fetch` and `platform_get_intake_status` at hand. On a local install, offer the brief as a first thing to try.
- **Done when:** On a local install with no keys but the model's, the script contains no plan, trial, price or connect card at any stage. The hosted script keeps its lines.
- **Fails first:** `orchestrator/tests/test_prd222_onboarding_section.py`, each stage for a local and a hosted install; `test_prd222_onboarding_tool_prior.py` for the kept tools. `test_f188_the_last_steps_fit_the_edition_and_the_apps.py` holds the words of the last stage.
- **Leave alone:** The stages. The section has a length limit: cut words to make room. Which plan is recommended.

**US-202. The first screen follows the setup rule.** As someone with work here already, I do not want to be asked what my business is. *Size M. Maintainer's yes: no.*
- **Today:** The opener shows whenever the stage is `not_started` (`onboarding/onboarding-opener.tsx:22`), and the chat hides its usual greeting by the same test of its own (`chatbot/chat.tsx:384`). The server does not run setup in a workspace already in use (`orchestrator/services/onboarding_content.py:80`), so the page asks and Auto does not follow up. There is no way to skip or start by choice.
- **Change:** `public_snapshot` (`orchestrator/services/onboarding_state.py:176`) also says whether setup is `offered`, by that same rule. The rule needs a database session, so the callers of `public_snapshot` pass one or take the answer from `onboarding_content.py`. The opener and `chat.tsx` both follow it. Two buttons, "Set up my workspace" and "Not now"; each sends an ordinary message to Auto. The script never says when to use the stage `skipped`: add one line, so "Not now" ends setup (`orchestrator/modules/context/sections/onboarding.py`).
- **Done when:** A workspace with documents or tickets sees the normal empty chat. A new one sees the opener, and both buttons work: after "Not now" the opener does not come back.
- **Fails first:** `onboarding/__tests__/onboarding-opener.test.tsx` and `orchestrator/tests/test_prd222_onboarding_state.py`.
- **Leave alone:** `stage` keeps its name and values. Ask the "in use" question only while setup is not finished: this answer is read often. If the question cannot be answered, show the opener as today. `onboarding_state.py` may not grow.

**US-203. A refused key says what to do.** As someone whose key stopped working, I want the reason, not "see the server log". *Size S. Maintainer's yes: no.*
- **Today:** Tickets and Playbook runs show "The AI provider refused the request (HTTP 401) … The details are in the server log" (`orchestrator/core/llm/credit.py:72,99`). Chat has a clear sentence for each case (`orchestrator/consumers/chatbot/turn_errors.py:119`), except its last one, which also names the log. On a local install the "add a key" card hides when any key is saved, even one that was refused (`local/first-run-nudge.tsx:69`).
- **Change:** Move chat's reasons to one place in `orchestrator/core/llm/` that `plain_failure` uses as well (core may not import from `consumers/`). Share the reason, not the ending: chat says "ask again", a run says "run it again". Name the provider when it is known. The card counts only a key that is active and not refused: `/api/keys` already sends `check_status`, and the page's type leaves it out.
- **Done when:** 401, 402, 403, 429 and 5xx give the same reason in chat, on a ticket and on a run. No sentence names a log.
- **Fails first:** a new test that runs each status through both paths, and `local/__tests__/first-run-nudge.test.tsx` with a refused key. `test_f169_a_provider_error_is_said_in_plain_words.py` and `test_f197_a_running_out_of_credit_is_said_once.py` hold the "server log" words today: change those words only.
- **Leave alone:** What counts as out of credit, and the run-again when credit returns (`orchestrator/core/llm/credit.py:165`). The other `orchestrator/tests/test_f197_*` files hold the credit words. The provider's own text still goes to the log and never to the screen.

**US-204. One way to write a placeholder.** As someone writing a step, I want the example to work. *Size S. Maintainer's yes: no.*
- **Today:** The help says to write `{variable_name}` (`workflows/playbook-step-builder.tsx:195,321`), and the editor colours it as if it worked. The engine fills `{{name}}`, `{input.name}` and `{input}` (`orchestrator/core/services/playbook_placeholders.py:20,58`). A plain `{name}` is filled only when an earlier step saved its answer under that name; an input written so reaches the agent as written. The count "N tools" on a step is of skills (`workflows/playbook-step-builder.tsx:287,302`).
- **Change:** The help and the example say `{{name}}`. The editor colours only what the engine fills. It warns under a `{name}` that matches an input and no earlier step's output, with a button that corrects it. The count says "N skills".
- **Done when:** Copying the example gives a prompt that is filled in when the Playbook runs.
- **Fails first:** a new `workflows/__tests__/playbook-placeholders.test.tsx`. Keep one list of examples that this test and an engine test both read.
- **Leave alone:** The engine. Do not make it fill `{name}`: prompts may hold JSON.

**US-205. Notices about money have a link.** As an owner told that credits are low, I want to go where I can act. *Size S. Maintainer's yes: no (D9). After US-106.*
- **Today:** These notices open nothing: low credits (`orchestrator/services/credits/alerts.py:74`), a product's monthly limit (`credits/caps.py:168`), billing (`orchestrator/services/billing/notices.py:30`), the provider's own balance (`orchestrator/services/credit_watch.py:123`) and "credit is back" (`orchestrator/core/llm/credit.py:243`).
- **Change:** A new link type `billing` opens Settings > Billing in both link tables. Use it only where billing is open. In all other cases, and for the provider's own balance, use `model_key`. These notices go to the whole workspace, but Billing is for owners and admins only (`frontend/lib/settings/sections.ts:77,104`), so the bell sends anyone else to Settings > Models. A message sent outside the app cannot know who reads it and keeps the Billing link.
- **Done when:** In the bell, each of the five opens a page the person is allowed to see.
- **Fails first:** the same two link tests as US-106, and one test per sender that a link type is set, with `BILLING_OPEN` on and off. One that a member's bell never links to Billing.
- **Leave alone:** When notices are sent, and their amounts.

**US-206. A blocked ticket stays in Needs you.** As an owner who missed an approval, I want the ticket to keep waiting for me. *Size M. Maintainer's yes: D1.*
- **Today:** An approval not answered in time leaves Needs you (`orchestrator/services/needs_you.py:143`). The ticket stays blocked, and none of the "stuck" cases covers it (`:202`). Its page still offers Approve under "Waiting for your approval", with no word that the time passed. ("You can still decide", `activity/board/ticket-approvals.tsx:36`, shows only when the blocked reason does not name the approval.)
- **Change:** A new stuck reason: a blocked ticket whose newest approval expired and can still be given. "Can still be given" is the server's rule, not a new one: a ticket's own card and an agent's send take a late yes, a tool call asked for in chat does not (`orchestrator/api/approval_grant_lapses.py:60`). Stuck rows are not limited by who may decide today, so this one must be. Words in both languages in `orchestrator/services/proactive/strings.py`: "Its approval was not answered in time. Open it to decide." The widget has its own table of reasons (`activity/widgets/needs-you-widget.tsx:97`): add it there too. The Blocked panel on the ticket says the time passed, in the words `ticket-approvals.tsx` has.
- **Done when:** The ticket is counted once and leaves when it is decided, cancelled or closed. The Board, bell and Command Center show the same number.
- **Fails first:** `orchestrator/tests/test_f246_needs_you_counts_what_waits.py` and `test_f274_needs_you_rows_name_their_ticket_and_mission.py`: add the case. A member who may not decide does not see it.
- **Leave alone:** How long an approval lasts, and who may answer. Approvals of signed changes (PRD-316), and tickets already cancelled or closed.

**US-207. Setup knows what was really built.** As a new person, I want the to-do list to be about my work. *Size S. Maintainer's yes: D8 for the app line; no for the rest.*
- **Today:** Setup asks "was anything built?" and counts every agent (`orchestrator/services/onboarding_state.py:533`), including the ones a new install starts with. So it can move on with nothing built. The first to-do says "Connect an app", then "Connect a second app" once one is connected, and is done only at two (`:657`). Reading the list leaves out the invite line where an install has one user (`orchestrator/api/workspaces.py:356`), but saving it (`:399`) does not, so the line appears after a tick.
- **Change:** Leave out the starting agents, found by their fixed `slug`, not their names, which a person may change: `orchestrator/core/seeds/seed_local_first_run.py:110,136,161` and `designer_slug` in `seed_brand_designer.py:65`. A stored slug may have an ending added when the plain one was taken: use the seed's own matching. After D8, "Connect an app" is done at one; keep the id `connect_second_app`, and make Auto's "a second app" agree (`orchestrator/modules/context/sections/onboarding.py:324`). Pass `multi_person` when the list is saved, as when it is read.
- **Done when:** A new local install has no evidence until something is made. Ticking a line never adds the invite line on a one-person install. After D8, connecting one app ticks the line.
- **Fails first:** `orchestrator/tests/test_prd222_boom_build_evidence.py` with the starting agents present, and `onboarding/__tests__/setup-checklist-card.test.tsx`. D8 changes `test_prd222_onboarding_state.py:365` and the two `test_f188_*` files that hold the app words.
- **Leave alone:** What "reset setup" deletes. A test ties the count to that rule (`test_prd222_boom_build_evidence.py:142`): change the count only, and explain the difference in the test. `onboarding_state.py` and `workspaces.py` may not grow.

**US-208. A failed step reads as a sentence.** As someone reading a failed Mission, I want words, not a code. *Size S. Maintainer's yes: no.*
- **Today:** The step panel prints `verification_fail` and the like (`missions/task-inspector.tsx:96`). Errors that say "Settings > Models" on tickets are plain text (`activity/board/ticket-finished.tsx:84`).
- **Change:** One table from code to sentence, `missions/step-failure-words.ts` *(new)*, for every code in `orchestrator/core/models/orchestration_enums.py:227` and the three written elsewhere: `authority_denied`, `reassigned_by_watch`, `replaced_by_replan`. An unknown code reads "This step did not finish." A small helper turns the names of our own pages into links, from a fixed list. Stored sentences write "Settings → Models" with an arrow, and some with ">": match both.
- **Done when:** No code with an underscore is on the screen, and "Settings → Models" in a ticket's error is a link.
- **Fails first:** a new test that reads the Python list and fails when a code has no sentence; one that text such as `<a href>` in an error stays text.
- **Leave alone:** The stored codes. `workflows/execution-kitchen.tsx` (1328 lines).

**US-209. A suggestion opens the step.** As someone improving a Playbook, I want the button to do something. *Size S. Maintainer's yes: no.*
- **Today:** "Apply" on a prompt suggestion opens the editor at its first page (`workflows/view-playbook-modal.tsx:471`). On a model or tool suggestion it only writes to the browser's console (`:474-479`). On the run page all three only show a passing message (`workflows/execution-kitchen.tsx:1196`). The server sends a step number, `step_index`, counted from 0, and no new text (`orchestrator/core/services/playbook_learning_service.py:170`); the page looks for `target_step` (`workflows/playbook-suggestions-panel.tsx:28`).
- **Change:** Replace Apply with **Open step**. It opens the editor at that step, from the details. On the run page it goes to the Playbook until US-307 gives the editor an address. No button when no step is named, or the person may not edit.
- **Done when:** The button on a suggestion for the second step opens the second step.
- **Fails first:** a new `workflows/__tests__/playbook-suggestions-panel.test.tsx` that uses the server's real shape.
- **Leave alone:** Nothing is changed for the person automatically. The learning service stays as it is. `execution-kitchen.tsx` may not grow: one handler replaces its three.

### Wave 3: Join up

**US-301. Raise a Mission's budget and see the figure.** As an owner, I want to say how much more it may spend. *Size M. Maintainer's yes: D2 (spending).*
- **Today:** A paused Mission says "raise the budget or resume" (`orchestrator/modules/coordination/dispatcher.py:533`). No screen raises it. Resume at 80% or more of the ceiling silently sets it to twice what was spent (`orchestrator/services/coordinator_service.py:3794`). The route takes an extra amount but saves it as `max_cost` (`orchestrator/api/missions.py:1348`), which the check does not read; the check reads `cost_ceiling`. The create form's hint is also wrong: an estimate never pauses a Mission (`missions/create-mission-modal.tsx:113`).
- **Change:** "Raise budget and resume" shows what was spent and a new ceiling, filled with the figure Resume would set. The route saves it as `cost_ceiling`, as approving a plan with a typed budget already does (`orchestrator/api/missions.py:1085`). When the person gave a figure, Resume must not then apply its own rule, or a figure just above what was spent would be overwritten. Refuse a figure at or below what was spent. Where the workspace has spending limits (PRD-307, `orchestrator/services/budgets/`), refuse one above its monthly limit; those limits still stop every call as they do now. The bar (`missions/mission-budget-bar.tsx`) shows even when there is no estimate (`missions/mission-detail-page.tsx:594`).
- **Done when:** The figure on the screen is the one that next stops the Mission, also when it is only a little above what was spent. A Mission with no ceiling resumes as today.
- **Fails first:** `orchestrator/tests/test_f153_a_budget_pause_says_why.py`, `test_f285_a_only_a_budget_the_owner_set_pauses_a_mission.py` and `missions/__tests__/mission-stop-detail.test.tsx`. Some hold today's words: change those only as D2 allows.
- **Leave alone:** Workspace limits, and who may resume. `missions.py`, `coordinator_service.py` and `dispatcher.py` may not grow. `additional_tokens` and `additional_cost` keep working for other callers.

**US-302. "No trial" is not "used up".** As a new person with no trial, I want the true reason. *Size S. Maintainer's yes: no for the words; D3 for any later grant.*
- **Today:** `grant_trial` may give nothing (`orchestrator/services/credits/trial.py:164,225`). The person then reads "Your credits are used up" (`onboarding/trial-exhausted-banner.tsx:14`, `orchestrator/services/credits/routing.py:52-59`).
- **Change:** The billing summary says whether this workspace was ever given credits of any kind, asked of the ledger by workspace. (`is_recorded` in `trial.py` asks by owner, and a second workspace of the same owner gets none.) If it never was, and no product pays for it: "This workspace has no trial credits. Add your own AI key to start." Chat, the banner and the setup script use the same words.
- **Done when:** A workspace never given a trial does not read "used up" anywhere. One that used its trial, or paid and ran out, reads as today.
- **Fails first:** `onboarding/__tests__/trial-exhausted-banner.test.tsx` and `orchestrator/tests/test_prd222_trial_enforcement.py`.
- **Leave alone:** Do not show which rule refused it. No change to limits or to when a trial is given.

**US-303. A key that cannot read documents says so.** As someone who adds a first key, I want to know that search will not work yet. *Size M. Maintainer's yes: no.*
- **Today:** Chat works with any provider's key. Memory and document search need a key for the embedding provider (OpenRouter by default). After a passing key nothing says that (`orchestrator/services/key_follow_up.py:71`), and Auto then asks for documents that fail. The readiness line says to restart the server (`orchestrator/services/readiness/strings.py:46`).
- **Change:** The answer after saving a key gains one field, whether documents can be read, by the rule the readiness check uses (`orchestrator/services/readiness/probes.py:137`). The key form shows it with a link. The setup script does not ask for documents until it is true. Correct the "restart" words if a new key is picked up without one: check `orchestrator/core/llm/embedding_manager.py:197` and say what you found.
- **Done when:** A first key from another provider shows one sentence, and Auto asks about the business instead of asking for files.
- **Fails first:** a new test beside `orchestrator/tests/test_prd268_readiness.py`, and one for `settings/models/agents/key-follow-up-view.ts`.
- **Leave alone:** The embedding model, and documents already read. No automatic change of provider.

**US-304. Try again keeps the plan.** As someone whose Mission failed on one step, I want that step retried. *Size M. Maintainer's yes: D4 (spending). After US-301.*
- **Today:** Try again in Needs you and on the Board always replans (`orchestrator/services/proactive/display_state.py:89`, `proactive/use-row-retry.ts:5`), which replaces the unfinished steps and is allowed only a few times. Retry on the Mission's page keeps the plan, and raises a spent ceiling as Resume does. That page also offers Replan on a cancelled Mission (`missions/mission-detail-page.tsx:499`), which the server refuses.
- **Change:** A new retry kind resumes the Mission. Replan is used when it failed while planning and has no steps (`orchestrator/modules/coordination/mission_retry.py:54`). The server chooses; the row says which: "Try again" or "Make a new plan". `retry()` knows only the source and status today, so the rows must also bring whether the Mission has steps, and whether its ceiling would rise (then the row opens the Mission's page). Draw Replan only on failed Missions.
- **Done when:** The row and the page do the same thing to the same Mission.
- **Fails first:** `orchestrator/tests/test_prd268_needs_you_status.py` for each kind, `missions/__tests__/mission-retry.test.tsx`, and a new test for `use-row-retry.ts`.
- **Leave alone:** The replan limit. Other clients read the retry kinds: keep accepting `replan_mission`. An older page treats a kind it does not know as "run the ticket again" (`use-row-retry.ts`): check what that does to a Mission's card before choosing the new name.

**US-305. Pausing an agent names its Playbooks.** As an owner, I want to know what stops when I pause an agent. *Size M. Maintainer's yes: no.*
- **Today:** Deleting an agent that a Playbook uses is refused with a list (`orchestrator/api/agents.py:1122`). Pausing it says nothing (`:1044`, `agents/page/head-actions/use-status-change.ts`), and the next timed run fails.
- **Change:** Share the delete check as a service. A read route answers which Playbooks use the agent and which have a live timer. The confirmation names them. Pausing is still allowed.
- **Done when:** Pausing an agent used by two Playbooks lists both, and marks the one with a timer.
- **Fails first:** a new route test (own workspace only, off timers not marked) and one for the confirmation.
- **Leave alone:** Nothing else is paused for the person. `agents.py` may not grow. The new route goes in the route list.

**US-306. The next runs come from the scheduler's own rule.** As someone setting a timer, I want the preview and the Calendar to match what happens. *Size M; two pull requests are fine. Maintainer's yes: no. After US-103.*
- **Today:** The preview reads the timer by hand in the browser's own time zone (`workflows/playbook-schedule-config.tsx:27`). It gets `*/15`, `1,3` and Sunday wrong. The server runs it in the zone saved with the timer, or the workspace's when none was saved (`orchestrator/services/playbook_scheduler.py:51`); the form never shows it. The Calendar is wrong too. It uses `next_run` (`orchestrator/services/schedule_util.py:127`, called at `activity_service.py:1070`), which uses the zone only for active hours and reads the timer itself as UTC. Checked by running both: `0 9 * * *` in London in July gives 09:00 UTC from `next_run` and 09:00 London (08:00 UTC) from the scheduler. The missed-run watcher has the same fault (`orchestrator/services/watch_ticker.py:399`).
- **Change:** One function gives the next runs of a timer from the scheduler's own `cron_trigger(expression, zone)` (`orchestrator/services/playbook_scheduler.py:36`), stepping `get_next_fire_time`. **Do not use `next_run` for this.** First pull request: the Calendar's Playbook rows and the missed-run watcher use it. Second: a small read route gives the next five runs and the zone, the hand-written reader is deleted, and the preview names the zone.
- **Done when:** The preview equals the scheduler's own next times for `*/15 * * * *`, `0 9 * * 0`, `0 9 1,15 * *` and a run in the week the clocks change, in UTC and in one zone that is not UTC. The Calendar shows the same times.
- **Fails first:** a test that the Calendar's time for a London timer in July is the scheduler's, a new route test with those four, and `workflows/__tests__/playbook-schedule-config.test.tsx`.
- **Leave alone:** Stored timers and their zones. Repeating tickets, which use UTC on purpose (`activity/board/schedule-choice.ts:8`), and other callers of `next_run` (check-ins, scheduled tasks): list them in the pull request. `activity_service.py` may not grow.

**US-307. A Playbook has an address.** As someone looking at a run, I want to open the Playbook behind it. *Size M. Maintainer's yes: no. After US-101 and US-109.*
- **Today:** "Edit Playbook" on a run opens the whole library (`activity/execution-detail.tsx:329`). The run page has no link to its Playbook (`workflows/execution-header.tsx`). `?tab=playbooks&id=` opens the Run dialog in Studio (`assignments/studio/assignments-hub.tsx:80`), and Classic ignores the id (`assignments/assignments-page.tsx:272`).
- **Change:** Add `&view=details` and `&view=edit` to that address, read by both styles. Without `view`, the address does what it does today. The run's title and Edit use it, and so does the "saved" message from US-101, with `view=details`. Classic gets both views: the two styles already share the dialogs (`workflows/playbook-dialogs.tsx`). An id that is gone says so.
- **Done when:** From a failed run, one click opens the right Playbook in both styles, and Back returns.
- **Fails first:** `assignments/__tests__/run-playbook-dialog.test.tsx` (the old address still opens Run) and `workflows/__tests__/playbook-run-page.test.tsx`.
- **Leave alone:** A viewer never gets the editor. Do not add a new page. `execution-kitchen.tsx`, which draws the run's title, may not grow.

**US-308. A website scan shows how it is going.** As a new person, I want to see that Auto is reading my site. *Size M. Maintainer's yes: no.*
- **Today:** A scan runs in the background and the server sends its progress (`orchestrator/api/wizard.py:395`), but no page shows it. The card and the hook that did were deleted as unused (#2121, commit `7304703bb`).
- **Change:** Bring both back, with the card's test, from that commit's parent (`git show 7304703bb^:<path>`, for `frontend/components/onboarding/intake-progress-card.tsx`, `frontend/hooks/use-intake-progress.ts` and `frontend/components/onboarding/__tests__/intake-progress-card.test.tsx`), and draw the card under the reply that starts the scan. The scan tool's answer holds the `profile_id` the card needs. It ends in words: what was found, or why it stopped. Without Redis the server sends "failed" with "Progress stream unavailable": the scan may be fine, so the card says only that progress cannot be shown.
- **Done when:** A started scan shows its progress in the chat, survives a reload within the hour the server keeps it (`orchestrator/modules/intake/progress.py:66`), and a failed one says what to do instead.
- **Fails first:** the restored `intake-progress-card.test.tsx`, with cases added for progress not available, connection lost, and a reload after the hour.
- **Leave alone:** The scan itself and its cost. Bring back only these three files. The card and hook are 380 lines before any wiring: cut them, or the pull request is too big.

**US-309. One word for the check-in.** As someone reading Activity, I want one name for one thing. *Size S. Maintainer's yes: D5.*
- **Today:** The agent's page says Heartbeat. Everything else says Routine: Activity (`activity/execution-detail.tsx:46,513`, `activity/activity-feed-row.tsx:41`, `orchestrator/services/activity_service.py:362,1032`), the Board (`activity/board/ticket-kind.ts:18-19`, `activity/board/board-card.tsx:270`, `command-center/board-tab.tsx:262`, `activity/widgets/board-glance-widget.tsx:38`), the Calendar (`command-center/calendar-actions.ts:76`, "Pause routine") and the agent's own Activity tab (`agents/page/tabs/activity/activity-copy.ts:32`).
- **Change:** The word from D5 on every screen, from `frontend/lib/glossary.ts`, which has no entry for it yet. Search for `routine`, in both cases, in `frontend/components` and in `activity_service.py`.
- **Done when:** No screen says Routine.
- **Fails first:** a new test that finds "Routine" in shown text. `activity/board/__tests__/ticket-kind.test.ts:17` holds "Routine" today: change it as D5 says.
- **Leave alone:** Routes, stored names and types (`save-as-routine`, `heartbeat`). "Task" for other tickets. Issue #810 covers "Recipe" in Settings > Webhooks and on the run's detail. `activity_service.py` may not grow.

### What can run at the same time

Stories in one row share files: do them in that order, one at a time. Different rows may run together, except where a story is in two rows or says "After".

| Shared files | Order |
|---|---|
| `mission_to_playbook.py`, `api/missions.py`, `mission-detail-page.tsx`, `mission-budget-bar.tsx` | 101, 102, 301, 304, 307 |
| `activity_service.py`, `playbook-trigger.ts`, `view-playbook-modal.tsx`, `calendar-actions.ts` | 103, 105, 209, 306, 307, 309 |
| `use-playbook-form.ts`, `create-playbook-modal.tsx`, `playbook-schedule-config.tsx`, `playbook-dialogs.tsx` | 107, 103, 209, 306, 307 |
| `notification-bell.tsx`, `notification_links.py`, `notification_catalogue.py`, `playbook_scheduler.py` | 104, 105, #2140, 106, 205 |
| `core/llm/credit.py`, `turn_errors.py`, `services/credits/` | 203, 205, 302 |
| `context/sections/onboarding.py` | 201, 202, 207, 302, 303 |
| `onboarding_state.py` | 202, 207 |
| `run-playbook-dialog.tsx`, `execution-detail.tsx`, `execution-kitchen.tsx` | 109, 209, 307, 309 |
| `workflow_recipes.py` | 101, 105 |
| `needs_you.py`, `proactive/strings.py`, `display_state.py`, `needs-you-widget.tsx` | 206, 304 |
| `chatbot/chat.tsx` | 108, 202, 308 |
| `orchestrator/reports/route-manifest.json` | 305, 306 |

Wave 1 as pull requests. The first three can be built side by side; US-105 shares `workflow_recipes.py` with US-101, so the second to merge takes main first.

| Pull request | Stories, in order |
|---|---|
| **Saved work runs again** | US-101, US-102, US-109 |
| **Timers tell the truth** | US-107, US-103, US-104, US-105 |
| **Setup and keys** | US-108, and US-203 from Wave 2 |
| **Notices open the right page** | US-106, and US-205 from Wave 2. After #2140 and the timers. |

Waves 2 and 3 are grouped the same way when they start. US-204 and US-208 share files with no other story and can fill a gap at any time; US-305 shares only the route list with US-306.

## 7. Not in this PRD

**Dropped or corrected when read again on main:**
- "Invite a teammate" does not normally show on a local install. It can appear after a tick; US-207 closes that.
- Auto already knows its starting helpers. Only the ready-made brief is missing (US-201).
- The site scan tool does say plainly that it is not set up. The script around it is wrong (US-201).
- The scan progress card no longer exists, so US-308 brings it back instead of drawing it.
- The server writes no new prompt for a suggestion, so none can be applied (US-209).

**Planned elsewhere, or for later:**
- "Do this again" offered in chat, and suggestions for missed or held Playbooks: PRD-268 US-C14, issue #1361.
- How big the trial is, and its rules: PRD-304 D2.
- A stored cause for every failure, with one fix button. US-208 is the small version.
- Search and paging on the server for a library of more than 100 Playbooks in Studio, which searches only the 100 it has loaded.
- A time zone for repeating tickets. The phone app's own links and words. Repair of Playbooks saved before US-102.

## 8. Left over from PRD-318

Nothing. The rest merged on 24 December 2026: US-202 (#2147), US-203 (#2148), US-204 (#2145), US-301 (#2152), US-302 (#2150), US-303 (#2151) and US-304 (#2153).

Three faults left on main are fixed in #2155, merged the same day: a near miss of a switched-off app action ran another action, a refused database question read as a success, and a GitHub App marked expired could not come back. Separately, #2140 comes before US-106.

## 9. Risks

| Risk | What we do |
|---|---|
| The library shows Playbooks people had not seen: old saved Missions and some from modules (US-101). | Same workspace only. The release note says so. |
| Saved Missions now run with their agents, and runs cost money (US-102). | Nothing starts by itself. A person presses Run or sets a timer. |
| Too many notices (US-104, US-106). | Once per workspace per outage, with a test. A restart may repeat it once, as the held notice does now. |
| Two answers about a timer (US-103, US-105). | US-105 replaces US-103's check with the shared state and leaves no second copy. |
| Tests hold today's words on purpose (US-203, US-206, US-207, US-301, US-309). | Those stories name the tests. The yes for each is given in section 5; US-203 changes words only. |
| Times in the Calendar move for timers outside UTC (US-306). | The runs do not move; only the picture is put right. The release note says so. |
| Run again may now wait for an approval (US-109). | It follows the rule the workspace already set. The message says so. |

## 10. How we will know

| Question | Measure |
|---|---|
| Can good work happen again? | Save a finished Mission, open it from the message and run it, in both styles, with no edit. Do it before and after Wave 1. |
| Do schedules tell the truth? | One Playbook each in on, off, held and unpaid: the card, details and Calendar agree with the scheduler. After US-306, do it with a timer in a zone that is not UTC. |
| Can a new person finish? | Three people who have not seen it set up a local install. We write down where they stop and whether they reload. |
| Does a notice help? | Every kind of notice in the catalogue is opened once by hand after US-205. |

No usage figures are given because none were taken. How many saved Missions are hidden, or timers off or held, is not known.

## 11. Questions answered

Answered on 24 December 2026.

| # | Question | Answer |
|---|---|---|
| Q1 | Should a saved Mission go to the Playbook or straight to Run? | To the Playbook's address as it works today; US-307 makes it the details. |
| Q2 | If a step's agent was deleted, choose another one? | No. Leave the step empty, name it in the message, and let the person choose. |
| Q3 | Should Classic get the whole of US-307? | Yes, details and edit, as Studio does. |
| Q4 | Does the phone app read the old notice addresses? | No. It reads the notice's type and id (US-106). A Playbook screen on the phone is an issue in its own repository, not work here. |
| Q5 | One pull request per story? | No. One per group of stories that share files (section 4). |
