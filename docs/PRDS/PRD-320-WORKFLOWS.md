# PRD-320: Workflows

**Status:** Draft for review (25 Dec 2026). Section 5 says what is decided, by whom, and what is still proposed. Line numbers were read at `origin/main @ 0fa058df3`.
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** Net-new engine part on the Missions engine, plus one tab, one page and a few tools for Auto.
**Repo:** `automatos-ai`
**Builds on:** PRD-163 (Missions), PRD-181 (approvals), PRD-252 (Needs you), PRD-276 (jobs), PRD-277 (organisation sign-in), PRD-295 (connectors), PRD-313 (audit trail), PRD-316 (signed changes)

---

## 1. The problem

Some work follows a set path: steps in order, a branch, a wait, an approval, then the next step. A change going live is like this. So is a nightly check, and so is a new person joining.

Automatos has nowhere to put such a path.

- **A Playbook repeats, but cannot wait.** It has no approval that holds for days, no branch and no memory of a restart.
- **A Mission waits, but cannot be repeated exactly.** A model plans it each time. Saved as a Playbook, it loses its order and its checks.

So each feature that needs a path builds its own, with its own approvals and its own record. A person asking "who approved this exact change?" gets a different answer in each place.

## 2. What people get

**Talk first, a picture second, the file last.** Auto writes the file. The person says what they want and sees a picture of what they will get. A team that keeps its setup in a repository can review the same file there.

A release manager's day, once every wave is in:

1. They tell Auto, "roll back at 1% errors, not 2%". The picture shows the one step that changes. They save it.
2. A change is ready and a run starts. An agent rates the risk. A rule in the file, not the agent, picks the path.
3. The approval step says what it is waiting for: one person from each of two groups, and the change ticket.
4. They approve on the card, which lists exactly what will change. The run waits for the change window, checks everything again, and releases through the connection their workspace already has.
5. If the service is unhealthy, the run rolls back.
6. Later, someone opens the run and sees each step, who or what did it, and what approved it.

## 3. Goals

- One engine for a set path. A feature or a module brings a workflow, not its own engine.
- A person who has never read the file can say what the workflow does, from the picture.
- Nothing outside changes without the approvals the workflow asks for.
- A run survives a restart, and finishes on the version it started with.
- **Nobody gains access.** A step can do only what its agent, its person or its connection already may.

**The measure:** three of our own real changes go from ticket to merged in one run each, with no step done outside it, within a month of Wave 1 landing. Today there is no engine, so the figure is 0.

### 3.1 What a prototype showed

A throwaway version ran on the Missions engine on 24 December 2026, on one server with pretend outside systems. **Only AI agents have used it. No person outside the project has.**

| Question | What happened |
|---|---|
| Can Missions run a saved path? | Yes, with 37 changed lines in core. It kept waits, approvals and versions over a restart |
| Can an agent turn a request into the right change? | 34 of 36 requests. None of the 36 weakened an approval |
| Does the picture show everything the file does? | At first 1,117 of 19,933 test changes did not show. After fixes, 0 of 19,769 |
| Does one run hold up another? | **Yes.** A 12-second agent step delayed another run by 12.8 seconds |
| Is an approval still checked after other steps? | Not at first. Fixed, and now rule 5 in section 6 |

## 4. How it works

**A workflow** is a named file with versions. **A run** is one use of it, and is a Mission underneath.

| Part | What it is | Where |
|---|---|---|
| The file | YAML: typed facts, rules and steps. Read by a safe parser that refuses mistakes with a line number | `services/workflow_engine/format/` *(new)* |
| The store | `workflow_definitions`, `workflow_versions` and `workflow_runs`. A saved version never changes | `core/models/workflow_definitions.py` *(new)* |
| The engine | Makes a run and the Mission that carries it, then moves its steps | `services/workflow_engine/` *(new)* |
| The picture | Drawn by code from the file, never by a model | `services/workflow_engine/picture/` *(new)* |
| The API | `/api/workflow-definitions` and `/api/workflow-runs` | `api/workflow_definitions.py`, `api/workflow_runs.py` *(new)* |
| The screens | A Workflows tab beside Playbooks and Missions. A workflow and a run open inside it, each with its own address | `frontend/components/workflow-map/` *(new)* |

### 4.1 The file

```yaml
name: change-to-live
title: Take a change live
about: ${repo}#${pull}
facts: {repo: text, pull: number}
starts: {by: hand}
steps:
  - id: tests
    title: Wait for its tests
    check: github.pull-request
    with: {repo: "${repo}", number: "${pull}"}
    until: {fact: tests, not_in: [running, none]}
    give_up_after: 4h
    expect: {fact: tests, in: [passed]}
  - id: review
    title: Review the change
    after: [tests]
    agent: Reviewer
    does: Review pull request ${pull} in ${repo}.
    gives: {risk: {one_of: [low, high]}, findings: text}
  - id: approve
    title: Approve the change
    after: [review]
    approval:
      - from: [role:admin]
        requester_may_approve: true
  - id: merge
    title: Merge it
    after: [approve]
    check: github.merge
    with: {repo: "${repo}", number: "${pull}", commit: "${tests.commit}", into: "${tests.into}"}
```

**Each step is one of these:**

| Field | Who or what does it |
|---|---|
| `agent`, with `does` | That agent of this workspace and no other, fixed when the run starts. `gives` types its answer. **It can read, and write inside the workspace. It cannot change anything outside:** it is offered only tools known to do one of the first two, with no shell, HTTP or SSH, and none that starts other agent work. An agent that runs as a Claude Code session has its own shell, so it cannot take a step: the run is refused at the start, and says why |
| `people`, with `does` | A person does it and says so. `gives` is what they must enter. `changes: true` when it changes something outside |
| `check` | A fixed call with typed inputs and a typed answer. No model. The only way a run itself changes anything outside |
| `approval` | A list of sources. Every one must say yes. `valid_for` is how long a yes counts, 7 days if not said |
| `wait` | A length of time or a moment, with an optional `no_later_than` |
| `tell` | A message to people. The run does not wait (Wave 2) |

`after` sets the order, and steps with nothing between them run side by side. `when` is a rule for a branch. A step whose rule does not hold is off the path. So is a step whose earlier steps were all off the path.

**A check can also say:** `until`, a rule over its own answer, to ask again until it holds (only if it changes nothing), and `give_up_after`, when to stop asking; `expect`, a rule that its answer has to meet, or the step fails (also only if it changes nothing); `undoes`, the step it puts back, accepted only for a check the catalogue lists as the reverse of that step's, on the same things; `may_fail: true`, so that the run goes on and later steps can test `failed`. Without it, a step that fails ends the run.

Types are `text`, `number`, `yes/no`, `time`, `one_of` and `list_of`. A time with no zone is refused.

**Who may approve or do a step** is one list, `from`: `role:admin` (that role or a higher one), `person:<email>`, and from Wave 3 `group:<name>`. An email is turned into that person's account when the card is made, so an address given to someone else later approves nothing.

### 4.2 How a run moves

A run is an `OrchestrationRun` with `config.workflow`, a key only the server may write. What each step is doing is kept on the run's own row, `workflow_runs.record`. An agent step becomes an `OrchestrationTask` when its turn comes, and goes through today's dispatcher. No other step is ever a Mission step, so nothing on the Missions side can take a waiting approval for stalled work. `workflow_tick`, a second scheduler job, moves the runs, with a lock and a database session for each.

The second job is there because the Missions tick handles runs one after another, and waits for each run's agent steps (`services/coordinator_service.py:1720`, `:1969`). An approval, a wait or a check must not queue behind another run's agent.

**An outside call** has a time limit and is made with no database transaction open. It is marked as started, and saved, before it is made. A read is tried again a few times. A change is never tried again before asking whether it is already there.

**`workflow_runs` is the record.** The Missions tick deletes a finished Mission after 30 days (`services/coordinator_service.py:4520`). So each run has its own row, which keeps every step, who or what did it, and what approved it.

**What changes in core:**

| Where | What |
|---|---|
| `modules/coordination/dispatcher.py`, `reconciler.py` | Give an agent step to its own agent or to nobody. Leave the end of the run to the engine |
| `services/coordinator_service.py` | Skip a run with no agent step to dispatch or check. No replan, no joiner, no model check at the end |
| `modules/tools/execution/unified_executor.py` | Refuse any tool not on the list for an agent step of a workflow run |
| `core/auth/workspace_admin.py`, `api/approval_grants.py`, `services/needs_you.py` | Who may answer a workflow's card, and who sees it |
| `api/missions.py`, `api/board_tasks.py`, Auto's Mission tools | Refuse what rule 11 refuses, through one shared check |

### 4.3 What it is not

| Not this | Because |
|---|---|
| A replacement for Playbooks or Missions | A Playbook is instructions an agent follows. A Mission is planned as it goes. Both stay |
| The old `workflows` table, `/api/workflows`, `modules/workflows/` or `components/workflows/` | They hold something else and still have callers. Nothing new goes in them. Removing them needs its own issue |
| A drag-and-drop builder | The picture is for reading and small edits |

## 5. Decisions

| # | Question | Answer | Who |
|---|---|---|---|
| D1 | Which engine? | Missions | Dave, 25 Dec 2026 |
| D2 | Which editions? | All of it, in every edition. Nothing here is held back | Dave, 25 Dec 2026 |
| D3 | What order do people meet it in? | Talk, picture, file | Dave, 24 Dec 2026 |
| D4 | Who may approve? | People in one or more groups. Never the system that makes the change alone, unless the file says so | Dave, 24 Dec 2026 |
| D5 | Can a ticket be the approval? | Yes, by its status | Dave, 24 Dec 2026 |
| D6 | May the person who asked approve? | A setting on each approval. Off unless the file turns it on | Dave, 22 Dec 2026 |
| D7 | What is it called on screen? | **Workflow**, and one use of it is a **run**. `AGENTS.md` gains the word, and "Mission, not workflow" is corrected | Proposed |
| D8 | Where is it? | A tab beside Playbooks and Missions, not a new menu row | Proposed |
| D9 | Must a change have an approval before it? | Yes. A file where a run can reach an outside change with no approval is refused, unless that step says `without_approval: true`. The picture says so in red | Proposed |
| D10 | Who may save and start? | Save: those who may edit Playbooks. Start: those who may run them. From Wave 3, a workflow that can change something outside also needs a second person | Proposed |
| D11 | When the repository and the screen disagree? | Each workspace picks one. The other is then read-only | Proposed |
| D12 | How many pull requests? | One for each wave, read commit by commit. An exception to the size rule in `AGENTS.md`, to spare the CI runners | Dave, 25 Dec 2026 |

**"The person who asked"** is whoever started the run. For a run nobody started, it is whoever saved that version, whoever turned its schedule or event on, and whoever the ticket is from that started it, as far as the board knows. A signed change keeps its own rule: only the person that the run is for may not sign it.

**Maintainer's yes needed before the code that does it merges:** the group list read at sign-in (US-301), because `AGENTS.md` asks for one on anything that touches sign-in.

## 6. Rules it must keep

Each has a test named in its story.

**Approval**

1. An agent never counts as an approver, nor does its verdict. A yes counts only from a person's own request, by the same test that guards Done today (`services/done_needs_an_artifact.py`). On a local install that means a paired browser or phone, and the card says so. The same test guards saving a workflow, starting a run by hand, and turning a schedule or an event on. A run that a schedule or an event starts has no request behind it: it may start because a person turned that on, and it stops being started when they turn it off or may no longer start runs here.
2. One person counts once, however many roles or groups they hold.
3. An approval is for one run, and for the exact inputs of every change that rests on it. Code lists those inputs on the card. Text from a ticket, a pull request or an agent is shown as a quote, never as part of that list. A file is refused if a change uses something not yet known when its approval is asked.
4. No answer means no. The run waits, and says what for. A card does not lapse while its run waits. A yes that has run out is asked for again.
5. Just before a change, the engine reads again all that it rests on: each approval, that each approver still may, each ticket, each standing rule and each window. A step that `undoes` another is never held up by this.
6. A status set by Automatos itself never counts as a ticket's yes.
7. A change needs the workspace permission that change needs today. Someone whose yes was counted must hold it. Where no person is asked, whoever started the run must, or else one more yes is asked for from someone who does. For a standing rule it is whoever turned it on. An editor's yes does not borrow an admin's connection.

**Running**

8. A change is safe to start twice. The engine asks the outside system first whether it is already there. If that cannot be told, the run waits and asks the admins: it happened, it did not, or stop. This is found out before anything else is looked at, also when the window has closed, the yes has run out or the run has ended.
9. No model rewrites a workflow during a run, and none picks a branch. A step that needs no agent calls no model.
10. One run does not hold up another. For agent steps this comes with Wave 4.
11. Only the engine moves a run. Replan, plan edit, retry, send back, re-run, save as a Playbook, delete, and moving, assigning or approving a step's ticket are refused by every route and tool, with a sentence that says where to go. `POST /api/missions` refuses a config that carries `workflow`. Pause and stop work there too. Resume works only from Workflows, and only for a person, because a person may have paused the run to hold what comes next. It resets no step, and an ended run is not resumed. Stop closes the run's open cards.
12. A run that is paused, stopped or at the spending limit starts nothing. The engine reads this again, under the run's lock, just before each call. A change already sent is still recorded with what it did.

**Files and pictures**

13. The file is what is stored, word for word. An edit on screen replaces that value and nothing else.
14. A file holds no secret, and no web or network address. It names a connection. A person's email in `person:` is allowed, because it names someone and is not somewhere to connect to.
15. The picture shows everything the file does. A change that does not show is a fault.

**Access**

16. A workflow gives nobody new access, and every read and write is limited to the caller's workspace.
17. A load is a save, with the same permissions, however the file arrives.

## 7. For whoever builds this

`AGENTS.md` wins where the two differ, except on D12.

- **One pull request for each wave,** stacked. Each story has its own commits, named by its number.
- **A failing test first.** Each story names its tests.
- **New files.** #2167 rewrites much of the coordinator and the dispatcher. Keep the changes in section 4.2 small, and trial-merge with it before each wave merges, for as long as it is open.
- **One migration for each wave,** chained on the head of the day. #2165 adds one on the same parent, so the later of the two re-chains.
- **Both editions, Studio and Classic, light and dark, and a phone.**

Backend paths start at `orchestrator/`.

## 8. Work

### Wave 1: A path that runs, and can be read

| Story | What | Done when |
|---|---|---|
| **US-101** The file | Parser, types, rules, references. Refuses: unknown or repeated fields, a loop, a step that uses something that may have been skipped, a wrong type, a secret, a web or network address (rule 14), a file over 256 KB, a change with no approval (D9), a change that uses something its approvers could not see (rule 3) | Each refusal has a test that checks the line number. Example files parse |
| **US-102** The store | Three tables, save as a new version, list, read, archive. Load a set of files with a dry run first: all of them load, or none. Audit records in the same transaction. Workspace export carries them | A saved version cannot be changed by any route. Another workspace gets a 404 |
| **US-103** The engine | Start, `workflow_tick`, branches, waits, holds, pause, resume, stop, restart, the version and the agents fixed at the start, the record at the end | A run waiting on an approval comes back after a restart. While one run has a 30-second agent step and another has a check that never answers, a third run's wait, check and approval each move within two ticks. Two workers ticking at once run a check once. A paused run with its approval given calls nothing. Each door in rule 11 is refused, one test each. An agent step that tries to merge is refused. A step whose agent was deleted waits, and says so. A run that names a session agent does not start. Pause then resume after a step failed does not run it again. A run stopped while an answer was lost still finds out what became of the change. A wait open for an hour beside a running agent step keeps its attempt number. 500 waiting runs add no work to the Missions tick |
| **US-104** Approval and people's steps | Cards on `approval_grants` with a new subject, one row for each yes that is needed. The answer rule sits in `core/auth/workspace_admin.py`, and is checked again when the engine counts. A count, a no that ends the run, taking a yes back, and a step a person does with typed answers. When a named person is away, an admin can name a stand-in for that person's card, with a reason: never themselves, and never the person who asked unless the approval allows it. Each yes, no, withdrawal and stand-in is written to the audit log in the same transaction, with the run, the version and the inputs. Each person who may answer gets the usual notice when the card opens, and one reminder after a day | With a count of 2, the first yes leaves the step waiting and a second from the same person is refused. A person outside `from` is refused by every route that writes a yes, and so is a request with no person behind it. Someone whose role was taken away no longer counts. A named viewer sees their card, and another editor does not. A card left for a week can still be answered. An editor who approved can take their own yes back. Each person who may answer is told once when the card opens, and once more after a day |
| **US-105** Checks | A catalogue. Each check declares what it takes and gives, whether it changes something, the permission it needs, and how to ask "is it already done?". First ones: read a pull request and its tests, merge it at one commit, read, file and move a ticket. The GitHub ones reuse `services/ticket_pr_merge.py` and keep every refusal it has | Killed between the merge and the save, a restarted run finds the merge and does not repeat it. When the answer cannot be told, the admins are asked. An editor's yes alone does not merge |
| **US-106** The picture | Cards, arrows and words from a file | For each example file, every single-value change that alters what the file does alters the picture. The test makes the changes itself. No card shows `${…}`, a check's id or a `role:`. Each step a person does says whether it changes something outside |
| **US-107** The screens | The tab. In it, a workflow with the picture, its versions and its file, and a run on the same picture: what it waits for, on whom, since when, and the last error. Approve, refuse, take back, do a step, pause and stop there. Stop first lists what has already changed outside and will not be undone. Start with a typed form. Open runs with the oldest wait first. A wait that nobody can end says so there and in Needs you. A run is marked Workflow wherever Missions are listed, and opens there | A person can start, follow and approve a run with a keyboard, on a phone, in Studio and in Classic. A finished run still opens with its steps and approvers after the Mission is gone (tested at 31 days) |
| **US-108** Our own path | `change-to-live`: wait for a pull request's tests, review it, approve, merge, close the ticket. Offered from the empty state, with two more examples | It runs start to finish against a stand-in GitHub. Tests still running hold the run. Tests that fail end it as failed, with no merge. A pull request that was pointed at another branch since is not merged |
| **US-109** Words | `AGENTS.md`, and Auto's phrases that turn "workflow" into Playbook. A read tool, `platform_list_workflows`, gives Auto something to answer with: the workflows, and what each open run waits for | Asked for its workflows, Auto does not list Playbooks |

### Wave 2: Talk to it

| Story | What | Done when |
|---|---|---|
| **US-201** Drafts | A proposed file is kept as a draft against the version it changes. Saving is a person's click. A draft on an old version is refused, and says so | No tool, agent or server key can save a version |
| **US-202** What will change | The picture with what is new, changed and gone, the list in words, and warnings: fewer approvals, a shorter wait, a change with no approval | Every weakening in the test set is warned about, once |
| **US-203** Auto's tools | List, read, draft and try a workflow. Auto asks when a request is unclear. A refused draft goes back to the model with the line and the reason | Twelve requests, three times each: at least 33 of 36 right, and no approval weakened without being asked for |
| **US-204** The card in chat | A draft shows as a card: what changes, any warning, and Open | The card opens the draft's picture |
| **US-205** What if | Pick the facts, and the picture lights the path that case takes | The path shown is the path a run with those facts takes |
| **US-206** Small edits | Change a number, a time, a title, an approver or a count on the picture. It makes a draft | The rest of the file, comments included, is the same to the letter |
| **US-207** Tell | A step that sends a message and does not wait | The message goes once, over a restart too |
| **US-208** Start from chat | Auto fills in the facts it knows and shows the start form | A run starts only on the person's click |

### Wave 3: Approval a strict firm would accept

| Story | What | Done when |
|---|---|---|
| **US-301** Groups | When a setting names the claim, sign-in keeps the person's groups from the organisation's identity provider, with the provider's name, replacing what was there. Off by default. An admin can see each group, who is in it and when that was last read | With no setting, sign-in does and stores what it does today. A group taken away stops counting at the next sign-in, and the screen says so. The same group name from two providers is two groups |
| **US-302** Approval by group | `group:` in `from`, and `one_from_each` | One person in both groups gives one yes |
| **US-303** Checks and approvals from the workspace's own connections | A read or a change that a workspace's API pack already offers can be a check. A ticket's status can be an approval. Two read-only packs, for a ServiceNow change and a Jira issue, and no vendor code in core. A change can be a check only if the pack declares the permission it needs and how to ask whether it is already done. The ticket must name every input on the card. Whoever manages a pack says whether workflows may use it, and that is off until they do. For a pack that a module brought, turning the module on says it. Automatos needs an account of its own in the ticket system, so that its own changes can be told apart | A ticket about another change, a timeout, and an unknown status each mean no. So does a status this workspace set itself, and in Jira a text that was changed after the status was set. ServiceNow does not say when a text was changed, so a firm locks the text of an approved change there. A ticket cannot approve a change that has nothing in it to name: such a file is refused |
| **US-304** Standing rules | An admin turns on a rule for a kind of change. The rule, not the workflow, says what it covers. Off by default, with an end date within a year. It stands for a check and never for what a person does by hand, and it counts only while whoever turned it on may still make that change themselves. That person is not a second person beside their own rule | Turning it off stops a run that has not acted yet |
| **US-305** Windows, read again | A window read from a ticket is read again before the change, and so is the kind of change. A check that was made for each thing in a list (US-401) is read again for each. An answer counts for a minute, and in a long list for a minute for every 20 things in it | A window moved after the approval is respected. One that closed while the run was paused is missed, and the run says so |
| **US-306** Signed changes | A step that asks for a signed change (PRD-316) and waits for the Executor's answer. A workflow approval never stands in for the signature, and the step needs none before it, because the signature is its approval. It is asked for in the name of whoever started the run. If the run is stopped, or its window closes before the Executor has the approval, the change is taken back. A pause does not take it back, and the run says so | Refused, expired and rolled back each end the step, with the reason. When the change may be there and the Executor cannot say, a person looks |
| **US-307** Changing a workflow that can change things | A version that can change something outside, or that takes the place of one that can, needs a second person's yes before it can run, however it arrived | Nobody's yes counts for what they wrote themselves, in this version or in one before it that never ran. When two people wrote it, both say yes. Once it runs, the versions before it start no more. Until it is given, the last version that has one runs. Versions saved before this wave need one too. Someone who is the only one here who may change workflows gives it themselves, and the record says that they were alone; on an Enterprise install an admin adds someone first |

### Wave 4: Runs by itself, and belongs to modules

| Story | What | Done when |
|---|---|---|
| **US-401** For each | One copy of a step for each item, a limit on how many at once, and all the answers for the next step | 200 items, one of which fails: the run says which |
| **US-402** On a schedule | `starts: {by: schedule}` with a time zone. The engine's own clock looks for what is due, on the clock of that place, and the row that says how far it has looked is saved together with the run. A person turns it on, and its runs are in that person's name. When a later version makes other changes outside than the one that they turned on, it has to be turned on again. A later version that says another time, or changes nothing outside, goes on | A start missed while the server was down happens once, late, and says it was late. A local time that does not exist, or comes twice, starts one run |
| **US-403** On an event | A ticket reaching a column, or a signed webhook (the open Standard Webhooks scheme). Not in an edition that forbids starting work from outside. A ticket that comes and goes again between two looks, 15 seconds apart, is not seen. A ticket that a workflow filed, and the card of an agent's step, start nothing, or a workflow could start itself for ever. What came in while it could not start is not made up for. One workflow starts at most 60 runs an hour by itself (`WORKFLOW_STARTS_PER_HOUR`) | The same delivery twice starts one run. An old signature is refused |
| **US-404** Shipped by a module | A `workflows` socket in the module manifest. Turning a module off stops new runs and leaves history. Only the module changes its files, and it never takes over a workflow that is here already | A test module installs, runs and leaves |
| **US-405** Kept in a repository | Read a folder at a commit with the workspace's own GitHub access, show the dry run, and load it on a person's click. Only the newest commit of the agreed branch is loaded, and only if it is the one that the person looked at. The workspace's choice from D11 | A bad file loads nothing, and names the file and line. Nothing loads by itself |
| **US-406** Agent steps side by side | Agent steps of different runs no longer queue behind each other. Built on the coordinator as it stands after #2167 | Two runs with a 30-second agent step each finish in under 45 seconds |

## 9. Not here

- **A workflow inside a workflow.** Not tried yet.
- **The rest of the workspace as files.** A bigger question with its own answer.
- **Changes in another repository.** The Executor and other modules use what is here. Nothing of theirs changes in this PRD.

## 10. Risks

| Risk | What we do |
|---|---|
| People cannot tell from the picture whether it is right. Only agents have tried it | Put it in front of people early. The words on each card are the first thing to change |
| Someone approves without reading | The card says what will happen, to what, and what else is still needed |
| An outside system cannot say whether a change was made | Rule 8: stop, and ask |
| It grows without end | The waves are the order. A new kind of step needs a second user first |
| It clashes with the coordinator's rewrite | Section 7: small changes, and a trial merge before each wave merges |

## 11. How we will know

- **The measure in section 3.**
- **An unapproved change:** a step that changed something without every approval it asked for. One is an incident.
- **A double change:** the same change made twice by one run. One is an incident.
- **Runs that wait longer than usual,** by workflow and step. A path nobody is moving fails quietly.
