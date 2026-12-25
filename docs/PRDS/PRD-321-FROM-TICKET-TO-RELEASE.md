# PRD-321: From ticket to release

**Status:** Draft for review (25 Dec 2026). Section 6 says what is decided, by whom, and what is still proposed. Code was read at `origin/main @ 35caadcf2`.
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** A module (PDLC: the product development life cycle), and the parts of core that it needs.
**Repo:** `automatos-ai`
**Builds on:** PRD-288 (modules), PRD-295 (connectors), PRD-296 (Git proxy and coding sandbox), PRD-313 (audit trail), PRD-316 (signed changes), PRD-320 (workflows)

---

## 1. The problem

Small changes wait for an engineer: a library to update, a one-line fix, a flaw that a scan found. Agents can now write many of them. That moves the queue, and does not remove it. Somebody still has to know whether the change is safe, whether it was really tested, and who agreed to it.

Today those answers are spread out. The tests are in CI, the review is on the code host, the approval may be in chat, and the release is somewhere else. When an agent wrote the change, its own account of the tests is the easiest thing to believe and the least reliable.

Automatos has most of the parts, and they do not meet:

- **Workflows** can branch, wait, and hold for a named person's yes on one commit. No step of a workflow can run an app's tests.
- **Coding sandboxes** can clone, test and push to a ticket's own branch, with no real Git credential inside. A sandbox belongs to one agent, and only that agent can say what happened in it.
- **Signed changes** can release something. Nothing links one to the ticket it came from.

## 2. What people get

**Automatos runs the change and proves it. It does not try to be the best at writing it.** A team can bring a pull request from any person or any agent.

1. **Connect an app.** Automatos works out how to set it up and test it, tries that in a sandbox, and shows what it saw. Nothing has to be added to the repository first.
2. **Prove a pull request.** The page says what was run at which commit, what passed, how risky the change is and why. The right people are asked, and their yes shows on the pull request itself.
3. **Hand over a ticket.** An agent makes the change in a sandbox. A second agent, which has not seen the first one's explanation, tests it against what the ticket asked for.
4. **See it through.** The release, and what happened after it, are on the same record. "Who approved this, and what tested it?" has one answer.

## 3. Goals

- An engine, never a model, says that a test passed.
- Every approval is for one commit, and counts on the code host too.
- A team of two is not stopped when one of them is away. A bank can be as strict as it needs.
- Nothing to install or write in an app before it is useful.
- Each wave is worth having alone.

**The measure:** within a month of Wave 1, 20 of our own pull requests go through it, and in none does it say "passed" where our CI says "failed". Within a month of Wave 2, five of our own tickets go from the ticket to a merge with no person writing code.

### 3.1 What trials showed

Three small trials, run by hand on 23 Dec 2026:

- **Agents can do this work.** Five of five image rebuilds reached a passing, signed image with nobody editing the result. A script started them, not the product.
- **Working out an app's set-up is not enough alone.** It worked for 4 of 10 repositories, against a bar of 8. It found the right test command in 8 of 10. What it lacked was mostly one fact each: a folder, or a tool to install first. So a person must be able to add that fact.
- **Some main branches fail their own tests.** One of the ten did, in our container. So the tests have to run on the main branch first, or an old failure is blamed on a new change.

One flaw was also taken from finding to a signed approval. Every hand-over worked, but the session running the trial rebuilt the lockfile, and not the coding agent. That is not yet proof that an agent can do the whole job.

## 4. How it works

The path is a workflow (PRD-320). There is no second engine, and no second kind of approval.

| # | Step | What happens | Who acts | Today |
|---|---|---|---|---|
| 1 | Intake | The ticket starts a run. An agent sorts it, and asks if it is unclear | Agent | Workflow parts exist |
| 2 | Agree | What "done" means is written down, sized to the risk | **A person** | Workflow parts exist |
| 3 | Change | An agent works in a sandbox, on the ticket's own branch | Agent | Sandbox exists. It is not tied to a run |
| 4 | Check | The app's own checks run at that commit, in a clean sandbox | Engine | **Missing** |
| 5 | Verify | A second agent tests against what was agreed | Second agent | Workflow parts exist |
| 6 | Risk | Worked out from the real diff, by rules | Engine | **Missing** |
| 7 | Approve | A yes for this commit, from the people that the risk calls for | **A person** | Exists. It does not count on the code host |
| 8 | Release | Merge, or a signed change that the Executor applies | Engine, Executor | Exists |
| 9 | After | The release and any incident are linked to the change | Engine | **Missing** |

**"Prove a pull request" is steps 4, 6 and 7.** It needs no coding agent, so it is first.

### 4.1 An app

An app is a part of a repository with its own way to be set up and tested. One repository can hold several. Automatos keeps, for each: the repository, the folder, the set-up command, the check command, the sandbox image and the owner.

- **It is worked out** from what is there: the task runner, the CI files, `devcontainer.json`, `CODEOWNERS`.
- **A person can correct it** on the page, or in an optional file, `.automatos/app.yaml`. The file is always read from the protected branch, so a pull request cannot change how it is judged.
- **What an app may do is earned** by something we saw working, not by a line in a file:

| Level | What we have seen | What it opens |
|---|---|---|
| Connected | We can read it | Draft pull requests, marked "not checked" |
| Checkable | Set-up and checks pass on the main branch, in our sandbox | Tickets, and proof |
| Traceable | A known owner, and telemetry that names the service and version | Incidents linked to changes |
| Releasable | A signed build with its provenance, and a known way back | Release through a signed change |

### 4.2 Running an app's checks

A new workflow check, `app.check`, runs the app's own command at one commit.

- **Its own sandbox, every time.** It never reuses the one that the agent worked in, because that one may not be clean.
- **It gives** `passed`, the commit, how many tests ran, which failed, which of those also fail on the main branch, and a bounded log. A test report (JUnit XML) is read if the app writes one. Otherwise the exit code is the answer, and the page says that is all there was.
- **"Could not check" is its own answer.** No sandbox, a failed set-up, a time limit, or no tests found: none of these is a pass or a fail, and a rule in the workflow has to say what follows.
- **It can take many minutes.** A workflow read has a short time limit today. Only a check that changes something may say "not yet". Reads need the same, so that a long test run holds no other run up. A sandbox command also has a limit of 15 minutes and answers only when it ends (`services/sandbox/protocol.py`), so a restart loses it. It has to be started, and then asked after.

### 4.3 Risk

Three tiers. The engine works the tier out from the diff, by rules that a person can read:

| Tier | Typical | What sets it |
|---|---|---|
| Routine | A library update, documentation | Only files of these kinds changed, and the checks passed |
| Standard | A feature or a fix in one app | Everything else |
| Sensitive | Sign-in, money, personal data, migrations, CI, policy | A path on the workspace's list, or a **changed or removed test** |

An agent may raise the tier and say why. Nothing but a new commit can lower it. No tier starts with no approval.

### 4.4 Who may approve

One rule cannot fit a bank and a team of two, so each workspace chooses:

| Setting | Whoever asked for the change | A sensitive change |
|---|---|---|
| Separate | Can never approve it | Two approvals |
| Separate when sensitive | Can approve the other two tiers | Two approvals, neither from them |
| Flexible | Can approve it | One approval |

- An agent never counts.
- An approval by the person who asked is marked as that, with the setting of the time.
- Only an admin changes the setting. It is audited, and it does not reach back to a run that has begun.
- The workflow reads the setting with a check and branches on it. So the picture shows who will be asked, and the engine needs no new rule.
- PRD-320's own rules stand below all of this: a workflow that can change something still needs a second person's yes before it may run (US-307).

### 4.5 Counting on the code host

An approval in Automatos that the code host does not know about can be walked around. So Automatos puts a status on the commit, and the team makes it required. The status is per commit, so a new push has none.

This is a change outside, so it is a step in the picture. It says "waiting", "approved by" with the names, or "refused". The connected GitHub App needs one more permission for it, which the team grants.

## 5. What is in core, and what is in the module

| Part | Home | Why |
|---|---|---|
| `app.check`, the risk check, the commit status, apps, sandboxes for a run | Core | A module made of data cannot run a command with a guarantee |
| The workflows, their agents' instructions, the pages that list apps and changes | The module | The module host takes these already |
| Signing a build | The team's own build | No agent holds a signing key |
| Applying a signed change | The Executor | The only thing that may change production |

**One record, not two.** The page for a change is read from the workflow run, its approvals and the audit trail. Nothing is copied into a second store that could disagree.

## 6. Decisions

| # | Question | Answer | Who, when |
|---|---|---|---|
| D1 | Who writes the code? | Our coding agents, for a ticket. The module owns everything around that | Dave, 22 Dec 2026 |
| D2 | May the person who asked also approve? | It is a setting | Dave, 22 Dec 2026 |
| D3 | What are the defaults for D2? | **Proposed:** "Separate" on Enterprise, "Flexible" elsewhere | Dave and Gerard |
| D4 | Where does a sandbox get packages from? | **Proposed:** an address that the operator sets, such as the mirror a company already has. We ship none. With no address, an app that has to download something stops at "Connected", and the page says why | Gerard |
| D5 | Which work first? | **Proposed:** library updates and small fixes. Not image rebuilds: a sandbox has no container builder, so the app's own CI must build, and that is Wave 3 | Dave |
| D6 | Who merges? | **Proposed:** the workflow, with the merge check that exists, only in repositories that the operator listed. In Enterprise it stays off unless switched on, as today | Dave and Gerard |
| D7 | Is the optional file `.automatos/app.yaml`? | **Proposed:** yes. Its only required key is its version | Dave and Gerard |
| D8 | Is there a tier with no approval? | **Proposed:** no. Ask again once there is a clean record to look at | Dave |

## 7. Rules it must keep

1. **A model cannot decide that a check passed.** The engine reads the exit code and the report.
2. **No sandbox, no run.** Work never falls back to the host.
3. **Nothing in the sandbox can approve, sign, merge or post the status.** It holds a grant for one repository and one branch, and no real credential.
4. **What the agent says it pushed is not trusted.** The engine reads the branch's newest commit itself.
5. **The checks of a pull request come from the protected branch,** along with the image and the commands.
6. **A changed or removed test makes a change sensitive,** and the reviewer sees which.
7. **An approval covers one commit.** A new push starts at step 4 again.
8. **Loops end.** After two failed rounds of checks, or three of review, a person is asked.
9. **Stopping is a good answer.** An agent can say that it cannot do the work, and the ticket says so.
10. **Text from a repository, a ticket or a log is data.** It is fenced before a model reads it, and never changes what the workflow does.
11. **A person's code is not a person's secret.** Logs are bounded, checked for secrets and kept no longer than the run's own record.
12. **Both editions.** Enterprise keeps sandboxes off until its operator switches them on. The page then says what is missing, in place of failing.

## 8. Work

Each wave is one pull request, or a stack if it is too large to read.

### Wave 1: Prove a pull request

| Story | What | Done when |
|---|---|---|
| **US-101** Apps | The table, how an app is worked out, the optional file, and the routes. Workspace-scoped, audited and carried by a workspace export | On the ten repositories of the trial it does no worse than the script did, and each miss can be put right on the page |
| **US-102** A sandbox for a run | A sandbox session can belong to a workflow run and not only to an agent. The engine opens it and always closes it | Stopping a run, or a restart in the middle, leaves no sandbox behind |
| **US-103** Checks that take long | A read may answer "not yet", as a change can. A sandbox command can be started and asked after, in all three drivers. The time limit is set for each app, up to one the operator sets | One run's 20-minute check holds up no other run, and survives a restart without starting twice |
| **US-104** `app.check` | Section 4.2, with the main branch's own result kept beside it | A failing test, a failed set-up, a time limit and "no tests found" give four different answers. A test that already failed on main is named as that |
| **US-105** Packages | The operator's address for packages, passed to the set-up command. Nothing else is reachable | An app that needs a download passes with the address, and says what is missing without it |
| **US-106** Risk | The rules of section 4.3 as a check, with the workspace's list of sensitive paths | Each rule has a test. No text in a diff, a title or a commit message can lower a tier |
| **US-107** Who may approve | The setting, its page, its audit row, and the check that reads it | With "Flexible", a team of two finishes a sensitive change while one is away, and the record says who approved their own |
| **US-108** The status | Section 4.5 as a change in the workflow | A new push after the yes shows no approval on the code host |
| **US-109** The workflow and its pages | "Prove a pull request", the list of apps, and the page of one change. Started by a person, or by a signed call where the edition allows it | It runs start to finish on one of our own pull requests |

### Wave 2: From a ticket

| Story | What | Done when |
|---|---|---|
| **US-201** Agree | An agent turns the ticket into what "done" means, and asks when it cannot. A person says yes. Silence is not a yes | An unclear ticket comes back with a question, not a pull request |
| **US-202** Change | A coding agent with a sandbox tied to the run. It pushes to the ticket's own branch, and the engine opens a draft pull request | The commit in the run is the one that the engine read. A push anywhere else is refused |
| **US-203** Verify | A second agent sees the agreed text and the diff, not the first one's explanation. It may add tests, on the same branch | With a fault planted in ten changes that pass their own tests, it finds at least seven |
| **US-204** Rounds | A failed check or a finding goes back to the first agent, up to the limits of rule 8 | The third failure asks a person, with what was tried |
| **US-205** The workflow | "Take a ticket to a merge", started by a ticket that comes into a column. Before it, the one-flaw trial again with the agent doing all of it | Five of our own tickets, chosen before the first is started. Stop and think again if fewer than three succeed |

### Wave 3: Release, and after

| Story | What | Done when |
|---|---|---|
| **US-301** The build | Read what the app's own CI built from the merged commit: its digest, its signature and its provenance | A build of another commit, or one with no valid signature, is refused |
| **US-302** Release | Hand that digest to a signed change (PRD-316) | The Executor applies the digest that was proved, and no other |
| **US-303** After | The release, a rollback and any incident are linked to the change | From an incident, one click shows what changed, what tested it and who approved it |
| **US-304** Notes for whoever runs it | The runbook and alert rules are proposed in the same pull request, when the app is at "Traceable" | An alert rule that fails its own test is not proposed |

**Wave 3 starts only after Wave 2 has met its measure.**

## 9. Not here

- **Testing beyond one change,** such as long exploratory runs over a whole app. That is a module of its own.
- **Our own CI.** The team's CI goes on as it is. Automatos runs the app's check to have proof it can stand behind.
- **Code hosts other than GitHub.** The app and the checks are named so that another can be added.
- **Building Automatos modules with agents.** A different use of the same sandbox.

## 10. Risks

| Risk | What we do |
|---|---|
| Weak tests pass everything, so proof means little | Say how many tests ran, and which of the changed lines they reach if the app's report says so. The second agent tests what was agreed |
| Our sandbox and their CI disagree | Show both. The first measure counts exactly this |
| The status is not made required, so it can be walked around | The app's page says whether it is required, as the code host reports it |
| Test runs cost time and money | One run for each commit, kept. The limit on sandboxes at once for each workspace stands |
| Code from a stranger's fork runs in our sandbox | It gets no credential and no network but the package address. An admin chooses whether forks are run at all, and the default is no |
| People approve without reading | The page leads with the risk, what failed and what changed in the tests. Not with a green tick |

## 11. How we will know

- **The measures in section 3.**
- **A false pass:** Automatos says "passed", and the team's CI fails at the same commit for a reason in the code. One is a fault to look into.
- **An unproved release:** something released with no passing check at that commit. One is an incident.
- **Time from ticket to merge,** and how much of it was waiting for a person.
- **How often a person refuses,** by tier. Nobody ever refusing is a warning too.
