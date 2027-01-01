# PRD-321: From ticket to release

**Status:** Decisions locked for Wave 1 (25 Dec 2026). Section 6 records every decision. Code was read at `origin/main @ 35caadcf2`.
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
- **Coding sandboxes** can clone, test and push to a ticket's own branch, with no real Git credential inside. What happened in one is told by the agent that used it.
- **Signed changes** can release something. Nothing links one to the ticket that asked for the change.

## 2. What people get

**Automatos runs the change and proves it. It does not try to be the best at writing it.** A team can bring a pull request from any person or any agent.

1. **Connect an app.** Automatos works out how to set it up and test it, tries that in a sandbox, and shows what it saw. Nothing has to be added to the repository first.
2. **Prove a pull request.** The page says what was run at which commit, what passed, how risky the change is and why. The right people are asked, and their yes shows on the pull request itself.
3. **Hand over a ticket.** An agent makes the change in a sandbox. A second agent, which has not seen the first one's explanation, tests it against what the ticket asked for.
4. **See it through.** The release, and what happened after it, are on the same record. "Who approved this, and what tested it?" has one answer.

## 3. Goals

- An engine, never a model, says what a test run gave.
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

The path is a workflow (PRD-320). There is no second engine, and no second kind of approval. The engine does need four additions, listed in section 4.6.

| # | Step | What happens | Who acts | Today |
|---|---|---|---|---|
| 1 | Intake | The ticket starts a run. An agent sorts it, and asks if it is unclear | Agent | Workflow parts exist |
| 2 | Agree | What "done" means is written down, sized to the risk | **A person** | Workflow parts exist |
| 3 | Change | An agent works in a sandbox, on the ticket's own branch | Agent | Sandbox exists. **An agent step cannot use one** |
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
- **It checks out exactly that commit.** Today a sandbox can only fetch a branch or a tag, so this is new in every driver. The sandbox may read that one repository. Its access is taken away before any of the repository's code runs.
- **It gives** `passed` (when test-count evidence confirms at least one test ran and zero failed), `passed (uncounted)` (when the command exits 0 with no parseable test report so the test count is unknown — never promoted to a counted pass), `failed`, `no tests found` (when a report or known runner confirms zero tests ran, such as JUnit `tests="0"` or pytest exit code 5), or `could not check`. Along with the outcome, it records the commit, how many tests ran (or `null` when uncounted), which failed, which of those also fail on the main branch, and a bounded log. A test report (JUnit XML) is read if the app writes one; otherwise the page states explicitly that only an uncounted exit code was observed.
- **"Could not check" is its own answer.** No sandbox, a failed set-up, or a time limit: none of these is a pass or a fail, and a rule in the workflow has to say what follows. "No tests found" is its own distinct result and never counts as a pass.
- **It can take many minutes.** A workflow read has a short time limit today. Only a check that changes something may say "not yet". Reads need the same, so that a long test run holds no other run up. A sandbox command also has a limit of 15 minutes and answers only when it ends (`services/sandbox/protocol.py`), so a restart loses it. It has to be started, and then asked after.

**What "passed" means, and what it does not.** It means that the app's command ended well on the change's own code. That code can cheat: it can replace the test runner, print a false report, or end early. No sandbox can prevent that. So "passed" never approves anything alone, and the rules below treat every file that could do this as sensitive.

### 4.3 Risk

Three tiers. The engine works the tier out from the diff, by rules that a person can read:

| Tier | Typical | What sets it |
|---|---|---|
| Routine | A library update, documentation | Only files of these kinds changed, and the checks passed |
| Standard | A feature or a fix in one app | Everything else |
| Sensitive | Sign-in, money, personal data, migrations, CI, policy | Any line of the list below |

A change is sensitive when any of these is true. The first six are built in and cannot be switched off:

- A test was changed or removed, or far fewer tests ran than on the main branch.
- It touches what runs the tests: the runner and its settings, build and task files, package scripts, CI.
- It touches what judges the change: `.automatos/`, `CODEOWNERS`, or instruction files that agents read, such as `AGENTS.md`.
- A lockfile points to a source that it did not point to before.
- The diff could not be read whole: cut short, too large, or binary.
- It touches payments, sign-in or personal data. This goes by the names of its files and folders (`services/pdlc/sensitive_areas.py`), so it can miss one. Documents, styles, pictures and translations do not count. The page says what was looked for, and how.
- It touches a path on the workspace's own list.

An agent may raise the tier and say why. Nothing in a run can lower it. No tier starts with no approval.

### 4.4 Who may approve

One rule cannot fit a bank and a team of two, so each workspace chooses:

| Setting | Whoever asked for the change | A sensitive change |
|---|---|---|
| Separate | Can never approve it | Two approvals |
| Separate when sensitive | Can approve the other two tiers | Two approvals, neither from them |
| Flexible | Can approve it | One approval |

- **Whoever asked** is everyone behind the change: who started the run, who opened the pull request, and who wrote or pushed a commit in it. Otherwise an author could have a colleague start the run, and then approve it.
- A person links their own GitHub account to be recognised. An author who is linked to nobody here is named on the card. Under "Separate", each approver confirms that it is not them.
- An agent never counts.
- An approval by the person who asked is marked as that, with the setting of the time.
- Only an admin changes the setting. It is audited, and it does not reach back to a run that has begun.
- The workflow reads the setting with a check and branches on it. So the picture shows who will be asked.
- PRD-320's own rules stand below all of this: a workflow that can change something still needs a second person's yes before it may run (US-307).

### 4.5 Counting on the code host

An approval in Automatos that the code host does not know about can be walked around. So, once everyone has said yes, Automatos puts a branch-scoped check on the commit on GitHub — named `automatos/approved (<branch>)`, with the approvers' names. Until then there is none, and a branch that requires it cannot be merged into. There is nothing to post for "waiting" or "refused".

- **It is required, branch-scoped, and only from us.** The team's branch rule for `<branch>` has to require `automatos/approved (<branch>)` **and name the Automatos app as its source**. Otherwise anything that may write a status there could post one with the same name, or a check earned for another target branch could satisfy `<branch>`. The app's page reads the rule, and says "not protected" when either part is missing.
- **It is for one commit into one branch.** Because GitHub ties check runs to the commit SHA alone, scoping the check name to the target branch prevents a commit approved for branch A from satisfying branch B's required check even if merged directly on GitHub without retargeting. Automatos also reads the commit and the target branch again just before it merges, and withdraws the check if a pull request is retargeted to another branch.
- **It is a change outside,** so it is a step in the picture. The connected GitHub app needs one more permission for it, which the team grants.

### 4.6 What the engine needs first

| Addition | Why |
|---|---|
| A read that may answer "not yet" | A test run takes minutes, not seconds |
| An agent step with a sandbox | Such a step has no shell today, and may not change anything outside. Here it may push to one branch of one repository, and nothing else |
| "Whoever asked" can hold several people | Section 4.4. Today it is whoever started the run, or turned its start on |
| A sandbox that a run owns | The engine opens it and always closes it. No agent's call reaches one that the engine uses for a check |

**No loops.** A workflow file cannot hold one, and this does not add them. A second round is written out as its own steps, so the picture shows how many there are. A new commit from a person starts a new run, and the old one is stopped.

## 5. What is in core, and what is in the module

| Part | Home | Why |
|---|---|---|
| `app.check`, the risk check, the check on the commit, apps, sandboxes for a run | Core | A module made of data cannot run a command with a guarantee |
| The pages for apps, for one change and for the setting | Core. They show only while the module is on | A page that a module brings may show only the module's own records. These show core's |
| The workflows, and their agents' instructions | The module | The module host takes these already |
| Signing a build | The team's own build | No agent holds a signing key |
| Applying a signed change | The Executor | The only thing that may change production |

**One record, not two.** The page for a change is read from the workflow run, its approvals and the audit trail. Nothing is copied into a second store that could disagree.

## 6. Decisions

| # | Question | Answer | Who, when |
|---|---|---|---|
| D1 | Who writes the code? | Our coding agents, for a ticket. This work owns everything around that | Dave, 22 Dec 2026 |
| D2 | May the person who asked also approve? | It is a setting | Dave, 22 Dec 2026 |
| D3 | What are the defaults for D2? | "Separate" on Enterprise, "Flexible" elsewhere | Dave, 25 Dec 2026 |
| D4 | Where does a sandbox get packages from? | An operator-configured read-only mirror/proxy URL inside the workspace's trust boundary (we ship none; apps needing downloads stop at "Connected" and say why when unconfigured). On non-Enterprise (local/SaaS), an admin may explicitly opt in to an allowlist of standard read-only public registries (PyPI/npm) | Dave, 25 Dec 2026 |
| D5 | Which work first? | Library updates, small fixes, and rootless container builds inside Wave 2 sandboxes (e.g. rootless BuildKit/Kaniko — with zero signing keys in sandboxes; image signing stays outside the sandbox) | Dave, 25 Dec 2026 |
| D6 | Who merges? | The workflow, with the merge check that exists, only in repositories that the operator listed. In Enterprise it stays off unless switched on, as today | Dave, 25 Dec 2026 |
| D7 | Is the optional file `.automatos/app.yaml`? | Yes. Its only required key is its version, always read from the protected branch, with UI overrides on the Apps page | Dave, 25 Dec 2026 |
| D8 | Is there a tier with no approval? | Default to approval required on every tier in the shipped PDLC workflow; because it is powered by the PRD-320 workflow engine, an admin can customize the workflow (subject to PRD-320 US-307 second-person review and edition guardrails) | Dave, 25 Dec 2026 |

## 7. Rules it must keep

1. **A model cannot decide that a check passed.** The engine reads the exit code and the report. Neither is proof against code that means to cheat (section 4.2).
2. **No sandbox, no run.** Work never falls back to the host.
3. **Nothing in the sandbox can approve, sign, merge or post the check.** An agent's sandbox can push to one branch of one repository. A check's sandbox can push nowhere. Neither holds a real credential.
4. **What the agent says it pushed is not trusted.** The engine reads the branch's newest commit itself.
5. **The command, the image and the lists come from the protected branch or from the app's page,** never from the change. Only an admin may change them on the page, and it is audited.
6. **A changed or removed test makes a change sensitive,** and the reviewer sees which.
7. **An approval covers one commit into one branch.** A new push needs a new run.
8. **Rounds end.** After two failed rounds of checks, or three of review, a person is asked.
9. **Stopping is a good answer.** An agent can say that it cannot do the work, and the ticket says so.
10. **Text from a repository, a ticket or a log is data.** It is fenced before a model reads it, and never changes what the workflow does.
11. **A person's code is not a person's secret.** Logs are bounded, checked for secrets and kept no longer than the run's own record.
12. **Both editions.** Enterprise keeps sandboxes off until its operator switches them on. The page then says what is missing, in place of failing.

## 8. Work

Each wave is one pull request, or a stack if it is too large to read.

### Wave 1: Prove a pull request

| Story | What | Done when |
|---|---|---|
| **US-101** Apps | The table, how an app is worked out, the optional file, and the routes. Workspace-scoped, audited and carried by a workspace export. An admin's permission to change a command, an image or a list | On the ten repositories of the trial it does no worse than the script did, and each miss can be put right on the page |
| **US-102** A sandbox for a run | A session is bound to a run, opened and closed by the engine, and refuses calls from agents. Every driver can fetch one exact commit, a pull request's included. Its access to the repository is read-only, and is taken away before the set-up command | Stopping or cancelling a run, or restarting with an orphaned/non-active sandbox, leaves no sandbox behind (active `app.check` sandboxes are preserved across orchestrator restart per US-103 so polling resumes without double-starting). Code in the sandbox cannot fetch or push |
| **US-103** Checks that take long | A read may answer "not yet", as a change can. A sandbox command can be started and asked after, in all three drivers. The time limit is set for each app, up to one the operator sets, and never longer than the sandbox may live (an hour today) | One run's 20-minute check holds up no other run, and an active check survives an orchestrator restart and resumes polling without starting twice |
| **US-104** `app.check` | Section 4.2, with the main branch's own result kept beside it | A counted pass, an uncounted exit-0 pass, a failing test, a failed set-up, a time limit, and "no tests found" each return their distinct result. A test that already failed on main is named as that |
| **US-105** Packages | The operator's read-only mirror/proxy address inside the workspace's trust boundary (plus optional explicit opt-in for standard read-only public PyPI/npm registries on non-Enterprise per D4), passed to the set-up command and let through by each runner and by the chart. Nothing else is reachable, and forks default to off | An app that needs a download passes with the configured mirror (or opted-in non-Enterprise allowlist), and says what is missing without it. Any other address is refused |
| **US-106** Risk | The rules of section 4.3 as a check, with the workspace's list of sensitive paths | Each rule has a test. No text in a diff, a title or a commit message can lower a tier |
| **US-107** Who may approve | The setting, its page, its audit row, the check that reads it, and linking a GitHub account | With "Flexible", a team of two finishes a sensitive change while one is away, and the record says who approved their own. With "Separate", an author cannot approve, whoever started the run |
| **US-108** The check on GitHub | Section 4.5 as a change in the workflow | A new push after the yes shows no approval on GitHub. One posted under the same name by anything else does not count, and the app's page says when the branch rule would let it |
| **US-109** The workflow and its pages | "Prove a pull request", the list of apps, and the page of one change. A person starts it with the pull request's address, or a signed call does where the edition allows it. For a newer commit, the page offers a new run | It runs start to finish on one of our own pull requests |

### Wave 2: From a ticket

| Story | What | Done when |
|---|---|---|
| **US-201** Agree | An agent turns the ticket into what "done" means, and asks when it cannot. A person says yes. Silence is not a yes | An unclear ticket comes back with a question, not a pull request |
| **US-202** Change | An agent step with a sandbox (section 4.6). It pushes to the ticket's own branch, and the engine opens a draft pull request | The commit in the run is the one that the engine read. A push anywhere else is refused |
| **US-203** Verify | A second agent sees the agreed text and the diff, not the first one's explanation. It may add tests, on the same branch | With a fault planted in ten changes that pass their own tests, it finds at least seven |
| **US-204** Rounds | A failed check or a finding goes back to the first agent, in steps written out up to the limits of rule 8 | After 2 failed check rounds or 3 failed review rounds, a person is asked with what was tried |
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
| Our sandbox and their CI disagree | Show both. The first measure counts this |
| The check is not required, or not tied to our app, so it can be walked around | The app's page says "not protected", as GitHub reports it |
| A hostile change fakes its own test result | "Passed" approves nothing alone. What could fake it is sensitive, and the card says which files those are |
| Test runs cost time and money | One run for each commit, kept. The limit on sandboxes at once for each workspace stands |
| Code from a stranger's fork runs in our sandbox | Its access is gone before its code runs, and it reaches nothing but the package address. An admin chooses whether forks are run at all, and the default is no |
| People approve without reading | The page leads with the risk, what failed and what changed in the tests. Not with a green tick |

## 11. How we will know

- **The measures in section 3.**
- **A false pass:** Automatos says "passed", and the team's CI fails at the same commit for a reason in the code. One is a fault to look into.
- **An unproved release:** something released with no passing check at that commit. One is an incident.
- **Time from ticket to merge,** and how much of it was waiting for a person.
- **How often a person refuses,** by tier. Nobody ever refusing is a warning too.
