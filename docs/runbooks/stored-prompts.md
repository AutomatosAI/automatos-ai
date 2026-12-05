# Stored prompts: change, make live, roll back (PRD-294)

**For:** a system admin of an Automatos install. **Where:** Settings, Prompts. **How it works:**
[PRD-294 §4.2 to §4.5](../PRDS/PRD-294-PROMPT-CHANGE-CONTROL.md).

The store holds the prompts the product sends to models: Auto's sections, the router, the planner, the
reviewers and judges, the summaries. Each has a contract in code (`orchestrator/core/services/prompt_contracts/`):
what uses it, the names the code fills in, and its default text. A prompt is one text for the whole install.

## Who can change a prompt

A system admin, signed in as a person: a Clerk or session sign-in, a paired phone, or the local edition's
operator. A key (an API key or an SDK key) is refused on every prompts route, whatever its role. Every
change records the person's `users.id`. Each version, change and test run is answered with that id and the
person's display name (`created_by_name`, `made_by_name`, `started_by_name`); the name is empty when the
system made it (a seed, a reset on upgrade) or the person no longer exists.

## Versions

A version is a **draft**, **live** or **archived**. One version of a prompt is live; the database refuses a
second one.

- **Save** makes a new draft. Saving never makes a version live.
- **Make live** takes a draft. It asks for a reason: one line, at most 200 characters.
- **Roll back** makes any archived version live again, not only the previous one, with a reason.
- **Reset to default** saves the code's own text as a new version and makes it live, with a reason.
- **Delete** removes a draft. Live and archived versions are the prompt's history and stay. A draft whose
  test run is queued or running cannot be deleted until the run ends: "This draft is being tested, so it
  cannot be deleted until its test run ends."
- **Compare** shows two versions side by side, lines added and removed; by default the live version
  against the newest draft.

## What a version must keep

The text is checked when it is saved and again when it is made live:

- It must keep every name the code fills in, written `{name}`. A version that drops one is refused:
  "This version drops {agent_name}. It cannot be made live."
- It must not add a name the code does not fill in: "This version adds {foo}, which the code does not
  fill in."
- Any other brace is text and is sent as written: a JSON example such as `{"agent_id": 1}` is fine.
- A text has a maximum length: four times the longest text the code sends today.
- A text cannot be empty, or only spaces and line breaks: "This version has no text, and a prompt cannot be
  empty." This holds for a prompt with no names to keep too.

The names a prompt takes are shown as chips under its text.

## The record

Each Make live, Roll back and Reset to default writes:

- a row in the prompt's own history (`system_prompt_changes`): the version made live, the one it replaced,
  the action, the reason, who and when. It is kept as long as the prompt;
- one row in the audit trail (`audit_logs`, actions `prompts:make_live`, `prompts:roll_back`,
  `prompts:reset`), with the prompt's slug, the two version numbers and the reason. Never the text.

The two are written together. If the audit row cannot be written, nothing changes and the version that
was live stays live: the screen says "Nothing was changed: the change could not be recorded. Try again."

## How fast a change applies

The process that served the change sends the new text at once. Every other process reads the store again
within 5 seconds. A read of the store that was already under way when the change was made never puts the
older text back. If the store cannot be read, a call site sends its contract's default text and the
server logs a warning naming the prompt.

## Test cases

Each prompt has test cases (`system_prompt_test_cases`), used to test a draft against the live version
before it is made live ([PRD-294 §4.5](../PRDS/PRD-294-PROMPT-CHANGE-CONTROL.md)). A case has:

- a **name**, unique among the prompt's cases;
- an **input**: the values the call is built from, by name. For a section of Auto's prompt, only `message`:
  the chat message the case sends. For any other prompt, every name the code fills into the text, plus what
  that call site sends beside the text (for example the planner's `goal` and `agent_roster`). The one list
  is `orchestrator/core/services/prompt_contracts/case_input.py`. A case must name exactly these keys: one
  the prompt does not take, or one left out, is refused with a sentence naming the keys it takes;
- at least one **check**: text the answer must contain, text it must not contain, or an **expectation**
  (one sentence a judge reads).

**Who.** The same rule as the prompts: a system admin signed in as a person. The routes are
`GET` and `POST /api/admin/prompts/{id}/cases`, `PUT` and `DELETE /api/admin/prompts/{id}/cases/{case_id}`.
Adding a case records the person's `users.id`.

**Starter cases.** Every prompt ships with 3 to 6 written cases (`orchestrator/core/seeds/prompt_test_cases/`),
written by the boot seed after the prompts are seeded. The seed only adds a starter case the prompt has
never had; it never rewrites one. A starter case can be edited and deleted like any other:

- edited (renamed too), it stays as the person left it;
- deleted, it stays deleted: the row is kept, hidden, so later boots do not add it back. Its name is free
  for a new case. To have it back, add it again by hand.

A starter case that does not fit its prompt, or whose name another case already holds, is skipped and the
server logs a warning naming it.

## Testing a draft

**Test** runs every case of the prompt twice: once with the draft's text and once with the live version's.
Each answer is asked of the model that prompt's call site really uses: the same service and the same provider
and model (for example the planner's `PLANNER_MODEL`, Auto's model in the workspace you act from, the
verifiers' fallback model, memory distilling's model). The call is built the way the call site builds it, with
the version's text in its place. For a section of Auto's prompt, a tool call in the answer is shown, never run.

**The checks.**

- *Must contain* and *must not contain* compare text **ignoring case**; spaces and punctuation count. A tool
  call's name and arguments are part of the answer they read.
- An *expectation* is judged by the install's default model (Settings, Orchestrator) with a fixed judging
  prompt in the code (`orchestrator/core/services/prompt_test_checks.py`). The judge answers pass or fail and
  one line why. An answer the judge gives that cannot be read, or a judge that cannot be asked, fails the check
  and says so; it never passes.
- A case passes for a version when every check passes. A case whose model call fails, or does not answer
  within 120 seconds, fails for that version with one sentence; the run goes on.

**Starting a run.** `POST /api/admin/prompts/{id}/runs` with `{"version_id": <the draft>}` answers at once with
the run `queued`. The run is a job on the job queue (`prompt_test.run`), run by a job worker: the process
needs the `worker` role and `JOBS_ENABLED` on, as for every other job. It moves `queued`, `running`, then
`done` or `failed`; read it with `GET /api/admin/prompts/{id}/runs/{run_id}` until it ends. Its results and
totals fill in case by case. A start is refused with one sentence when the prompt has no live version, the
version is the live one or not a draft, the prompt has no cases or more than 25, or the call site's model is
not set or not allowed. One run of a prompt is queued or running at a time: a second start is refused until it
ends. A run is tried once; it is never run again on its own.

**A run that stops.** A run has 30 minutes from when it was started, its wait in the queue included; past that
it is stopped and fails, saying so, and keeps the cases it finished. A run that breaks before its first case
(for example, the call site's model cannot be read) fails at once with "The run failed. The server log has the
details.", so a new run can be started. A case that cannot be built into its call fails for both versions with
one sentence; the run goes on. A run whose row has gone, or that is no longer running, stops after the case
in hand and makes no further model call. A run still queued or running 45 minutes after it was started (the server
restarted, or no job worker took it) reads as failed, with the reason, the next time the prompt's runs or
versions are read or a run of it is started.

**What it costs.** Each case makes two answer calls, and two judge calls when it has an expectation. A run the
system starts to test the live version against itself (a re-test after its model changed) asks each case once
and records the same answer on both sides, so it costs half. Before a
run, `GET /api/admin/prompts/{id}/runs/estimate?version_id=<the draft>` gives the number of model calls and
the two models. It gives a cost only from what earlier runs really cost: the average cost per case of the
prompt's last five finished runs on the same provider and model, times the cases now. With no such run it
gives no cost, and says so.

**Where the cost is booked.** Every call of a run, answers and judgements alike, writes a usage row
(`llm_usage`) with `request_type` `prompt_test` and `execution_id` `prompt_test:<run id>`, in the workspace you
started the run from. `prompt_test` is overhead: the install's cost, never a workspace's credits. The run's
cost is the sum of those rows.

## When a prompt's model changes

A stored prompt is written for the model it runs on. The system checks whether that model has moved:

- after a save or a reset of a setting that picks a prompt's model, in System Settings or through the platform tool;
- after the Auto model restamp;
- once a day at 04:00 UTC, and once at boot. These two also catch a change nobody saved: the environment, the
  install's model policy, a migration.

For each prompt with a live version and at least one test case, the check compares where its calls go now (the
service, the provider and the model) with the latest finished run on the live version. A prompt with no finished
run has nothing to compare and is left alone. A prompt whose model is not set, or not allowed on this install,
is logged and skipped.

When any of the three differs, the system starts a re-test of the live version on the model it runs on now. A
re-test asks each case once. One run of a prompt is queued or running at a time: a prompt with a run in progress
is skipped, and the next check catches it. A re-test never changes a prompt's text.

A re-test that finishes with a failed case, or that could not finish, files one ticket in the install's default
workspace, in Review for a person: the prompt, the old and the new model, the cases that failed and a link to
the run. One ticket is open per prompt and model change. Nothing waits on a re-test, and nothing changes until
a person acts.

A re-test that could not finish (the model did not answer, the run broke) is not started again on the same
model for 24 hours. The checks in between start nothing, so a model that cannot answer is not called again on
every save.

The re-tests are the install's overhead, never a workspace's credits.

## What Make live records about the test

Make live and the version list show the latest test run on that exact version: its state, totals, cost and
when. A draft with no finished run can still be made live, with the reason Make live always asks for. Its
change row has `without_test` set and its audit row says `"without_test": true`. After a finished run, the
audit row names it (`"test_run_id"`). Roll back and Reset to default record no test.

## Which version served a call

Each model call's usage row (`llm_usage.prompt_versions`) names the stored prompts the call was built
from, as `{"slug": version}`; `null` means the code's default text was sent because the store had no live
version. A prompt read while a call is being built is booked on the first model call that follows it.

## HARNESS proposes a change

HARNESS can propose a new version of a stored prompt whose test cases fail. It does so only in the install's
default workspace (`DEFAULT_WORKSPACE_ID`), while that workspace's HARNESS mode is `propose` and
`HARNESS_SELF_MANAGEMENT_ENABLED` is on. After each HARNESS run there, a job (`harness_prompt.tick`) looks at
every prompt with cases.

**The evidence.** A prompt is a candidate when the latest finished run in which its live version answered has
cases that version failed: a re-test after its model changed, or a person's test of a draft against it.
HARNESS's weekly counts of agents' work are never evidence for a prompt. A prompt is skipped while it has an
open HARNESS card, while a run of it is queued or running, once HARNESS has written a draft from that run, and
when the run was HARNESS's own test. HARNESS never drafts its own prompt, `harness-prompt-draft`.

**The draft.** For each candidate, a job (`harness_prompt.draft`) makes one model call. It is the only model
call HARNESS makes. The call uses the stored prompt `harness-prompt-draft` (edit and test it like any other)
with the prompt's name, its use, the names the code fills in, its live text and up to ten failing cases. It is
booked as `harness_prompt_draft`, overhead, with `execution_id` `harness_prompt_draft:<run>:<slug>`. The draft
is saved as a new version through the same check as a person's draft, by the author `system:harness`. A draft
the check refuses, an answer with no draft in it, or a call that fails, raises no card; the job log says why.
The job is tried once.

**The test.** The draft is then tested against the live version, a run started by the system on the model the
call site uses now, booked as `prompt_test`. A job (`harness_prompt.propose`) looks at the run every five
minutes, for up to an hour. When it finished, HARNESS raises the card. A run that failed, or did not finish in
that time, raises no card; the job log says why.

**The card.** It appears in Command Center > Governance > Approvals and on a HARNESS evidence ticket. Under
"Why" it shows: the failed cases and the first reason each failed, the model they ran on, and a link to that
run's result (`/settings/prompts?prompt=<slug>&run=<run id>`); the draft's test (cases run, passes and
failures of each version, answers changed, cost, and its link); and the lines the draft removes (`- `) and
adds (`+ `), up to 60. A prompt has one open HARNESS card at a time. Only a system admin signed in as a person
approves, denies or withdraws it. Approving makes that draft live if the live version is still the one the
card names; the change row's action is `harness` and its reason "Proposed by HARNESS, approved by <person>".
If another version went live in the meantime, nothing changes and the card ends `drifted`. That is checked
twice: before the change starts, and again by the store while it holds the prompt's lock, so a version a person
made live at the same moment is never replaced. The card's ledger entry is written in the same transaction as
the change: a prompt is never live with its card still open.

## HARNESS watches its change

After a HARNESS change goes live, each HARNESS run in the default workspace re-runs the prompt's cases once a
week, for `HARNESS_POST_CHANGE_MAX_WEEKS` weeks: the version HARNESS made live against the version it replaced,
on the model the call site uses now, booked as `prompt_test`. The re-runs stop when another version goes live.

The weekly report sums the passes of the finished re-runs. When the version HARNESS made live passed fewer
cases than the one it replaced, HARNESS raises a second card: roll the prompt back to the replaced version.
It follows the same rules: one open card per prompt, a system admin decides, and nothing changes if another
version went live since. Approving rolls back through Roll back, with the reason "Rolled back by HARNESS,
approved by <person>", and the HARNESS change is marked `rolled_back`. Once a rollback card for a change has
been raised, denied or withdrawn, HARNESS does not raise another for it. A system admin can still roll back by
hand in Settings > Prompts at any time.
