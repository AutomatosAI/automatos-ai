# PRD-298: Playbooks — a review step can send the work back, a bounded number of times, then a person decides

**Status:** Built and merged, 10 Dec 2026: Wave 1 (backend) in #1855, Wave 2 (Studio) in #1853, Wave 3 (Auto's guide) in the skills repository and in core's seeded copy. A step's gate travels in a Marketplace bundle and shows in the install preview (§6, D13), in the pull request that adds this sentence. Not yet run against a real model or looked at in a browser. Open: D7. D1, D2 and D13 in §7 are the owner's, given on 10 Dec 2026. D3 to D12 are the author's and stand unless the owner changes them. D7 is flagged for review.

---

## 1. Introduction

A Playbook is a fixed list of steps that runs top to bottom. That is right for most work. It is wrong for one common shape: a step that checks another step's work.

When a reviewer step finds a blocking problem today, nothing happens with that finding. The run carries on to the next step, or ends as completed, with "request changes" sitting in a step's answer. A person then reads the review, copies the findings and sends the work back by hand. In build-then-review runs on our own code, the reviewer has found real blocking defects after the builder's own tests had passed, and each one needed that manual send-back.

This PRD adds one thing: **a review gate on a step.**

- The step ends its answer with a verdict: approve, request changes, or escalate.
- **Approve:** the run carries on.
- **Request changes:** the run goes back to the step named on the gate, with the reviewer's findings added to that step's prompt, and runs forward from there to the review again.
- That happens at most a set number of times (2 unless the step says otherwise, never more than 5). After that the run stops and asks the owner.
- **Escalate, or a verdict that cannot be read:** the run stops and asks the owner.

A verdict only routes the run. It is not an approval: it merges nothing, deploys nothing and satisfies no approval a person or a policy asks for.

A Playbook with no gate runs exactly as it does today.

---

## 2. What exists today

All paths are under `orchestrator/` unless they start with `frontend/`. **[T]** marks what was re-read in the code at core `9e2a4ed4f`.

**The run loop.** `api/recipe_executor.py` `_execute_recipe_inner` sorts the steps by `order` (`:1263`) and walks them once with `for idx, step in enumerate(steps)` (`:1382`) **[T]**. Before each step it checks for a cancel, the total timeout (`:1394-1408`) and the dollar ceiling (`:1410-1442`) **[T]**. There is no branch, jump or loop. The only repeats are a failed step's retries (`while attempt <= max_retries`, `:1785`), and the only choice is `error_handling`: `stop` ends the run, `skip` moves on (`:1903-1930`) **[T]**.

**What a step leaves behind.** On success the answer goes to `answers[output_key]` and `finished_steps[step_order]`, and to the scratchpad by step order (`:1854-1870`) **[T]**. A compact result is appended to `step_results` and saved to `RecipeExecution.step_results`, a JSONB list (`:1948-1964`) **[T]**. The compact result keeps the first 200 characters of the answer (`_build_compact_step_result`, `:968-1004`) **[T]**; the whole answer is in memory only while the loop runs, and in the step's stored log.

**Steps are JSON.** `WorkflowRecipe.steps` is a JSONB column. `validate_steps` (`core/models/core.py:1446-1464`) checks only that each step has its required keys (`step_id`, `order`, `agent_id`, `prompt_template`; a `generate_document` step needs the first two) **[T]**. The executor already reads optional keys a step may carry: `max_retries`, `output_key`, `pre_exec`, `max_iterations` (`:1444-1479`) **[T]**. A new optional key needs no migration.

**A step's order may be missing.** Steps added by Auto carry `step_number` and no `order`; `core/playbook_steps.py` fills it on read and on write **[T]**. The executor uses `step.get('order', idx + 1)` after the sort (`:1445`) **[T]**.

**Stopping for the owner.** A step that asks the owner a question ends the run and puts the question in the owner's Questions, on the run's card: `services/playbook_owner_ask.py` `stop_for_owner` (`:336-392`) **[T]**. The owner's answer runs the whole Playbook again from step 1 with the answer in every step's prompt (`owner_answers_block`, `rerun_after_answer`) **[T]**. A run a website visitor started never reaches the owner's Questions; `stop_for_owner` returns False and the caller fails the run (`:348-349`) **[T]**.

**The owner-question check reads every answer.** After a step succeeds, `owner_question` looks for an explicit ask, a `NEEDS YOU:` line, a choice put to the owner, or a request for something the step needs (`services/playbook_owner_ask.py:158-172`), and a match stops the run (`api/recipe_executor.py:1842-1844`) **[T]**. A reviewer's findings often read like requests.

**Session Mode steps.** A step whose agent runs as a session files a ticket and waits for it (`_execute_step`, `services/cli_ticket_lane.run_cli_ticket_and_wait`); the session reads only its ticket, so the prompt carries the earlier output **[T]** (the call site; the lane's internals were not re-read). API and session steps both come back as `status` and `result`, and the loop turns either into `step_result["output"]` (`:1825-1832`) **[T]**.

**Send Back on a ticket.** A person can send a board ticket back with a note, and the next attempt's prompt carries it (`services/ticket_redo.py` `redo_block`, `:231`) **[T]**. It reads the ticket's own review fields, so it serves a ticket and not a Playbook step.

**The board card's progress.** After each step the run's card gets `step_progress = {current: len(step_results), total: total_steps}` (`:1966-1971`, `services/board_task_bridge.py:76-98`) **[T]**.

**Authoring.**
- Studio: `frontend/components/workflows/playbook-step-builder.tsx` edits a step, with `create-playbook-modal.tsx` and `frontend/hooks/use-playbook-form.ts`. `view-playbook-modal.tsx` shows a Playbook. The forms are hand-written **[T]** (file list; the forms were not re-read line by line).
- Auto: `platform_add_playbook_step` and `platform_update_playbook_step` (`modules/tools/discovery/handlers_playbooks.py:371-497`, schemas in `actions_playbook_steps.py` and `actions_playbooks.py`) **[T]**. The update tool copies a fixed list of fields: `agent_id`, `order`, `error_handling`, `output_key` (`:473`) **[T]**.

**Reading a run.** `frontend/components/workflows/playbook-step-progress.tsx` builds one row per step and takes `stepResults.find(r => r.order === i + 1)`, the first result with that order (`:108`) **[T]**.

**Bounds a run already has.** The total timeout always applies. The dollar ceiling applies only when the Playbook sets one: `_playbook_cost_ceiling_usd` returns 0, meaning unlimited, unless `execution_config` carries `cost_ceiling` (`:1164-1172`) **[T]**. Session Mode steps spend subscription quota, which the dollar ceiling does not count.

---

## 3. Goals and non-goals

### Goals

- A reviewer step's "request changes" reaches the step that did the work, with the findings, without a person copying them.
- The loop is bounded by a number every run has, not only by time or money.
- A person decides whenever the reviewer and the builder do not converge, the reviewer asks for one, or the verdict cannot be read.
- Every verdict, round and send-back is on the run's record.
- It works the same for API steps, Session Mode steps and sandboxed steps, because it reads only the step's answer.
- A Playbook with no gate is unchanged.

### Non-goals

- **A multi-way switch.** Routing a run to one of several steps on a typed value is not in this PRD (D1).
- **A visual workflow canvas.** A gate is two fields on a step.
- **A new kind of approval.** The verdict routes the run and nothing else (D2).
- **Changing Send Back on tickets, or Missions.**

---

## 4. Design

### 4.1 The gate on a step

A step may carry one optional key:

```json
"review_gate": { "send_back_to": 1, "max_loops": 2 }
```

- `send_back_to`: the order of the step that redoes the work. It must be an agent step that comes before this one.
- `max_loops`: how many times this gate may send the work back in one run. Optional; 2 when left out; a whole number from 1 to 5.

A Playbook may have more than one gate. Each gate counts its own rounds, and a count never resets within a run. That makes the number of step runs in any run finite: a gate with `max_loops` of 2 sends back at most twice, whatever any other gate does.

The defaults and the cap are named constants in the gate's module. There is no setting, no flag and no migration (D10).

### 4.2 Checked when it is saved

A Playbook with a gate that could not work is refused when it is saved, by the API and by Auto's tools alike, with a message that says which step and why. Refused:

- a gate on a `generate_document` step;
- `send_back_to` that is not a whole number, names no step, names this step or a later one, or names a `generate_document` step;
- `max_loops` that is not a whole number from 1 to 5;
- any other key inside `review_gate`;
- a gate on a step whose `error_handling` is `skip` (§4.6).

### 4.3 The verdict

The executor adds a short instruction to the end of a gate step's prompt. The Playbook's author writes the review; they do not write the format. The instruction asks the step to end its answer with one JSON object:

```json
{"verdict": "request_changes", "feedback": "What must change, point by point."}
```

`verdict` is `approve`, `request_changes` or `escalate`. Case, spaces and hyphens are forgiven (`REQUEST CHANGES` reads as `request_changes`). The verdict is the last JSON object in the answer that has a `verdict` key, inside a code fence or not.

`feedback` is what the next step is given. When the object has none, the rest of the answer is used.

Anything else is unreadable: no such object, a value outside the three, or text that is not JSON. An unreadable verdict is never an approve (D4).

The same rule serves every kind of step, because it reads only the answer (D3).

### 4.4 What each verdict does

After a gate step completes:

| Verdict | Rounds used so far | What happens |
|---|---|---|
| `approve` | any | The run carries on to the next step, or ends. |
| `request_changes` | fewer than `max_loops` | The round is counted. The run goes back to the `send_back_to` step and runs forward from there. |
| `request_changes` | `max_loops` | The run stops and asks the owner (§4.5). |
| `escalate` | any | The run stops and asks the owner. |
| unreadable | any | The run stops and asks the owner. |

**Going back.** The step named by `send_back_to` runs again with a block added to the end of its prompt: that the review sent the work back, which round this is of how many, the reviewer's feedback, and the step's own previous answer, so it revises the work it did and does not start again blind (each capped at a named length). Every step between it and the gate then runs again in order, and the gate reviews the new work.

**Reviewing again.** A gate that reviews for the second time or later is told so: its prompt carries which review this is and the changes it asked for last time, so it checks those first and does not start a fresh list each round. Their answers replace the earlier ones in the scratchpad, in `answers` and in `finished_steps`, so a later step reads the latest work (D6).

**Session Mode.** A session step that runs again files a new ticket, as any session step does, with the feedback in its prompt. The session lane is not changed (D7).

**The owner-question check.** On a gate step with a readable verdict, the verdict decides. The checks that read an answer's wording for a question to the owner are not applied to it, because a reviewer's findings read like requests. An explicit ask (the step called the ask tool) still stops the run for the owner (D12).

### 4.5 Stopping for the owner

The run stops the way a step's own question stops it today: `stop_for_owner`, with the question in the owner's Questions on the run's card. The question says what happened and carries the reviewer's last feedback:

- after the last allowed round: that the review sent the work back N times and still asks for changes;
- on `escalate`: that the review asked for a person;
- on an unreadable verdict: that the review step gave no verdict that could be read, so nothing was assumed.

Answering runs the Playbook again from step 1 with the owner's answer in every step's prompt, as it does today (D8). Where a run may not ask the owner (a website visitor's run), the run fails with the same text.

### 4.6 A gate cannot be skipped

`error_handling: skip` on a gate step would let a run walk past a review that failed to run. It is refused on save (§4.2). A Playbook saved before this change cannot have a gate, so there is nothing to convert. The executor also treats a gate step's `error_handling` as `stop` whatever is stored, so a gate that did not run always ends the run.

### 4.7 The record

Each run of a step still appends one compact result to `step_results`, so a step that ran three times has three results, in the order they ran.

- A gate step's result carries `review`: `verdict` (or `unreadable`), `feedback` (capped), `round`, `max_loops`, `sent_back_to`, and `outcome` (`continued`, `sent_back`, `asked_owner`).
- A step that ran again because of a gate carries `review_round`: which round it is.

Nothing else about the record changes. The dollar ceiling already sums `step_results`, so repeated steps are counted. Its estimate of the next step's cost divides by how many steps have run, not by the step's place in the list, so it stays right when steps repeat. The board card's `step_progress.current` is the step's place in the list, so it never passes the total.

### 4.8 Authoring and reading

**Auto.** `platform_add_playbook_step` and `platform_update_playbook_step` take `review_gate`, checked as in §4.2; passing `null` on update removes it. `platform_get_playbook` shows each step's order and its gate.

A step Auto adds has no `order`, and a run sorts a missing order as 0, so on a Playbook saved from Studio or the API (whose steps carry an `order`) it would run first wherever it was put. So when Auto adds or deletes a step on a Playbook whose steps carry an `order` and are already in run order, every step's `order` is rewritten as its place from 1. A Playbook Auto built (no `order` on any step) keeps having none, and a list the run would reorder keeps its orders as they are. A new step's `send_back_to` names the step by the order `platform_get_playbook` showed before the add, and is re-pointed to that step's order after it; existing gates follow their steps the same way, and a step a gate sends back to is not deleted until that gate changes.

**Studio (Wave 2).**
- The step builder has a "Review gate" control on every agent step after the first: on or off, which earlier step to send the work back to, and how many times.
- The Playbook view shows a gate on its step: "Sends back to step N, up to M times."
- The run view shows one row per step with its latest result, how many times it ran, and on a gate step the verdict and the feedback of each round. The progress bar never passes 100%.

---

## 5. User stories and waves

### Wave 1 — The gate runs (backend)

- **US-101 The gate is checked on save.** A Playbook with a gate that breaks a rule in §4.2 is refused by create and update, with the step and the reason. A valid gate is stored as given.
- **US-102 The verdict is read strictly.** Each of the three verdicts is read from a fenced and an unfenced object, with case and spacing forgiven. No object, a fourth value, and broken JSON are all unreadable. The last object with a `verdict` key wins.
- **US-103 Request changes goes back.** A two-step Playbook, build then review with a gate. The reviewer asks for changes once, then approves. The builder runs twice, its second prompt carries the feedback and the round, the reviewer runs twice, and the run completes. `step_results` has four results in run order.
- **US-104 The loop is bounded.** The reviewer always asks for changes. With `max_loops` of 2 the builder runs three times and the reviewer three times, then the run stops for the owner with the last feedback in the question. No fourth round starts.
- **US-105 A person decides.** `escalate` and an unreadable verdict each stop the run for the owner on the first review. Neither carries on.
- **US-106 A verdict grants nothing.** An `approve` changes no approval, grant, card state or review path. The run's card ends where a run with no gate would leave it.
- **US-107 The record.** The gate's `review` and the redone step's `review_round` are in `step_results` as §4.7 says.
- **US-108 Steps between run again.** With build, test, review, and a gate on review that sends back to build, a send-back runs build and test again before review.
- **US-109 The findings are not taken for a question.** A review whose feedback is worded as a request ("please fix…", "can you…?") with a readable verdict is routed by the verdict. A gate step that calls the ask tool still stops for the owner.
- **US-110 A gate is never skipped.** A gate step that fails ends the run, whatever `error_handling` it stores.
- **US-111 No gate, no change.** A Playbook with no gate produces the same `step_results`, card progress and ending as before.
- **US-112 Auto can set a gate.** Auto's add and update step tools store a valid gate, refuse an invalid one with the reason, and remove one on `null`. Reading a Playbook shows it.
- **US-113 The ceiling counts repeats.** With a dollar ceiling set, a run that loops stops at the ceiling.

### Wave 2 — Authoring and reading in Studio (frontend)

- **US-201 The step builder sets a gate.** On an agent step after the first: switch the gate on, pick the earlier step, set the number of times. Saved as §4.1; an existing gate loads back into the form.
- **US-202 The Playbook view shows a gate.**
- **US-203 The run view shows the loop.** One row per step with its latest result; a count when a step ran more than once; each round's verdict and feedback on a gate step. Progress never passes 100%.

### Wave 3 — Auto's own guide

- **US-301 Auto's platform skill explains the gate:** when to offer one, where to put it, the two fields, and that the reviewer needs no format instructions. This is in the skills repository and, word for word, in core's seeded copy (`orchestrator/core/seeds/platform-management-skill.md`, section 7i).

---

## 6. Changes that need the maintainer's yes

None of the kinds AGENTS.md lists: no migration, no change to sign-in, permissions or tenancy, no new dependency, no route removed, no guardrail touched.

One thing spends money: a gate makes a run repeat steps. The repeat is bounded by `max_loops` on every run, by the total timeout on every run, and by the dollar ceiling where the Playbook sets one. A Playbook gets a gate only when someone adds it.

**Decided by the maintainer on 10 Dec 2026: gates travel in Marketplace bundles.** The bundle format takes `review_gate` as an optional step key (`services/marketplace_bundles/schema.py` `STEP_KEYS`, `REVIEW_GATE_SPEC`): an object of `send_back_to`, a whole number with the bounds of a step's `order`, and optionally `max_loops`, a whole number from 1 to 5. The bundle schema stays 1. The export (`export_playbooks.py` `_step`) carries a step's gate unchanged and leaves the key out of a step that has none. The format checks only the gate's shape; the import stores the gate on its step, and the model's own check (`WorkflowTemplate.validate_steps`, which calls `review_gate_problem`) refuses a Playbook whose gate could not work, so nothing of it is written. An install that has not updated refuses a bundle whose step carries a gate (`unknown-key`) and takes every other bundle as before. Inside one install, submitting a Playbook to the Marketplace and installing it from there copy its steps whole (`services/package_installer.py` `_clone_recipe_to_workspace`, `api/workflow_recipes.py` `_clone_recipe_row` and `_submit_recipe_clone`), and the install's agent remap rewrites only a step's agent keys (`modules/tools/discovery/cascade_installer.py` `_remap_recipe_steps`, `_unpin_foreign_helpers`), so only the bundle export trimmed the key. Before a person adds a Playbook from Automatos Cloud, the install preview shows each gated step's gate, the step it sends the work back to and at most how many times (`services/marketplace_bundles/disclosure.py` `step_of`, read through `gate_of`).

---

## 7. Decisions

| # | Decision | Whose |
|---|---|---|
| D1 | This PRD is the bounded review gate. A multi-way switch is not part of it. | Owner, 10 Dec 2026 |
| D2 | A verdict routes the run and grants nothing. An automated approve never merges, never deploys and never stands in for an approval. | Owner, 10 Dec 2026 |
| D3 | The verdict is a JSON object at the end of the step's answer. No new tool: a tool would need a second build for Session Mode and sandboxed steps. | Author |
| D4 | An unreadable verdict stops for the owner. It is never read as approve. | Author |
| D5 | Rounds: 2 by default, 5 at most, counted per gate, never reset within a run. | Author |
| D6 | A send-back runs the named step and every step after it again, up to the gate. | Author |
| D7 | Each Session Mode round is a new ticket; the session lane is not changed. One continuous card across rounds was the other option. **For review.** | Author |
| D8 | Stopping for the owner reuses the existing stop and its rerun from step 1. A rerun that resumes at the sent-back step was not built. | Author |
| D9 | A gate step cannot be `skip`. | Author |
| D10 | No setting, no flag, no migration. The gate is opt-in per step. | Author |
| D11 | The executor adds the verdict instruction to the gate step's prompt. | Author |
| D12 | On a gate step a readable verdict outranks the owner-question wording checks; an explicit ask still wins. | Author |
| D13 | A step's gate travels in a Marketplace bundle, as an optional step key; the bundle schema number stays 1 (section 6). | Owner, 10 Dec 2026 |

---

## 8. How we will know it worked

Read from `RecipeExecution.step_results` on runs of Playbooks that have a gate:

- the share of `request_changes` verdicts followed by an `approve` in the same run, with no person involved;
- the share of gated runs that stopped for the owner, split by reason (rounds used up, escalate, unreadable);
- rounds per run.

The first check is a small batch of real tickets through build then review with `max_loops` of 2, counting the same three things and the reviewer's false alarms. An unreadable-verdict rate above a few percent means the instruction in §4.3 needs work.

---

## 9. Not checked

- The session lane's internals (`services/cli_ticket_lane.py`) were not re-read; §2 relies on its call site.
- Whether the Playbook report, the learning service and the agent performance counters read `step_results` in a way that repeated orders would skew. Wave 1 checked each reader. Where a reader counts steps, numbers them by place or shows one result per step, it now reads each step's latest result (`latest_per_step`, which leaves a run with no repeated step exactly as it was):
  - the step-log route and Auto's run read (`playbook_run_results` `step_output`) show the step's latest result through one helper, `result_shown`; with no repeats, the first result with that order, as before;
  - the Command Center step progress and `api/workflows.py`'s step total;
  - the Playbook report: one line per step with its tokens "across its K runs", "Steps: 2 (4 step runs)", and a summary that counts steps;
  - the budget stop's words name each completed step once, and a step that already ran "did not run again";
  - `playbook_quality_service` `_assess_completeness`, `playbook_memory_service`'s run fact and agent mapping, and both loops of `playbook_learning_service`.

  `run_verdict`'s step record keeps every run and adds a review's verdict and outcome and a redo's `review_round`, so the judge sees a send-back. Left as they are, since each run of a step is a real run: the run detail route (the whole list), the step-outcome waits, `watch_decider`, the quality service's other measures (ratios over runs), the activity totals and agent filter, and the harness metrics query. In the learning service's performance metrics, the fallback duration (when the run has no start and end times) now sums each step's latest run only.
- The frontend forms were listed, not read line by line.
- Nothing was run. Every claim about behaviour in §2 is from reading the code.
