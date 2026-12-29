# How to write a workflow file

A workflow takes one piece of work through its steps. The file is YAML. People do not read it: they read a picture that code draws from it.

```yaml
name: change-to-live          # small letters, numbers and dashes. It never changes
title: Take a change live     # what people call it
about: ${repo}#${pull}        # what one run is about, made of facts
facts: {repo: text, pull: number, urgent: yes/no}   # what a run asks for when it starts
starts: {by: hand}
steps:
  - id: tests                 # its name for other steps
    title: Wait for its tests # what people see
    check: github.pull-request
    with: {repo: "${repo}", number: "${pull}"}
    until: {fact: tests, not_in: [running]}    # ask again until this holds
    expect: {fact: tests, in: [passed]}        # and fail the run unless this does
  - id: review
    title: Review it
    after: [tests]            # the steps that come before it. With no `after` it starts at once
    agent: Reviewer
    does: Review pull request ${pull}.
    gives: {risk: {one_of: [low, high]}, notes: text}
  - id: approve
    title: Approve it
    after: [review]
    approval: [{from: [role:admin], count: 2}]
    valid_for: 1d             # how long a yes counts
  - id: merge
    title: Merge it
    after: [approve]
    check: github.merge
    with: {repo: "${repo}", number: "${pull}", commit: "${tests.commit}", into: "${tests.into}"}
```

**Kinds of value:** text, number, yes/no, time, {one_of: [a, b]}, {list_of: text}. In a rule, yes/no is true or false.

**Each step has one of:**
- `agent` + `does`: a workspace AI agent; `gives` names output fields and kinds.
- `people` + `does`: human task; `gives` is what they enter; set `changes: true` if it alters external state.
- `check` + `with`: deterministic call from the list below. Optional `until` (with `give_up_after: 4h`), `expect`, `may_fail: true` (later steps read `<id>.failed`/`<id>.error`), and `undoes: <id>`.
- `approval`: list of required lines (each from distinct people). Fields: `from`, `count`, `requester_may_approve` (`true` allows starter; `false` requires independent 4-eyes; omitting inherits workspace policy; Enterprise `ENTERPRISE_LOCK_INDEPENDENT_APPROVAL` locks independent approvers by tier), optional `sensitivity` (`standard`, `sensitive`, `production`, `destructive`), or `one_from_each: ["group:Release managers", "group:Security"]`.
  External ticket line (for checks supporting ticket approvals): `{ticket: servicenow.change, with: {number: "${ticket}"}, approved_when: {fact: approval, in: [approved]}, refused_when: {fact: approval, in: [rejected]}}` (ticket must name what changes).
  Standing rule line (only if named by the user): `{standing_rule: small-fixes}`.
  `change.signed` is signed on its own card (no prior approval); pass template `values` as `[{name: replicas, value: "6"}]`.
- `wait`: `{for: 4h}` or `{until: "${opens}", no_later_than: "${closes}"}`.
- `tell` + `says`: notify people without pausing.

**Loops:** add `for_each: "${build.files}"` (or inline list) on `agent`/`check` steps (not mutating steps), referencing `${item}` or `${item.name}`, with optional `at_once: 5`. Outputs: `<id>.answers`, `<id>.done`, `<id>.not-done`, and with `may_fail: true` `<id>.failed`/`<id>.error`.

**People:** `role:owner`, `role:admin`, `role:editor`, `role:viewer` (or higher), `person:<email>`, or `group:<exact SSO group name>` (ask if unknown).

**Branches:** add `when: {fact: review.risk, in: [high]}` (ops: `in`, `not_in`, `over`, `under`, `at_least`, `at_most`, `empty`, `{all: [...]}`, `{any: [...]}`). Unmatched steps (or steps whose entire `after` list skipped) are skipped. Rejoin branches with `after: [approve, security]`. Never reference an answer from a step that may be skipped.

**Triggers (`starts`):** `{by: hand}` (always available manually too). Automated triggers must supply `with` for all facts:
- `{by: schedule, at: "0 9 * * 1", zone: Europe/London, with: {repo: acme/shop}}`: 5-field cron (min 5m interval, `${schedule.time}`; ask for zone).
- `{by: ticket, column: review, with: {ticket: "${ticket.id}"}}`: board column (`inbox`, `assigned`, `in_progress`, `review`, `blocked`, `done`, `failed`), exposing `${ticket.id}`/`${ticket.title}`. `ticket.file` does not re-trigger; agents must not file into their own trigger column.
- `{by: webhook, with: {repo: "${body.repository.name}"}}`: signed JSON call exposing `${body.…}`.
  Saving does not enable automatic triggers; a user activates them on the workflow page and runs execute under their identity. Say so.

**Interpolation:** `${repo}` (fact), `${tests.commit}` (step output), `${about}`.

**External changes** require approval on every path after all inputs they use. Only if the user explicitly asks to skip approval, set `without_approval: true` and warn them plainly. `undoes` steps need no approval.

**Never** put a password, key, or web address in a file.
