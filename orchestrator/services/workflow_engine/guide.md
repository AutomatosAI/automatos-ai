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

**Kinds of value:** text, number, yes/no, time, json (bounded untyped payload for `transform` and `is_type` only), {one_of: [a, b]}, {list_of: text}. In a rule, yes/no is true or false.

**Each step has one of:**
- `agent` + `does`: workspace AI agent; `gives` names output fields.
- `people` + `does`: human task; `gives` is what they enter; `changes: true` if external mutation.
- `check` + `with`: deterministic call below. Optional `until` (`give_up_after: 4h`), `expect`, `may_fail: true` (outputs `<id>.failed`/`<id>.error`), `undoes: <id>`.
- `approval`: list of distinct-person requirements: `from`, `count`, `requester_may_approve` (bool; omitting inherits workspace policy; Enterprise `ENTERPRISE_LOCK_INDEPENDENT_APPROVAL` locks independence by tier), optional `sensitivity` (`standard`, `sensitive`, `production`, `destructive`), or `one_from_each: ["group:A", "group:B"]`.
  Ticket line: `{ticket: servicenow.change, with: {number: "${ticket}"}, approved_when: {fact: approval, in: [approved]}, refused_when: {fact: approval, in: [rejected]}}` (ticket must name what changes). Standing rule: `{standing_rule: small-fixes}`. `change.signed` is signed on its own card (`values`: `[{name: replicas, value: "6"}]`).
- `wait`: `{for: 4h}` or `{until: "${opens}", no_later_than: "${closes}"}`.
- `tell` + `says`: notify without pausing.
- `transform` + `sets` + `gives`: pure shaping (no AI/IO). Fns: `lower`, `upper`, `trim`, `replace`, `split`, `join`, `slice`, `length`/`len`, `concat`, `format_number`, `starts_with`, `ends_with`, `contains`, `round`, `floor`, `ceil`, `abs`, `min`, `max`, `parse_number`, `to_text`, `to_bool`, `parse_json`, `to_json`, `map`, `filter`, `sum`, `count`, `first`, `last`, `unique`, `pluck`, `sort_by`, `flatten`, `keys`, `values`, `get`, `pick`, `omit`, `merge`, `coalesce`/`default`, `if`, `is_type`, `parse_time`, `add_seconds`, `add_days`, `diff_seconds`.
- `repeat`: bounded loop (`max_attempts: 1..10`, `until:`, `on_exhausted: fail|continue`, `body: 1..15` steps; no nested `repeat`/inner `approval`). Context: `${attempt}`, `${max_attempts}`, `${previous_error}`. Gives: `attempts`, `succeeded`, `last_error` (+ `export:` with `default:` if `continue`).

**Loops:** `for_each: "${build.files}"` (or list) on read-only `agent`/`check` (`${item}`, `at_once: 5`). Gives `answers`, `done`, `not-done` (+ `failed`/`error` if `may_fail: true`).

**People:** `role:owner`, `role:admin`, `role:editor`, `role:viewer` (or higher), `person:<email>`, or `group:<exact SSO group name>` (ask if unknown).

**Branches:** `when: {fact: review.risk, in: [high]}` (ops: `in`, `not_in`, `eq`, `neq`, `over`, `under`, `at_least`, `at_most`, `empty`, `contains`, `not_contains`, `starts_with`, `ends_with`, `matches`, `is_type`, `{all}`, `{any}`). `matches`: linear regex (<=64 chars, no backrefs/lookarounds, <=512-char input). Unmatched steps skip; rejoin via `after: [a, b]`. Never reference a step that may skip.

**Triggers (`starts`):** `{by: hand}` (always available manually too). Automated triggers must supply `with` for all facts:
- `{by: schedule, at: "0 9 * * 1", zone: Europe/London, with: {repo: acme/shop}}`: 5-field cron (min 5m interval, `${schedule.time}`; ask for zone).
- `{by: ticket, column: review, with: {ticket: "${ticket.id}"}}`: board column (`inbox`, `assigned`, `in_progress`, `review`, `blocked`, `done`, `failed`), exposing `${ticket.id}`/`${ticket.title}`. `ticket.file` does not re-trigger; agents must not file into their own trigger column.
- `{by: webhook, with: {repo: "${body.repository.name}"}}`: signed JSON (`${body.…}`).
  Saving never enables triggers; users activate them on the workflow page and runs execute under their identity. Say so.

**Interpolation:** `${repo}` (fact), `${tests.commit}` (step output), `${about}`.

**External changes** require approval on every path after all inputs they use. Only if the user explicitly asks to skip approval, set `without_approval: true` and warn them plainly. `undoes` steps need no approval.

**Never** put a password, key, or web address in a file.
