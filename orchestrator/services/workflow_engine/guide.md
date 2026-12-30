# Writing a workflow file

Workflows are YAML. People view a drawn picture, not the raw file.

```yaml
name: change-to-live          # lowercase, digits, dashes (immutable)
title: Take a change live
about: ${repo}#${pull}        # run label from facts
facts: {repo: text, pull: number, urgent: yes/no}
starts: {by: hand}
steps:
  - id: tests
    title: Wait for tests
    check: github.pull-request
    with: {repo: "${repo}", number: "${pull}"}
    until: {fact: tests, not_in: [running]}
    expect: {fact: tests, in: [passed]}
  - id: review
    title: Review it
    after: [tests]
    agent: Reviewer
    does: Review pull request ${pull}.
    gives: {risk: {one_of: [low, high]}, notes: text}
  - id: approve
    title: Approve it
    after: [review]
    approval: [{from: [role:admin], count: 2}]
    valid_for: 1d
  - id: merge
    title: Merge it
    after: [approve]
    check: github.merge
    with: {repo: "${repo}", number: "${pull}", commit: "${tests.commit}", into: "${tests.into}"}
```

**Kinds:** `text`, `number`, `yes/no` (`true`/`false` in rules), `time`, `json` (bounded payload for `transform`/`is_type` only), `{one_of: [a, b]}`, `{list_of: text}`.

**Step types (exactly one per step):**
- `agent` + `does` (+ `gives`).
- `people` + `does` (+ `gives`, `changes: true` for external mutation).
- `check` + `with`: call below. Optional `until` (`give_up_after: 4h`), `expect`, `may_fail: true` (`failed`/`error`), `undoes: <id>`. Composio checks (`composio.<app>.<action>`) accept optional `account:` alias and `gives:` (plus `result: json`).
- `approval`: `from`, `count`, `requester_may_approve` (inherits workspace policy; Enterprise locks independence), `sensitivity` (`standard|sensitive|production|destructive`), `one_from_each`, `{ticket: ..., approved_when: ..., refused_when: ...}`, `{standing_rule: <name>}`. `change.signed` is signed directly.
- `wait`: `{for: 4h}` or `{until: "${opens}", no_later_than: "${closes}"}`.
- `wait_for_signal`: `{source: composio|connector|webhook_signal, event: <type>, correlation_key: "${id}", timeout: 72h, on_timeout: fail|continue}` (`gives` need `{kind, default}` for `continue`).
- `tell` + `says`: non-blocking notice.
- `transform` + `sets` + `gives`: pure shaping (no AI/IO) — string, math, collection, object, time, and coercion functions (`lower`, `upper`, `concat`, `format_number`, `parse_number`, `map`, `filter`, `sum`, `count`, `pluck`, `coalesce`, `if`, `is_type`, etc.).
- `repeat`: bounded loop (`max_attempts: 1..10`, `until:`, `on_exhausted: fail|continue`, `body: 1..15` steps, no nested `repeat`/inner `approval`). Context: `${attempt}`, `${max_attempts}`, `${previous_error}`. Gives: `attempts`, `succeeded`, `last_error` (+ `export`).

**Other:** `for_each` on read-only `agent`/`check` (`${item}`, `at_once: 5`). **People:** `role:owner|admin|editor|viewer`, `person:<email>`, `group:<name>`. **Branches:** `when:` (`in`, `not_in`, `eq`, `neq`, `over`, `under`, `at_least`, `at_most`, `empty`, `contains`, `not_contains`, `starts_with`, `ends_with`, `matches`, `is_type`, `all`, `any`); never reference a step that may skip.

**Triggers (`starts`):** `{by: hand}` (always available). Others require `with` for all facts:
- `{by: schedule, at: "0 9 * * 1", zone: Europe/London, with: {...}}` (5-field cron, min 5m, `${schedule.time}`).
- `{by: ticket, column: review, with: {...}}` (`${ticket.id}`, `${ticket.title}`; no self-retrigger).
- `{by: webhook, profile: standard_webhooks|shopify_hmac|github_hmac|stripe_v1|bearer_secret|ddef_hmac, with: {...}}` (optional `redact_fields`).
- `{by: event, connection: <app>, event: <slug>, filter: ..., with: {...}}` (Local/SaaS).
- `{by: alert, severity: [critical, high], alertname: [...], with: {...}}` (`${alert.labels.*}`).
Saving never activates triggers; people turn them on and runs execute under their identity.

**Rules:** External changes require approval on every path unless the user explicitly requests `without_approval: true`. Never put secrets or URLs in a file.
