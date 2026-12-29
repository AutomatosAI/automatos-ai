# PRD-324: Workflow Engine Primitives & Managed SaaS Webhooks / Event Bridge

**Status:** Approved (Waves 1–3 grounded in passing engineering spikes `EXP-061`–`EXP-065`, `met: yes`; §9 sign-off decisions locked 29 Dec 2026). Serves `IDEA-073` and `IDEA-074`.
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** Core workflow engine primitives (`PRD-320` extension) + managed multi-vendor SaaS webhooks & unified event bridge.
**Repo:** `automatos-ai`
**Builds on:** PRD-276 (Postgres durable job queue), PRD-277 (Edition capabilities), PRD-293 (Webhook secret rotation & step-up), PRD-295 (Native connectors & Enterprise webhook boundary), PRD-299 (Route/action/CLI parity), PRD-309 (Vault-Ref credentials), PRD-313 (Audit trail), PRD-316 (Signed approvals), PRD-320 (Workflow Engine), PRD-321 (PDLC), PRD-322 (Unified Connection Manifest), Tracks A–D (`#2203`–`#2206`)

---

## 1. The problem & capability audit (`origin/main`)

`PRD-320` already provides Automatos's strongest governance differentiator over general automation platforms: static approval-on-every-path verification (`format/graph.py`), typed `facts` and step `gives` (`format/kinds.py`), pre-mutation state re-verification (`again.py`), 3-layer configurable approval independence (`approval_independence.py`), human-only activation (`by_itself.py`), and signed per-workflow webhooks (`POST /api/workflow-calls/{start_id}`).

However, a direct codebase audit of `origin/main` paired with five validation spikes (`EXP-061`–`EXP-065`) exposed concrete execution and ingress gaps that block real-world commerce, operations, and multi-attempt engineering workflows:

| Capability | Current state on `origin/main` | Concrete gap proven by audit & spikes |
| --- | --- | --- |
| **Triggers (`starts:`)** | 4 modes (`format/starting.py`): `hand`, `schedule` (5-field cron + IANA timezone, `>= 5m`), `ticket` (board column with loop guard), and `webhook` (Standard Webhooks HMAC). | No `by: event` (connected SaaS apps / native connectors) or `by: alert` (infrastructure alerts). `composio_trigger_events.py` only inspects legacy `WorkflowTemplate`; `connector_signals.py` only files `BoardTask` rows; `core/monitoring/automatos_alerts.py` deduplicates globally via `UNIQUE(fingerprint, starts_at)` without `workspace_id`. |
| **Webhook verification (`calls_in.py`)** | `POST /api/workflow-calls/{start_id}` verifies only Standard Webhooks (`webhook-id`, `webhook-timestamp`, `webhook-signature`), base64-decodes `whsec_` unconditionally, caps bodies at `256 KiB`, locks `WorkflowStart` with `FOR UPDATE` *before* HMAC verification, and returns `503` when an edition forbids autonomous triggers. | Real SaaS senders (Shopify `X-Shopify-Hmac-Sha256`, Stripe `Stripe-Signature`, GitHub `X-Hub-Signature-256`, Alertmanager Bearer) cannot connect without a custom proxy. Real 100-item Shopify orders (`363–545 KB`) hit `413 Payload Too Large`. Pre-auth `FOR UPDATE` creates an unauthenticated lock-contention DoS vector, and `503` causes infinite vendor retries on Enterprise installs. No delivery audit log, test ping, secret grace-window rotation, or admin dead-letter replay exists. |
| **Transformations** | `format/values.py` supports `${path}` substitution only. | No pure deterministic `transform` step — reshaping webhook JSON, computing order totals, filtering line items, or normalizing alert labels forces an LLM `agent` turn (non-deterministic, slower, burns tokens). |
| **Branching (`when:`)** | `format/rules.py` supports `in`, `not_in`, `over`, `under`, `at_least`, `at_most`, `empty` with `all` / `any`. | No `eq`/`neq`, `contains`, `not_contains`, `starts_with`, `ends_with`, `matches` (ReDoS-safe regex), or `is_type` operators. |
| **Loops & Retries** | `format/graph.py` strictly forbids all cycles (`CycleError`). `for_each` fans out read-only steps; `until:` polls a single `check`. | No bounded retry-with-feedback loop (e.g., agent writes fix → `app.check` fails → feed failure back to agent up to `N` attempts). `moving.py` hardcodes `COPY = "."` exclusively for `for_each`, `again.py` assumes flat step IDs, and `graph.changes()` does not recurse into nested step containers. |
| **Mid-flow Signals** | `wait` supports fixed timers and maintenance windows only; webhooks can only *start* runs. | Workflows cannot pause mid-flight for a correlated external callback (e.g., dispatch order → wait for `shipment_dispatched` matching `order_id` → notify customer). Naive `SKIP LOCKED` waiter lookup loses wakeups deterministically when a callback arrives concurrently with entering the wait state (`40/40` lost in `EXP-064`). |
| **Deterministic App Actions** | Built-in `github.*`/`pdlc.*`/`app.*`/`ticket.*`/`change.signed` checks + admin-installed OpenAPI Partner Packs (`checks/packs.py`). | Connected Composio actions cannot run as deterministic `check` steps — calling Shopify, Gmail, or Jira deterministically still requires an LLM `agent` wrapper, and Composio `readOnlyHint` alone is unsafe for classifying mutations (`EXP-065` caught 3 state-mutating actions with `readOnlyHint=true` and 2 untagged mutating actions). |

---

## 2. What people get

Builders, SMB commerce operators, and platform engineers author end-to-end **deterministic + agentic + governed** workflows natively in `PRD-320`:

1. **Zero-LLM data shaping (`transform`) & expressive branching (`when:`):** Reshape real Shopify/Stripe/GitHub/Alert payloads, compute totals, filter arrays, coerce types, and route on substring/prefix/regex/type rules with compile-time static type checking and `<10 ms` bounded evaluation.
2. **Bounded agent-fix & chase loops (`repeat`):** Run `max_attempts: 1..10` retry-with-feedback loops (e.g., agent patch → `app.check` → feed `${previous_error}` into attempt 2) while keeping the outer workflow a verifiable DAG, preserving crash/resume replay in Postgres, and enforcing approval-on-every-path + `again.py` re-reads on every mutating attempt.
3. **Direct third-party SaaS webhooks (`POST /api/workflow-calls/{start_id}`):** Point Shopify, Stripe, GitHub, Alertmanager, or Standard Webhooks senders directly at a workflow's URL using pluggable signature profiles, a `1 MB` payload cap, zero-downtime secret rotation, per-workspace rate limits, redacted delivery history, dry-run test pings, and 1-click admin dead-letter replay.
4. **Zero-copy-paste Event-to-Workflow bridge & mid-flow callbacks (`by: event`, `by: alert`, `wait_for_signal`):** Subscribe workflows declaratively to already-connected apps and alerts, or pause mid-run waiting for a correlated external signal with race-free early-arrival buffering and timeout escalation.
5. **Deterministic Composio actions (`composio.<app>.<action>`):** Invoke connected SaaS app actions directly as typed `check` steps bound to Track D (`read_only` / `write_approved`) account aliases with fail-closed mutability classification — zero LLM cost, full static approval enforcement.

---

## 3. Evidence from engineering spikes (`EXP-061`–`EXP-065`)

All five validation spikes passed (`met: yes`) against `origin/main` and real PostgreSQL 16:

- **`EXP-061` (17/17 pytest passed, 0.64 s):** Proved a pure-stdlib deterministic `transform` grammar + extended `when:` operators across 5 commerce/ops scenarios (Shopify order totals & line-item filter, customer receipt summary, SKU prefix routing, Prometheus alert label normalization, PR changed-files path filter) with **0 LLM calls** and **9/9 compile-time static type rejections**. Adversarial fuzzing passed well under the `10 ms` budget: catastrophic ReDoS patterns `(a+)+$` / `([a-zA-Z]+)*$` rejected in **0.003–0.005 ms**; ambiguous 511-char Thompson NFA `(a|aa)+b` completed in **1.105 ms**; 50-level nested JSON rejected in **0.026 ms**; 10k-element list rejected in **0.065 ms**. Studio canvas audit confirmed `picture/place.py` lays out `transform` automatically with only 3 closed-union additions (`CardKind`, `map-card.tsx`, `spec.KINDS`) + `Say.lines()`.
- **`EXP-062` (5/5 real-Postgres tests passed):** Proved bounded `repeat` across (1) 3-attempt `fail -> fail -> pass` with `${attempt}`/`${previous_error}`, (2) `max_attempts` exhaustion, (3) mid-loop crash/resume directly at the next unfinished inner step with zero replay of completed steps, (4) static refusal of unapproved mutating steps inside/after `repeat` and nested `repeat` (depth > 1), and (5) live `again.look()` blocking mutation when CI status flipped `passed -> failed`. Surfaced 3 concrete `PRD-320` engine catches baked directly into Wave 1 (`moving.py` `.` separator collision, `again.py` attempt-ID unwrap, recursive `graph.changes()`).
- **`EXP-063` (15/15 real-Postgres tests passed):** Verified all 5 signature profiles (`standard_webhooks`, `shopify_hmac`, `github_hmac`, `stripe_v1`, `bearer_secret`) with uniform `401` anti-enumeration and 10x concurrent Shopify burst dedup (**avg 5.3 ms**, 1 run + 9 idempotent `200`s). Measured real Shopify `orders/create` payload sizes: 5 items (`22.5 KB`), 25 items (`94.2 KB`), 100 items / 5 metafields (**`363.3 KB` → `413` at 256 KiB cap**, `202` at 1 MB in `0.95 ms`), 100 items / 10 metafields (**`532.6 KB` → `202` at 1 MB** in `1.36 ms`). Surfaced 4 security/correctness catches baked into Wave 2: pre-auth `FOR UPDATE` lock DoS, unconditional `whsec_` base64 decode crash, `503` vs `403` on Enterprise refusal, and sibling drift in `composio_webhook_signature.py` (missing V3 timestamp drift check) & `webhook_signatures.py` (`hmac.compare_digest` on `str`).
- **`EXP-064` (6/6 real-Postgres concurrency tests passed):** Verified normalized `WorkflowEvent` adapters across Composio V3, native Connector `automatos-signal/v1`, and Prometheus/Alertmanager alerts; 10x concurrent duplicate burst → 1 outbox row, 1 started run (**avg 2.4 ms**); 5 concurrent `SKIP LOCKED` drainers over 20 events → 20/20 started once; strict two-workspace isolation (0 cross-tenant leaks on identical `delivery_id`/`correlation_key`); Enterprise `allows_autonomous_webhook_triggers=False` fail-closed. Uncovered a critical concurrency bug: naive `FOR UPDATE SKIP LOCKED` on `wait_for_signal` caused **40/40 deterministic lost wakeups** under `Barrier(2)` concurrent arrival; acquiring **`pg_advisory_xact_lock`** keyed by `(workspace_id, event_type, correlation_key)` on both dispatch and wait-entry reduced lost wakeups to **0/20**.
- **`EXP-065` (2,045 live cached actions audited across GitHub/Gmail/Jira/Shopify + 8/8 real PRD-320 pytest passed):** Fail-closed read-verb allowlist classifier achieved **0% false negatives (0/956 read-only)** verified by stratified random sample, full Gmail read-only audit, and full 956-row verb scan. Caught 3 state-mutating actions carrying `readOnlyHint=true` (`SHOPIFY_BULK_QUERY_OPERATION`, `SHOPIFY_RUN_BULK_OPERATION_QUERY`, `GITHUB_DEPENDENCY_GRAPH_GENERATE_SBOM_REPORT`), 2 untagged mutating Shopify actions, 15 read actions requesting write-level OAuth scopes (proving dispatch-time classifier enforcement is mandatory on Track D `read_only` aliases), and `category` being 100% NULL globally.

---

## 4. Concrete YAML / DSL Contract

All additions preserve 100% backward compatibility with existing `PRD-320` workflows. Every new field is validated strictly at parse/save time (`422 BadWorkflow` with exact line numbers); unknown fields are rejected (`format/spec.py`).

### 4.1 Triggers (`starts:`)

`starts:` retains `hand`, `schedule` (5-field cron + IANA timezone, `>= 5m` minimum interval), and `ticket`, and extends `webhook` plus adds `event` and `alert`:

```yaml
# 1. Manual trigger (unchanged — every workflow can also be started by hand)
starts:
  by: hand

# 2. Scheduled cron trigger (unchanged)
starts:
  by: schedule
  at: "0 9 * * 1-5"
  zone: Europe/London
  with:
    run_time: "${schedule.time}"

# 3. Managed SaaS webhook trigger (extended with pluggable signature profile)
starts:
  by: webhook
  profile: shopify_hmac          # standard_webhooks (default) | shopify_hmac | github_hmac | stripe_v1 | bearer_secret
  redact_fields:                 # optional dot-paths scrubbed from delivery audit logs
    - customer.email
    - shipping_address
  with:
    order_id: "${body.id}"
    currency: "${body.currency}"
    order: "${body}"             # declared as kind `json` (bounded untyped payload) for downstream `transform` shaping

# 4. Unified connected-app event trigger (Wave 3 — Local & SaaS only)
starts:
  by: event
  connection: shopify            # connected app slug or native connector provider (github | slack | shopify | ...)
  event: orders/create           # vendor event type or Composio trigger slug
  filter:                        # optional standard when: rule evaluated against ${event.*} before starting a run
    fact: event.financial_status
    in: ["paid", "authorized"]
  with:
    order_id: "${event.id}"
    total_text: "${event.total_price}"

# 5. Infrastructure alert trigger (Wave 3 — Local & SaaS; Enterprise opt-in via ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED)
starts:
  by: alert
  severity: [critical, high]     # allowlisted: critical | high | warning | info
  alertname: ["HighErrorRate", "PodCrashLooping"]  # optional exact list; omit to match all alerts at severity
  with:
    service: "${alert.labels.service}"
    summary: "${alert.annotations.summary}"
    fingerprint: "${alert.fingerprint}"
```

**Typed input/output contract & bounded `json` kind:** Every `starts.with` key must correspond to a declared entry in top-level `facts:`. Because real-world SaaS webhooks and alerts contain optional or `null` fields (e.g., a Shopify line item with `sku: null`, or dynamic Prometheus `labels`), `format/kinds.py` adds a strictly bounded `json` kind (depth `<= 24`, serialized size `<= 1 MB` at ingress / `<= 256 KiB` at step output). A `json` fact may be passed into `transform` (which extracts, coalesces, and coerces it into strictly typed non-null `gives:` outputs) and `when: {is_type: ...}`, while governed downstream `check`, `approval`, `wait`, and `tell` inputs continue to require strictly typed non-`json` kinds (`text`, `number`, `yes/no`, `time`, `one_of`, `list_of`, structs). Before persisting mapped facts onto `WorkflowRun.facts`, `redact_fields` and `secret_scrubber` scrub sensitive paths on stored webhook `json` facts as well as on `workflow_webhook_deliveries`. Runtime mapping validates every mapped fact through `format/kinds.fit()` before creating a `WorkflowRun`; type mismatches fail cleanly with `422` (for webhooks) and record a redacted `rejected_payload` receipt in `workflow_webhook_deliveries` so admins can inspect and replay after fixing the workflow.

### 4.2 Pure Deterministic Transformations (`transform`)

A `transform` step performs side-effect-free JSON shaping, arithmetic, list filtering/aggregation, string formatting, date arithmetic, and strict type coercion with **zero LLM calls** and **zero external I/O** (`changes() == False`):

```yaml
steps:
  - id: shape-order
    title: Compute order totals and extract fulfilment items
    transform:
      sets:
        subtotal: "sum(map(order.line_items, item => parse_number(item.price) * item.quantity))"
        tax_total: "round(parse_number(order.total_tax), 2)"
        grand_total: "round(sum(map(order.line_items, item => parse_number(item.price) * item.quantity)) + parse_number(order.total_tax), 2)"
        physical_skus: "pluck(filter(order.line_items, item => item.requires_shipping == true), 'sku')"
        item_count: "count(order.line_items)"
        is_high_value: "parse_number(order.total_price) >= 500"
        receipt_line: "concat('Order #', to_text(order.order_number), ' — ', upper(order.currency), ' ', format_number(parse_number(order.total_price), 2))"
    gives:
      subtotal: number
      tax_total: number
      grand_total: number
      physical_skus: {list_of: text}
      item_count: number
      is_high_value: yes/no
      receipt_line: text
```

**Grammar & sandbox invariants (pure stdlib recursive-descent parser in `format/transform.py` — NEVER `eval()`, `exec()`, `compile()`, or Python `getattr`):**
- **Literals:** single/double-quoted strings, finite numbers (`int`/`float`, rejecting `NaN`/`Inf`), booleans (`true`/`false`), list literals `[...]`, object literals `{k: v}`.
- **Safe path resolution:** strict `Mapping` key lookup only (dotted identifiers such as `order.line_items`, `shape-order.subtotal`, `item.sku` and bounded non-negative integer indexing `items[0]` — NEVER `getattr`). Any segment starting with `_` is statically rejected.
- **Operators:** `+`, `-`, `*`, `/` (float division; division by zero raises deterministic `TransformError`), `%`, `==`, `!=`, `<`, `<=`, `>`, `>=`, `and`, `or`, `not`, plus ternary `if(cond, a, b)`.
- **Allowlisted pure functions:**
  - *Strings:* `lower`, `upper`, `trim`, `split`, `join`, `replace`, `slice`, `length`, `concat`, `format_number` (`decimals` clamped strictly to `0..20`), `starts_with`, `ends_with`, `contains`.
  - *Numbers & explicit coercion:* `round`, `floor`, `ceil`, `abs`, `min`, `max`, `parse_number` (strict finite decimal parsing), `to_text`, `to_bool`.
  - *Collections:* `map(xs, item => expr)`, `filter(xs, item => pred)`, `sum(xs)`, `count(xs)`, `first(xs)`, `last(xs)`, `unique(xs)`, `pluck(xs, 'key')`, `sort_by(xs, 'key')`, `flatten(xs)`.
  - *Time (timezone-aware ISO-8601 per `kinds.as_time`):* `parse_time`, `add_seconds`, `add_days`, `diff_seconds`.
  - *Objects & guards:* `get(obj, 'key', default)`, `pick(obj, ['k1', 'k2'])`, `merge(obj1, obj2)`, `coalesce(a, b, ...)`, `is_type(v, 'text'|'number'|'yes/no'|'time'|'list'|'object')`.
- **Static type checking:** At compile time, every `sets.<k>` expression is type-inferred against upstream `facts` and `gives` (`format/kinds.py`). If `not kinds.accepts(gives[k], inferred_kind)` (e.g., `add` of `text` and `number`, `filter` on non-list, mismatched `if` branch types, `parse_number` on `number`), `parse()` raises `BadWorkflow` (`422`) with the exact YAML line number before the workflow can be saved.
- **Hard DoS bounds (enforced on EVERY intermediate evaluator operation as well as final outputs):**

| Limit | Cap | Failure mode |
| --- | --- | --- |
| Expression length | `2,048` chars | Compile-time `BadWorkflow` (`422`) |
| AST nodes / nesting depth | `256` nodes / depth `16` | Compile-time `BadWorkflow` (`422`) |
| Input payload JSON depth | `24` levels | Runtime `StepFailed` (or `may_fail` capture) |
| Intermediate & output string length (incl. `concat`, `replace`, `join`) | `64 KiB` | Runtime `StepFailed` |
| Intermediate & output list length across ALL list producers (`split`, `flatten`, `pluck`, literals, `map`/`filter`/`sum`/`sort_by`/`unique`) | `1,000` elements | Runtime `StepFailed` |
| Intermediate & output object key count (incl. `merge`, literals) | `1,000` keys | Runtime `StepFailed` |
| `format_number` decimal places | `0..20` (clamped / rejected outside range) | Compile-time or runtime `StepFailed` |
| AST evaluation operations per step | `10,000` ops (deterministic step counter) | Runtime `StepFailed` (`<10 ms` guaranteed) |
| Total step `gives` serialized JSON size | `256 KiB` total | Runtime `StepFailed` |

### 4.3 Extended Logic Branching (`when:`)

`format/rules.py` extends `COMPARE` while preserving every existing rule and `all` / `any` combinator:

| Operator | Allowed fact kinds | Semantics |
| --- | --- | --- |
| `eq` / `neq` | Any primitive (`text`, `number`, `yes/no`, `time`, `one_of`) | Strict typed equality (`True != 1`, numeric `1 == 1.0`). |
| `in` / `not_in` | Existing (`text`, `number`, `yes/no`, `time`, `one_of`) | Exact typed membership against non-empty list. |
| `over` / `under` / `at_least` / `at_most` | Existing (`number`, `time`) | Strict ordering (timezone-aware for `time`). |
| `empty` | Existing (`list_of`) | `len(x) == 0 is value`. |
| `contains` / `not_contains` | `text` (substring) or `list_of` (typed element) | Substring check on `text`; typed element membership on `list_of`. |
| `starts_with` / `ends_with` | `text` (or `one_of` strings) | Exact prefix/suffix check. |
| `matches` | `text` (or `one_of` strings) | Linear-time **Thompson NFA** regex engine (zero backtracking `re`). Pattern `<= 64` chars, compiled NFA `<= 128` states, no backreferences/lookarounds (rejected at save time). Runtime inputs `> 512` chars fail closed with `StepFailed` so attackers cannot pad past the cap to bypass a guard. |
| `is_type` | Any fact | Runtime kind check against `text \| number \| yes/no \| time \| list \| object`. |

Multi-branch routing uses mutually explicit `when:` guards on sibling DAG nodes (verified by `POST /api/workflow-definitions/path` "what-if" simulator) so every branch remains statically analyzable for `Graph.approved()`.

### 4.4 Bounded Loops (`repeat`)

`repeat` provides structured, statically bounded retry-with-feedback iteration while preserving the outer workflow as an acyclic DAG (`TopologicalSorter`):

```yaml
steps:
  - id: fix-and-verify
    title: Fix failing checks (up to 3 attempts)
    after: [triage-failure]
    repeat:
      max_attempts: 3                  # REQUIRED: integer strictly in 1..10
      until:                           # OPTIONAL: evaluated after inner body succeeds; exits early when True
        fact: run-tests.passed
        eq: true
      on_exhausted: continue           # fail (default) | continue (exposes succeeded: false for downstream routing)
      body:                            # 1..15 acyclic inner steps (no nested repeat, no inner approval)
        - id: draft-patch
          title: Draft code fix
          agent: engineer
          does: |
            Attempt ${attempt} of ${max_attempts}.
            Previous failure: ${previous_error}
            Inspect the failing test and propose a minimal patch.
          gives:
            summary: text
            commit_sha: text
        - id: run-tests
          title: Verify patch in sandbox
          after: [draft-patch]
          check: app.check
          with:
            app: "${app_name}"
            commit: "${draft-patch.commit_sha}"
    gives:                             # built-in guaranteed outputs; optional `export:` promotes fields on success
      attempts: number
      succeeded: yes/no
      last_error: text
```

**Static & runtime invariants (incorporating all 3 `EXP-062` catches):**
1. **Statically bounded & acyclic:** `max_attempts` must be an integer in `1..10`; `body` must contain `1..15` steps forming a valid inner DAG; nested `repeat` (depth `> 1`) is rejected at parse time (`422 BadWorkflow`).
2. **Statically typed attempt context & retry semantics:** Every inner step receives `${attempt}` (`number`, 1-indexed), `${max_attempts}` (`number`), and `${previous_error}` (`text`, guaranteed `""` on attempt 1). If an inner step (without `may_fail: true`) fails during an attempt, that attempt ends as failed, its error becomes `${previous_error}` for the next attempt, and `until:` is skipped for that attempt. When all non-skipped inner steps complete, `until:` (if present) is evaluated against the attempt's `gives`: if `until:` holds (or no `until:` is set), `repeat` finishes with `succeeded: true`; if `until:` does not hold, `${previous_error}` is set to `"; ".join(rules.seen(until, ...))` and the next attempt begins up to `max_attempts`. On exhaustion, `on_exhausted: fail` (default) fails the `repeat` step (respecting outer `may_fail`), whereas `on_exhausted: continue` completes with `{attempts, succeeded: false, last_error}`. Optional `export:` fields promoted from inner steps require `on_exhausted: fail` (guaranteeing non-null typed outputs downstream) or explicit typed `default` values when `on_exhausted: continue`.
3. **Distinct journal key separator & flat-step unwrapping across the engine (`EXP-062` catch #1):** Inner attempt records use `ATTEMPT = "@"` (`<repeat_id>@<attempt>:<inner_id>`), completely separate from `for_each`'s `COPY = "."`, eliminating `Moving.step()` `KeyError: 'items'` collisions. `format/meaning.py` statically rejects inner step ID collisions with `facts`, `RESERVED`, and outer step IDs. `start.py` (`_agents` / `_agents_at_once`) pins `repeat.body` inner agent assignments at run start, and `agents.py`, `moving.py` (scoping `facts()` strictly to the current attempt's inner outputs plus `${attempt}`, `${max_attempts}`, `${previous_error}`), `outside.settle()`, `changed.listed()`, `ends.end()`, and `views._Run` all unwrap `ATTEMPT = "@"` cleanly.
4. **Recursive mutation, approval & Track A Enterprise sensitivity enforcement (`EXP-062` catch #3):** `format/graph.py:changes()`, `Moving.changes()`, `format/meaning.py:_approved_first()`, and Track A `approval_independence.py` (`_covered_steps`, `_step_own_tier`, `classify_step_sensitivity`) MUST recurse into `step["repeat"]["body"]`. If *any* inner step is mutating (`changes == True` or `sandbox.write == True`) or sensitive/production, the outer `repeat` inherits its highest mutation & sensitivity tier: `Graph.approved()` requires an unconditional `approval` step on every path *before* `repeat`, Enterprise Layer 1 lock (`ENTERPRISE_LOCK_INDEPENDENT_APPROVAL`) enforces 4-eyes independence on that upstream approval, and `confirm.changes_outside()` requires version confirmation on edit. Inner `approval` steps are statically forbidden in v1 (avoiding ambiguous grant reuse across attempts).
5. **Pre-mutation `again.py` re-verification (`EXP-062` catch #2):** `again._sources()` and `again._judge()` unwrap `<repeat_id>@<attempt>:<inner_id>` to its outer `<repeat_id>` DAG node before querying `graph.before()`, ensuring external reads and maintenance windows are re-checked before *every* mutating inner attempt.
6. **Crash/resume & FinOps budget guard:** Each inner step commits independently to `WorkflowRun.record`; restarting mid-attempt resumes at the exact next unfinished inner step with zero replay of finished attempts/steps. If an inner `agent` step hits workspace FinOps `limit_reached`, `pause_at_limit` pauses the run cleanly at the current attempt.

### 4.5 Mid-Flow External Signal Wait (`wait_for_signal`)

```yaml
steps:
  - id: wait-shipment
    title: Wait for warehouse shipment callback
    after: [dispatch-to-factory]
    wait_for_signal:
      source: webhook_signal          # composio | connector | webhook_signal
      event: shipment_dispatched      # exact event_type to match
      correlation_key: "${shape-order.order_id}"  # string (1..200 chars), workspace-scoped
      timeout: 72h                    # bounded duration: 1m..30d
      on_timeout: continue            # fail (default) | continue (sets timed_out: true)
    gives:
      timed_out: yes/no
      tracking_number: {kind: text, default: ""}   # typed default REQUIRED when on_timeout: continue
      carrier: {kind: text, default: ""}
```

**Static soundness & runtime validation for `wait_for_signal`:** Because `format/kinds.py` has no `null` value, `on_timeout: continue` is statically rejected (`422 BadWorkflow`) whenever any custom `gives` field lacks an explicit typed `default:` value (`on_timeout: fail` requires no defaults). At runtime, if the evaluated `correlation_key` is empty, non-string, `> 200` characters, or contains ASCII control characters, the step fails closed (`StepFailed`) rather than registering a wild or malformed waiter.

### 4.6 Governed Actions Contract

Automatos intentionally provides **four governed action lanes** and **forbids raw arbitrary-URL outbound HTTP steps** (`http.post` with arbitrary YAML URLs) to prevent SSRF and credential exfiltration:

| Action lane | YAML syntax | Governance & SSRF boundary |
| --- | --- | --- |
| **1. Built-in Platform / PDLC Checks** | `check: github.* \| pdlc.* \| app.* \| ticket.* \| change.signed` | Typed `CheckSpec`, pinned endpoints, `again.py` re-reads, static approval enforcement. |
| **2. Admin-Pinned HTTP / Webhook Outbound** | `check: <partner-pack>.<operation>` (`checks/packs.py`) | Admin-installed OpenAPI Partner Pack with host pinning, DNS-pinned outbound client, `REDIRECT_REFUSED`, response size caps, per-pack credentials, rate/concurrency limits, and `PRD-313` audit rows. |
| **3. Deterministic Composio App Actions *(new in Wave 3)*** | `check: composio.<app>.<action_slug>` + optional `account: <alias>` | Zero-LLM direct execution; `calls_composio` edition gate; fail-closed mutability classifier (`0%` false negatives in `EXP-065`); Track D `scope_tier` enforcement at compile time and dispatch time; static approval required on every mutating/untagged action. |
| **4. Agent Turns, Human Tasks & Notifications** | `agent: <role>`, `people: <group>`, `tell: <destination>` | Typed `gives`, Rule 10 untrusted data fencing, Track A approval independence, workspace FinOps budgets. |

Example deterministic Composio step with Track D alias binding:

```yaml
  - id: send-receipt
    title: Email order receipt to customer
    after: [approve-fulfilment]
    check: composio.gmail.gmail_send_email
    account: ops-sender               # Track D alias (must have scope_tier: write_approved)
    with:
      recipient_email: "${order.customer_email}"
      subject: "Receipt for ${shape-order.receipt_line}"
      body: "${shape-order.receipt_line}"
```

---

## 5. Managed SaaS Webhooks & Unified Event Bridge (`IDEA-074`)

### 5.1 Pluggable Signature Profiles on `POST /api/workflow-calls/{start_id}`

Each activated `WorkflowStart` (`sort == "webhook"`) stores its `signature_profile` (default `"standard_webhooks"`). All verification runs **before** acquiring any DB row lock and uses constant-time comparison over UTF-8 bytes:

| Profile | Verification header(s) | Signing algorithm | Idempotency key | Timestamp replay window |
| --- | --- | --- | --- | --- |
| `standard_webhooks` *(default)* | `webhook-id`, `webhook-timestamp`, `webhook-signature` (`v1,<b64>`) | HMAC-SHA256 over `<id>.<ts>.<body>` with base64-decoded `whsec_` key | `webhook-id` | `±300 s` |
| `shopify_hmac` | `X-Shopify-Hmac-Sha256` (base64) | HMAC-SHA256 over raw body bytes with UTF-8 Shopify secret | `SHA-256(raw_body)` (authenticated body digest) + `X-Shopify-Webhook-Id` header logged for traceability | Authenticated body-digest dedup (`workflow_runs.start_key` + 7d delivery log) |
| `github_hmac` | `X-Hub-Signature-256` (`sha256=<hex>`) | HMAC-SHA256 over raw body bytes with UTF-8 GitHub secret | `SHA-256(raw_body)` (authenticated body digest) + `X-GitHub-Delivery` header logged for traceability | Authenticated body-digest dedup (`workflow_runs.start_key` + 7d delivery log) |
| `stripe_v1` | `Stripe-Signature` (`t=<unix>,v1=<hex>[,v1=...]`, rejecting duplicate `t=` fields) | HMAC-SHA256 over `<t>.<body>` with UTF-8 Stripe `whsec_...` secret (matching any `v1=`) | JSON body `id` (validated string length `1..200`, required) | `±300 s` |
| `bearer_secret` | `Authorization: Bearer <token>` | Constant-time comparison of `SHA-256(token)` vs `SHA-256(secret)` bytes (zero length leak; min 24 chars when supplied, 32 random bytes when auto-generated) | `Idempotency-Key` or `X-Request-Id` header (optional; fresh UUID if omitted — intended for trusted TLS internal callers such as Alertmanager; external SaaS senders should use HMAC profiles) | Optional per-header dedup |

**Key operational & security guarantees (`EXP-063`):**
- **Payload cap raised to 1 MB (`1_000_000` B):** Both `api/workflow_calls.py:MAX_BYTES` and `main.py:PATH_BODY_LIMITS[WORKFLOW_CALLS_ROUTE]` move from `256 KiB` to `1_000_000` B (matching `POST /api/connectors/webhook`), allowing 100-item Shopify order payloads while rejecting oversized bodies on the wire (`413`).
- **Pre-auth lock DoS eliminated, post-auth TOCTOU recheck & workspace rate limiting:** `calls_in.receive()` fetches `WorkflowStart` read-only (no `with_for_update()`), verifies the signature against the active secret (and, if unexpired, `previous_secret_encrypted`) recording the matched secret's digest, checks the edition gate, and enforces the per-workspace Redis sliding-window rate limit (`WORKFLOW_CALLS_WORKSPACE_RPM`, default `120/min`, returning `429` + `Retry-After`) **strictly after** cryptographic verification succeeds (while `per_ip_limit` shields pre-auth traffic so unauthenticated spoofers cannot exhaust a victim tenant's quota). Before inserting the `WorkflowRun`, `calls_in.receive()` acquires `FOR UPDATE` on `WorkflowStart` and rechecks that `turned_off_at IS NULL` and that the matched secret digest is still valid (still the active secret or an unexpired grace-window secret — returning uniform `401` if revoked or turned off concurrently), then inserts the run idempotently (`202` new / `200` duplicate).
- **Authenticated replay defense for timestamp-less vendors (`shopify_hmac`, `github_hmac`):** Because `X-Shopify-Webhook-Id` and `X-GitHub-Delivery` headers are **not** covered by the vendor HMAC (an attacker replaying a captured body could forge a fresh header ID), `shopify_hmac` and `github_hmac` bind replay deduplication to the authenticated body content (`SHA-256(raw_body)` — which covers signed vendor event/order IDs and timestamps inside the JSON body) as `start_key = webhook:<profile>:<payload_sha256>`, while still requiring and logging the vendor delivery header for correlation. Distinct legitimate events carry distinct signed payloads (e.g., distinct `id`/`updated_at`/event timestamps); an identical byte-for-byte replay returns `200` idempotently regardless of spoofed delivery headers. In addition to `workflow_runs.start_key`, `calls_in.receive()` checks `workflow_webhook_deliveries` (`outcome IN ('accepted', 'rejected_payload')` on `payload_sha256` within the 7-day window) so repeated retries of an already-rejected malformed delivery deduplicate cleanly, while explicit admin **Replay** bypasses dedup with a fresh `replay:<delivery_id>:<attempt>` key.
- **Anti-enumeration & edition responses:** Unknown `start_id`, disabled trigger, malformed headers, or signature mismatch all return uniform `401 {"detail": "This call is not signed for anything here."}`. Authenticated requests hitting an edition that forbids autonomous triggers return **`403 Forbidden`** (replacing `503`, preventing endless vendor retry storms).
- **Onboarding, zero-downtime secret rotation & secret hygiene:** `POST /api/workflow-definitions/{id}/turn-on` accepts an optional `secret` body field (minimum `16` chars for HMAC profiles `shopify_hmac`/`github_hmac`/`stripe_v1`, minimum `24` chars for `bearer_secret`, or auto-generated 32-byte secret for `standard_webhooks`/`bearer_secret`), paired with `POST /api/workflow-definitions/{id}/webhook/set-secret` and `POST /api/workflow-definitions/{id}/webhook/rotate-secret` — all guarded by `workspace:manage` + `require_a_person` + `require_step_up` (plus `5/hour/workspace` rate limit on rotate/set), optional `grace_minutes` (`0..1440`, default `0` for immediate leak revocation), Fernet / Enterprise Vault-Ref encryption, and `PRD-313` audit entries with zero secret material. Rotating with `grace_minutes == 0` immediately clears `previous_secret_encrypted` and `previous_secret_expires_at`; turning off a `WorkflowStart` (`by_itself._off`) clears both active and previous secrets; and customer-supplied vendor secrets are never echoed back in HTTP responses (`secret: null`, `secret_configured: true`).

### 5.2 Unified `WorkflowEvent` Bridge & Concurrency Protocol

A single normalized `WorkflowEvent` envelope (`workspace_id`, `source`, `connection_key`, `event_type`, `delivery_id`, `correlation_key`, `severity`, `payload`, `received_at`) flows through a durable Postgres outbox (`workflow_event_outbox`, `UNIQUE(workspace_id, source, delivery_id)`, with `status` [`pending` | `processed` | `dead_letter`], `attempts`, `next_attempt_at`, `last_error`, and scheduled processed-row retention purge to prevent poison-pill infinite retries and unbounded growth) drained via `SELECT ... FOR UPDATE SKIP LOCKED` workers (zero Redis dependency):

1. **Ingress adapters (additive — zero breakage to existing routes):**
   - `api/composio_trigger_events.py`: after verified Composio signature (with V3 `±300 s` drift check added) + workspace entity lookup, enqueues `WorkflowEvent(source="composio", ...)` whenever an active workflow definition in that workspace subscribes to the `event_type` via `starts: {by: event}` **OR** declares any `wait_for_signal` step matching that `event_type` — independently of whether a live `workflow_signal_waiters` row already exists, so early-arrival buffering captures callbacks arriving before `wait_for_signal` is entered.
   - `services/connector_signals.py`: after verified `POST /api/connectors/webhook` HMAC and `automatos-signal/v1` mapping, enqueues `WorkflowEvent(source="connector", ...)` **only when `editions.current().allows_autonomous_webhook_triggers` is `True`** and an active workspace workflow subscribes to that `event_type` via `starts: {by: event}` or any `wait_for_signal` step (Enterprise continues creating human-triaged Board Tickets only).
   - `core/monitoring/automatos_alerts.py`: transitions `infrastructure_alerts` from global `UNIQUE(fingerprint, starts_at)` to two partial unique indexes — `(workspace_id, fingerprint, starts_at) WHERE workspace_id IS NOT NULL` (per-workspace isolation) and `(fingerprint, starts_at) WHERE workspace_id IS NULL` (backward compatibility for cluster-global alerts) — via a zero-downtime **two-stage expand/contract** rollout: Stage 1 (Wave 3) adds both `CONCURRENTLY` partial unique indexes while keeping the legacy constraint intact and deploys updated `UPSERT_SQL`, `WORKSPACE_UPSERT_SQL`, and `CREATE_TABLE_SQL`; Stage 2 (post-rollout contract migration) drops `infrastructure_alerts_fingerprint_starts_at_key` once no legacy writers remain live. Only rows with `workspace_id IS NOT NULL` enqueue `WorkflowEvent(source="alert", ...)` into the outbox (cluster-global `NULL`-workspace alerts never cross into tenant workflows).
   - `POST /api/workflow-signals/{signal_endpoint_id}`: workspace-scoped signed callback endpoint (provisioned by a `workspace:manage` admin via `POST /api/workflow-signals/endpoints` + `require_a_person` + `PRD-313` audit) for custom mid-flow `wait_for_signal` senders, reusing Wave 2 pluggable signature profiles, `1 MB` cap registered in `orchestrator/main.py:PATH_BODY_LIMITS` (`/api/workflow-signals/`: `1_000_000` B) so unauthenticated oversized streams are rejected on the wire, uniform `401`, configured `correlation_key` header/JSON path (`1..200` chars, no control chars), and `allows_autonomous_webhook_triggers` gate.
2. **Race-free, deadlock-free & crash-recoverable `wait_for_signal` with early-arrival buffering (`EXP-064`):**
   - Both `dispatch_signal()` and `enter_wait_for_signal()` acquire:
     ```sql
     SELECT pg_advisory_xact_lock(hashtextextended(:workspace_id || ':' || :event_type || ':' || :correlation_key, 0));
     ```
   - **Zero AB-BA deadlock lock ordering & durable crash recovery:** `workflow_signal_waiters` tracks `status` (`waiting` → `claimed` → `delivered`) and `claimed_at`. Because `enter_wait_for_signal()` runs inside `advance()` while holding the `WorkflowRun` row lock (`WorkflowRun -> advisory_lock`), `dispatch_signal()` MUST **never** acquire a `WorkflowRun` row lock while holding `pg_advisory_xact_lock`. Instead, `dispatch_signal()` atomically transitions the matching waiter `waiting -> claimed` (recording `claimed_at` and delivered payload) and commits the advisory-lock transaction first, then wakes/advances `WorkflowRun` in a separate transaction (applying the payload and marking `claimed -> delivered`, while respecting `PAUSED` runs without bypassing pause). A periodic sweeper recovers crashed/lost wakes by scanning `status = 'claimed'` waiters with `claimed_at < now() - interval '30 seconds'` whose `WorkflowRun` is still `WAITING` and idempotently re-waking them.
   - If the signal arrives *before* the run reaches `wait_for_signal`, `dispatch_signal()` buffers it in `workflow_signal_buffer` (default TTL `15m`, configurable `1m..24h`, capped at `500` active unexpired rows per workspace — when the cap is hit inside the async outbox drainer, the drainer drops/dead-letters the event and emits an audit warning rather than retrying forever; direct HTTP signal endpoints return `429`).
   - When the run reaches `wait_for_signal`, `enter_wait_for_signal()` acquires the same advisory lock, consumes any matching unconsumed buffer row atomically (FIFO by `received_at`), or registers a waiter row in `workflow_signal_waiters` (`UNIQUE(run_id, step_id)`, strictly `workspace_id`-scoped). Signals wake the oldest matching active waiter (FIFO single-consumer), and stopping, cancelling, or timing out a run deletes its `workflow_signal_waiters` row atomically so dead runs never steal signals from active runs.

### 5.3 Edition & Governance Boundary Matrix

| Capability | `local` | `saas` | `enterprise` |
| --- | --- | --- | --- |
| `transform`, extended `when:`, bounded `repeat` | Enabled | Enabled | Enabled (pure in-boundary engine) |
| `starts: {by: webhook}` (`POST /api/workflow-calls/{start_id}`) | Enabled | Enabled | **Forbidden (`403`, fail-closed)** via `allows_autonomous_webhook_triggers=False` |
| `starts: {by: event}` (Composio / external connector webhooks) | Enabled | Enabled | **Forbidden (fail-closed)** — external webhooks remain human-triaged Board Tickets only |
| `wait_for_signal` from external webhooks / Composio | Enabled | Enabled | **Forbidden (fail-closed)** (`allows_autonomous_webhook_triggers=False`) |
| `starts: {by: alert}` (in-cluster Prometheus / Alertmanager) | Enabled | Enabled | **Enabled by default** (`allows_internal_alert_triggers=True`, configurable via `ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED`, default `true`) — external webhooks/events/signals remain unconditionally forbidden |
| `check: composio.<app>.<action>` | Enabled (`calls_composio=True`) | Enabled (`calls_composio=True`) | **Disabled by default** (`calls_composio=False`); follows `ENTERPRISE_CALLS_COMPOSIO` + `enforces_write_account_approval=True` |

---

## 6. Security & Governance Invariants

1. **Strict multi-tenant isolation:** Every query, outbox row, signal buffer entry, waiter row, delivery audit receipt, advisory lock key, and rate-limit bucket is strictly partitioned by `workspace_id`. Two workspaces sharing identical `delivery_id`, `correlation_key`, or `fingerprint` can never collide, inspect, replay, or wake each other's runs.
2. **Zero `eval` / zero arbitrary code execution / bounded expression DoS:** `transform` uses a pure-stdlib recursive-descent AST evaluator with strict `Mapping` lookup (never `getattr`) and hard compile-time, intermediate-op, and output limits (`2,048` chars, `256` AST nodes, depth `16`, `64 KiB` string, `1,000` list items across all list producers, `1,000` object keys, `format_number` decimals `0..20`, `10,000` eval ops, `256 KiB` total output). `matches` uses a pure-stdlib linear-time Thompson NFA (`<= 64`-char pattern, `<= 128` states, `<= 512`-char input failing closed on overflow).
3. **SSRF & egress defense:** No arbitrary-URL outbound HTTP step is added to `PRD-320`. All external HTTP calls continue routing exclusively through admin-pinned Partner Packs (`checks/packs.py`), built-in pinned checks, or Composio actions.
4. **Prompt injection & untrusted data fencing (Rule 10):** External webhook/event payloads passed into any downstream `agent` step pass through `fence_external_tool_output()` and `redact_secrets()`; deterministic `transform`/`when:` steps read structured JSON directly without touching an LLM prompt.
5. **Approval & `PRD-320` Rule 1 invariants:**
   - No Auto tool or webhook ever silently saves, confirms, turns on, or approves a workflow.
   - Any mutating step inside `repeat.body` or via `composio.*` (fail-closed classifier) requires an unconditional `approval` on every path before it, obeys Track A 3-layer approval independence (including Enterprise Layer 1 lock), and runs live `again.look()` re-verification before acting.
   - Every webhook/event/alert-triggered run executes strictly in the name of `WorkflowStart.turned_on_by`, auto-halting if that person loses permission or a newer version changes external mutations.
6. **Zero-body persistence on unauthenticated rejections, redacted receipts vs replayable payloads & GDPR cascade:** `workflow_webhook_deliveries` NEVER stores request bodies or signature headers on `401` (`rejected_auth`) calls (eliminating unauthenticated DB storage exhaustion). For authenticated deliveries, the human-readable **audit receipt** (`payload_preview` / `mapped_facts_redacted`, exposed in delivery logs and Auto diagnostics) is scrubbed by both `secret_scrubber` and per-workflow `redact_fields`, whereas the optional short-lived **Fernet-encrypted replay blob** (`replay_payload_encrypted`, stored only for authenticated `rejected_payload`/`failed_start` deliveries with a hard `7d` TTL purge on Local/SaaS and disabled by default on Enterprise) preserves non-secret business fields needed for replay while still scrubbing credentials/API keys via `secret_scrubber` (and `POST .../replay` supports optional admin-supplied `override_fields` when intentionally redacted PII fields must be re-supplied at replay time). `redact_fields` + `secret_scrubber` are also applied to stored webhook `json` facts on `WorkflowRun.facts`. All 5 new tables (`workflow_webhook_deliveries`, `workflow_event_outbox`, `workflow_signal_waiters`, `workflow_signal_buffer`, `workflow_signal_endpoints`) carry `ON DELETE CASCADE` on `workspace_id` and are classified `not_moved` in `services/workspace_move/table_map.py`.
7. **`PRD-313` audit trail coverage:** Every `turn_on`, `turn_off`, `secret_rotated`, `delivery_replayed`, `signal_endpoint_created`, and mutating `composio.*` check execution emits a structured `AuditService` event with actor ID, workspace ID, definition/run ID, and zero secret values.

---

## 7. Concrete Delivery Waves

Each wave is scoped as one self-contained, cleanly reviewable PR in `AutomatosAI/automatos-ai`, verified by unit + real-Postgres tests, frontend Vitest, CLI tests, parity gates, and dual adversarial local review before merge.

### Wave 1 — Deterministic `transform`, Extended `when:` Operators & Bounded `repeat` Loops (`IDEA-073` Core Engine)

**Goal:** Ship the pure deterministic execution, extended branching, and bounded retry-with-feedback loop primitives in `PRD-320` with **zero Alembic migrations** (reusing `WorkflowRun.record` JSONB).

| Story | Deliverable | Key Files |
| --- | --- | --- |
| **US-101** | **Pure-stdlib `transform` step compiler, static type inferrer & runtime:** Add `format/transform.py` (recursive-descent parser, strict `Mapping` lookup only — never `getattr`, allowlisted pure functions with `format_number` decimals clamped `0..20`, static type inference against `format/kinds.py`, bounded `json` kind, and hard intermediate + final DoS caps on every op: 2,048 chars / 256 nodes / depth 16 / `64 KiB` string / `1,000` list items across all producers / `1,000` object keys / `10,000` ops / `256 KiB` total output). Wire `"transform"` into `format/spec.py`, `format/shape.py`, `format/meaning.py`, `move.py` (synchronous in-memory execution, zero LLM calls), and `views.py` (`POST /api/workflow-definitions/path` what-if simulation). | `orchestrator/services/workflow_engine/format/transform.py` *(new)*, `format/kinds.py`, `format/spec.py`, `format/shape.py`, `format/meaning.py`, `move.py`, `views.py` |
| **US-102** | **Extended `when:` operators + Thompson NFA `matches`:** Add `eq`, `neq`, `contains`, `not_contains`, `starts_with`, `ends_with`, `matches`, and `is_type` to `format/rules.py` with static kind checking in `rules.check()`. Implement pure-stdlib linear-time Thompson NFA engine (`format/safe_regex.py`, 64-char pattern cap, 128 states, 512-char runtime input cap failing closed with `StepFailed`). Update rule consumers: `Say._rule` (`picture/say.py`), `Paths.questions` (`compare/cases.py`), and `_of_rule` (`format/edit.py`). | `orchestrator/services/workflow_engine/format/safe_regex.py` *(new)*, `format/rules.py`, `picture/say.py`, `compare/cases.py`, `format/edit.py` |
| **US-103** | **Bounded `repeat` loop container + `EXP-062` & Track A engine contracts:** Add `"repeat"` (`max_attempts: 1..10`, `until:`, `on_exhausted: fail \| continue`, `body: 1..15` inner DAG steps, no nested `repeat`, no inner `approval`) to `format/spec.py`, `format/shape.py`, `format/meaning.py` (recursing `_approved_first` + rejecting inner step ID collisions with `facts`, `RESERVED`, and outer step IDs), `format/graph.py` (recursive `changes()`), and `approval_independence.py` (recursing into `repeat.body` in `_covered_steps`, `_step_own_tier`, `classify_step_sensitivity`). Pin inner agents in `start.py` (`_agents` / `_agents_at_once`), add `ATTEMPT = "@"` separator and attempt-scoped `facts()` in `moving.py`, unwrap `ATTEMPT = "@"` in `again.py`, `agents.py`, `outside.settle()`, `changed.listed()`, `ends.end()`, and `views._Run`, and implement crash/resume + FinOps budget pause in `move.py` & `repeat.py`. | `orchestrator/services/workflow_engine/repeat.py` *(new)*, `format/{spec.py, shape.py, meaning.py, graph.py}`, `approval_independence.py`, `start.py`, `moving.py`, `again.py`, `agents.py`, `outside.py`, `changed.py`, `ends.py`, `views.py`, `move.py` |
| **US-104** | **Wave 1 Studio UI, CLI & Auto parity:** Add `"transform"` and `"repeat"` to `CardKind` (`frontend/types/workflows.ts`), `map-card.tsx`, and `picture/say.py`; render live attempt progress (`Attempt 2 / 3`) and collapsible attempt history in `run-view.tsx`; update `what-if.tsx` to display deterministic `transform` outputs. Update `guide.md` and `guide.py` so Auto drafts/simulates new primitives via `platform_draft_workflow` / `platform_try_workflow` (Rule 1 preserved). Add `automatos workflows validate` and `automatos workflows simulate` in `clients/automatos-cli`. | `orchestrator/services/workflow_engine/picture/say.py`, `guide.md`, `guide.py`, `frontend/types/workflows.ts`, `frontend/components/workflow-map/{workflow-map.tsx, map-card.tsx}`, `frontend/components/workflow-engine/{run-view.tsx, what-if.tsx}`, `clients/automatos-cli/src/automatos_cli/commands/workflows.py` *(new)*, `orchestrator/tests/test_prd324_w1_primitives.py` *(new)* |

**Wave 1 Verification Gate:** `pytest` covering all 5 commerce/ops transform scenarios, static type rejections, ReDoS/depth/list/step-cap adversarial fuzzing (`<10 ms`), real-Postgres bounded `repeat` (fail→retry→pass, exhaustion, mid-loop crash/resume, static approval refusal, nested `repeat` refusal, `again.py` re-read blocking mutation) + zero regressions on existing `test_prd320_*` tests + frontend Vitest + CLI tests.

---

### Wave 2 — Managed SaaS Webhooks: Vendor Signature Profiles, 1 MB Cap, Secret Rotation & Delivery Replay (`IDEA-074` Part 1)

**Goal:** Make `POST /api/workflow-calls/{start_id}` production-ready for direct Shopify, Stripe, GitHub, Alertmanager, and Standard Webhooks SaaS traffic with full auditability, secret rotation, and multi-tenant isolation.

| Story | Deliverable | Key Files |
| --- | --- | --- |
| **US-201** | **Pluggable signature profiles & `EXP-063` hardening:** Create `services/workflow_engine/webhook_profiles.py` implementing constant-time UTF-8 verification for `standard_webhooks`, `shopify_hmac`, `github_hmac`, `stripe_v1` (validating `event_id` string length `1..200` and rejecting duplicate `t=`), and `bearer_secret` (constant-time SHA-256 digest comparison; min 24 chars or auto-32B). Update `format/starting.py` (`profile`, `redact_fields`), `by_itself.py` (accepting optional `secret` on `turn-on` with min `16` chars for HMAC / `24` for Bearer, never echoing user-supplied secrets), and `calls_in.py`: remove pre-auth `with_for_update()` lock, verify active or unexpired grace-window secret lock-free, return `403 ForbiddenInEdition` instead of `503` on Enterprise, enforce `WORKFLOW_CALLS_WORKSPACE_RPM` **only after** signature verification succeeds (`per_ip_limit` shields pre-auth), then acquire `FOR UPDATE` on `WorkflowStart` to recheck `turned_off_at IS NULL` and that the matched secret digest is still active/unrevoked before inserting the `WorkflowRun`; bind `shopify_hmac`/`github_hmac` replay dedup to authenticated `SHA-256(raw_body)` (`start_key` + 7d `workflow_webhook_deliveries` check on `outcome IN ('accepted', 'rejected_payload')`) rather than unsigned delivery headers alone; apply `redact_fields`/`secret_scrubber` to stored webhook `json` facts. Raise `api/workflow_calls.py:MAX_BYTES` and `main.py:PATH_BODY_LIMITS[WORKFLOW_CALLS_ROUTE]` to `1_000_000` B (1 MB). Fix sibling drift in `api/composio_webhook_signature.py` (V3 `±300 s` drift check) and `api/webhook_signatures.py` (UTF-8 `bytes` in `hmac.compare_digest`). | `orchestrator/services/workflow_engine/webhook_profiles.py` *(new)*, `calls_in.py`, `by_itself.py`, `format/starting.py`, `api/workflow_calls.py`, `api/workflow_errors.py`, `api/composio_webhook_signature.py`, `api/webhook_signatures.py`, `main.py`, `config.py` |
| **US-202** | **Alembic migration, zero-downtime secret rotation & delivery audit log:** One Alembic migration adding `signature_profile`, `previous_secret_encrypted`, `previous_secret_expires_at`, `event_filter` on `workflow_starts`, plus `workflow_webhook_deliveries` (`ON DELETE CASCADE` on `workspace_id`, classified `not_moved` in `services/workspace_move/table_map.py`, `expires_at` TTL). Implement `POST /api/workflow-definitions/{id}/webhook/{set-secret, rotate-secret}` (`workspace:manage` + `require_a_person` + `require_step_up`, `5/hr/workspace` limit, optional `grace_minutes: 0..1440`), `GET /api/workflow-definitions/{id}/webhook/deliveries`, `POST /api/workflow-definitions/{id}/webhook/deliveries/{delivery_id}/replay` (all requiring `workspace:manage` + `require_a_person` + strict `(workspace_id, definition_id, delivery_id)` scoping; replay accepts optional `override_fields` for intentionally redacted PII, executes under `WorkflowStart.turned_on_by`, and refuses when `by_itself.what_stops_it()` is non-`None`), and `POST /api/workflow-definitions/{id}/webhook/test` (dry-run executes fact mapping + `transform` + `when:` simulation only — zero external checks/agents and no `WorkflowRun`). Zero body storage on `401` rejections; distinct redacted `payload_preview` receipt (`secret_scrubber` + `redact_fields`) vs short-lived Fernet-encrypted `replay_payload_encrypted` (`secret_scrubber`-only, 7d TTL purge); `PRD-313` audit coverage. | `orchestrator/alembic/versions/prd324_w2_saas_webhooks_*.py` *(new)*, `core/models/workflow_definitions.py`, `services/workspace_move/table_map.py`, `services/workflow_engine/webhook_deliveries.py` *(new)*, `api/workflow_definitions.py`, `reports/{route-manifest.json, audit-coverage.json, config-surface.json}`, `contracts/mcp-route-parity.json` |
| **US-203** | **Wave 2 Studio UI, CLI & Auto parity:** Update `frontend/components/workflow-engine/by-itself.tsx` with signature profile picker, vendor secret input (never re-displayed), copyable endpoint URL, secret rotation modal with grace-window option, **Send test payload** panel, and new `webhook-deliveries.tsx` receipt table with 1-click **Replay**. Add `automatos workflows webhook {info, test, deliveries, replay, rotate-secret}` to `clients/automatos-cli`. Register read-only `platform_list_workflow_deliveries` in `actions_workflows.py` / `handlers_workflows.py` + utterance corpus + `claims_backed.py` parity (keeping `consumers/chatbot/` vertical-agnostic per repo-root `scripts/ci/check-no-shopify-in-generic.sh`) so Auto can diagnose failed webhooks without exposing secrets. | `frontend/components/workflow-engine/{by-itself.tsx, webhook-deliveries.tsx}` *(new)*, `clients/automatos-cli/src/automatos_cli/commands/workflows.py`, `orchestrator/modules/tools/discovery/{actions_workflows.py, handlers_workflows.py}`, `core/seeds/utterances/workflows.yaml`, `orchestrator/tests/test_prd324_w2_saas_webhooks.py` *(new)* |

**Wave 2 Verification Gate:** Real-Postgres tests across all 5 signature profiles (positive, tampered body, wrong secret, non-ASCII header, expired timestamp, 10x concurrent burst dedup, 550 KB Shopify payload `202`, `> 1 MB` `413`, uniform `401`, Enterprise `403`, grace-window secret rotation + expiry, per-workspace `429`, zero-body `401` delivery hygiene, cross-workspace replay denial) + `test_prd299_w1_route_parity` + `test_prd313_w1_coverage` + `test_prd232_us005_utterance_corpus` + frontend Vitest + CLI tests.

---

### Wave 3 — Unified Event Bridge, Mid-Flow `wait_for_signal` & Deterministic Composio Actions (`IDEA-074` Part 2 + `IDEA-073` Part 2)

**Goal:** Connect already-authenticated apps and alerts directly into `PRD-320` triggers, support race-free mid-flow callback resumption, and expose deterministic Composio actions with fail-closed mutability and Track D scope enforcement.

| Story | Deliverable | Key Files |
| --- | --- | --- |
| **US-301** | **Unified `WorkflowEvent` Postgres outbox & `starts: {by: event \| alert}`:** One Alembic migration adding `workflow_event_outbox` (`UNIQUE(workspace_id, source, delivery_id)`, `status` [`pending` \| `processed` \| `dead_letter`], `attempts`, `next_attempt_at`, `last_error`, processed retention purge), `workflow_signal_waiters` (`UNIQUE(run_id, step_id)`, `status` [`waiting` \| `claimed` \| `delivered`], `claimed_at`), `workflow_signal_buffer` (TTL-capped, max 500/workspace), `workflow_signal_endpoints` — all 4 with `ON DELETE CASCADE` on `workspace_id` and classified `not_moved` in `services/workspace_move/table_map.py`. Zero-downtime **two-stage expand/contract** `infrastructure_alerts` migration: **Stage 1 (this PR)** creates both partial unique indexes via `CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS` (`(workspace_id, fingerprint, starts_at) WHERE workspace_id IS NOT NULL` and `(fingerprint, starts_at) WHERE workspace_id IS NULL`, with `indisvalid` cleanup) while keeping the legacy `UNIQUE(fingerprint, starts_at)` constraint intact, and deploys updated `UPSERT_SQL`, `WORKSPACE_UPSERT_SQL`, and `CREATE_TABLE_SQL` in `core/monitoring/automatos_alerts.py`; **Stage 2 (post-rollout contract PR)** runs `SET LOCAL lock_timeout = '10s'; ALTER TABLE infrastructure_alerts DROP CONSTRAINT IF EXISTS infrastructure_alerts_fingerprint_starts_at_key` once all legacy writer pods have rolled out. Also add a `CONCURRENTLY` composite index on `composio_actions_cache(app_name, lower(action_slug))`. Implement `services/workflow_engine/event_bridge.py` (`SKIP LOCKED` drainer + poison-pill backoff/dead-lettering; `NULL`-workspace alerts never enqueue) and wire additive emitters in `api/composio_trigger_events.py`, `services/connector_signals.py`, and `core/monitoring/automatos_alerts.py` (enqueuing whenever any active workspace definition subscribes to the `event_type` via `starts: {by: event}` OR declares a matching `wait_for_signal` step, even before a waiter row exists). Extend `format/starting.py` and `by_itself.py` with `event` and `alert` triggers; add `allows_internal_alert_triggers` (`ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED`, default `True` on Enterprise so in-cluster alerts work out of the box while remaining operator-disableable, and external webhooks/events/signals stay unconditionally forbidden) to `core/editions.py`. | `orchestrator/alembic/versions/prd324_w3_event_bridge_*.py` *(new)*, `core/models/workflow_events.py` *(new)*, `services/workspace_move/table_map.py`, `services/workflow_engine/event_bridge.py` *(new)*, `format/starting.py`, `by_itself.py`, `api/composio_trigger_events.py`, `services/connector_signals.py`, `core/monitoring/automatos_alerts.py`, `core/editions.py` |
| **US-302** | **Mid-flow `wait_for_signal` + signed signal callback endpoint:** Add `"wait_for_signal"` to `format/spec.py`, `format/shape.py`, `format/meaning.py` (rejecting `on_timeout: continue` when custom `gives` fields lack typed `default:` values), `move.py`, and new `services/workflow_engine/signals.py` using **`pg_advisory_xact_lock(hashtextextended(workspace_id || ':' || event_type || ':' || correlation_key, 0))`** on both `enter_wait_for_signal()` and `dispatch_signal()`. Enforce zero AB-BA deadlock lock order + durable crash recovery (`dispatch_signal()` transitions `waiting -> claimed` with `claimed_at` + payload under the advisory lock and commits without locking `WorkflowRun`, then wakes/advances `WorkflowRun` separately transitioning `claimed -> delivered` while respecting `PAUSED`; a periodic sweeper idempotently re-wakes `status='claimed'` waiters older than `30s` whose `WorkflowRun` is still `WAITING`). Fail closed (`StepFailed`) on empty/non-string/`>200`-char/control-char `correlation_key`; on 500-row buffer cap inside the async outbox drainer, drop/dead-letter + audit warning instead of looping. Add `POST /api/workflow-signals/{endpoint_id}` (reusing Wave 2 signature profiles, uniform `401`, `allows_autonomous_webhook_triggers` gate) and register `"/api/workflow-signals/": 1_000_000` in `orchestrator/main.py:PATH_BODY_LIMITS`. | `orchestrator/services/workflow_engine/signals.py` *(new)*, `api/workflow_signals.py` *(new)*, `main.py`, `router_manifest.py`, `format/{spec.py, shape.py, meaning.py}`, `move.py`, `reports/{route-manifest.json, audit-coverage.json}`, `contracts/mcp-route-parity.json` |
| **US-303** | **Deterministic `composio.<app>.<action>` checks with lazy indexed resolution, fail-closed mutability & Track D enforcement:** Create `services/workflow_engine/checks/composio_actions.py` resolved **lazily on `__getitem__` only** inside `checks/here.py` (`_Here.__iter__` and `__len__` MUST exclude `composio.*`; `guide.py` lists connected Composio apps separately; strictly gated on `editions.current().calls_composio`; querying only the workspace's connected `composio_connections` + indexed `(app_name, lower(action_slug))` lookup in `composio_actions_cache`; disconnected apps resolve to `gone(name)` under `checks_to_read()`). Extend `_inputs()`/`CheckSpec` for optional parameters, support optional declared `gives:` on `composio.*` checks (failing closed if a declared required field is missing from the runtime response) alongside an always-available `result: json` output (capped at `256 KiB` and secret-scrubbed) for downstream `transform` steps, and add `"account"` to `GOES_WITH["check"]` (Composio-only, Track D alias-validated, propagated into `Call`). Implement the `EXP-065` fail-closed mutability classifier (read-verb prefix allowlist + mutating keyword denylist explicitly including `OPERATION` and `GENERATE` + `destructiveHint`/`readOnlyHint` cross-check; never trusting `readOnlyHint` alone or `category`; unknown/untagged → `changes=True` + `permission="workspace:manage"`). Provide `already` on mutating Composio checks (raising `CannotTell` on crash recovery when `unsettled=True` so `_ask_admins` confirms instead of double-executing, satisfying `Check.__post_init__`). Enforce Track D `scope_tier` (`read_only` raises `ScopeTierViolation` before any outbound call on mutating/untagged/cross-app actions; `write_approved` requires active `ApprovalGrant` at dispatch and statically forbids `without_approval: true`). Cap responses at `256 KiB` and scrub secrets. | `orchestrator/services/workflow_engine/checks/composio_actions.py` *(new)*, `checks/{base.py, here.py}`, `format/{spec.py, shape.py, meaning.py}`, `guide.py` |
| **US-304** | **Wave 3 Studio UI, CLI, Auto parity & starter templates:** Add `"wait_for_signal"` card to `frontend/types/workflows.ts` / `workflow-map.tsx` / `map-card.tsx` / `picture/say.py`; add `by: event` / `by: alert` activation panels to `by-itself.tsx` and deterministic `composio.*` action + Track D alias selector with Read-only / Write-approval badges. Add `automatos workflows triggers list` and `automatos workflows signals {list, send}` in `clients/automatos-cli`. Update `guide.md` / `guide.py` and ship two built-in starter workflows in `services/workflow_engine/examples/`: `order-fulfilment-webhook.yaml` and `alert-triage-and-fix-loop.yaml`. | `frontend/types/workflows.ts`, `frontend/components/workflow-map/{workflow-map.tsx, map-card.tsx}`, `frontend/components/workflow-engine/by-itself.tsx`, `orchestrator/services/workflow_engine/examples/{order-fulfilment-webhook.yaml, alert-triage-and-fix-loop.yaml}` *(new)*, `guide.md`, `guide.py`, `clients/automatos-cli/src/automatos_cli/commands/workflows.py`, `orchestrator/tests/test_prd324_w3_event_bridge_and_composio.py` *(new)* |

**Wave 3 Verification Gate:** Real-Postgres concurrency tests (`Barrier(2)` early/concurrent arrival `wait_for_signal` with 0/20 lost wakeups, 10x duplicate event burst, 5 concurrent `SKIP LOCKED` drainers, strict two-workspace isolation on shared `delivery_id`/`correlation_key`/`fingerprint`, timeout expiry routing, Enterprise fail-closed on external `by: event` & `wait_for_signal` + opt-in `by: alert`) + Composio fail-closed mutability regression suite (including the 3 `readOnlyHint` mutators and 2 untagged Shopify actions) + Track D `ScopeTierViolation` tests + route/audit/manifest parity + frontend Vitest + CLI tests.

---

## 8. Explicitly deferred to follow-up waves

- **Sub-workflow composition (`call_workflow`, `IDEA-073`):** Requires a dedicated spike on version pinning, cycle detection across definitions, approval-grant scoping between parent and child runs, and cascading cancellation/pause semantics. Queued for Wave 4 (`PRD-324b`).
- **Workflow-level `on_failure` compensation handler (`IDEA-073`):** Existing per-step `undoes:` rollback declarations and `may_fail: true` cover immediate recovery needs; workflow-level compensation requires defining interaction with unsettled external changes and partial approval rollbacks. Queued for Wave 4 (`PRD-324b`).
- **Inner `approval` steps inside `repeat.body`:** Intentionally disallowed in v1 so an `ApprovalGrant` cannot be ambiguously reused across loop attempts; approvals sit cleanly before or after a `repeat` block.
- **Raw arbitrary-URL outbound HTTP steps (`http.post`):** Intentionally excluded permanently for SSRF hygiene; outbound HTTP/webhook actions route through admin-pinned OpenAPI Partner Packs (`checks/packs.py`) or deterministic Composio actions.

---

## 9. Sign-off decisions (locked 29 Dec 2026)

1. **`replay_payload_encrypted` default on SaaS vs Enterprise (`US-202`):** **Locked:** Store short-lived Fernet-encrypted failed-mapping payloads (`rejected_payload` / `failed_start`) for **7 days** on Local/SaaS (never on `401` rejections; scrubbed by `secret_scrubber` to retain non-secret business fields for replay, distinct from the `redact_fields`-scrubbed `payload_preview` audit receipt) and **disabled (`0d`) by default on Enterprise** (opt-in per workspace setting).
2. **Enterprise in-cluster `starts: {by: alert}` (`US-301`):** **Locked:** **Enabled by default on Enterprise** (`allows_internal_alert_triggers=True`, configurable via `ENTERPRISE_INTERNAL_ALERT_TRIGGERS_ENABLED` defaulting to `true`), while external webhooks (`by: webhook`, external `by: event`, external `wait_for_signal`) remain **unconditionally forbidden** on Enterprise.
3. **Default SaaS per-workspace webhook rate limit (`US-201`):** **Locked:** `WORKFLOW_CALLS_WORKSPACE_RPM = 120` requests/minute/workspace post-auth (overridable by plan tier; pre-auth IP rate limiting stays separate).
4. **Composio action `gives` typing (`US-303`):** **Locked:** Support optional declared `gives:` (fail-closed if a declared field is missing at runtime) **plus** an always-available `result: json` field (`256 KiB` cap, secret-scrubbed) so downstream `transform` steps can always reshape arbitrary Composio responses cleanly.
