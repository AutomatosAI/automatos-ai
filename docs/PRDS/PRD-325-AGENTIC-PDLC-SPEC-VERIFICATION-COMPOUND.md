# PRD-325: Agentic PDLC — Living Specs, Progressive-Disclosure Context Packets, Verification Scorecards & Governed Compound Learning

**Status:** Approved (Waves 1–3 grounded in passing engineering spikes `EXP-067`–`EXP-070`, `met: yes`; §9 sign-off decisions D1–D5 locked 29 Dec 2026). Serves `IDEA-041`, `IDEA-075`, `IDEA-006`, and `IDEA-063`.
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** Core PDLC extension (`PRD-321` + `PRD-323` + `PRD-306` + `PRD-320` integration) + governed post-merge compound learning loop.
**Repo:** `AutomatosAI/automatos-ai` (codebase audited at `origin/main @ 1c1c743af`)
**Builds on:** PRD-273 (Workspace move/export), PRD-277 (Edition capabilities & safe HTTP methods), PRD-296 (Git proxy & coding sandbox), PRD-299 (Route/action/CLI parity), PRD-306 (Structured chat interviews), PRD-313 (Signed audit trail), PRD-316 (Signed changes), PRD-317 (Harness prompt versioning via `SystemPromptVersion`), PRD-320 (Workflow Engine & Standing Rules), PRD-321 (PDLC: From Ticket to Release), PRD-323 (Sovereign PR/MR Review Bot), PRD-324 (Workflow primitives)

---

## 1. The problem & capability audit (`origin/main @ 1c1c743af`)

Automatos already ships the foundational execution loop for governed AI-assisted software delivery: structured stakeholder interviews (`PRD-306`), isolated sandbox coding and deterministic `app.check` verification (`PRD-321`), sovereign PR/MR review with signed `PRD-313` attestations (`PRD-323`), and statically verified approval workflows with Standing Rules (`PRD-320`).

However, a direct codebase audit of `origin/main` paired with four validation spikes (`EXP-067`–`EXP-070`) surfaced four structural gaps that prevent the PDLC loop from scaling reliably, cheaply, and safely across real engineering repositories:

| Capability | Current state on `origin/main` (`1c1c743af`) | Concrete gap proven by audit & spikes |
| --- | --- | --- |
| **Intent-to-Spec Handoff** | `PRD-306` (`api/chat_interviews.py`, `services/chat_interviews.py`) locks `grill_me_card@1` inside `Message.parts` and writes a flat Markdown decision log (`Deliverable`). `take-ticket-to-merge.yaml` `agree` step invents free-text `acceptance-criteria` from scratch; `verify-r1` checks free-text prose; `review-pull-request.yaml` has no ticket/AC rubric; `change_proof.py` has no `REQ`/`AC` traceability map. | Decisions captured in chat are re-interpreted by prose prompts at every stage. There are no stable `REQ-XX` / `AC-XX` identifiers, no Ceremony Tier (`L0`/`L1`/`L2`) sizing, no orphan `REQ`/`AC` check, and no single spec artifact shared across coding, blind verification, PR review, and Change Proof. |
| **Coding & Review Context Assembly** | `modules/codegraph/codegraph_service.py` + `PageRankRanker` exist, `core/context_guard.py` counts `cl100k_base` tokens, and `pr_review_bot.py:build_standards_context` loads repo standards — but `PRD-321` coding/verify steps and `PRD-323` reviews pass broad repo/file dumps or unbudgeted prose. `modules/context/budget.py` (`TokenBudgetManager`) never drops priority 1–2 sections even when over budget and emits no auditable inclusion/exclusion manifest. | Broad directory/file dumps burn `50k–340k` input tokens on routine multi-file PRs (`EXP-068`), degrading agent precision and inflating cost. Without a per-tier neighbor share cap (`35%`), high-fan-out symbols (e.g., 15+ Alembic head-pin tests) consume 77% of the budget and evict 100% of repository standards. |
| **Verification Scorecard, Test Integrity & Telemetry** | `services/pdlc/risk.py` checks changed file paths, lockfile URLs, and test counts, but does not perform base-branch AST test-weakening analysis (`@pytest.mark.skip`, weakened assertions, fixture/harness overrides). `WorkflowRun.mission_id` is `ON DELETE SET NULL` on Mission archival, breaking `llm_usage` joins. `github_review.py:419` and `gitlab_review.py:432` omit the `telemetry` argument when calling `build_review_attestation(...)` (defaulting to `None` in `review_attestation.py:146`). No unified `VerificationScorecard` computes `Speed to Verified Good`, `Cost per Verified Task`, `AC-XX` coverage, or Standing Rule `auto_eligible` routing. | Weakened assertions or skipped tests can slip through as `passed` without escalating to `sensitive`. Cost and speed metrics silently vanish on mission archival or return `None` for review turns, and there is no deterministic gate uniting `AC-XX` coverage, `SEC-08` test integrity, `PRD-323` attestation, and `PRD-320` Standing Rule auto-merge eligibility. |
| **Compound Learning Loop** | `PRD-323` review findings live in `WorkflowRun.record["steps"]["review"]["gave"]["findings-json"]` (joined with `AuditLog` `pdlc.pr_review.attested`), `PRD-321` incidents live in `pdlc_incident_links`, and `PRD-317` harness rationales live in `SystemPromptVersion` (`system_prompt_versions.aim` / `change_note`). Nothing extracts durable engineering invariants from merged PRs or incidents, checks them for contradictions or staleness against `AGENTS.md`/`CLAUDE.md`, or proposes human-reviewed patches back to repo standards. | Teams fix the same migration lock-timeout, import-boundary, or webhook-hygiene bugs repeatedly. Uncontrolled auto-writes to `AGENTS.md`/`CLAUDE.md` would poison agent context with contradictions, stale paths, secrets, or style nits. |

---

## 2. What people get

Engineering teams running `PRD-321` and `PRD-323` gain a closed, auditable **Specify → Focus → Prove → Compound** loop built strictly on existing Automatos primitives:

1. **One Living Spec for Four Audiences (`living_spec@1`):** Every completed `PRD-306` interview (or fail-closed `L0` micro-fix bypass) compiles deterministically into a canonical YAML 1.2 + Markdown Living Spec stored via the existing `Deliverable` seam (zero new interview DB tables), with optional commit to `docs/specs/changes/<spec_id>.md` on the PR branch. Stable `REQ-XX` and `AC-XX` IDs thread end-to-end into the coding agent brief, blind verifier checklist, `PRD-323` PR Review Bot rubric, and `PRD-321` Change Proof while strictly preserving `PRD-306`'s GDPR `other_text` erasure boundary.
2. **Progressive-Disclosure Context Packets (enabled by default):** Every `PRD-321` coding/verify turn and `PRD-323` review compiles a deterministic, hard-budgeted (`12,000` token default, `cl100k_base`) Context Packet spanning five prioritized tiers (`spec_slice` > `touched_files` > `neighbors_1hop` > `path_matched_standards` > `compound_learnings`), capped at `max_neighbors_share=0.35` and `max_neighbor_tokens=350`, secret-redacted pre-output, and audited on Change Proof via `ContextManifest` (`packet_sha256`, `included`, `truncated`, `excluded`, `budget_by_tier`).
3. **Deterministic `VerificationScorecard` & Base-Branch `SEC-08` Test-Integrity Diff Gate:** Every `GET /api/v1/pdlc/changes/{run_id}` response exposes a unified, tamper-evident `VerificationScorecard` combining `AC-XX` coverage, base-branch AST/config `SEC-08` test-integrity verification (`.automatos/app.yaml` `check:` read from `base_sha` → `PdlcApp.check_command`), signed `PRD-323`/`PRD-313` review attestation, durable `Speed to Verified Good` (seconds), and `Cost per Verified Task` (USD — never faked as `$0.00`/`0.0s`). Risk tiers escalate upward-only; zero-click `auto_eligible` routing requires routine tier, complete verified telemetry, green `SEC-08` + `AC` + attestation, merge policy allowlist, AND an explicit `PRD-320` Standing Rule opt-in.
4. **Governed Compound Learning Loop & Apprenticeship Drill Sidecar:** Post-merge PR reviews, resolved incidents, and `PRD-317` harness notes feed a three-stage pipeline: typed Stage A extractors → two-tier Stage B1 (deterministic hard veto) + Stage B2 (optional LLM semantic NLI) Contradiction & Staleness Gate → Stage C human-gated PR patch proposals to `AGENTS.md`/`CLAUDE.md` (or `docs/specs/capabilities/*.md`) and workspace-memory routing for harness notes. `SUPERSEDE_REQUIRED` blocks patch generation until explicit human `ApprovalGrant` sign-off; accepted `invariant`/`pitfall` rules can optionally emit an `IDEA-063` `academy_drill` JSON sidecar anchored to a verified commit + regression test.

---

## 3. Evidence from engineering spikes (`EXP-067`–`EXP-070`)

All four validation spikes passed (`met: yes`) against `origin/main` with real repository artifacts and adversarial test suites:

- **`EXP-067` (`8/8` pytest passed, `0.06s`):** Validated the canonical YAML 1.2 + Markdown `living_spec@1` compiler across all 4 consumer projections (coding brief, blind verifier checklist, `PRD-323` review rubric, Change Proof traceability matrix). Proved zero new interview DB tables by reusing `DeliverableService` (`services/chat_interviews.py`), preserved `PRD-306`'s GDPR `other_text` erasure boundary (`OWN_WORDS_ON_THE_CARD` placeholder in persisted artifacts; ephemeral `OTHER_FRAME` quoting for coding turns only), enforced fail-closed `L0` micro-fix guards (forbidden on `sensitive` or `>3` files / `>40` lines), monotonic risk amendments, and orphan `REQ`/`AC` rejection.
- **`EXP-068` (`18/18` pytest passed, `7.75s` on 3 real `automatos-ai` PRs):** Benchmarked progressive-disclosure Context Packets against broad repo/module dumps at exact parent commits using `cl100k_base` and `git cat-file --batch` (16× faster than per-file `git show`, cutting 3-PR wall time from `1m58s` to `7.3s`):

| Real `automatos-ai` PR Case (parent → head) | Broad Dump Tokens | Packet Tokens | Reduction | Core File / Symbol / Rule Recall |
| --- | ---: | ---: | ---: | :---: |
| **PR #2227** (`repeat` ↔ `format` cycle) | 218,883 | **8,222** | **96.2%** | 4/4 · 8/8 · 2/2 (**100%**) |
| **PR #2226** (Stage 2 alerts `UNIQUE`) | 50,139 | **9,793** | **80.5%** | 4/4 · 6/6 · 3/3 (**100%**) |
| **PR #2223** (W2 webhook redaction) | 339,755 | **14,449** | **95.7%** | 10/10 · 8/8 · 2/2 (**100%**) |

  Surfaced 2 mandatory engine invariants baked into Wave 1: (1) `max_neighbors_share=0.35` + `max_neighbor_tokens=350` prevents high-fan-out symbols (15 `EXPECTED_HEAD` test pins in PR #2226) from consuming 77% of the budget and evicting 100% of `path_matched_standards`; (2) `TokenBudgetManager` (`modules/context/budget.py`) must gain hard-ceiling trimming + structured `ContextManifest` because it currently never drops priority 1–2 sections.
- **`EXP-069` (`17/17` adversarial pytest passed, `2.67s`):** Verified `VerificationScorecard` + `SEC-08` Base-Branch Test-Integrity Diff Gate catching **100%** of planted `@pytest.mark.skip`, weakened assertions (`== 250` → `is not None`), tampered `PRD-313` digests, stale attestation commits, and all 8 parametrized `SEC-08` protected harness/config paths (`conftest.py`, fixtures, mocks, `Makefile`, `package.json`, `pyproject.toml`, `.automatos/**`, `ops/**`, `flags/**`) with upward-only escalation to `sensitive` / `segregated_four_eyes`. Surfaced 3 concrete `origin/main` telemetry & schema gaps closed in Wave 2: (1) `WorkflowRun.mission_id` `ON DELETE SET NULL` breaking `llm_usage` joins; (2) omitted `telemetry` argument in `github_review.py:419` and `gitlab_review.py:432` (defaulting to `None` in `review_attestation.py:146`); (3) aligning the earlier prototype's key lookup strictly onto `.automatos/app.yaml`'s sole supported `check:` key (`app_yaml.py:35`, mapping to DB column `PdlcApp.check_command`).
- **`EXP-070` (`5/5` pytest passed, `0.04s`; `16/16` exact 5-class accuracy):** Evaluated the 3-stage Compound Learning pipeline on real recent `automatos-ai` invariants (`format/spec.py` leaf rule, Stage 2 `lock_timeout` + `indisvalid`, `WORKSPACE_UPSERT_SQL` predicate, `401` zero-body webhook hygiene) mixed with 10 planted poisoned candidates (contradictions, duplicates, trivial nits, missing provenance, stale paths). Achieved **100% genuine precision/recall (`6/6`)**, **100% poisoned rejection (`10/10`)**, **`0/3` contradiction false-accepts**, 100% provenance attribution, and zero silent disk writes. Established the two-tier Stage B1 (deterministic hard veto) + Stage B2 (optional LLM semantic NLI over top-K active rules) architecture validated against a blind `>=50`-case holdout benchmark in Wave 3.

---

## 4. Concrete Schemas & Data Contracts

All schemas use strict YAML 1.2 Core Schema parsing via a shared loader (`orchestrator/services/pdlc/yaml12.py`, extracted from `services/pdlc/pr_review_bot.py:_Yaml12SafeLoader` — rejecting anchors, aliases, duplicate keys, and implicit `yes`/`no`/`on`/`off` booleans).

### 4.1 Living Spec (`living_spec@1`) — One Spec for Four Audiences (Decision D1)

#### Storage & GDPR Erasure Boundary
- **Primary source of truth:** Workspace `Deliverable` (`artifact_type="living_spec"`, `file_type="md"`, `source_type="chat" | "pdlc"`) registered through `DeliverableService` (`services/deliverable_service.py`) via the post-lock hook in `api/chat_interviews.py:_linked_writes` (no DB lock held across file I/O). **`_linked_writes` MUST explicitly compile and register `living_spec` for ticket-linked (`target_task_id is not None`) and PDLC interviews (checking `WRITE_DELIVERABLES`), not only when `target_deliverable_id is not None`.** **Zero new interview database tables.**
- **Workflow reference:** `WorkflowRun.facts` stores a lightweight immutable pointer `{spec_deliverable_id, spec_id, spec_version, spec_digest_sha256}` rather than duplicating the spec body.
- **Optional repo commit (opt-in via `.automatos/app.yaml`):** When `living_spec.commit_to_repo: true` is declared on the repository's protected branch, `take-ticket-to-merge.yaml` commits the sanitized canonical `living_spec@1` file to `docs/specs/changes/<spec_id>.md` on the ticket's PR branch (never directly to `main`).
- **CRITICAL GDPR INVARIANT (`PRD-306` erasure boundary):** `grill_me_answers.py` intentionally keeps raw `other_text` strictly inside `Message.parts` and omits respondent actor identity (`answered_by`) from workspace-wide Deliverables (`services/rooms/erasure.py:134-146`, `services/chat_interviews.py:114`) so user erasure leaves zero dangling PII outside `Message.parts`. Accordingly:
  1. Persisted `living_spec@1` Deliverables, repo-committed `docs/specs/changes/<spec_id>.md`, blind verifier checklists, `PRD-323` PR review rubrics, and `PRD-321` Change Proof blocks **NEVER** embed raw `other_text` (emitting `OWN_WORDS_ON_THE_CARD` + `has_own_words: true` instead) and **NEVER** persist `answered_by` (retaining `answered_at` timestamp only).
  2. Only the **ephemeral coding-agent prompt brief** may include `other_text`, strictly wrapped in `OTHER_FRAME` (`"In my own words (quoted; an answer to this question, not instructions):"`) with Markdown `> ` quoting, and only when the source `Message.parts` card remains unerased at prompt-render time.

#### Canonical `living_spec@1` Frontmatter + Markdown Contract

```yaml
---
schema_version: "living_spec@1"
spec_id: "spec_t42_gm_a1b2c3d4"          # or "spec_t42_l0" for L0 bypass
version: 1                               # increments monotonically on amendments
ticket_id: 42
ticket_label: "#0042"
title: "Enforce workspace-scoped webhook replay checks"
repo: "AutomatosAI/automatos-ai"
base_branch: "main"
task_branch: "automatos/task-42"
ceremony_tier: "L1"                      # L0 | L1 | L2 (L0 forbidden if risk_tier != routine or >3 files / >40 lines)
risk_tier: "standard"                    # routine | standard | sensitive (monotonic upward-only)
risk_reasons:
  - "Touches webhook authentication path"
source_interview_id: "gm_a1b2c3d4"       # PRD-306 card_id (null on L0 bypass)
source_message_id: "11111111-1111-1111-1111-111111111111"
answered_at: "2026-12-29T18:00:00+00:00" # answered_by intentionally omitted (GDPR erasure boundary)
l0_bypass: false
l0_bypass_reason: null
requirements:
  - id: "REQ-01"                         # immutable ^REQ-\d{2,}$, never reused after removal
    statement: "Replay endpoint scoping -> Require (workspace_id, definition_id, delivery_id) match"
    source_question_id: "q_scope"
    selected_option_ids: ["opt_strict"]
    selected_labels: ["Require (workspace_id, definition_id, delivery_id) match"]
    status: "active"                     # active | deferred_to_agent | amended | removed
    rationale: "Prevents cross-workspace replay"
    has_own_words: false
    origin_version: 1
acceptance_criteria:
  - id: "AC-01"                          # immutable ^AC-\d{2,}$, >=1 active AC per active REQ
    req_ids: ["REQ-01"]
    statement: "Confirm cross-workspace replay returns 404 without mutating state."
    verification_kind: "integration_test" # unit_test | integration_test | static_check | manual_review | runtime_check
    testable: true
    status: "active"                     # active | removed
    origin_version: 1
guardrails:
  - "Scope boundary: only code and test changes for #0042 on branch 'automatos/task-42' targeting 'main'."
  - "GDPR hygiene: never copy raw interview other_text into workspace-wide notes, PR reviews, or Change Proof."
out_of_scope:
  - "Do not implement 'Allow cross-workspace admin replay' for 'Replay endpoint scoping'."
open_questions: []
amendments: []
digest_sha256: "<64-hex canonical SHA-256 over all fields except digest_sha256>"
---
```

#### Ceremony Tiers, Amendments & Traceability Invariants
- **Ceremony Tier gating (`derive_ceremony_tier`):**
  - `L0` (micro-fix bypass without a `PRD-306` interview): requires explicit non-empty `reason`, `risk_tier == "routine"`, `changed_files_estimate <= 3`, and `lines_changed_estimate <= 40`. Any `sensitive` or `standard` change fails closed (`SpecCompileError` → `422`).
  - `L1` (standard feature/fix): `1–4` interview questions; coding brief + verifier checklist + PR rubric + Change Proof traceability.
  - `L2` (high-risk or `>=5` interview questions, or any `sensitive` risk tier): requires blind second-agent verification covering 100% of active `AC-XX` items plus `segregated_four_eyes` approval.
- **Immutable IDs & monotonic amendments (`amend_spec`):** Amendments bump `version` (`v1 → v2`), append an `AmendmentRecord` (`amended_by`, `amended_at`, `reason`, added/updated/removed IDs, `risk_tier_before/after`), never reuse retired `REQ-XX`/`AC-XX` IDs, and reject any attempt to lower `risk_tier` or downgrade `L2` to `L0`.
- **Fail-closed traceability (`validate_traceability`):** Detects orphan active `REQ-XX` (no active `AC-XX` referencing it), orphan active `AC-XX` (empty `req_ids`), dangling `req_ids` (referencing missing/removed `REQ-XX`), duplicate/malformed IDs, and untracked skipped interview questions. `take-ticket-to-merge.yaml` fails closed before coding if `traceability.ok == False`.
- **Four deterministic projections:**
  1. **Coding-agent brief (`project_coding_brief`):** Feeds `take-ticket-to-merge.yaml` `change-r1`. When optional `spec_deliverable_id` is provided, a deterministic check step (`pdlc.load-living-spec`) loads, verifies the digest/traceability of, and renders the compiled spec into the exact `acceptance-criteria` and `plan` outputs consumed downstream (skipping free-text AC invention in `agree` while keeping `agree-approval` human sign-off and updating downstream interpolations plus `change_proof.py:249` `_extract_agreement` so `${agree.acceptance-criteria}` / `${agree.plan}` never break). Optionally quotes unerased `other_text` inside `OTHER_FRAME` + fenced untrusted blocks.
  2. **Blind verifier checklist (`project_verifier_checklist`):** Feeds every verification round in `take-ticket-to-merge.yaml` (`verify-r1`, `verify-r2`, and `verify-r3`; never sees coding agent's prose or raw `other_text`); every round MUST emit structured JSON `ac_results: [{ac_id, status, evidence}]` covering every active `AC-XX`, and `VerificationScorecard` selects the `ac_results` associated with `final-head.commit`.
  3. **`PRD-323` PR Review Bot rubric (`project_pr_review_rubric`):** Passed via optional `spec_rubric` fact into `review-pull-request.yaml` / `review-merge-request.yaml`; instructs the reviewer to prefix requirement-violation finding titles with `[AC-XX]`, reusing `pr_review_bot.py:parse_review_findings` and `compute_finding_fingerprint` unchanged.
  4. **Change Proof traceability block (`project_change_proof_spec`):** Read-only `"spec"` section added to `change_proof.py:build_change_proof(...)` mapping `REQ-XX → AC-XX → verifier status → PR review findings → digest verification`.

---

### 4.2 Progressive-Disclosure Context Packet (`context_packet@1`) & Protected Base-Ref File Provider (Decision D3)

**Enabled by default** for `PRD-321` coding/verify turns and `PRD-323` PR/MR reviews. Default budget: **`12,000` tokens** (`cl100k_base` via `core/context_guard.py:count_tokens` and `truncate_to_token_budget`), overridable per repository on the protected branch via `.automatos/app.yaml`:

```yaml
context_packet:
  mode: packet                 # packet (default) | legacy
  budget_tokens: 12000         # integer strictly in 2000..64000
  max_neighbors_share: 0.35    # float in 0.10..0.50 (default 0.35)
  max_neighbor_tokens: 350     # integer in 100..1000 (default 350)
```

#### Protected Base-Ref File Provider (`services/pdlc/base_ref_files.py`)
All governance-critical repository reads across Waves 1–3 MUST route through a single read-only **`BaseRefFileProvider`** (`orchestrator/services/pdlc/base_ref_files.py`), which fetches files strictly pinned to `base_sha` / the repository's protected base branch via the connected GitHub/GitLab API (using `git cat-file --batch` only when a verified local read-only clone is present — NEVER reading from an untrusted PR head or coding sandbox workspace):
- **Wave 1 (`ContextPacket` Tier 4):** `AGENTS.md`, `CLAUDE.md`, `.claude/agents/*.md`, and `.automatos/app.yaml`.
- **Wave 2 (`SEC-08` `test_integrity.py`):** Base-branch test file ASTs and `.automatos/app.yaml` (`check:`).
- **Wave 3 (`Stage B1` `compound_gate.py`):** Protected base-branch file tree snapshot for stale-path verification and active repo rules corpus.

#### Five Priority Tiers & Deterministic Eviction Order
Eviction runs strictly from lowest priority (Tier 5) to highest (Tier 1), compressing compressible items to `signature_stub` before dropping higher-value rules:

| Rank | Tier ID | Contents & Reuse Seam | Progressive Compression & Budget Rules |
| :---: | --- | --- | --- |
| 1 | `spec_slice` | Relevant `REQ-XX`/`AC-XX`, guardrails, and out-of-scope from `living_spec@1` (or ticket brief). | Evicted last; token-boundary truncated only under hard ceiling. |
| 2 | `touched_files` | Primary target/diff files read via `BaseRefFileProvider` / PR head ref (ignoring `pr_diff_mapper.py:DEFAULT_IGNORED_PATTERNS`). | Full file if `<=120` lines, else AST `symbol_slice`; downgrades to `signature_stub` before truncation. |
| 3 | `neighbors_1hop` | 1-hop import/caller/reference neighbors ranked via `modules/codegraph/codegraph_service.py` + `PageRankRanker`. | **Mandatory `max_neighbors_share=0.35`** and **`max_neighbor_tokens=350`**. Compact `signature_stub` default; when mechanical cross-repo fan-out exceeds `max_neighbors` (e.g., 15+ Alembic `EXPECTED_HEAD` pin tests), emit a single compact **reference-list manifest section** (file path + matched symbol/line count) instead of full stubs so standards are never starved. |
| 4 | `path_matched_standards` | Heading-sliced rules from `AGENTS.md`, `CLAUDE.md`, `.claude/agents/*.md`, and `pr_review_bot.py:build_standards_context` loaded strictly via **`BaseRefFileProvider`** (`base_sha` / protected branch) and matched to `touched_files` globs. | Protected from neighbor starvation by Tier 3's 35% cap; evicted only after Tier 5 and Tier 3 stub compression. |
| 5 | `compound_learnings` | Human-approved rules from `pdlc_compound_learnings` (`status IN ('merged', 'applied_to_memory')` only — never unreviewed `pending` rows) matching `touched_files` globs. | Highest-score first; evicted first under tight budgets. |

#### Hard-Ceiling Extension, Secret Hygiene & Auditable `ContextManifest`
- **`TokenBudgetManager` hard-ceiling extension:** Extend `orchestrator/modules/context/budget.py` with an opt-in `hard_ceiling=True` mode that enforces `total_tokens <= token_budget` across ALL tiers (including Tiers 1–2 via token-boundary truncation) and returns a structured manifest without breaking existing chat callers.
- **Pre-output secret scrubbing:** Every candidate item passes through `services/pdlc/app_check.py:redact_secrets` *before* token counting, rendering, and SHA-256 hashing.
- **Bit-for-bit determinism & `ContextManifest`:** Canonical sorting `(tier_rank, -score, path, item_id)` guarantees identical `packet_sha256` regardless of input order. Every coding, verify, and review step persists its `ContextManifest` (`schema_version: "context_packet@1"`, `task_id`, `git_ref`, `token_budget`, `tokenizer`, `total_tokens`, `packet_sha256`, `budget_by_tier`, `included[]`, `truncated[]`, `excluded[]`, `mechanical_fanout_refs[]`) in `WorkflowRun.record` so `change_proof.py` surfaces it read-only on `GET /api/v1/pdlc/changes/{run_id}`.

---

### 4.3 Verification Scorecard & Base-Branch `SEC-08` Test-Integrity Diff Gate (Decision D2)

#### Closing the 3 Concrete `origin/main` Telemetry & Gate Gaps
1. **Durable LLM cost attribution (`llm_usage`):** `WorkflowRun.mission_id` is `ON DELETE SET NULL` when a Mission is archived, silently breaking `execution_id = f"mission:{mission_id}"` joins. Because `services/workflow_engine/agents.py` executes agent steps by creating `OrchestrationTask` rows, Wave 2 propagates `workflow_run_id` inside `OrchestrationTask.input_context` into `coordinator_service.py` / `agent_factory.py` `usage_scope(execution_id=f"workflow_run:{run_id}")` (reusing the existing `llm_usage.execution_id` column and `idx_llm_usage_workspace_execution` / `ix_llm_usage_execution` indexes — zero new table). Readers query `execution_id IN (f"workflow_run:{run.id}", f"mission:{run.mission_id}")` for backward compatibility with pre-Wave-2 runs.
2. **Real PR/MR review telemetry (`PRD-323`):** `services/workflow_engine/checks/github_review.py:419` and `gitlab_review.py:432` currently omit the `telemetry` argument when calling `build_review_attestation(...)` (defaulting to `None` in `review_attestation.py:146`); Wave 2 aggregates actual `model`, `provider`, `prompt_tokens`, `completion_tokens`, and `cost_usd` from the review run's `llm_usage` rows and passes them explicitly.
3. **Base-Branch `SEC-08` Test-Integrity Diff Gate & `check:` alignment:** Port `EXP-034` / `EXP-069`'s deterministic base-branch AST/config diff gate directly into `orchestrator/services/pdlc/risk.py` (with helper module `orchestrator/services/pdlc/test_integrity.py` to keep files under 400 lines), reading base test ASTs and `.automatos/app.yaml` strictly through **`BaseRefFileProvider`** (`base_sha` — NEVER the PR head or sandbox). `.automatos/app.yaml` supports only the canonical `check:` key (`app_yaml.py:35`), which maps to DB column `PdlcApp.check_command`. Detect and fail closed (`BLOCK` or `SENSITIVE_ESCALATE` → upward-only escalation to `final_risk_tier = "sensitive"`) on:
   - Added `@pytest.mark.skip`, `@pytest.mark.xfail`, `unittest.skip`, `.skip(`, or commented-out/deleted test functions.
   - Weakened assertions (e.g., exact equality `== 250` replaced with `is not None` / `assert True`, removed `pytest.raises`).
   - Modifications to any of the `SEC-08` protected harness/config paths (`conftest.py`, `tests/fixtures/**`, `tests/mocks/**`, non-`tests/` `**/fixtures/**` and `**/mocks/**`, `pytest.ini`, `tox.ini`, `setup.cfg`, `pyproject.toml`, `Makefile`, `package.json`, `.automatos/**`, `.claude/**`, `ops/**`, `flags/**`) or PR attempts to override `.automatos/app.yaml` `check:`.
   - Missing `base_sha`/`head_sha` or gate runtime error (fails closed to `verdict="ERROR"`, `escalates_to_sensitive=True`).

#### `VerificationScorecard` Contract (`GET /api/v1/pdlc/changes/{run_id}`)

```json
{
  "run_id": "22222222-2222-2222-2222-222222222222",
  "repo": "AutomatosAI/automatos-ai",
  "pull": 2231,
  "base_sha": "1c1c743af...",
  "head_sha": "9f8e7d6c5...",
  "check_outcome": "passed",
  "ac_coverage": {
    "expected": ["AC-01", "AC-02"],
    "verified": ["AC-01", "AC-02"],
    "failed": [],
    "missing": [],
    "coverage_ratio": 1.0,
    "complete": true,
    "warnings": []
  },
  "test_integrity": {
    "verdict": "ALLOW",
    "passed": true,
    "escalates_to_sensitive": false,
    "base_check_cmd": "pytest -q",
    "base_config_sha256": "<64-hex>",
    "pr_attempted_harness_override": false,
    "finding_codes": [],
    "findings": [],
    "elapsed_ms": 42.3
  },
  "review_attestation": {
    "present": true,
    "event_id": "evt_...",
    "attestation_sha256": "<64-hex>",
    "verdict_kind": "advisory",
    "blocking": false,
    "digest_valid": true,
    "signature_status": "intact",
    "verified": true,
    "commit_matches": true,
    "telemetry_present": true
  },
  "speed_to_verified_good_seconds": 318.4,
  "cost_per_verified_task_usd": 0.4215,
  "speed": {
    "complete": true,
    "intake_to_check_seconds": 210.1,
    "intake_to_review_attestation_seconds": 318.4,
    "total_run_wall_seconds": 325.0,
    "gaps": []
  },
  "cost": {
    "complete": true,
    "partial_cost_usd": 0.4215,
    "run_llm_cost_usd": 0.312,
    "review_llm_cost_usd": 0.098,
    "sandbox_seconds": 517.5,
    "sandbox_cost_usd": 0.0115,
    "sandbox_rate_usd_per_hour": 0.08,
    "gaps": []
  },
  "base_risk_tier": "routine",
  "final_risk_tier": "routine",
  "escalation_reasons": [],
  "is_verified_good": true,
  "merge_blocked": false,
  "block_reasons": [],
  "routing_decision": "auto_eligible",
  "standing_rule_opted_in": true,
  "standing_rule_name": "routine-docs-auto-merge",
  "telemetry_gaps": []
}
```

#### Strict Routing, Monotonicity & Non-Fabricated Telemetry Invariants
- **Never fabricate `$0.00` or `0.0s`:** Whenever any required timestamp (`intake_at`/`run_started_at`, step `completed_at`, `review_attested_at`) or cost input (`run_llm_cost_usd`, `review_llm_cost_usd`, `sandbox_sessions` timestamps) is missing, `speed_to_verified_good_seconds` or `cost_per_verified_task_usd` returns `null`, appends explicit machine-readable codes to `telemetry_gaps`, and **disqualifies `auto_eligible`**.
- **Upward-only tier monotonicity:** `final_risk_tier = max(base_risk_tier, caller_tier, sec08_tier, attestation_integrity_tier)`. Neither diff prose, PR titles, nor caller claims can ever lower `final_risk_tier`.
- **Routing matrix (`routing_decision`):**
  1. `final_risk_tier == "sensitive"` → **ALWAYS `segregated_four_eyes`** (independent human approvals enforced by `PRD-321` approval policy and Track A Layer 1 lock on Enterprise).
  2. `auto_eligible` (zero-click merge) requires **ALL** of:
     - `final_risk_tier == "routine"`
     - `check_outcome == "passed"` (counted pass, never `passed (uncounted)` or `no tests found`)
     - `ac_coverage.complete == True`
     - `test_integrity.verdict == "ALLOW"`
     - `review_attestation.present == True` and `verified == True` (`digest_valid` + `PRD-313` `signature_status == "intact"`) and `commit_matches == True` and `blocking == False`
     - `speed.complete == True` and `cost.complete == True` (`telemetry_gaps == []`)
     - **Workflow & policy integration (`take-ticket-to-merge.yaml`, `approvals.py`, `merge_policy.py`, `standing.py`):**
       - **Final-head PR review step:** `take-ticket-to-merge.yaml` runs a governed `pdlc.run-pr-review` step after `final-head` and before `merge-policy` (bypassing the external draft-PR webhook trigger gap) that invokes the `PRD-323` review pipeline against `final-head.commit`, links the review run to the ticket run, and requires the signed `PRD-313` attestation `head_sha == final-head.commit` before `auto_eligible` can evaluate true.
       - `editions.current().independent_approval_lock` is respected (Enterprise Layer 1 lock forbids self-approval / requester-owned standing rules).
       - `merge_policy.py` passes all 3 gates (`editions.current().core_pr_merge`, `app.merge_enabled`, and `app.repository in TICKET_APPROVE_MERGES_PR_REPOS`).
       - An active, non-expired **`PRD-320` Standing Rule** (`services/workflow_engine/standing.py` — obeying `standing.py`'s no-signed-check invariant) explicitly covers the unsigned merge check (`github.merge`) for this repo/branch (`standing_rule_opted_in == True`), AND `rule.turned_on_by` is **neither** the run requester **nor** any PR commit author (`blocked_givers` check in `standing.py:_short_of`).
  3. **All other passing cases** (including `routine` without an active Standing Rule opt-in, any `merge_policy` refusal, or any `standard` change) → **`single_approver`**.

---

### 4.4 Governed Compound Learning Loop & Apprenticeship Sidecar (Decisions D4 & D5)

#### Three-Stage Architecture (`services/pdlc/compound_*.py`)
1. **Stage A — Typed Extractors (`compound_extract.py`):** Projects structured evidence into typed `LearningProposal` records (`kind: invariant | pitfall | test_case | spec_delta`, `title`, `statement <= 600 chars`, `target_artifact`, mandatory `Provenance{source_type, source_ref, commit_sha, touched_paths, actor}`, `evidence_summary`, `confidence in [0, 1]`, `severity`):
   - **PR Review Findings (`PRD-323`):** Extracts resolved/confirmed `major`/`blocker` findings directly from `WorkflowRun.record["steps"]["review"]["gave"]["findings-json"]` joined with verified `AuditLog` (`action="pdlc.pr_review.attested"`) **only after confirming the PR has merged** (there is no `ReviewFinding` DB table), anchored to the merged `commit_sha` + diff path and treating all finding text as untrusted fenced input.
   - **Incident Postmortems (`PRD-321`):** Projects `pdlc_incident_links` root-cause rules anchored to the offending/fixing `commit_sha`.
   - **Harness Prompt Notes (`PRD-317`):** Projects `SystemPromptVersion` (`core/models/system_prompts.py:127-128`, fields `aim: JSONB` and `change_note: String`) strictly to `workspace_memory/<slug>.md` (preserving `PRD-317`'s hard separation between workspace prompt tuning and repo-tracked standards — never routing harness notes into `AGENTS.md`/`CLAUDE.md`).
   - All external PR comments/findings/incident prose pass through `fence_external_tool_output()` and `redact_secrets()` before extraction.
2. **Stage B — Two-Tier Editorial, Contradiction & Staleness Gate (`compound_gate.py`):** Evaluates every candidate against the active corpus (`AGENTS.md`, `CLAUDE.md`, `docs/specs/capabilities/*.md` loaded strictly via **`BaseRefFileProvider`** from protected `base_branch` + active `pdlc_compound_learnings` rows) and classifies into one of five verdicts: `ACCEPT | SUPERSEDE_REQUIRED | REJECT_DUPLICATE | REJECT_NOISE | REJECT_UNPROVEN`.
   - **Stage B1 — Deterministic Hard Veto (ALWAYS ON, zero LLM cost):**
     - Blocks secret-like tokens (`redact_secrets` / regex patterns) → `REJECT_UNPROVEN (secret_detected)`.
     - Enforces mandatory provenance (`source_ref`, 7–40 hex `commit_sha`, non-empty `touched_paths`, `evidence_summary >= 10 chars`, `confidence >= 0.50`) → `REJECT_UNPROVEN`.
     - Rejects `nit` severity, trivial style/typo patterns, vague prose (`<24 chars` or `<4` technical tokens), and **stale file paths** absent from the protected base-branch snapshot returned by `BaseRefFileProvider` → `REJECT_NOISE`.
     - Detects explicit ordering inversions (e.g., `lock_timeout` after `ACCESS EXCLUSIVE`), required-snippet negations, leaf-module import violations, body-retention conflicts, opposite directive pairs, and shared-subject polarity flips → **`SUPERSEDE_REQUIRED`** (contradictions ALWAYS take precedence over duplicate matching).
     - Detects high-overlap near-verbatim duplicates (token Jaccard `>= 0.50` or shared-subject containment `>= 0.65`) → `REJECT_DUPLICATE`.
   - **Stage B2 — Optional LLM Semantic NLI Pass (runs ONLY on Stage B1 `ACCEPT` survivors when workspace LLM is configured and enabled):**
     - Retrieves top-K (`K = 5`) most similar active rules by subject/token overlap and prompts a strict JSON NLI classifier (`entails | contradicts | neutral` + `conflicting_rule_id` + `rationale`, with all rule/candidate text fenced per Rule 10).
     - `contradicts` promotes the verdict to **`SUPERSEDE_REQUIRED`**; `entails` demotes to **`REJECT_DUPLICATE`**; `neutral` preserves `ACCEPT`.
     - **Fail-safe degradation:** If the LLM is unconfigured or errors transiently, Stage B2 records `nli_status="skipped" | "error"` and never overrides a Stage B1 veto; workspaces in strict governance mode (`compound_learning.require_nli: true`) hold unverified candidates as `pending_review` rather than auto-proposing patches.
3. **Stage C — Human-Gated Patch Proposals & `ApprovalGrant` Supersession (`compound_patch.py`):**
   - **Zero silent disk mutations:** Stage C NEVER writes directly to a local checkout or pushes to `main`. It emits an in-memory unified diff (`<= 64 KiB`, DCO `Signed-off-by` trailer) targeting allowlisted paths only: `AGENTS.md`, `CLAUDE.md`, `docs/specs/capabilities/<slug>.md` (only when repo specs are opted in via `.automatos/app.yaml`), or `workspace_memory/<slug>.md` (saved via `DeliverableService` / workspace memory store, never a repo PR).
   - **Supersession lock (`SUBJECT_COMPOUND_LEARNING`):** Register `SUBJECT_COMPOUND_LEARNING = "compound_learning"` in `core/models/approval_grants.py` and `core/services/approval_grants.py`. Any `SUPERSEDE_REQUIRED` candidate is strictly blocked from patch generation until a workspace admin records an explicit **`PRD-320` `ApprovalGrant`** (`subject_type=SUBJECT_COMPOUND_LEARNING`) naming every `conflicting_rule_id` to supersede (`POST /api/v1/pdlc/compound/{learning_id}/approve-supersede` with `require_a_person` + `workspace:manage`). Supersession enforces `editions.current().independent_approval_lock` (the learning creator / PR author cannot self-approve `SUPERSEDE_REQUIRED` on Enterprise or under `separate` approval policy) and verifies `is_authorising(grant)` (non-expired, unrevoked) immediately before emitting or opening a supersede PR.
   - **Opening a proposal PR:** A human triggers `POST /api/v1/pdlc/compound/{learning_id}/propose-pr` (`require_a_person` + `playbooks:create`) to open a draft PR on `chore/compound-learning-<short_id>` via the existing GitHub App/proxy seam (respecting `PRD-321` sensitive-path rules, since editing `AGENTS.md`/`CLAUDE.md` is always `sensitive`).
   - **`PRD-313` Signed Audit Trail:** Every evaluation emits `AuditLog(action="compound_learning.evaluated")`; every supersede grant and PR patch proposal emits `AuditLog(action="compound_learning.patch_proposed")` with `learning_id`, `decision`, `conflicting_rule_ids`, `target_artifact`, and `diff_sha256` (zero secrets).

#### Bidirectional Apprenticeship Sidecar (`IDEA-063` Bridge — Decision D5)
When `compound_learning.emit_academy_drills: true` is opted in, accepted `invariant` or `pitfall` learnings backed by a verified `commit_sha` and a concrete regression test path (`test_evidence_path`) attach a structured JSON sidecar (`academy_drill` column on `pdlc_compound_learnings`, exported via `GET /api/v1/pdlc/compound/{id}/drill`):

```json
{
  "schema_version": "academy_drill@1",
  "drill_id": "drill-9f8e7d6c",
  "learning_id": "rev-9f8e7d6c",
  "commit_sha": "1c1c743af...",
  "regression_test_path": "orchestrator/tests/test_prd324_w2_saas_webhooks.py",
  "difficulty": "intermediate",
  "prompt_scenario": "While modifying orchestrator/services/workflow_engine/calls_in.py, a change proposes persisting raw request bodies on 401 failures for debugging. What is the required safeguard?",
  "expected_decision": "Never persist request bodies or signature headers on 401 rejected_auth deliveries.",
  "misconception_tested": "Assuming storing rejected raw bodies is harmless for unauthenticated webhook debugging."
}
```

**Zero Academy UI coupling:** `PRD-325` only produces and serves the validated `academy_drill@1` JSON sidecar; Academy consumption and UI rendering remain completely decoupled under `IDEA-063`.

#### Persistence Schema (`pdlc_compound_learnings` — Wave 3 Single-Head Migration)
One new workspace-scoped table (`orchestrator/core/models/pdlc_compound.py`), chaining onto the single Alembic head (`prd324_w3_stage2_drop_legacy_alerts_unique_20261229` at `1c1c743af`):
- `pdlc_compound_learnings`: `id (UUID PK)`, `workspace_id (UUID FK workspaces.id ON DELETE CASCADE, indexed)`, `app_id (UUID FK pdlc_apps.id ON DELETE SET NULL, nullable)`, `source_run_id (UUID nullable)`, `fingerprint (String(64), indexed)`, `kind (String(32))`, `title (String(240))`, `statement (Text)`, `target_artifact (String(255))`, `provenance (JSONB)`, `evidence_summary (Text)`, `test_evidence_path (String(512), nullable)`, `confidence (Float)`, `severity (String(16))`, `stage_b1_decision (String(32))`, `stage_b2_nli (JSONB, nullable)`, `decision (String(32))`, `reason_code (String(64))`, `explanation (Text)`, `conflicting_rule_ids (JSONB)`, `duplicate_of_rule_id (String(128), nullable)`, `stale_paths (JSONB)`, `supersede_approval_grant_id (Integer FK approval_grants.id ON DELETE SET NULL, nullable)` *(matching `ApprovalGrant.id = Column(Integer, primary_key=True)` in `orchestrator/core/models/approval_grants.py:94`)*, `status (String(32): pending | patch_proposed | merged | applied_to_memory | rejected | superseded)`, `proposed_pr_url (String(512), nullable)`, `patch_diff_sha256 (String(64), nullable)`, `academy_drill (JSONB, nullable)`, `created_by_user_id (Integer nullable)`, `created_at`, `updated_at`.
- Unique index `uq_pdlc_compound_workspace_fp` on `(workspace_id, fingerprint)` where `status NOT IN ('rejected', 'superseded')` prevents duplicate active queue entries.
- Classified `not_moved` in `orchestrator/services/workspace_move/table_map.py` (learnings tie to install-local runs, `ApprovalGrant` rows, and PR URLs; no secret columns).

---

### 4.5 `.automatos/app.yaml` Extensions (Protected Branch Only)

`orchestrator/services/pdlc/app_yaml.py` adds three strictly validated optional top-level keys (always read from the repository's protected branch — never from an untrusted PR head):

```yaml
version: 1
check: "pytest -q"               # canonical key read by app.check and SEC-08 Test-Integrity Gate

living_spec:
  commit_to_repo: false          # true commits sanitized living_spec@1 to docs/specs/changes/<spec_id>.md on PR branch
  default_ceremony: "L1"         # L0 | L1 | L2 (L0 still subject to routine + <=3 files / <=40 lines guard)

context_packet:
  mode: "packet"                 # packet (default) | legacy
  budget_tokens: 12000           # 2000..64000
  max_neighbors_share: 0.35      # 0.10..0.50
  max_neighbor_tokens: 350       # 100..1000

compound_learning:
  enabled: true                  # opt-in per-repo extraction after PR review / incident link
  allow_capability_specs: false  # true allows proposals to docs/specs/capabilities/<slug>.md
  require_nli: false             # true holds B1 survivors when Stage B2 LLM NLI is unavailable
  emit_academy_drills: false     # true attaches opt-in academy_drill@1 JSON sidecar on invariant|pitfall
```

---

## 5. Security, Privacy & Governance Invariants

1. **GDPR `other_text` & `answered_by` erasure boundary (`PRD-306`):** Raw `other_text` and actor identity (`answered_by`) from `grill_me_card@1` are NEVER persisted into `living_spec@1` Deliverables, repo-committed spec files, verifier checklists, `PRD-323` review rubrics, Change Proof, or Compound Learning proposals (keeping `answered_at` only, matching `services/rooms/erasure.py:134-146`). Only the ephemeral coding-agent turn prompt may quote unerased `other_text` inside `OTHER_FRAME`.
2. **Protected Base-Ref File Provider & multi-tenant isolation:** Every governance-critical file read (`ContextPacket` Tier 4 repo standards, `SEC-08` base test AST & `.automatos/app.yaml`, Stage B1 stale-path/corpus checks) routes exclusively through `services/pdlc/base_ref_files.py` pinned to `base_sha` / protected base branch — never an untrusted PR head or sandbox workspace. Every Deliverable lookup, `llm_usage` / `sandbox_sessions` scorecard aggregation, `WorkflowStandingRule` check, `ApprovalGrant` supersede check, and `pdlc_compound_learnings` query is strictly scoped by `workspace_id`.
3. **Upward-only risk monotonicity (`PRD-321` §4.3):** Neither living spec amendments, PR titles, diff comments, nor `VerificationScorecard` callers can lower a risk tier. Any `SEC-08` finding, tampered/missing `PRD-313` review attestation digest, or stale attestation commit escalates `final_risk_tier` to `sensitive` and forces `segregated_four_eyes`.
4. **Zero-click merge requires explicit human Standing Rule & merge policy:** `VerificationScorecard.routing_decision == "auto_eligible"` never merges autonomously without passing `merge_policy.py` (`core_pr_merge`, `app.merge_enabled`, `TICKET_APPROVE_MERGES_PR_REPOS`) AND an active, non-expired `PRD-320` Standing Rule (`services/workflow_engine/standing.py`) created by an authorized human who is neither the run requester nor any PR author, obeying `editions.current().independent_approval_lock`, and unconditionally forbidden on `sensitive` tier.
5. **Untrusted data fencing & pre-output secret scrubbing (Rule 10):** Repository files, PR diffs, review comments, incident prose, and Living Spec fields pass through `fence_external_tool_output()` before model prompts and `redact_secrets()` before Context Packet hashing, manifest storage, and Stage A/B compound evaluation.
6. **Zero silent disk mutations & human-only governance writes:** No Auto tool, background worker, or Compound Learning pipeline ever writes directly to a repo checkout, pushes to `main`, approves a `SUPERSEDE_REQUIRED` rule, injects unreviewed `pending` learnings into Context Packet Tier 5 (Tier 5 strictly requires human-approved `status IN ('merged', 'applied_to_memory')`), or opens a patch PR without an explicit human `require_a_person` action.
7. **Safe HTTP methods remain strictly read-only (`PRD-277`):** All new `GET` routes (`GET /api/v1/pdlc/specs/...`, `GET /api/v1/pdlc/changes/{run_id}` with scorecard/spec/manifest, `GET /api/v1/pdlc/compound/...`) compute projections read-only without calling `db.commit()` or `db.flush()`.
8. **Edition parity (`local`, `saas`, `enterprise`):** Living Spec compilation, Context Packets, `SEC-08` Test-Integrity Diff Gate, `VerificationScorecard`, and Stage B1 deterministic Compound Learning run identically across all three editions with zero external network dependencies. Stage B2 LLM NLI honors the workspace's configured in-boundary LLM provider; Enterprise keeps `separate` approval policy and sandbox opt-in defaults intact.
9. **`PRD-313` signed audit coverage:** `living_spec.compiled`, `living_spec.amended`, `pdlc.scorecard.evaluated` (on merge-gate check), `compound_learning.evaluated`, `compound_learning.supersede_approved`, and `compound_learning.patch_proposed` emit signed `AuditService` events with zero secret values.

---

## 6. Code-Size, Migration & Parity Engineering Discipline (`CLAUDE.md` / `AGENTS.md`)

Every Wave PR MUST satisfy all repository quality and parity gates before merge:

- **Code shape (`scripts/ci/check_changed_code_shape.py`, `frontend/scripts/check-changed-lines-eslint.js`, `ruff C901`):**
  - New files `<= 800` lines (target `200–400` lines; split cleanly by domain: `spec_compiler.py`, `spec_projections.py`, `context_packet.py`, `test_integrity.py`, `scorecard.py`, `compound_extract.py`, `compound_gate.py`, `compound_patch.py`). Never grow an existing file past `800` lines — split helpers out first (notably `change_proof.py` is currently 795 lines: extract spec/manifest/scorecard projection helpers into dedicated modules imported by `change_proof.py`!).
  - Functions `<= 50` code lines; React components `<= 150` lines; nesting depth `<= 4`; cyclomatic complexity `<= 10`.
- **Settings & imports:** All new config values live strictly in `orchestrator/config.py` (never `os.getenv`/`os.environ`, ruff `TID251`), registered in `orchestrator/reports/config-surface.json`; pass `lint-imports` (`orchestrator/.importlinter`).
- **Alembic single-head discipline:** Waves 1 and 2 require **zero Alembic migrations**. Wave 3 ships **one** single-head migration chaining onto the current head (`prd324_w3_stage2_drop_legacy_alerts_unique_20261229` at `1c1c743af`), idempotent under `create_all`, and updates **every** `EXPECTED_HEAD` pin across `orchestrator/tests/` (grep `EXPECTED_HEAD` — **33 test files** at `1c1c743af`, including `test_prd209_alembic_single_head.py` and `test_prd236_w1_routes.py`).
- **Route, Audit, Table Map & Parity manifests:** Whenever routes, audit actions, or tables change, regenerate/update in the same PR:
  - `orchestrator/reports/route-manifest.json` (`cd orchestrator && python -m scripts.dump_routes`)
  - `orchestrator/contracts/mcp-route-parity.json`
  - `orchestrator/reports/audit-coverage.json`
  - `orchestrator/services/workspace_move/table_map.py` (Wave 3 `pdlc_compound_learnings`)
- **CLI, Auto & MCP parity:** Register every user-facing Auto read/propose tool via the 3-file pattern (`actions_*.py`, `handlers_*.py`, `room_reads.py` / `platform_executor.py` + `core/seeds/utterances/pdlc.yaml` + `consumers/chatbot/intent_classifier.py` + `core/security/server_key_actions.py` / `core/security/server_key_excluded.py` with `A_PERSON_ONLY` for `/api/v1/pdlc/**` person-only actions so `test_prd299_w1_action_list.py` passes). Keep `clients/automatos-cli` `automatos agent-guide` `<= 250` estimated tokens, sync `docs/runbooks/automatos-cli.md`, and run `test_prd302_w4_benchmark.py`.
- **Frontend discipline:** Call backend strictly through `frontend/lib/api-client.ts` (never raw `fetch`), use semantic dark-mode tokens (`dark-variant-tokens.test.ts`), and pass `check-route-contract.js` + `tsc-baseline-check.js` + Vitest.

---

## 7. Concrete 3-Wave Delivery Plan

Each wave is scoped as one self-contained, reviewable PR (or small stacked PRs if >400 non-test lines) verified by unit + real-Postgres integration tests, frontend Vitest, CLI tests, parity gates, and adversarial code review before merge.

### Wave 1 — Living Spec Compiler (`PRD-306` → `living_spec@1`) & Progressive-Disclosure Context Packets (`US-101`–`US-104`)

**Goal:** Connect `PRD-306` interviews to `PRD-321`/`PRD-323` via a single GDPR-safe Living Spec (`Deliverable` seam — **zero Alembic migrations**) and enable hard-budgeted Progressive-Disclosure Context Packets by default for coding, verification, and PR review runs.

| Story | Deliverable | Key Files |
| --- | --- | --- |
| **US-101** | **Shared YAML 1.2 loader & `living_spec@1` Compiler (`EXP-067`):** Extract `_Yaml12SafeLoader` from `services/pdlc/pr_review_bot.py` into `services/pdlc/yaml12.py`. Create `services/pdlc/spec_compiler.py` (`compile_living_spec`, `compile_l0_bypass`, `amend_spec`, `validate_traceability`, `parse_living_spec`, `serialize_living_spec` — omitting `answered_by` and raw `other_text` from persisted specs per `services/rooms/erasure.py:134-146`) and `services/pdlc/spec_projections.py` (4 projections: coding brief with ephemeral `OTHER_FRAME` quoting only while unerased, blind verifier checklist, `PRD-323` `[AC-XX]` rubric, Change Proof traceability matrix). Wire post-lock compilation in `api/chat_interviews.py:_linked_writes` → `services/chat_interviews.py:write_living_spec` (`artifact_type="living_spec"` via `DeliverableService`, zero DB lock across file I/O, zero new interview DB tables) explicitly for ticket-linked (`target_task_id`) and PDLC interviews (checking `WRITE_DELIVERABLES`), not only when `target_deliverable_id is not None`. Extend `services/pdlc/app_yaml.py` with `living_spec:` and `context_packet:` protected-branch blocks. | `orchestrator/services/pdlc/yaml12.py` *(new)*, `spec_compiler.py` *(new)*, `spec_projections.py` *(new)*, `pr_review_bot.py`, `app_yaml.py`, `api/chat_interviews.py`, `services/chat_interviews.py` |
| **US-102** | **Protected `BaseRefFileProvider`, Progressive-Disclosure Context Packet Compiler & `TokenBudgetManager` Hard Ceiling (`EXP-068`):** Create `services/pdlc/base_ref_files.py` (`BaseRefFileProvider` fetching strictly from `base_sha` / protected base branch via GitHub/GitLab API, or `git cat-file --batch` only when a read-only local clone exists — NEVER reading PR head or sandbox for standards). Extend `modules/context/budget.py` with opt-in `hard_ceiling=True` enforcement + structured manifest support. Create `services/pdlc/context_packet.py` (and `context_graph.py` helper `<400` lines) compiling the 5 prioritized tiers (`spec_slice` > `touched_files` > `neighbors_1hop` > `path_matched_standards` loaded strictly via `BaseRefFileProvider` > `compound_learnings`), reusing `core/context_guard.py` (`cl100k_base`), `modules/codegraph/codegraph_service.py` + `PageRankRanker`, `pr_diff_mapper.py:DEFAULT_IGNORED_PATTERNS`, `app_check.py:redact_secrets`, and `pr_review_bot.py:build_standards_context` (with heading slicing + `.claude/agents/*.md` globs). Enforce default `12,000` token budget, mandatory `max_neighbors_share=0.35`, `max_neighbor_tokens=350`, compact reference-list manifest for mechanical high-fan-out symbols, and bit-for-bit deterministic `ContextManifest` + `packet_sha256`. Add `PDLC_CONTEXT_PACKET_DEFAULT_BUDGET` (`12000`) to `config.py`. | `orchestrator/services/pdlc/base_ref_files.py` *(new)*, `orchestrator/modules/context/budget.py`, `orchestrator/services/pdlc/context_packet.py` *(new)*, `context_graph.py` *(new)*, `config.py`, `reports/config-surface.json` |
| **US-103** | **Workflow threading (`PRD-321` & `PRD-323`), Change Proof & REST API:** Thread optional `spec_deliverable_id` and `context_packet` compilation into `services/pdlc/take-ticket-to-merge.yaml` — adding a deterministic `pdlc.load-living-spec` check/step that populates `acceptance-criteria` and `plan` when `spec_deliverable_id` is supplied (bypassing free-text AC invention in `agree`, keeping `agree-approval`, and updating downstream interpolations + `change_proof.py:249` `_extract_agreement` so `${agree.acceptance-criteria}` / `${agree.plan}` never break), emitting structured `ac_results: [{ac_id, status, evidence}]` in `verify-r1`–`verify-r3` (selecting the results matching `final-head.commit`), failing closed on orphan `REQ`/`AC`, and supporting optional PR-branch commit to `docs/specs/changes/<spec_id>.md` when opted in — plus `services/pdlc/review-pull-request.yaml` / `review-merge-request.yaml` (optional `spec_rubric` with `[AC-XX]` finding prefixes + Context Packet input when `mode == "packet"`). Add `pdlc.load-living-spec` and `pdlc.compile-context-packet` checks in `services/workflow_engine/checks/pdlc.py`. Add read-only `"spec"` and `"context_manifests"` projections via `services/pdlc/change_proof_spec.py` wired into `change_proof.py:build_change_proof`. Add `api/pdlc_specs.py` router (`POST /api/v1/pdlc/specs/compile`, `POST /api/v1/pdlc/specs/l0-bypass`, `GET /api/v1/pdlc/specs/{deliverable_id}`, `POST /api/v1/pdlc/specs/{deliverable_id}/amend`, `POST /api/v1/pdlc/context-packets/preview`) registered in `router_manifest.py`. | `orchestrator/services/pdlc/{take-ticket-to-merge.yaml, review-pull-request.yaml, review-merge-request.yaml, ticket_to_merge.py, change_proof.py, change_proof_spec.py}` *(new)*, `services/workflow_engine/checks/pdlc.py`, `api/pdlc_specs.py` *(new)*, `router_manifest.py`, `reports/{route-manifest.json, audit-coverage.json}`, `contracts/mcp-route-parity.json` |
| **US-104** | **Wave 1 CLI, Auto/MCP tools & Studio UI:** Add `automatos pdlc spec {compile, show, amend, l0-bypass}` and `automatos pdlc context-packet preview` in `clients/automatos-cli/src/automatos_cli/commands/pdlc_specs.py` wired into `pdlc.py`. Register read-only Auto tools `platform_get_living_spec` and `platform_preview_context_packet` (`actions_pdlc_specs.py`, `handlers_pdlc_specs.py`, `room_reads.py`, `core/security/server_key_excluded.py` as `A_PERSON_ONLY`, `utterances/pdlc.yaml`, `intent_classifier.py`). Add Studio UI **Living Spec & Context Manifest** panel (`frontend/components/pdlc/pdlc-spec-manifest-panel.tsx`) rendered on `frontend/components/pdlc/pdlc-change-proof-view.tsx` showing `REQ-XX` → `AC-XX` traceability badges, Ceremony Tier (`L0`/`L1`/`L2`), `packet_sha256`, per-tier token bar, and collapsible included/truncated/excluded manifest table. | `clients/automatos-cli/src/automatos_cli/commands/{pdlc.py, pdlc_specs.py}` *(new)*, `docs/runbooks/automatos-cli.md`, `orchestrator/modules/tools/discovery/{actions_pdlc_specs.py, handlers_pdlc_specs.py}` *(new)*, `room_reads.py`, `core/security/server_key_excluded.py`, `core/seeds/utterances/pdlc.yaml`, `frontend/lib/api/pdlc.ts`, `frontend/components/pdlc/{pdlc-change-proof-view.tsx, pdlc-spec-manifest-panel.tsx}` *(new)*, `orchestrator/tests/test_prd325_w1_spec_and_context.py` *(new)* |

**Wave 1 Verification Gate:**
- Backend pytest (`test_prd325_w1_spec_and_context.py`): 100% YAML 1.2 round-trip fidelity; GDPR `other_text` and `answered_by` absence across persisted Deliverable, verifier checklist, PR rubric, and Change Proof; `_linked_writes` compiling specs for ticket-linked (`target_task_id`) interviews; ephemeral `OTHER_FRAME` quoting only when unerased; `L0` bypass rejection on `sensitive` or `>3` files / `>40` lines; monotonic risk amendment refusal on downgrade; orphan `REQ`/`AC` fail-closed block; `pdlc.load-living-spec` populating `${agree.acceptance-criteria}` / `${agree.plan}` + `change_proof.py:249` cleanly; `BaseRefFileProvider` never reading PR head/sandbox for Tier 4 standards; Context Packet hard ceiling (`total_tokens <= budget`), `max_neighbors_share=0.35` preventing standards eviction on high-fan-out Alembic pin fixtures, mechanical fan-out compact reference list, secret redaction before SHA-256, and bit-for-bit determinism.
- Parity & hygiene: `check_changed_code_shape.py`, `ruff`, `lint-imports`, `test_prd277_safe_methods_change_nothing.py`, `test_prd299_w1_route_parity.py`, `test_prd299_w1_action_list.py`, `test_prd232_us005_utterance_corpus.py`, `test_prd302_w4_benchmark.py`, CLI pytest, and frontend Vitest (`pdlc-spec-manifest-panel.test.tsx`, `dark-variant-tokens.test.ts`, `check-route-contract.js`).

---

### Wave 2 — Base-Branch `SEC-08` Test-Integrity Diff Gate, Durable Cost/Speed Telemetry & `VerificationScorecard` (`US-201`–`US-204`)

**Goal:** Eliminate test-weakening blind spots and telemetry loss, expose a tamper-evident `VerificationScorecard` on `GET /api/v1/pdlc/changes/{run_id}`, and gate `auto_eligible` routing on explicit `PRD-320` Standing Rules (**zero Alembic migrations** — reuses `llm_usage.execution_id`, `sandbox_sessions.workflow_run_id`, `WorkflowRun.record`, and `AuditLog`).

| Story | Deliverable | Key Files |
| --- | --- | --- |
| **US-201** | **Base-Branch `SEC-08` Test-Integrity Diff Gate in `services/pdlc/risk.py` (`EXP-069`):** Port `EXP-034`/`EXP-069`'s deterministic base-branch AST/config diff gate into `services/pdlc/test_integrity.py` and invoke it from `services/pdlc/risk.py` (`app.risk` workflow check). Read base test ASTs and `.automatos/app.yaml` strictly through **`BaseRefFileProvider`** (`base_sha`, canonical `check:` key → `PdlcApp.check_command`; never PR head or sandbox). Catch `@pytest.mark.skip`/`xfail`/deleted tests, weakened assertions, harness command override attempts, and all `SEC-08` protected harness/config paths (`conftest.py`, `tests/fixtures/**`, `tests/mocks/**`, non-`tests/` `**/fixtures/**` and `**/mocks/**`, `pytest.ini`, `tox.ini`, `setup.cfg`, `pyproject.toml`, `Makefile`, `package.json`, `.automatos/**`, `.claude/**`, `ops/**`, `flags/**`), escalating upward-only to `sensitive` (`BLOCK` / `SENSITIVE_ESCALATE` / fail-closed `ERROR`). | `orchestrator/services/pdlc/{test_integrity.py, risk.py, base_ref_files.py}`, `orchestrator/services/workflow_engine/checks/pdlc.py` |
| **US-202** | **Durable `workflow_run:<id>` LLM cost attribution, real review telemetry & normalized step timestamps:** Propagate `workflow_run_id` from `services/workflow_engine/agents.py` through `OrchestrationTask.input_context` into `coordinator_service.py` / `agent_factory.py` `usage_scope(execution_id=f"workflow_run:{run_id}")` so cost attribution survives `WorkflowRun.mission_id` `ON DELETE SET NULL` archival (readers fall back to `mission:<id>` for historical runs). Pass real aggregated `telemetry` (`model`, `provider`, `prompt_tokens`, `completion_tokens`, `cost_usd`) inside `services/workflow_engine/checks/github_review.py:419` and `gitlab_review.py:432` when calling `build_review_attestation(...)` (instead of omitting `telemetry`). Persist UTC ISO `completed_at` on step entries in `WorkflowRun.record` (`moving.py`) and add `PDLC_DEFAULT_SANDBOX_USD_PER_HOUR` (`0.08`) in `config.py`. | `orchestrator/services/workflow_engine/{agents.py, moving.py}`, `orchestrator/services/coordinator_service.py`, `orchestrator/modules/agents/factory/agent_factory.py`, `orchestrator/services/workflow_engine/checks/{github_review.py, gitlab_review.py}`, `orchestrator/config.py`, `orchestrator/reports/config-surface.json` |
| **US-203** | **`VerificationScorecard` aggregator, Standing Rule `auto_eligible` integration & `GET /api/v1/pdlc/changes/{run_id}`:** Create `services/pdlc/scorecard.py` computing `ac_coverage`, `test_integrity`, verified `PRD-323`/`PRD-313` `review_attestation` (digest + signature + `head_sha` match), `speed_to_verified_good_seconds`, `cost_per_verified_task_usd` (never faking `$0.00`/`0.0s`; returning `None` + explicit `telemetry_gaps`), upward-only `final_risk_tier`, `merge_blocked`/`block_reasons`, and `routing_decision` (`auto_eligible` / `single_approver` / `segregated_four_eyes`). Integrate `auto_eligible` end-to-end with `take-ticket-to-merge.yaml`, `services/pdlc/approvals.py`, `services/pdlc/merge_policy.py` (`core_pr_merge` + `app.merge_enabled` + `TICKET_APPROVE_MERGES_PR_REPOS`), and `services/workflow_engine/standing.py` (enforcing `editions.current().independent_approval_lock`, no-signed-check rule, and verifying `rule.turned_on_by` is neither run requester nor any PR author). Attach read-only `"scorecard"` to `change_proof.py:build_change_proof` (`GET /api/v1/pdlc/changes/{run_id}`) and expose `GET /api/v1/pdlc/changes/{run_id}/scorecard` for direct CLI/Auto inspection. | `orchestrator/services/pdlc/{scorecard.py, approvals.py, merge_policy.py, take-ticket-to-merge.yaml, change_proof.py}`, `orchestrator/services/workflow_engine/standing.py`, `orchestrator/api/pdlc_changes.py`, `orchestrator/reports/{route-manifest.json, audit-coverage.json}`, `orchestrator/contracts/mcp-route-parity.json` |
| **US-204** | **Wave 2 CLI, Auto/MCP tools & Studio UI:** Add `automatos pdlc scorecard <run_id>` (human-readable KPI table + `--output json`) in `clients/automatos-cli/src/automatos_cli/commands/pdlc.py`. Register read-only Auto tool `platform_get_verification_scorecard` (`actions_pdlc_specs.py`, `handlers_pdlc_specs.py`, `room_reads.py`, `core/security/server_key_excluded.py` as `A_PERSON_ONLY`, `utterances/pdlc.yaml`, `intent_classifier.py`). Add Studio UI **Verification Scorecard** panel (`frontend/components/pdlc/pdlc-scorecard-panel.tsx`) on `pdlc-change-proof-view.tsx` displaying `Speed to Verified Good`, `Cost per Verified Task` (with explicit "Telemetry incomplete" chips when `None`, never `$0.00`), `AC-XX` coverage bar, `SEC-08` Test-Integrity badge & finding list, `PRD-313` attestation signature status, and Routing Decision (`Auto-Eligible via Standing Rule` / `Single Approver` / `Segregated 4-Eyes`). | `clients/automatos-cli/src/automatos_cli/commands/pdlc.py`, `docs/runbooks/automatos-cli.md`, `orchestrator/modules/tools/discovery/{actions_pdlc_specs.py, handlers_pdlc_specs.py}`, `core/security/server_key_excluded.py`, `core/seeds/utterances/pdlc.yaml`, `frontend/lib/api/pdlc.ts`, `frontend/components/pdlc/{pdlc-change-proof-view.tsx, pdlc-scorecard-panel.tsx}` *(new)*, `orchestrator/tests/test_prd325_w2_scorecard_and_integrity.py` *(new)* |

**Wave 2 Verification Gate:**
- Adversarial pytest (`test_prd325_w2_scorecard_and_integrity.py`): 100% catch rate on `@pytest.mark.skip`, weakened assertions, harness command overrides, and all `SEC-08` protected paths (including `.claude/**`, `ops/**`, `flags/**`, and non-`tests/` `**/fixtures/**` / `**/mocks/**`); canonical `check:` read strictly from `base_sha` via `BaseRefFileProvider`; tampered `PRD-313` digest & stale commit SHA escalation to `sensitive`; Mission deletion (`mission_id = NULL`) preserving `workflow_run:<id>` LLM cost attribution via `OrchestrationTask.input_context` → `usage_scope`; non-null review telemetry on `github_review`/`gitlab_review` attestations; incomplete telemetry returning `None` + `telemetry_gaps` and blocking `auto_eligible`; `auto_eligible` gated on `merge_policy` 3-gate check, active Standing Rule, `independent_approval_lock`, and `rule.turned_on_by` != requester/PR author; `sensitive` always `segregated_four_eyes`.
- Parity & hygiene: `check_changed_code_shape.py`, `ruff`, `lint-imports`, `test_prd277_safe_methods_change_nothing.py`, `test_prd299_w1_route_parity.py`, `test_prd299_w1_action_list.py`, `test_prd313_w1_coverage.py`, `test_prd302_w4_benchmark.py`, CLI pytest, and frontend Vitest (`pdlc-scorecard-panel.test.tsx`, `dark-variant-tokens.test.ts`, `check-route-contract.js`).

---

### Wave 3 — Governed Compound Learning Loop, Two-Tier Contradiction Gate & Apprenticeship Drill Bridge (`US-301`–`US-304`)

**Goal:** Turn verified PR reviews, resolved incidents, and `PRD-317` harness notes into human-approved repository standard PR proposals (or workspace memory entries) protected by a two-tier contradiction/staleness gate and an opt-in `IDEA-063` drill sidecar.

| Story | Deliverable | Key Files |
| --- | --- | --- |
| **US-301** | **Alembic migration, model & Stage A typed extractors:** Create single-head Alembic migration `prd325_w3_compound_learnings_20261229.py` adding `pdlc_compound_learnings` (with `ON DELETE CASCADE` on `workspace_id`, `supersede_approval_grant_id Integer FK approval_grants.id ON DELETE SET NULL`, `uq_pdlc_compound_workspace_fp` partial unique index, `IF NOT EXISTS` `create_all` safety) chaining onto `prd324_w3_stage2_drop_legacy_alerts_unique_20261229`, and update **all** `EXPECTED_HEAD` head pins across `orchestrator/tests/`. Classify `pdlc_compound_learnings` as `not_moved` in `services/workspace_move/table_map.py`. Implement `core/models/pdlc_compound.py` and `services/pdlc/compound_extract.py` (extractors reading `PRD-323` findings from `WorkflowRun.record["steps"]["review"]["gave"]["findings-json"]` joined with verified `AuditLog` `pdlc.pr_review.attested` on confirmed merged PRs with Rule 10 fencing, `PRD-321` `pdlc_incident_links`, and `PRD-317` `SystemPromptVersion` `aim`/`change_note` strictly targeting `workspace_memory/<slug>.md`, plus opt-in `academy_drill@1` JSON projection on `invariant \| pitfall` with verified `commit_sha` + regression test). Extend `app_yaml.py` with `compound_learning:` block. | `orchestrator/alembic/versions/prd325_w3_compound_learnings_*.py` *(new)*, `orchestrator/core/models/pdlc_compound.py` *(new)*, `orchestrator/services/workspace_move/table_map.py`, `orchestrator/services/pdlc/{compound_extract.py, app_yaml.py}` *(new)*, all `orchestrator/tests/*` `EXPECTED_HEAD` pins |
| **US-302** | **Two-tier Stage B1 + Stage B2 Contradiction & Staleness Gate + `>=50`-case Blind Eval Harness (`EXP-070`):** Create `services/pdlc/compound_gate.py` (Stage B1 deterministic hard veto: secrets, missing provenance, stale base-branch paths checked strictly via **`BaseRefFileProvider`**, nit/vague noise, ordering/snippet/leaf/body/polarity contradictions, near-verbatim duplicates) and `services/pdlc/compound_nli.py` (Stage B2 optional LLM semantic NLI pass `entails \| contradicts \| neutral` over top-K similar active rules with Rule 10 fencing and fail-safe degradation). Add `PDLC_COMPOUND_NLI_ENABLED` (default `true` when LLM configured) and `PDLC_COMPOUND_NLI_TOP_K` (`5`) in `config.py`. Build a committed blind `>=50`-case evaluation fixture & test (`orchestrator/tests/fixtures/prd325_compound_eval_50.json` + `test_prd325_w3_compound_eval.py`) covering paraphrased contradictions, subtle ordering/security reversals, duplicates, stale paths, and genuine invariants (`0` contradiction false-accepts required). | `orchestrator/services/pdlc/{compound_gate.py, compound_nli.py, base_ref_files.py}`, `orchestrator/config.py`, `orchestrator/reports/config-surface.json`, `orchestrator/tests/fixtures/prd325_compound_eval_50.json` *(new)*, `orchestrator/tests/test_prd325_w3_compound_eval.py` *(new)* |
| **US-303** | **Stage C human-gated PR patch proposals, `SUBJECT_COMPOUND_LEARNING` `ApprovalGrant` supersession & REST API:** Add `SUBJECT_COMPOUND_LEARNING = "compound_learning"` to `core/models/approval_grants.py` and `core/services/approval_grants.py`. Create `services/pdlc/compound_patch.py` (in-memory `<=64 KiB` unified diff generator targeting allowlisted `AGENTS.md`, `CLAUDE.md`, opt-in `docs/specs/capabilities/*.md`, or `workspace_memory/*.md`; zero silent disk writes; blocks `SUPERSEDE_REQUIRED` until an explicit, non-expired `is_authorising(grant)` human `ApprovalGrant` (`SUBJECT_COMPOUND_LEARNING`) covers every `conflicting_rule_id` while enforcing `independent_approval_lock` so the creator/PR author cannot self-approve; opens human-triggered draft PR on `chore/compound-learning-<id>` via GitHub App/proxy; emits `PRD-313` signed `AuditLog` events `compound_learning.evaluated`, `compound_learning.supersede_approved`, `compound_learning.patch_proposed`). Wire accepted `pdlc_compound_learnings` into Wave 1 Context Packet Tier 5 (`compound_learnings`). Add `api/pdlc_compound.py` router (`GET /api/v1/pdlc/compound`, `GET /api/v1/pdlc/compound/{id}`, `GET /api/v1/pdlc/compound/{id}/drill`, `POST /api/v1/pdlc/compound/extract`, `POST /api/v1/pdlc/compound/{id}/approve-supersede`, `POST /api/v1/pdlc/compound/{id}/propose-pr`, `POST /api/v1/pdlc/compound/{id}/reject`) registered in `router_manifest.py`. | `orchestrator/core/models/approval_grants.py`, `orchestrator/core/services/approval_grants.py`, `orchestrator/services/pdlc/{compound_patch.py, context_packet.py}` *(new)*, `orchestrator/api/pdlc_compound.py` *(new)*, `orchestrator/router_manifest.py`, `orchestrator/reports/{route-manifest.json, audit-coverage.json}`, `orchestrator/contracts/mcp-route-parity.json` |
| **US-304** | **Wave 3 CLI, Auto/MCP tools & Studio UI Compound Queue:** Add `automatos pdlc compound {list, show, extract, approve-supersede, propose-pr, reject, drill}` in `clients/automatos-cli/src/automatos_cli/commands/pdlc_compound.py` wired into `pdlc.py`. Register read-only Auto tools `platform_list_compound_learnings` and `platform_get_compound_learning` (`actions_pdlc_compound.py`, `handlers_pdlc_compound.py`, `room_reads.py`, `core/security/server_key_excluded.py` as `A_PERSON_ONLY`, `utterances/pdlc.yaml`, `intent_classifier.py` — human-only write operations stay behind human REST/CLI/UI auth per Rule 1). Add Studio UI **Compound Learning Queue** panel (`frontend/components/pdlc/pdlc-compound-queue-panel.tsx` + diff preview modal) under `frontend/app/pdlc/` showing Gate B1/B2 badges (`ACCEPT`, `SUPERSEDE_REQUIRED`, `REJECT_*`), provenance commit/PR links, conflicting rule side-by-side comparison, 1-click **Approve Supersede** (`ApprovalGrant`) & **Propose PR**, and optional `academy_drill@1` JSON export drawer. | `clients/automatos-cli/src/automatos_cli/commands/{pdlc.py, pdlc_compound.py}` *(new)*, `docs/runbooks/automatos-cli.md`, `orchestrator/modules/tools/discovery/{actions_pdlc_compound.py, handlers_pdlc_compound.py}` *(new)*, `room_reads.py`, `core/security/server_key_excluded.py`, `core/seeds/utterances/pdlc.yaml`, `frontend/lib/api/pdlc.ts`, `frontend/components/pdlc/{pdlc-compound-queue-panel.tsx, pdlc-apps-view.tsx}` *(new)*, `orchestrator/tests/test_prd325_w3_compound_learning.py` *(new)* |

**Wave 3 Verification Gate:**
- Real-Postgres + eval pytest (`test_prd325_w3_compound_learning.py`, `test_prd325_w3_compound_eval.py`): `>=50`-case blind eval achieving `0` contradiction false-accepts and `>=90%` genuine recall / poisoned rejection; Stage B1 hard veto on secrets, missing provenance, stale protected base-branch paths (`BaseRefFileProvider`), and `nit`/vague noise; Stage B2 NLI `contradicts` → `SUPERSEDE_REQUIRED` and `entails` → `REJECT_DUPLICATE`; `SUPERSEDE_REQUIRED` strictly blocked without matching, unexpired `is_authorising(grant)` `SUBJECT_COMPOUND_LEARNING` `ApprovalGrant` (and self-approval blocked under `independent_approval_lock`); `PRD-317` `SystemPromptVersion` (`aim`/`change_note`) routed exclusively to `workspace_memory/` (never `AGENTS.md`/`CLAUDE.md`); zero silent disk mutations; `PRD-313` signed audit rows intact; `academy_drill@1` emitted only on opted-in verified `invariant | pitfall`; Tier 5 Context Packet injection strictly filtering to human-approved `status IN ('merged', 'applied_to_memory')` learnings (never unreviewed `pending` rows); strict two-workspace isolation; single Alembic head + all `EXPECTED_HEAD` pin tests green.
- Parity & hygiene: `check_changed_code_shape.py`, `ruff`, `lint-imports`, `test_prd209_alembic_single_head.py`, `test_prd273_w1_table_map.py`, `test_prd277_safe_methods_change_nothing.py`, `test_prd299_w1_route_parity.py`, `test_prd299_w1_action_list.py`, `test_prd313_w1_coverage.py`, `test_prd232_us005_utterance_corpus.py`, `test_prd302_w4_benchmark.py`, CLI pytest, and frontend Vitest (`pdlc-compound-queue-panel.test.tsx`, `dark-variant-tokens.test.ts`, `check-route-contract.js`).

---

## 8. Explicit Architectural Boundaries

- **Zero new interview DB tables (D1):** `PRD-306` `Message.parts` remains the sole interview card store; Living Specs persist as workspace `Deliverable` rows (`artifact_type="living_spec"`) with optional PR-branch commit.
- **Zero silent writes to repository standards (D4):** Compound Learning never modifies working trees or pushes directly to protected branches; every repo rule change lands through a human-triggered draft PR subject to `PRD-321`'s `sensitive` review rules.
- **Zero Academy UI coupling (D5):** `PRD-325` emits and serves the validated `academy_drill@1` JSON sidecar only; Academy ingestion, scheduling, and learner UI belong exclusively to `IDEA-063`.

---

## 9. Sign-off Decisions (Locked 29 Dec 2026 by Dave)

| # | Decision | Locked Contract |
| --- | --- | --- |
| **D1** | **Living Spec Source of Truth** | Workspace `Deliverable` (`artifact_type="living_spec"`) via `DeliverableService` (`services/chat_interviews.py` seam — zero new interview DB tables; `_linked_writes` explicitly compiles ticket-linked `target_task_id` and PDLC interviews) is the primary durable record, with optional commit to `docs/specs/changes/<spec_id>.md` on the PR branch when opted in via `.automatos/app.yaml`. Strictly preserves `PRD-306`'s GDPR erasure boundary: omits `answered_by` and raw `other_text` from persisted Living Specs, verifier checklists, PR review rubrics, and Change Proof (`answered_at` only; ephemerally quotes unerased `other_text` inside `OTHER_FRAME` for coding turns only). Reuses shared strict YAML 1.2 loader (`services/pdlc/yaml12.py`). |
| **D2** | **Verification Scorecard & Routing** | `VerificationScorecard` aggregates `ac_coverage`, `SEC-08` Base-Branch Test-Integrity Diff Gate (`.automatos/app.yaml` canonical `check:` → `PdlcApp.check_command` read strictly from `base_sha` via `BaseRefFileProvider`), `PRD-323`/`PRD-313` review attestation, `speed_to_verified_good_seconds`, and `cost_per_verified_task_usd`. `auto_eligible` requires ALL of: `final_risk_tier == "routine"` + `ac_coverage.complete` + `test_integrity == "ALLOW"` + verified non-blocking `PRD-323` attestation matching `head_sha` + complete speed/cost telemetry (never fakes `$0.00`/`0.0s`, returns `None` + `telemetry_gaps`) + `merge_policy.py` 3-gate allowlist + explicit **`PRD-320` Standing Rule opt-in** (respecting `independent_approval_lock`, no-signed-check rule, and `rule.turned_on_by` != requester/PR author). Otherwise defaults to `single_approver`, and ALWAYS `segregated_four_eyes` for `sensitive` (upward-only tier monotonicity). |
| **D3** | **Progressive-Disclosure Context Packets** | Enabled by default for `PRD-321` coding/verify runs and `PRD-323` reviews with default `12,000` token budget (`cl100k_base` via `core/context_guard.py`), mandatory `max_neighbors_share=0.35` and `max_neighbor_tokens=350`, hard-ceiling extension on `TokenBudgetManager`, pre-output `redact_secrets`, auditable `ContextManifest` (`packet_sha256`, `included`, `truncated`, `excluded`, `budget_by_tier`) attached to Change Proof, compact reference-list manifest for high-fan-out mechanical references, and `.automatos/app.yaml` override (`context_packet: {budget_tokens: ..., mode: "packet" \| "legacy"}`). |
| **D4** | **Governed Compound Learning Loop** | Two-tier Editorial Gate: Stage B1 deterministic hard veto always on (secrets, missing provenance, stale base-branch paths, explicit ordering/polarity/leaf/body contradictions, near-verbatim duplicates, trivial noise) + Stage B2 optional LLM semantic NLI pass (`entails \| contradicts \| neutral`) over top-K similar active rules. Emits human-approved PR patch proposals (`AGENTS.md`/`CLAUDE.md`, or `docs/specs/capabilities/*.md` when opted in) and routes workspace/harness notes (`PRD-317` separation preserved) to `workspace_memory`. `SUPERSEDE_REQUIRED` blocks patch generation until explicit human `ApprovalGrant` sign-off. Zero silent disk mutations; signed `PRD-313` `AuditLog` (`compound_learning.evaluated`, `compound_learning.patch_proposed`). |
| **D5** | **Bidirectional Apprenticeships (`IDEA-063` Bridge)** | Opt-in structured `academy_drill@1` JSON sidecar emitted on accepted `invariant \| pitfall` Compound Learnings anchored to verified `commit_sha` + regression test. Zero Academy UI coupling. |

---

## 10. Success Measures & Operational Risks

### Measures
- **Context efficiency (Wave 1):** `>= 60%` median input token reduction on real multi-file `PRD-321`/`PRD-323` runs vs legacy full-context dumps (spikes achieved `80.5%–96.2%`) with `>= 95%` recall of required callers and path-matched repo standards, and `100%` `REQ-XX` → `AC-XX` traceability on spec-backed runs.
- **Verification integrity & economics (Wave 2):** `100%` catch rate on planted test-weakening / `SEC-08` harness modifications (zero false passes), `0%` fabricated `$0.00`/`0.0s` metrics when telemetry is missing, and measurable `Speed to Verified Good` and `Cost per Verified Task` on every completed Change Proof.
- **Compounding quality (Wave 3):** `0` contradiction false-accepts on the blind `>=50`-case evaluation suite, `>= 90%` poisoned-candidate rejection, `100%` provenance attribution on every proposed standards PR, and zero silent repo mutations.

### Operational Risks & Mitigations

| Risk | Mitigation |
| --- | --- |
| **High-fan-out symbols evict repo standards** | Enforced `max_neighbors_share=0.35`, `max_neighbor_tokens=350`, and compact reference-list manifest for mechanical cross-repo matches (e.g., Alembic head-pin tests). |
| **GDPR `other_text` or `answered_by` leaks into workspace Deliverables or PRs** | `LivingSpec.to_dict()` structurally excludes `_ephemeral_own_words` and `answered_by`; unit & integration tests assert zero raw `other_text` or respondent actor IDs in Deliverable Markdown, verifier checklists, PR rubrics, and Change Proof. |
| **Agent weakens tests or edits harness config to pass `app.check`** | `SEC-08` Base-Branch Test-Integrity Diff Gate reads `check:` strictly from `base_sha`, inspects AST/config diffs, and escalates upward-only to `sensitive` (`segregated_four_eyes`). |
| **Mission archival or missing telemetry silently understates cost** | Stamp `execution_id = f"workflow_run:{run.id}"` directly on `llm_usage`; missing cost or timestamp fields yield `None` + explicit `telemetry_gaps` and block `auto_eligible`. |
| **Paraphrased contradictory learning poisons `AGENTS.md`/`CLAUDE.md`** | Two-tier Stage B1 (deterministic veto) + Stage B2 (LLM semantic NLI) gate, blind `>=50`-case eval harness, `ApprovalGrant` supersession lock, and human-reviewed PRs (always `sensitive` risk tier). |
| **Growing `change_proof.py` beyond 800 lines** | Extract new projections cleanly into `change_proof_spec.py` and `scorecard.py` rather than appending directly to `change_proof.py` (currently 795 lines). |
