# PRD-323: Sovereign PR Review Bot — Standalone & PDLC-Native

**Status:** Wave 1 Shipped & Live-Verified (`DDEF-Studios/ddef-factory-sim`, #2215)
**Origin:** `IDEA-066` · **Evidence:** `EXP-066` (live `DDEF-Studios/ddef-factory-sim` proof)
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** Core PDLC capability + standalone GitHub PR review bot + PRD-320 workflow checks.
**Repo:** `automatos-ai`
**Builds on:** PRD-295 (Native GitHub App & durable webhooks), PRD-313 (Audit trail), PRD-320 (Workflow Engine & check catalogue), PRD-321 (PDLC `app.yaml`, `github.pr-diff`, `github.commit-check`), PRD-322 (Connection specs & Zero-to-Site).

---

## 1. The problem

Engineering teams want automated, high-signal, inline pull request reviews that run inside their own security boundary (BYOK / Sovereign LLM, native GitHub App, zero third-party SaaS source egress) without forcing full container-sandbox PDLC adoption on every repo.

Today, Automatos has:
- Native GitHub App authentication (`services/native_github.py`) and durable HMAC-verified webhook ingestion (`services/connector_signals.py`).
- Pinned, redacted, Rule-10-fenced diff reading (`github.pr-diff` in `services/workflow_engine/checks/github_pr.py`).
- Branch-scoped commit checks (`services/pdlc/github_checks.py`), hardcoded to `automatos/approved ({branch})` and `conclusion="success"`.

What is missing:
1. **Deterministic inline line anchoring:** Sending raw LLM line numbers to GitHub's PR Review API fails with HTTP 422 when any comment falls outside a diff hunk or targets a deleted/ignored file.
2. **Native inline PR Reviews & thread lifecycle:** `native_github.py` cannot post inline PR reviews (`POST /pulls/{n}/reviews`), list GraphQL `reviewThreads`, or resolve stale threads (`resolveReviewThread`).
3. **Parameterized Check Runs:** `github_checks.py` cannot emit `automatos/pr-review` with `success | neutral | failure` conclusions.
4. **Repo-local review policy & standards:** No strict parser for `.automatos-review.yaml` or fenced loader for `AGENTS.md` / `CLAUDE.md` conventions.
5. **PRD-320 checks & ready-to-run workflow:** No `github.post-review` or `github.resolve-review-thread` checks, and no built-in `review-pull-request.yaml` template.
6. **PR lifecycle webhook triggers:** `connector_signals.py` only marks `opened` / `reopened` PR events actionable, ignoring `synchronize`, `ready_for_review`, `review_requested`, and `issue_comment.created`.

---

## 2. What people get

A **Sovereign PR Review Bot** that works both:
- **Standalone:** Connect a workspace's GitHub App, drop an optional `.automatos-review.yaml` in the repo, and run `review-pull-request` on any PR (advisory `COMMENT` by default, optional `REQUEST_CHANGES` gating; automated `APPROVE` is intentionally disallowed).
- **PDLC-Native:** Composes cleanly with `take-ticket-to-merge`, `prove-pr`, and `draft-site-to-deploy` using the exact same `github.pr-diff`, `github.post-review`, `github.resolve-review-thread`, and `github.commit-check` checks.

Every inline comment is:
- **Pinned to the exact head commit SHA** (`commit_id`).
- **Validated against parsed unified-diff hunks** (zero HTTP 422 crashes; out-of-hunk or overflow findings are deterministically demoted to the review summary body).
- **Secret-redacted** before LLM ingress and before GitHub egress.
- **Fingerprinted** with a hidden marker (`<!-- automatos-review:fingerprint=<16-hex> -->`) so fixed findings are auto-resolved via GraphQL `resolveReviewThread` on the next commit without touching human threads.

---

## 3. Evidence from engineering spike (`EXP-066`)

Live end-to-end validation ran on `DDEF-Studios/ddef-factory-sim` using OpenRouter `qwen/qwen4-35b-a3b` (`temperature=0.0`, `reasoning.effort=low`, `response_format=json_object`):

| Metric | Merged PR #2 (baseline) | Temp Draft PR #3 (2 deliberate bugs) |
| --- | --- | --- |
| Provider | PrimeIntellect | Wafer |
| Latency | 3.72 s | 6.85 s |
| Tokens (in / out / reasoning) | 2,428 / 1,042 / 757 | 525 / 986 / 217 |
| Reported cost | **$0.0002604** | **$0.0001932** |
| Findings / Inline anchored / Demoted | 1 / 1 / 0 (**100%**) | 5 / 5 / 0 (**100%**) |
| GitHub `POST /pulls/{n}/reviews` | — | **HTTP 200** (`review_id=6538205355`) |
| Negative out-of-hunk anchor (`line=15`) | — | **HTTP 422** (confirms parser requirement) |
| GraphQL `reviewThreads` + `resolveReviewThread` | — | **5 found, HTTP 200 `isResolved: true`** |
| `POST /check-runs` with user OAuth token | — | **HTTP 403** (`You must authenticate via a GitHub App.`) |
| Cleanup (close PR + delete branch) | — | HTTP 200 / HTTP 204 |

Key architectural findings from `EXP-066`:
1. **Explicit `[R:N]` / `[L:N]` line markers** drove **100% inline anchoring** (6/6 findings across two runs, zero demotions).
2. **GitHub Check Runs require a GitHub App installation token** (user OAuth returns HTTP 403), confirming the Wave 1 decision to route exclusively through `services/native_github.py` and `services/pdlc/github_checks.py`.
3. **Sub-cent economics** (`$0.00019–$0.00026/PR` on `qwen/qwen4-35b-a3b`) make per-push PR reviews viable for both SaaS and self-hosted deployments.

---

## 4. Security & governance invariants

1. **Rule 10 untrusted data fencing:** PR diffs, changed file lists, and repo standards files (`AGENTS.md` / `CLAUDE.md`) are secret-redacted, byte-capped (32 KB diff / 8 KB standards), and fenced via `fence_external_tool_output` before reaching any model.
2. **Strict anchor validation:** Every inline comment `(path, line, side)` is checked against parsed diff hunks; invalid anchors are demoted to the summary body and never sent to GitHub.
3. **Bounded egress:** Inline comment count is capped (`1..25`), automated workflow review `event` is allowlisted (`COMMENT | REQUEST_CHANGES`; low-level `native_github` also validates `APPROVE`), and Check Run `conclusion` is allowlisted (`success | neutral | failure | cancelled`).
4. **Owned-thread resolution only:** `github.resolve-review-thread` verifies the target thread belongs to the specified PR and carries the expected Automatos fingerprint marker before calling `resolveReviewThread`.
5. **YAML 1.2 safe configuration:** `.automatos-review.yaml` uses a strict YAML 1.2 Core Schema loader (rejecting YAML 1.1 implicit booleans such as `yes`/`no`/`on`/`off`), rejects unknown keys, rejects control characters and path traversal in `ignore_paths`, and caps file size.
6. **Enterprise webhook boundary preserved:** Expanding `ACTIONABLE_GITHUB_KINDS` in `connector_signals.py` preserves `allows_autonomous_webhook_triggers()` — enterprise workspaces continue to route external webhooks to human-triaged Board Tickets only.

---

## 5. Delivery waves

### Wave 1 (this PR) — Core Engine & Workflow Integration
- **Diff-hunk line mapper (`orchestrator/services/pdlc/pr_diff_mapper.py`):**
  - Pure-stdlib unified-diff parser supporting both `git diff` (`diff --git a/... b/...`) and `github.pr-diff` (`--- <path> (<status>)`) formats, stripping outer Rule 10 fences cleanly.
  - Default lockfile, build-output, generated-file, and binary filtering plus custom `ignore_paths` glob matching.
  - 32 KB byte cap, `redact_secrets`, Rule 10 fencing, `[R:N]`/`[L:N]` LLM formatting, optional bounded snap distance, and deterministic out-of-hunk demotion.
- **Native GitHub PR review & GraphQL thread actions (`orchestrator/services/native_github.py`):**
  - `GITHUB_CREATE_PR_REVIEW`: `POST /repos/{owner}/{repo}/pulls/{pull_number}/reviews` with strict `commit_id`, `event`, and bounded inline comment validation (`<= 25`).
  - `GITHUB_LIST_PR_REVIEW_THREADS`: GraphQL query supporting `owner`/`repo`/`pull_number` or `pull_request_id`, bounded pagination (`first` in `1..100`), optional `only_unresolved`.
  - `GITHUB_RESOLVE_PR_REVIEW_THREAD`: GraphQL `resolveReviewThread` mutation with GraphQL node ID validation.
- **Parameterized GitHub Check Runs (`orchestrator/services/pdlc/github_checks.py`):**
  - 100% backward compatible default `automatos/approved ({branch})` / `conclusion="success"`.
  - Optional `check_name`, `conclusion` (`success | neutral | failure | cancelled`), `title`, and `summary` on `post_commit_check`; optional `check_name` lookup/withdrawal support.
- **PR Review Bot config & logic (`orchestrator/services/pdlc/pr_review_bot.py`):**
  - Strict YAML 1.2 `.automatos-review.yaml` loader (`enabled`, `triggers`, `lenses`, `min_severity`, `block_on`, `ignore_paths`, `max_comments`, `auto_resolve`, `check_name`).
  - Fenced `AGENTS.md` / `CLAUDE.md` standards context builder (`<= 8 KB`).
  - Structured findings parser, deterministic SHA-256 fingerprint marker, severity filter, `ReviewVerdict` (`APPROVE` -> `success`, `REQUEST_CHANGES` -> `failure`, `COMMENT` -> `neutral`), payload composer, and stale-thread auto-resolve matcher.
- **PRD-320 checks & built-in workflow:**
  - `orchestrator/services/workflow_engine/checks/github_review.py`: `github.post-review` (`COMMENT | REQUEST_CHANGES` only, never silent `APPROVE`), `github.resolve-review-thread` (requires matching `viewer.login` + fingerprint), and `github.review-check` (refuses reserved `automatos/approved*` prefix).
  - Registered in `orchestrator/services/workflow_engine/checks/catalogue.py`.
  - Built-in template `orchestrator/services/pdlc/review-pull-request.yaml` (`starts: {by: hand}`, advisory `COMMENT` mode with `without_approval: true`, posting `automatos/pr-review` via `github.review-check`).
- **Expanded GitHub webhook signals (`orchestrator/services/connector_signals.py`):**
  - Added `github.pull_request.synchronize`, `github.pull_request.ready_for_review`, `github.pull_request.review_requested`, and `github.issue_comment.created` (human PR comments mentioning `@automatos` or `@auto` only) to `ACTIONABLE_GITHUB_KINDS`.

### Wave 2 — Studio UI & CLI Experience
- Studio UI configuration panel for `.automatos-review.yaml` posture, lens toggles, severity threshold, and review metrics (cost/PR, inline-anchor rate, auto-resolved threads, noise/false-positive dismissals).
- `automatos pdlc review` CLI command for running ad-hoc local or remote PR reviews and inspecting structured findings JSON.
- Mention-triggered (`@automatos review`) and reviewer-assigned trigger routing on top of Wave 1 webhook signals.

### Wave 3 — Multi-Forge Parity & Evidence Plane Attestation
- GitLab Merge Request parity (`discussions`, inline `position` diff anchors, thread resolution, and commit statuses).
- Evidence Plane attestation records linking each `ReviewVerdict`, diff digest, model/cost telemetry, and resolved thread IDs to the PR merge audit trail (PRD-313).
