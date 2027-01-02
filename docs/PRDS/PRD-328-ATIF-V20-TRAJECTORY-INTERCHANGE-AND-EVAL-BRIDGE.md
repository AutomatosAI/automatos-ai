# PRD-328: ATIF v2.0 Trajectory Interchange, Crash-Safe Journaling & Harbor Eval Bridge

**Status:** Approved (Decisions `D1`–`D5` locked by Dave in 5-round `/grill-me`, 2 Jan 2027; empirically validated by `EXP-072`, `EXP-073`, and `EXP-074` all `met: yes`; Hydrogen AppSec & SRE Adversarial Audits `APPROVED`). Serves `IDEA-079` (and complements `IDEA-006`, `IDEA-060`, `IDEA-075`).
**Owner:** Dave (daarthur) · **Reviewer:** Gerard Kavanagh
**Type:** Cross-Runtime ATIF v2.0 Trajectory Standard + Crash-Safe Journaling + Multi-CLI Ingest + DuckDB Analytics & Harbor Eval Adapter
**Repo:** `AutomatosAI/automatos-ai` (grounded on `origin/main @ e979ddff7`)
**Builds on:** PRD-82A/82B (Missions `orchestration_runs`/`orchestration_tasks`/`orchestration_events`), PRD-181 (`ApprovalGrant`), PRD-256 (`core/observability/otel.py` & `genai.py`), PRD-262 (Dependency lock guard `test_prd262_api_locks.py` & `image-budgets.json`), PRD-263 (HARNESS v2), PRD-273 (`services/workspace_move/table_map.py` & workspace storage), PRD-296 (`services/sandbox/reaper.py`, `services/sandbox-runner/`), PRD-299 (Route/MCP/CLI parity & `LISTED_BY_DEFAULT`), PRD-313 (Signed audit trail), PRD-320 (Workflow Engine `workflow_runs`), PRD-321 (PDLC Change Proof), PRD-325 (Governed Compound Learnings)

---

## 1. Problem & Capability Audit (`origin/main @ e979ddff7`)

Automatos executes agentic work across four runtime families — API Missions (`orchestration_runs` / `orchestration_tasks` / `orchestration_events`), Workflow Engine runs (`workflow_runs` + PDLC Change Proofs), coding sandboxes (`services/sandbox-runner/`), and Session Mode (`services/cli-host/` wrapping Claude Code, Codex, Antigravity, Copilot). Today:

| Area | Current state at `e979ddff7` | Concrete gap |
| --- | --- | --- |
| **Fragmented execution records** | Mission steps live in `orchestration_tasks` / `orchestration_events`; workflow steps in `workflow_runs.record["steps"]`; tool calls in `tool_execution_logs`; LLM tokens/cost in `llm_usage`; approvals in `approval_grants`. | No vendor-neutral, schema-validated, single-file execution artifact exists for enterprise auditors (EU AI Act Art. 12, DORA, SOC2), cross-runtime debugging, or external evaluation suites. |
| **Mid-action crash blind spots** | `sandbox-runner` (`services/sandbox-runner/app.py`) and `cli-host` (`services/cli-host/automatos_cli_host/`) post results back after execution completes; `docker_backend.py`/`k8s_backend.py` use live container `exec` for artifacts and `run_idle_reaper` / `services/sandbox/reaper.py` destroy dead sessions. | A hard `SIGKILL` or OOM kill inside a sandbox or CLI host drops the in-flight tool invocation and un-flushed child subagent chain before DB persistence commits. |
| **No multi-CLI ingest into HARNESS / Compound** | `harness_metrics.py` queries 6 internal Postgres tables; `services/pdlc/compound_extract.py` reads only internal PR reviews, incident links, and prompt versions. | External developer CLI transcripts (`claude-code`, `antigravity-cli`, `codex`, `cursor-cli`, OTLP traces) cannot be ingested into Automatos workspaces for unified failure diagnostics or Compound Learning extraction. |
| **No Harbor benchmark bridge** | Eval scripts in `orchestrator/evals/` are Automatos-internal Python scripts. | Automatos + HARNESS cannot emit ATIF v2.0 trajectories directly into Harbor benchmark harnesses (`Terminal-Bench`, `SWE-bench`, business-ops evals). |

### Empirical Validation & Python 3.11 Compatibility Finding (`EXP-072`–`EXP-074` + SRE Audit)

- **`EXP-072` (`met: yes`):** `0` `atif.validate()` findings on `.atif-e.jsonl` and `.atif.jsonl`; **93.1%** size reduction (`112,938` B → `7,847` B) via `urn:sha256` blob offload; `0` secret leaks; 3 flat DuckDB queries (`82.4ms` total, zero recursive CTEs). Strict schema rules: `MediaSource.digest` MUST match `^urn:sha256:[0-9a-f]{64}$` and externalized blob parts MUST use `OutputContentPart(type="document", ...)`.
- **`EXP-073` (`met: yes`):** 10/10 real OS `SIGKILL` (`-9`) worker subprocess runs (`4 mid_tool`, `3 mid_subagent`, `3 torn_line`) repaired and consolidated with `0` validation findings, `100%` prior completed steps preserved, exact parent+child interrupted action attribution (`end_time is None`), `p50 = 0.016ms` / `p99 = 0.119ms` unbuffered append latency, and `2.0–4.0ms` reaper time.
- **`EXP-074` (`met: yes`):** 3/3 controlled runtimes (`claude-code`, `antigravity-cli`, `otel`) + real local Antigravity (`117 KB`, `27/27 = 100%` canonical) and Claude Code (`205 KB`, `4/4 = 100%` shell/file/search canonical) transcripts auto-detected and converted with `0` validation findings and `0` leaked secrets. Caught two critical normalization rules:
  1. Upstream `BuiltinActionNormalizer` returns `None` for Automatos `workspace_*` and `shell_exec` tools — Wave 1 MUST include `AutomatosActionNormalizer`.
  2. Adapter-side canonicalization MUST run first to preserve adapter-envelope `cwd` and `exit_code`, followed by custom `AutomatosActionNormalizer` post-normalization (never overwriting populated `cwd`/`exit_code`).
- **Python 3.11 Lockfile Constraint (SRE Audit Finding #1):** Upstream PyPI `atif==2.0.0` declares `Requires-Python: >=3.12` (due to 8 PEP 695 annotations), whereas `orchestrator/Dockerfile`, `scripts/ci/lock_check.py`, and `orchestrator/tests/test_prd262_api_locks.py` strictly pin Python `3.11` until `PRD-262 US-058`. Rather than blocking `PRD-328` on a platform-wide Python 3.12 migration, Wave 1 ships a **Python 3.11+ native Pydantic v2 ATIF v2.0 wire-format module (`orchestrator/services/trajectories/atif_v2.py`)** reusing `pydantic==2.14.1` already in `orchestrator/requirements.lock`, emitting/validating/consolidating/converting exact official `atif@2.0` and `atif-e@2.0` JSONL. Every emitted and converted format is cross-validated against official PyPI `atif[pydantic]==2.0.0` `atif.validate()` in conformance verification, and `atif_v2.py` provides a clean swap-in seam once `PRD-262 US-058` moves `orchestrator` to Python 3.12.

---

## 2. Locked Design Decisions (`D1`–`D5`, 2 Jan 2027 — Hardened)

- **D1 — Full 3-Wave Rollout:**
  - **Wave 1 (ATIF v2.0 Engine, Redaction Airlock, Exporters & API/CLI Parity):** Build `orchestrator/services/trajectories/` (`atif_v2.py` Python 3.11 Pydantic v2 codec/validator/consolidator, iterative key-aware redaction airlock, `AutomatosActionNormalizer`, workspace-scoped blob store, deterministic exporters for Missions, Workflows, and PDLC Change Proofs); expose aligned export routes and `automatos trajectory export` CLI.
  - **Wave 2 (Crash-Safe `.atif-e.jsonl` Streaming, Host-Side Reaper Recovery & Multi-CLI Ingest):** Emit unbuffered host-side `.atif-e.jsonl` journals in `services/sandbox-runner/` (with post-destroy grace retention) and stdlib-only `0600` journals in `services/cli-host/`; wire torn-line repair + defense-in-depth redaction + consolidation into `services/sandbox/reaper.py`; add `trajectories` Postgres metadata index table (`prd328_w2_trajectories_20270102.py`, `table_map.py`, GDPR hooks) and Multi-CLI import API + CLI (`claude-code`, `antigravity-cli`, `codex`, `cursor-cli`, `otel`, raw `.atif.jsonl` / `.atif-e.jsonl`).
  - **Wave 3 (DuckDB Analytics, HARNESS/Compound Consumer, Auto Tools, Studio UI & Harbor Adapter):** Pin `duckdb` (`cp311` universal wheels) in `orchestrator/requirements.in` + `requirements.lock`, update `.github/image-budgets.json`, and add `duckdb` to `LITE_EXCLUDED` in `orchestrator/scripts/split_lock.py` (with pure-Python analytics fallback on `:lite`); ship hardened in-process DuckDB cross-runtime analytics feeding HARNESS diagnostics and PDLC Compound Learnings; register 3 Auto tools (excluded from `LISTED_BY_DEFAULT`); add Studio UI Export/Import & crash-diagnostics view; ship Harbor benchmark adapter (`orchestrator/evals/harbor_adapter.py`).
- **D2 — Storage, Blobs & GDPR Retention:**
  - Persist consolidated `.atif.jsonl` at `workspaces/{workspace_id}/trajectories/{trajectory_record_id}/trajectory.atif.jsonl` and offloaded `> 16 KB` tool outputs at `workspaces/{workspace_id}/trajectories/blobs/sha256/{hex}` inside `S3_DOCUMENTS_BUCKET` (`core.storage.get_s3_client()`, MinIO locally / S3 hosted), using strict `^urn:sha256:[0-9a-f]{64}$` digests and `OutputContentPart(type="document", ...)`.
  - Default retention: **`90` days** (`TRAJECTORY_RETENTION_DAYS = 90`, pruned by periodic job `trajectories.prune_expired`).
  - **Reference-counted blob deletion:** Because blobs are content-addressed within a workspace, `DELETE` and retention pruning MUST verify no other `TrajectoryRecord` in the same workspace still references a digest in `blob_digests` before deleting the S3 object. Cross-workspace blob lookups are forbidden; imported trajectories referencing `urn:sha256:` digests absent from the caller's workspace are stripped (annotated) or rejected (`422`), never resolved across workspaces.
  - Storage-less local fallback: when `core.storage.is_storage_configured()` is `False`, on-demand export streams `.atif.jsonl` with action outputs truncated inline to `<= 16 KB` (`truncated: true`), and persisted trajectory records fall back to bounded `inline_jsonl` (`<= 256 KB` cap; `413` if exceeded without object storage).
  - **GDPR Art. 17 & Workspace Erasure:**
    - Whole-workspace erasure: `workspaces/{workspace_id}/` is automatically wiped by `services/workspace_purge_stores.py` (`s3_purge_targets`); SQL `trajectories` carries `workspace_id` (`ON DELETE CASCADE`) for auto-discovery in `workspace_purge.py` and registers in `services/workspace_move/table_map.py` as `not_moved("trajectories", _TELEMETRY)`.
    - User-level erasure & `created_by IS NULL` defense: ALL **persisted** `.atif.jsonl` files and blobs (including `reaper`-consolidated crash runs and imported transcripts) are persisted with **`pii_redacted=True` unconditionally** so background runs with `created_by IS NULL` cannot retain unredacted user PII. In addition, `services/trajectories/repository.py` exposes `erase_user_trajectories(db, *, workspace_id, user_id)` wired into `services/gdpr_service.py`'s `erase_data_subject` path (when `subject_id` parses as a valid UUID matching `created_by`) to delete user-created trajectory rows and unreferenced S3 objects/blobs.
- **D3 — Redaction Airlock & PII Policy (Security Boundary):**
  - **Always-on, non-disableable secret scrubbing:** `services/trajectories/redaction.py` wraps `orchestrator/core/monitoring/secret_scrubber.py`'s `redact_log_secrets(text)` and `redact_context_value(key, value)`. Every write, export, import, reaper consolidation, and blob offload MUST:
    1. Parse JSON/JSONL first (defeating `\u0073\u006b-...` JSON-escape bypasses),
    2. Walk dicts/lists **iteratively** (bounded depth `<= 64`, preventing `RecursionError` DoS), calling `redact_context_value(key, value)` on every dict entry (catching unprefixed `{"password": ...}` / `{"x-api-key": ...}`) and `redact_log_secrets()` with `64 KB` overlapping chunk bounds (preventing ReDoS on `2 MB` blobs / `10 MB` imports),
    3. Re-run `redact_log_secrets()` on the final serialized line.
    No query parameter, env var, or admin flag may disable secret scrubbing.
  - **PII redaction (`redact_pii`):** Scrubs emails, phone numbers, and IPv4/IPv6 addresses. Always **`True`** on every persisted trajectory (reaper, import, storage). On on-demand export routes, defaults to **`redact_pii=true`**; only human callers (`NO_KEY`) with `workspace:manage` permission may pass `redact_pii=false` for live internal debugging, which writes an immutable `core.workspaces.audit.AuditLog` event (`action="trajectory.exported_unredacted_pii"`). Non-admin or server-key callers requesting `redact_pii=false` receive HTTP `403`.
- **D4 — Crash-Safe `.atif-e.jsonl` Streaming & Adapter Normalization Rules:**
  - Enabled by default (`ATIF_JOURNAL_ENABLED = true` in `config.py`; kill-switchable to `false`).
  - **Host-side `sandbox-runner` journaling (AppSec #4 + SRE #3):** `services/sandbox-runner/` writes `.atif-e.jsonl` **on the runner's own state directory** (outside the untrusted sandbox container, `0600` perms) as `create_session`, `sync_repo`, `exec`, `start_exec`, `poll_exec`, `cancel_exec`, and `destroy_session` execute, retaining finished/crashed session journals for a bounded `15 min` post-destroy TTL so `orchestrator/services/sandbox/reaper.py` can still harvest them even after an OOM-kill or `sandbox-runner`'s own `run_idle_reaper` destroys the container. `GET /v1/sessions/{session_id}/journal` validates `session_id` (`^[A-Za-z0-9_-]{1,80}$`), opens with `O_NOFOLLOW` + regular-file verification, and enforces a hard `10 MB` byte cap.
  - **`cli-host` zero-dependency journaling:** `services/cli-host/automatos_cli_host/` writes unbuffered `.atif-e.jsonl` using pure Python 3.9+ stdlib only (`0600` perms, pre-write secret scrubbing), schema-validated against official `atif.validate()` in CI.
  - **Reaper consolidation & driver optionality:** `SandboxManager` / `reaper.py` treats `read_journal(session_id)` as an optional driver capability (returning `None` for `byo_docker_sbx`, `byo_cloudflare_sandbox`, `agentcore`). When a journal is retrieved, `reaper.py` runs `redaction.py` (secrets + PII) BEFORE `repair_torn_trailing_line()` + `consolidate()` + `validate()`, saving `TrajectoryRecord(status="crashed", interrupted_actions=[...], pii_redacted=True)`. Any journal I/O fault is logged and never blocks container destruction (`5s` timeout).
  - **Multi-CLI ingest normalization order:** `detect_adapter()` → adapter conversion with adapter-side canonicalization first (preserving `cwd` and `exit_code`) → `AutomatosActionNormalizer` post-pass (filling `None` canonicals only) → mandatory secret + PII redaction (`redact_pii=True`) → schema validation (`422` on errors).
- **D5 — Aligned Routes, Auth, CLI Parity, Auto Tools & Analytics:**
  - **Exact route prefixes & RBAC (SRE #2, #6 & AppSec #1, #8):**
    - `GET /api/missions/{id}/trajectory.atif.jsonl` (`missions:read`; filters `workspace_id == ctx.workspace_id`, `404` on cross-workspace IDs)
    - `GET /api/workflow-runs/{id}/trajectory.atif.jsonl` (`playbooks:read`; `404` on cross-workspace IDs)
    - `GET /api/v1/pdlc/changes/{run_id}/trajectory.atif.jsonl` (`playbooks:read`; `404` on cross-workspace IDs)
    - `POST /api/v1/trajectories/import` (`playbooks:write`; decompressed cap `10 MB`, `413` over cap)
    - `GET /api/v1/trajectories`, `GET /api/v1/trajectories/analytics`, `GET /api/v1/trajectories/{id}`, `GET /api/v1/trajectories/{id}/download` (`playbooks:read`)
    - `POST /api/v1/trajectories/{id}/extract-learnings` (`playbooks:write`)
    - `DELETE /api/v1/trajectories/{id}` (`NO_KEY` + `workspace:manage`)
  - **CLI & Server-Key Auth Policy (AppSec #1):**
    - `clients/automatos-cli/src/automatos_cli/commands/trajectories.py` uses `pdlc_common.human_client(ctx)` (`HumanApiClient`, `ams_` human session token — matching `workflows.py` and `pdlc_targets.py`).
    - Read/export/import routes also accept scoped `ak_srv_` server keys for headless CI/Harbor automation with **`redact_pii=True` unconditionally enforced**; `redact_pii=false` and `DELETE /api/v1/trajectories/{id}` strictly enforce `NO_KEY` (`_refuse_server_key` → `403` for `sdk_key`/`api_key`) + `workspace:manage`.
  - **Auto parity (SRE #5):** Register `platform_trajectories_list`, `platform_trajectory_inspect`, and `platform_trajectory_diagnose` in `orchestrator/modules/tools/discovery/actions_trajectories.py` + `handlers_trajectories.py`. Do **NOT** add them to `LISTED_BY_DEFAULT` in `orchestrator/services/mcp_server/catalogue.py` so `test_prd299_mcp_default_list.py` remains within `DEFAULT_LIST_BUDGET_TOKENS` while keeping them discoverable via `find_action`/`run_action` and `?tools=all`.
  - **Analytics (AppSec #7 + SRE #4):** Postgres `trajectories` metadata index + hardened in-process `:memory:` DuckDB over workspace-staged `{tempdir}/{record.id}.atif.jsonl` UUID filenames (`SET disabled_filesystems='HTTP,S3,GCS'; SET memory_limit='256MB'; SET threads=2;`, max `100` files / `50 MB` scan, `5s` timeout), with a transparent pure-Python fallback when `duckdb` is excluded in `:lite`.

---

## 3. Architecture & Data Model

### 3.1 New Service Package (`orchestrator/services/trajectories/`)

```text
orchestrator/services/trajectories/
├── __init__.py
├── atif_v2.py            # Python 3.11+ Pydantic v2 ATIF v2.0 models, codec, validator, consolidator & 5 built-in adapters
├── redaction.py          # Iterative depth-bounded key-aware secret_scrubber wrapper + PII scrubber
├── normalizer.py         # AutomatosActionNormalizer (workspace_*, shell_exec, platform_*) + chain
├── storage.py            # Workspace-scoped S3/MinIO trajectory + ref-counted urn:sha256 blob store + <=16KB inline fallback
├── exporter.py           # Mission, WorkflowRun, PDLC Change Proof -> ATIF v2.0 (.atif.jsonl) + validate()
├── journal.py            # Unbuffered .atif-e.jsonl writer + torn-line reaper repair + defense-in-depth redact + consolidate
├── importer.py           # Multi-CLI auto-detect + decompressed-cap guard + convert + post-normalize + redact + validate
├── repository.py         # Postgres `trajectories` CRUD, workspace scoping, 90d retention prune, user GDPR erasure
├── analytics.py          # Hardened in-process DuckDB cross-runtime queries (+ :lite pure-Python fallback)
└── harness_bridge.py     # Extracts recurring tool-failure & crashed-sandbox signals for HARNESS & PRD-325 Compound Gate
```

### 3.2 `AutomatosActionNormalizer` Mapping Contract (`normalizer.py`)

| Automatos Tool Name(s) | ATIF v2.0 `CanonicalAction.type` | Canonical Fields Mapped |
|---|---|---|
| `workspace_exec`, `shell_exec`, `sandbox_exec` | `shell_command` | `command`, `cwd`, `exit_code` (preserving already-populated adapter `cwd`/`exit_code`) |
| `workspace_read_file`, `read_file` | `file_read` | `path`, `scope="workspace"` |
| `workspace_write_file`, `workspace_edit_file`, `edit_file`, `write_file` | `file_write` | `path`, `scope="workspace"`, `diff` (when available) |
| `workspace_search_files`, `workspace_grep`, `workspace_list_dir` | `search` | `query` / `pattern`, `path` |
| `invoke_subagent`, `delegate_task` | `subagent` | `target_agent` / `role` (paired with sibling `parent_trajectory_id` & `parent_action_id`) |
| `platform_pdlc_*`, `composio.*`, MCP tools | preserves raw `name` + `arguments` (plus native `Action.approval` when backed by `ApprovalGrant`) |

### 3.3 Postgres `trajectories` Index Table (Wave 2 Alembic Migration)

- **Migration:** `orchestrator/alembic/versions/prd328_w2_trajectories_20270102.py` (`down_revision = "prd326_w2b_cluster_agents_20261230"`).
- **Model:** `orchestrator/core/models/trajectories.py` (`TrajectoryRecord`, table `trajectories`), imported in `orchestrator/core/models/__init__.py` so `test_prd273_w1_table_map.py` and `Base.metadata` discover it automatically:
  - `id` (`UUID`, PK), `workspace_id` (`UUID`, FK `workspaces.id` `ON DELETE CASCADE`, indexed)
  - `source_kind` (`String(32)`: `mission` | `workflow` | `pdlc_change` | `sandbox` | `cli_host` | `import`)
  - `source_id` (`String(128)`, nullable, indexed)
  - `source_runtime` (`String(64)`: `automatos` | `claude-code` | `antigravity-cli` | `codex` | `cursor-cli` | `otel` | `atif`)
  - `status` (`String(32)`: `completed` | `crashed` | `running` | `imported` | `failed`)
  - `title` (`String(255)`), `otel_trace_id` (`String(64)`, nullable)
  - `trajectory_sha256` (`String(64)` — SHA-256 hex of consolidated redacted `.atif.jsonl`)
  - `storage_key` (`String(512)`, nullable — `workspaces/{ws_id}/trajectories/{id}/trajectory.atif.jsonl`)
  - `inline_jsonl` (`Text`, nullable — bounded `<= 256 KB` fallback when `is_storage_configured() == False`)
  - `blob_digests` (`JSONB`, default `[]` — `["urn:sha256:<64-hex>", ...]`)
  - `step_count` (`Integer`), `action_count` (`Integer`), `failed_action_count` (`Integer`), `canonical_action_count` (`Integer`)
  - `input_tokens` (`BigInteger`), `output_tokens` (`BigInteger`), `estimated_cost_usd` (`Float`)
  - `interrupted_actions` (`JSONB`, default `[]` — `[{"trajectory_id", "action_id", "name"}]`)
  - `pii_redacted` (`Boolean`, default `True`), `created_by` (`UUID`, nullable, indexed), `created_at` (`DateTime(tz)`), `expires_at` (`DateTime(tz)`, indexed — `created_at + 90d`)
- **Table Map & GDPR:**
  - `not_moved("trajectories", _TELEMETRY)` in `orchestrator/services/workspace_move/table_map.py`.
  - `erase_user_trajectories(db, *, workspace_id, user_id)` wired into `orchestrator/services/gdpr_service.py`'s `erase_data_subject` path alongside `workspace_purge.py` + `s3_purge_targets`.

### 3.4 Automatos ATIF v2.0 Extensions

Stored in ATIF v2.0 trajectory `extra`:
- `app.automatos.otel`: `{"trace_id": ..., "workspace_id": ..., "source_kind": ..., "source_id": ...}`
- `app.automatos.pdlc.scorecard`: `{"verdict": ..., "risk_tier": ..., "tests_passed": ..., "ac_coverage": ...}`
- `app.automatos.redaction`: `{"secrets_scrubbed": true, "pii_redacted": true|false, "blobs_offloaded": <int>, "truncated_outputs": <int>}`

---

## 4. Wave Plan & Acceptance Criteria

### Wave 1 — ATIF v2.0 Wire Engine, Redaction Airlock, Exporters, API & CLI Parity

| Story | Scope & Acceptance Criteria |
|---|---|
| **US-101: Python 3.11 ATIF v2.0 Wire Engine (`atif_v2.py`)** | Ship `orchestrator/services/trajectories/atif_v2.py` implementing official `atif@2.0` & `atif-e@2.0` Pydantic v2 models (`Trajectory`, `Step`, `Action`, `CanonicalAction`, `ApprovalInfo`, `MediaSource`, `OutputContentPart`, `Metrics`), JSONL codec, schema validator (enforcing `^urn:sha256:[0-9a-f]{64}$` & `type="document"`), and deterministic `.atif-e.jsonl` → `.atif.jsonl` consolidator. Zero new Python 3.11 lockfile breakage (`test_prd262_api_locks.py` stays green), and cross-validated with `0` findings against official PyPI `atif[pydantic]==2.0.0` `atif.validate()`. |
| **US-102: Iterative Key-Aware Redaction Airlock & `AutomatosActionNormalizer`** | Ship `services/trajectories/redaction.py` (wrapping `redact_log_secrets` + `redact_context_value` iteratively with depth cap `<= 64`, `64 KB` chunk bounds, post-parse + final-line double pass, plus configurable PII scrubber) and `normalizer.py` (`AutomatosActionNormalizer`). Unit tests verify `0` leaked secrets (including `\u0073\u006b-` JSON-escaped tokens and `{"password": "..."}` / `{"x-api-key": "..."}` dicts), `0` `RecursionError` on 100-deep payloads, and `100%` canonical mapping of `workspace_*` / `shell_exec` tools. |
| **US-103: Mission, Workflow & PDLC Change Proof Exporters + Blob Store** | Ship `services/trajectories/storage.py` (workspace-scoped S3/MinIO `workspaces/{ws_id}/trajectories/blobs/sha256/<hex>` with strict `urn:sha256` validation + `<= 16 KB` inline truncation fallback when storage is unconfigured) and `exporter.py` converting `OrchestrationRun`, `WorkflowRun`, and `PDLC Change Proof` (including `ApprovalGrant` → native `Action.approval`, `LLMUsage` tokens/cost, sibling subagent lineage, OTel `trace_id`, and `app.automatos.pdlc.scorecard`) to `.atif.jsonl`. |
| **US-104: Aligned Workspace Export API & CLI** | Add `orchestrator/api/trajectories.py` exposing `GET /api/missions/{id}/trajectory.atif.jsonl` (`missions:read`), `GET /api/workflow-runs/{id}/trajectory.atif.jsonl` (`playbooks:read`), and `GET /api/v1/pdlc/changes/{run_id}/trajectory.atif.jsonl` (`playbooks:read`). Enforce workspace isolation (`404` on cross-workspace IDs), `redact_pii=true` default, `NO_KEY` + `workspace:manage` + `core.workspaces.audit.AuditLog` (`trajectory.exported_unredacted_pii`) for `redact_pii=false` (`403` otherwise), `Content-Type: application/x-ndjson`, and `X-ATIF-SHA256` header. Add `clients/automatos-cli/src/automatos_cli/commands/trajectories.py` using `pdlc_common.human_client(ctx)` (`automatos trajectory export <mission|workflow|pdlc-change> <id> --out ...`). |

### Wave 2 — Crash-Safe Host-Side `.atif-e.jsonl` Streaming, Reaper Recovery & Multi-CLI Ingest

| Story | Scope & Acceptance Criteria |
|---|---|
| **US-201: `trajectories` Table, Alembic Migration, Table Map & GDPR** | Add `core/models/trajectories.py` (exported in `core/models/__init__.py`), Alembic migration `prd328_w2_trajectories_20270102.py` (`down_revision = "prd326_w2b_cluster_agents_20261230"`), `table_map.py` (`not_moved("trajectories", _TELEMETRY)`), `repository.py` (CRUD, ref-counted blob deletion, 90-day `trajectories.prune_expired` job, `erase_user_trajectories`), and wire `erase_user_trajectories` into `gdpr_service.py`'s `erase_data_subject`. `test_prd273_w1_table_map.py` and GDPR purge tests pass. |
| **US-202: Host-Side `.atif-e.jsonl` Journaling in `sandbox-runner` & `cli-host`** | Add `ATIF_JOURNAL_ENABLED: bool = True` in `config.py`. Emit unbuffered `.atif-e.jsonl` **host-side** on `services/sandbox-runner/`'s own state directory (`0600` perms, outside the untrusted container, retained for `15 min` post-destroy TTL) across session create/sync/exec/poll/cancel/destroy, exposing `GET /v1/sessions/{session_id}/journal` (`^[A-Za-z0-9_-]{1,80}$` validation, `O_NOFOLLOW`, regular-file check, `10 MB` cap). Add stdlib-only `0600` `.atif-e.jsonl` writer in `services/cli-host/automatos_cli_host/` (zero third-party imports, schema-tested against ATIF v2.0 validator). |
| **US-203: Reaper Torn-Line Repair, Defense-in-Depth Redaction & Crash Consolidation** | Wire `services/trajectories/journal.py` (`redact` → `repair_torn_trailing_line` → `consolidate` → `validate`) into `services/sandbox/reaper.py` via optional `read_journal(session_id)` driver capability (`None` on `byo_*`/`agentcore`). Persists `TrajectoryRecord(status="crashed", interrupted_actions=[...], pii_redacted=True)` with `0` validation findings even on mid-write `SIGKILL` torn lines; bounded `5s` timeout & fail-safe logging ensure container cleanup is never blocked. |
| **US-204: Multi-CLI & OTel Ingest API + CLI** | Ship `services/trajectories/importer.py` supporting auto-detection & conversion for all 5 external formats (`claude-code`, `antigravity-cli`, `codex`, `cursor-cli`, `otel`) plus native `atif` / `atif-e`, preserving adapter `cwd`/`exit_code` before applying `AutomatosActionNormalizer` post-pass, enforcing `10 MB` **decompressed** byte cap (`413` over cap), strict `^urn:sha256:[0-9a-f]{64}$` digest check (no cross-workspace resolution), mandatory secret + PII redaction (`pii_redacted=True`), and schema validation (`422` on errors). Expose `POST /api/v1/trajectories/import`, `GET /api/v1/trajectories`, `GET /api/v1/trajectories/{id}`, `GET /api/v1/trajectories/{id}/download`, and `DELETE /api/v1/trajectories/{id}` (`NO_KEY` + `workspace:manage`, ref-counted blob cleanup), plus `automatos trajectory import <file>` and `automatos trajectory list` CLI commands. |

### Wave 3 — Hardened DuckDB Analytics, HARNESS/Compound Bridge, Auto Tools, Studio UI & Harbor Adapter

| Story | Scope & Acceptance Criteria |
|---|---|
| **US-301: Hardened In-Process DuckDB Cross-Runtime Analytics** | Add `duckdb` (`cp311` universal wheels) to `orchestrator/requirements.in`, recompile `requirements.lock` + `requirements-dev.lock`, add `duckdb` to `LITE_EXCLUDED` in `orchestrator/scripts/split_lock.py`, and update `.github/image-budgets.json` with documented rationale (`test_prd262_api_locks.py` green). Ship `services/trajectories/analytics.py` staging files strictly as `{tempdir}/{record.id}.atif.jsonl` (UUID only) inside a confined `TemporaryDirectory()`, running `:memory:` DuckDB with `SET disabled_filesystems='HTTP,S3,GCS'; SET memory_limit='256MB'; SET threads=2;`, max `100` files / `50 MB` scan, `5s` timeout (plus pure-Python fallback on `:lite`). Expose `GET /api/v1/trajectories/analytics`. |
| **US-302: HARNESS Diagnostics & PDLC Compound Learning Bridge** | Ship `services/trajectories/harness_bridge.py` + `POST /api/v1/trajectories/{id}/extract-learnings` (`playbooks:write`) without modifying `harness_diagnose.py`'s `DIAGNOSE_READS` contract (`test_prd263_harness_key_contract.py` stays green). Extracts recurring canonical tool-failure & crashed-sandbox diagnostics from both native and imported external CLI trajectories and feeds candidate `LearningProposal` records into `PRD-325`'s editorial gate (`services/pdlc/compound_gate.py`). |
| **US-303: Auto Tools (`platform_trajectory_*`)** | Add `orchestrator/modules/tools/discovery/actions_trajectories.py` and `handlers_trajectories.py` wired into `platform_actions.py` and `platform_executor.py` (`platform_trajectories_list`, `platform_trajectory_inspect`, `platform_trajectory_diagnose`, workspace-scoped and secret/PII-redacted). Keep all 3 OUT of `LISTED_BY_DEFAULT` in `services/mcp_server/catalogue.py` (`test_prd299_mcp_default_list.py` & `test_prd299_w5_tool_list_size.py` pass). |
| **US-304: Studio UI Export, Import & Crash-Diagnostics View** | Add **Export ATIF v2.0** download button on Mission detail (`frontend/app/missions/[id]/page.tsx`) and PDLC Change Proof (`frontend/app/pdlc/changes/[runId]/page.tsx`), plus a **Trajectories** view (`frontend/app/pdlc/trajectories/page.tsx` linked under PDLC navigation) displaying persisted & imported trajectories, crashed-action diagnostic chips (`interrupted_actions`), cross-runtime DuckDB summary cards, and drag-and-drop multi-CLI transcript import (`claude-code`, `antigravity-cli`, `codex`, `cursor-cli`, `otel`, `.atif.jsonl`). Clean at `375px` mobile (zero horizontal overflow). |
| **US-305: Harbor Benchmark Eval Adapter** | Ship `orchestrator/evals/harbor_adapter.py` exposing an ATIF v2.0 Harbor-compatible agent harness wrapper + CLI entry (`python -m evals.harbor_adapter --task ... --out ...`) that executes a task, streams redacted `.atif-e.jsonl`, consolidates & validates `.atif.jsonl`, and writes the Harbor result manifest (`result.json` + `trajectory.atif.jsonl`). |

---

## 5. Security, Privacy & Operational Guardrails

1. **Zero Secret Leakage (Fail-Closed):** Every trajectory creation, stream, import, reaper recovery, blob offload, and download passes through `services/trajectories/redaction.py` (iterative depth-bounded `<= 64`, `redact_context_value` + `redact_log_secrets` with `64 KB` chunk bounds + final serialized pass). Tests assert `0` leaks on `sk-or-v1-`, `AKIA`, `ghp_`, `ak_srv_`, JWTs, PEM blocks, JSON-escaped `\u0073\u006b-`, and unprefixed `{"password": "...", "x-api-key": "..."}` entries.
2. **Strict Tenant, Path & Blob Isolation:** All DB queries filter by `workspace_id == ctx.workspace_id` (`404` on cross-workspace IDs). S3 keys are server-derived (`workspaces/{workspace_id}/trajectories/...`), digests validated against `^urn:sha256:[0-9a-f]{64}$`, blobs reference-counted on delete/prune, and DuckDB stages strictly `{tempdir}/{record.id}.atif.jsonl` with `disabled_filesystems='HTTP,S3,GCS'`.
3. **Auth & PII Auditability:** Mission exports require `missions:read`; workflow/PDLC/trajectory reads require `playbooks:read`; imports/learning extraction require `playbooks:write`; `redact_pii=false` and `DELETE` strictly require `NO_KEY` + `workspace:manage`, with `core.workspaces.audit.AuditLog` (`trajectory.exported_unredacted_pii`). All persisted trajectories enforce `pii_redacted=True`.
4. **DoS & Resource Caps:** Import enforces `10 MB` **decompressed** payload limit (`413`); single blob cap `2 MB`; inline storage-less fallback cap `256 KB` (`413`); DuckDB capped at `100` files / `50 MB` / `256 MB` RAM / `5s` timeout.
5. **Host-Side Reaper Safety:** `sandbox-runner` writes `.atif-e.jsonl` host-side (`0600`, `15 min` post-destroy TTL), never reading container-writable paths; `GET /v1/sessions/{id}/journal` enforces `O_NOFOLLOW` + regular-file + `10 MB` cap; `reaper.py` wraps harvest in `try/except` with `5s` timeout and runs `redaction.py` before consolidation.
6. **Zero-Dependency `cli-host` Preservation:** `services/cli-host/` remains pure Python 3.9+ stdlib with `0600` journal file permissions.

---

## 6. Verification & Rollout Gates

- **Wave 1 Gate:** `test_prd262_api_locks.py`, `test_prd328_w1_export_and_redaction.py` (Mission/Workflow/PDLC export, ATIF v2.0 validation + official `atif[pydantic]==2.0.0` cross-validation check, `AutomatosActionNormalizer`, blob offload + inline fallback, iterative/escaped secret & PII redaction + `403`/`404` checks, CLI `human_client` tests), Hydrogen AppSec + SRE reviews `APPROVED`, full CI green.
- **Wave 2 Gate:** `test_prd273_w1_table_map.py`, `test_prd328_w2_streaming_reaper_ingest.py` (real `SIGKILL` torn-line reaper test, host-side `sandbox-runner` post-destroy journal harvest, `O_NOFOLLOW`/cap checks, `cli-host` stdlib journal validated by ATIF v2.0, all 5 external adapters preserving `cwd`/`exit_code`, decompressed `10 MB` cap, ref-counted blob delete, GDPR workspace + user erasure), Hydrogen AppSec + SRE reviews `APPROVED`, full CI green.
- **Wave 3 Gate:** `test_prd262_api_locks.py`, `test_prd263_harness_key_contract.py`, `test_prd299_mcp_default_list.py`, `test_prd299_w5_tool_list_size.py`, `test_prd328_w3_analytics_bridge_harbor.py` (hardened DuckDB SQL + `:lite` fallback, HARNESS/Compound bridge, Auto `platform_trajectory_*` tools, Harbor adapter E2E), frontend Vitest + `next build`, Hydrogen AppSec + SRE reviews `APPROVED`, full CI green.
- **Live Verification Gate:** Deploy merged `main` to `dave-ubuntu` k3s (`http://192.168.4.73:30300`), verify Alembic migration, live ATIF export, live multi-CLI import (`antigravity-cli` / `claude-code`), DuckDB analytics endpoint, Auto tool call, and Studio Trajectories UI.
