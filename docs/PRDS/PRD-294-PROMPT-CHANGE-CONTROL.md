# PRD-294: Prompts — the stored prompt is the one that runs, a draft is tested before it goes live, and any change can be rolled back

**Status:** Written 4 Dec 2026. Not built. D1 to D5 in §7 are the owner's, given on 4 Dec 2026. O1 is open and goes to the owner as a multiple-choice question. D6 to D18 are the author's and stand unless the owner changes them.

**Written alongside:** PRD-293 (Settings). That PRD gives Prompts its place in Settings, under Platform; this one says what the Prompts screen does and what the code behind it reads.

---

## 1. Introduction

Settings has a Prompts tab. It lists 15 stored prompts, keeps their versions, and lets a system admin save a new version, make one live and roll back. Models change and prompts have to change with them, so this is a useful thing to have. Today it does almost nothing: of the 15 stored prompts, one is read by the code, and the text of that one never reaches the model either. Every other prompt the product sends is text in the code.

The same screen carries a third-party scoring service. It was built to have prompts reviewed outside the product. It did not work out, and it is removed.

This PRD makes four changes:

- **The stored prompt is the one that runs.** A chosen set of prompts (§4.2) is read from the store at its call site, filled in safely, and checked when it is saved. Stored prompts that nothing can read are removed.
- **Versions with a record.** Making a version live and rolling back each ask for a reason, kept with who and when, and written to the audit trail. Roll back reaches any earlier version. Two versions can be compared. A change applies within seconds.
- **A draft is tested before it goes live.** Each prompt has test cases. Test runs the draft and the live version over them, with the model that call site really uses, and shows what changed and what it cost.
- **The product keeps prompts current.** When a call site's model changes, its prompt's cases run again. HARNESS can propose a prompt change, which a person approves in Approvals.

---

## 2. What exists today

All paths are under `orchestrator/` unless they start with `frontend/`, `services/`, `.github/` or another top-level folder. **[T]** marks what was re-read in the code at core `ccabafced`. Counts without a mark come from an inventory of every prompt in the code, read on 4 Dec 2026 at the commit before.

**How many prompts.** About 150 distinct prompt blocks are sent to models; about 130 are code constants. The rest are text a person already edits elsewhere: Auto's soul (`custom_persona_prompt` on Auto's agent row), agent personas, Playbook step prompts, heartbeat prompts, Skills, and the 15 stored prompts.

**The store.**
- Tables: `system_prompts` (slug unique, category, `variables` JSONB, `is_active`, `futureagi_eval_enabled`), `system_prompt_versions` (`version_number`, `content`, `change_note`, `status` draft|active|archived, `created_by`, `eval_scores`), `system_prompt_eval_runs`, all in `core/models/system_prompts.py` **[T]**. No workspace column: everything is install-wide **[T]**. No Alembic revision creates them; `main.py:287` imports the models so `create_all` builds them, and `alembic/versions/prd262_boot_columns.py` adds `futureagi_eval_enabled` **[T]**.
- Seeds: `core/seeds/seed_system_prompts.py` `PROMPT_MANIFEST`, 15 slugs, create-only: an existing slug is skipped (`:335-337`) **[T]**. Run by the boot leader's "System prompts" stage (`core/seeds/leader_stage.py:50,195`) **[T]**.
- Reader: `core/services/prompt_registry.py`. `get()` fills in with `str.format_map` and catches only `KeyError` (`:71-74`); `get_raw()` returns the text unfilled (`:78-80`) **[T]**. Each process keeps a 60-second cache per slug (`CachedPrompt.ttl`, `:28`) **[T]**. When the database read fails it logs at debug and uses `_HARDCODED_DEFAULTS`, which holds 7 slugs whose text differs again from the seeds (`:106-115`, `:149-199`) **[T]**.
- Routes: `api/admin_prompts.py`, prefix `/api/admin/prompts` (`:42`): list, categories, get, versions, create a version (`?activate=true` makes it live at once), activate, rollback, delete a non-live version, the scoring toggle, assessment runs, assess **[T]**. Every route calls `_assert_admin` (`:49-62`) **[T]**.

**Which stored prompts the code reads.** Non-test readers of the registry in `orchestrator/`: one, `core/routing/engine.py:883` (`get_raw("routing-classifier")`) **[T]**. `modules/context/sections/custom.py` reads prompts of category `custom` straight from the tables, but no context mode in `modules/context/modes.py` includes that section, so it never runs **[T]**. No seeded slug has category `custom` **[T]**.

**What happens to `routing-classifier`.** In `_build_classification_prompt` (`core/routing/engine.py:845`), the stored text is filled with `custom.format_map({"message": ..., "available_routes": ...})` (`:885`) inside `try`, and `except Exception: pass` (`:889-890`) falls through to the code's own text (`:892-910`) **[T]**. The seeded text ends with the line `{"agent_id": <int>, "confidence": <float 0-1>}` (`core/seeds/seed_system_prompts.py:98-99`) **[T]**, and the registry's own fallback ends with the same line **[T]**. `format_map` reads `{"agent_id": <int>, ...}` as a field named `"agent_id"` (quotes included) with a format spec, finds no such key, and raises `KeyError`; the error is swallowed with nothing logged. So whenever the store returns that text, the router sends the code's text instead. An edit that drops the line would take effect, and would also drop the answer format the parser reads and the semantic hint (`semantic_hint`), which the stored text has no name for. (By Python's format rules; not run.)

**The other 14 slugs.** None has a reader **[T]** (the grep above). Each has a same-purpose prompt in the code that is a constant:

| Slug | The prompt the code really sends |
|---|---|
| `chatbot-friendly`, `-professional`, `-technical` | Auto's personality presets, `consumers/chatbot/personality.py:79,87,95` (`_PERSONALITY_MAP` `:102`), used when Auto's soul is empty **[T]** |
| `complexity-analyzer` | `_ASSESSMENT_RUBRIC`, `consumers/chatbot/auto.py:712`; built by `build_assessment_prompt` `:782` **[T]** |
| `task-decomposer` | `_SYSTEM_PROMPT`, `modules/coordination/planner.py:674` **[T]** |
| `quality-assessor` | `_VERIFIER_SYSTEM_PROMPT`, `modules/coordination/verification.py:147` **[T]** |
| `nl2sql-generator` | built inline, `modules/nl2sql/query/nl2sql_service.py:169` **[T]** |
| `agent-selector`, `master-orchestrator` | no single counterpart: agent choice is the router and the assessor |
| `memory-injection` | the memory section, `modules/context/sections/memory.py` |
| `persona-executive-assistant`, `-data-analyst`, `-code-reviewer`, `-creative-writer` | personas live in the `personas` table (`core/seeds/seed_personas.py`) and on the agent row |

For none of the 15 is the stored text the text sent.

**What the store does not do** **[T]** (`api/admin_prompts.py`, `core/models/system_prompts.py`):
- `variables` is a free description; nothing checks that a new version keeps the names the code fills in, or adds none it does not know. `PromptVersionCreate` checks only `content` length ≥ 1.
- No comparison of two versions.
- Activate (`:232-271`) and rollback (`:274-314`) flip `status` and write nothing else: no reason, no who, no when, no audit row.
- Rollback makes the highest-numbered archived version live, so a second rollback swaps the same two versions back.
- One live version per prompt is held by code only; the reader takes the highest-numbered active row (`prompt_registry.py:131-139`).
- A change clears the cache in the process that served the request; other processes see it within 60 seconds.
- Nothing ties a tested version to making it live.

**Who may write.** This PRD sets the rule: a system admin, signed in as a person (§4.4).

**Testing prompts.** Nothing in the repo runs "a prompt's text plus a set of cases, and compares two versions". The pieces that exist:
- `evals/memory_profiles.py` runs two prompt arms (the code's own texts) over inline cases with `--live --model`.
- `evals/proactive/` runs live prompts over cases against bars, on Auto's model, through `runtime.chat_llm` and one workspace's settings and usage rows (`runtime.py:1-30`) **[T]**. Its gold sets are local only.
- `modules/coordination/verification.py`: an LLM judge with a fixed system prompt, a model of another family (`_select_verifier_model` `:114`) and a tolerant JSON reader (`_extract_judge_json` `:290`) **[T]**.
- `core/llm/call_map.py` `manager_route(service_name, ...)` (`:80`) says where a caller's model call would go without making one **[T]**.
- Usage and cost: every call writes an `LLMUsage` row with `request_type` and `total_cost` (`core/models/core.py:176-212`) **[T]**; each purpose is classed overhead or customer in `services/credits/classification.py` **[T]**.

**The third-party scoring (FutureAGI).** Every piece, with its path **[T]** unless marked:

| Piece | Where |
|---|---|
| Service | `core/services/futureagi_service.py` (542 lines; `SCORING_FLAG_TTL_SECONDS` `:39`, `schedule_live_eval` `:391`, `_collect_optimization_dataset` `:458`) |
| Chat hook | `consumers/chatbot/service.py:1237-1242` (`_post_response` calls `schedule_live_eval` after every turn) |
| Routes | `api/admin_prompts.py`: `PATCH /{id}/futureagi-toggle` `:348`, `GET /{id}/assessment-runs` `:375`, `POST /{id}/assess` `:406`; the eval-run imports and docstring lines 10-11 |
| Columns, table, schemas | `system_prompts.futureagi_eval_enabled`, `system_prompt_versions.eval_scores`, `system_prompt_eval_runs`, relationship `eval_runs`, `EvalRunResponse`, `EvalRunCreate`, the `eval_scores`/`futureagi_eval_enabled`/`active_eval_scores` response fields (`core/models/system_prompts.py`) |
| Config | `config.py:1822-1829` (`FUTUREAGI_API_KEY`, `AGENT_OPT_WORKER_URL`, `AGENT_OPT_WORKER_TOKEN`); `reports/config-surface.json`; `infrastructure/.env.example:120-132`; `envs/api.defaults:200`; `charts/automatos/values.yaml:230`; `charts/automatos/tests/default_render_test.yaml:305,401`; `deploy/kind/values.yaml:11`; `deploy/kind/strict-values.yaml:49`; `infrastructure/railway-manifest.json` (the service and its variables) |
| Worker image | `services/agent-opt-worker/` (whole folder: `main.py`, `worker_auth.py`, `worker_config.py`, `Dockerfile`, `requirements.in`, `requirements.lock`, `requirements-test.txt`, `overrides.txt`, `pytest.ini`, `automatos_logging.py`, `automatos_metrics.py`, `tests/`) |
| CI | `.github/workflows/test.yml` (lane `agent_opt` `:67,118,131,146`; job `agent-opt-worker` `:1911-2003`); `.github/workflows/images.yml` (`:32,190,338,410-414`); `.github/workflows/smoke-images.yml:189`; `.github/dependabot.yml:21,54`; `.github/image-budgets.json`; `scripts/ci/backend_test_durations.json`. The `REMOVED:` package lists in `smoke-images.yml:388` and `test.yml:1186` name `futureagi` as a package that must be absent: they stay. |
| Wording | `modules/tools/discovery/actions_monitoring.py:29,62`, `core/monitoring/automatos_logging.py:412` name the worker as a log source |
| Screen | `frontend/components/settings/SystemPromptsTab.tsx` (728 lines): the scoring fields, `AssessmentRun`, the runs fetch, `toggleFutureAGI`, the optimiser apply path, `triggerAssessment`, the Assessments tab and the score panel |
| Tests | `tests/test_prd262_futureagi_worker_client.py`, `test_prd262_agent_opt_worker_image.py`, `test_prd262_boot_columns.py`, `test_prd289_w1_room_eval_traffic.py`; mentions in `test_prd209_alembic_single_head.py:111`, `test_prd236_w1_routes.py:286`, `test_p2w2_authz_boundary_sweep.py:181-194`, `test_afp_keys_own_turn_stores_no_memory.py:222-224`, `test_config_env_centralization.py`, `test_httpx_request_urls_are_never_logged.py`, `test_prd203_cs8_worker_auth.py`, `test_prd262_*` image and package tests |
| Generated | `reports/route-manifest.json:142-150` |
| Docs | `docs/prompt-optimization/` (7 files), `docs/prompt-optimization-system-prompts/` (4 files), `docs/PRDS/58-PROMPT-MANAGEMENT-FUTUREAGI-INTEGRATION.md`, `docs/PRDS/29-FUTURE-AGI-OBSERVABILITY.md`; 30 Markdown files under `docs/` mention it |

Nothing in HARNESS, stats or agents reads `system_prompt_eval_runs` or `eval_scores` (inventory grep).

**HARNESS.** `services/harness_*.py` make no model call; each module says so (`harness_cards.py:9`, `harness_grants.py:13`, `harness_changes.py:37`, `harness_diagnose.py:38`, `harness_metrics.py:49`, `harness_post_change.py:34`) **[T]**. A change kind (`ChangeKind`, `harness_changes.py:157`) has a detector, a risk and, for an apply kind, inner actions, a params builder, a predicted metric, guard metrics, a prior-value reader and a rollback builder **[T]**. The registry `KINDS` (`:460-484`): apply kinds `heartbeat_tune`, `tool_assignment_remove`, `rollback`; report kinds `reconnect_app`, `model`, `description`, `temperature`, `tags`, `routing`, `power_mode` **[T]**. Every prescription targets an agent (`TARGET_AGENT`, `:94`, `:526`) and the validator refuses Auto (`drop_reason` `:507`) **[T]**. A proposal becomes an Approvals card for the workspace owner, a `platform_harness_apply` grant with a `harness_task_ledger` row (`harness_grants.py:1-13`, `raise_cards` `:339`), in a `propose` workspace while `HARNESS_SELF_MANAGEMENT_ENABLED` is on (`:226-234`) **[T]**. The ledger keeps `target_agent_id` (`core/models/harness.py:77`), and the post-change check judges only rows with one (`harness_post_change.py:305`) **[T]**. There is no prompt kind.

**When a model changes.** No event is sent. The nearest hook: `api/system_settings.py` `_restamp_auto_models` (`:101`, called at `:241,388,424`) and the tool path `modules/tools/discovery/handlers_workspace.py:499-508` call `core/llm/auto_model_sync.restamp_after_settings_change` (`:250`), which acts only when `changes_platform_default` (`:230`) is true: category `orchestrator_llm`, a route key **[T]**. Other things that change a call site's model and fire nothing: the `system_llm` setting (`core/llm/manager.py` `SERVICE_CATEGORY_MAP` sends the assessor, planner, verifiers, digest-class calls there), `PLANNER_MODEL` (`config.py:419`), `MEMORY_DISTILL_MODEL` (`config.py:447`), `coordination.verifier_model_mapping` and `verifier_fallback_model` (`config.py:1390`), the install's allowed-model policy, and data migrations that move Auto rows **[T]** for the names; the policy and migrations from the inventory.

**The audit trail.** Command Center's Governance audit pane (`frontend/components/command-center/governance/audit-pane.tsx`) reads `audit_logs` (`core/workspaces/audit.py` `AuditLog`) **[T]**. Install-wide admin actions write there through `services/admin_audit.py` `record` and `record_after`, in the workspace the admin acted from, else the install's default (`core/auth/session_audit.audit_workspace`) **[T]**. `services/audit_retention.py` exists **[T]**: audit rows have a retention period.

**The screen.** `frontend/components/settings/SystemSettingsTab.tsx` draws a "Prompts" tab (`value="system_prompts"`, `:207-210`) holding `SystemPromptsTab` **[T]**. It lists prompts by category, shows versions, saves a draft or a live version, activates, rolls back, deletes, and carries the scoring controls **[T]**. It shows no comparison.

---

## 3. Goals and non-goals

### Goals
1. Every prompt in the store is the text its call site sends, filled in as the code fills it, and a test proves it for each one.
2. A version that would break its call site cannot be saved.
3. Every change to what is live has a reason, a person and a time, in the prompt's history and in the audit trail. Any earlier version can be made live again.
4. A change reaches every process within seconds.
5. A draft can be tested on cases against the live version, with the call site's own model, before it goes live; the result says what changed and what it cost.
6. A model change re-tests the prompts that model serves; a failure reaches the operator.
7. HARNESS can propose a prompt change through its own loop.
8. The third-party scoring is gone: code, image, routes, columns, config, CI and docs.

### Non-goals
- Text a person already edits elsewhere keeps its own screen: Auto's soul, personas, Playbook steps, heartbeat prompts, Skills, the platform skill file.
- Prompts that are plumbing stay code constants (§4.2 rule): strict output formats the code parses, tool schemas and nudges, the AI-identity rule, safety checks, test fixtures.

---

## 4. Design

### 4.1 Remove the third-party scoring (Wave 1)

Everything in §2's FutureAGI table goes, in one pull request where it fits and in as few as the 400-line rule allows:
- The service file, the chat hook, the three routes, the screen's controls and tab, the worker folder, its CI lane and job, its image build, budget and Dependabot entry, its config names and deploy values, the log-source wording, the tests that test only it, the two doc folders. Old PRD files 29 and 58 stay as history with a status line "Removed by PRD-294".
- **A new Alembic revision** chained onto the head at build time (today `prd291_w3_agents_unmapped_columns_20261203`): `DROP TABLE IF EXISTS system_prompt_eval_runs`, `ALTER TABLE system_prompts DROP COLUMN IF EXISTS futureagi_eval_enabled`, `ALTER TABLE system_prompt_versions DROP COLUMN IF EXISTS eval_scores`. Both head pins move (`tests/test_prd209_alembic_single_head.py`, `tests/test_prd236_w1_routes.py`). It is safe on a `create_all` database, which no longer has them once the model drops them.
- `reports/route-manifest.json` and `reports/config-surface.json` are regenerated.
- Tests that mention the scoring in passing (route lists, the room test, the memory test) drop the mention; they are not weakened.
- No shim, no flag, no stub service.

### 4.2 The stored prompt is the one that runs (Wave 1)

**The contract.** Each stored prompt has one contract in code, in one registry module beside `core/services/prompt_registry.py`:

| Field | What it is |
|---|---|
| `slug` | the stable name |
| `used_by` | one line: what uses it, in plain words |
| `call_site` | the module that sends it |
| `placeholders` | the names the code fills in, as a frozen set |
| `default` | the code's own text: the seed, and what "Reset to default" returns to |
| `route` | how the call site picks its model: a service name (and the setting it reads, where the call site passes a model) for `core/llm/call_map.manager_route` |
| `renderer` | builds the messages the call site sends from a case's input and a given text (§4.5) |

`_HARDCODED_DEFAULTS` and the 15-entry `PROMPT_MANIFEST` are replaced by the contracts. The seed writes a contract's prompt row and its version 1 from `default` when the slug is absent, and keeps `display_name`, `description` and the placeholder list in step with the contract on every boot (the text a person saved is never overwritten).

**Reading and filling in.** The call site asks the registry for the live text and fills it with a substitution that replaces `{name}` only for the contract's declared names and leaves every other brace as written. A JSON example in a prompt is safe, and `{{` is no longer an escape: defaults moved from `str.format` templates (for example `services/calibration/prompt.py:40`) are stored with single braces. If the store cannot be read, the call site uses the contract's `default` and the registry logs at warning with the slug; never silent, never a debug line.

**What stays code beside a stored prompt.** Where a call site parses the answer, the output format stays a code constant that the call site appends after the stored text (for example the planner's `_OUTPUT_SCHEMA_INSTRUCTIONS`, `planner.py:846`; the assessor's `_ASSESSMENT_OUTPUT`, `auto.py:765`; the router's JSON line). A token the parser looks for is a placeholder the code fills in (for example `{no_answer}` in the clarification answer). The AI-identity rule (`modules/context/ai_identity_rule.py`) is always appended by code, after the stored text, so no edit can remove it.

**Which prompts enter the store.** The rule: a prompt belongs in the store when it shapes what a person sees or what the product decides; it stays a code constant when it is plumbing whose wording is tied to a parser, a tool schema, a safety check or a test fixture. The list (D17):

| # | Slug | What uses it | Call site | Placeholders | Wave |
|---|---|---|---|---|---|
| 1-3 | `chatbot-friendly`, `chatbot-professional`, `chatbot-technical` (kept) | Auto's personality when its soul is empty | `consumers/chatbot/personality.py:79,87,95` | none | 1 |
| 4 | `auto-base` | Auto's identity, memory note, how it works, response rules | `personality.py:123` | `assistant_name`, `greeting`, `personality_block`, `comm_suffix` | 1 |
| 5 | `auto-tools` | how Auto uses tools | `personality.py:214` | none | 1 |
| 6 | `auto-platform-skill` | what Auto can do on the platform | `personality.py:267` | none | 1 |
| 7 | `auto-memory-rules` | what Auto stores in memory | `personality.py:316` | none | 1 |
| 8 | `auto-what-i-avoid` | Auto's anti-patterns | `personality.py:369` | `owner_rules` | 1 |
| 9 | `auto-owner-rules` | Auto checks the owner's facts before agreeing | `services/brief_facts.py:59` | none | 1 |
| 10 | `auto-how-i-respond` | Auto's reply style after an action | `personality.py:389` | none | 1 |
| 11 | `auto-execution-policy` | Auto's execution policy | `modules/context/sections/identity.py:153` | none | 1 |
| 12 | `auto-plan-mode` | plan mode | `consumers/chatbot/service.py:110` | none | 1 |
| 13 | `auto-short-reply` | Auto's short replies (the ATOM path) | `consumers/chatbot/atom_prompt.py:79` | `name`, `greeting`, `today`, `identity`, `description_block`, `persona_block`, `facts_block`, `owner_block`, `memory_block` | 1 |
| 14 | `routing-classifier` (kept) | picks the agent for a message | `core/routing/engine.py:845` | `message`, `available_routes`, `semantic_hint` | 1 |
| 15 | `complexity-analyzer` (kept) | respond, assign or Mission | `consumers/chatbot/auto.py:712,782` | `message`, `conversation_turn`, `platform_context` | 1 |
| 16 | `agent-identity` | an agent's identity outside chat (Tasks, heartbeats, Playbook steps) | `modules/context/sections/identity.py:58` | `agent_name`, `agent_type`, `workspace_name`, `description_block`, `persona_block` | 1 |
| 17 | `task-decomposer` (kept) | Mission planning | `modules/coordination/planner.py:674` | `min_tasks`, `max_tasks` | 1 |
| 18 | `mission-replanner` | replanning after a failed Task | `planner.py:911` | `min_tasks`, `max_tasks` | 1 |
| 19 | `clarification-answer` | Auto answers a worker agent mid-run | `services/orchestrator_answers.py:485` | `no_answer` | 1 |
| 20 | `task-plan-questions` | questions before a Task is created | `api/board_tasks.py:2078` | none | 1 |
| 21 | `task-plan-refine` | turns the answers into a Task | `api/board_tasks.py:2158` | none | 1 |
| 22 | `quality-assessor` (kept) | reviews a Task's output | `modules/coordination/verification.py:147` | none | 1 |
| 23 | `mission-consistency` | checks a Mission's outputs agree | `verification.py:832` | none | 1 |
| 24 | `run-judge` | judges a watched run | `modules/coordination/run_verdict.py:188` | none | 1 |
| 25 | `watch-diagnosis` | why a watched run failed | `services/watch_decider.py:122` | none | 1 |
| 26 | `watch-tweak` | a one-run step prompt rewrite | `services/watch_decider.py:135` | none | 1 |
| 27 | `workspace-digest` | Auto's read of the workspace | `services/digest_service.py:76` | none | 1 |
| 28 | `conversation-summary` | compacts a long chat | `core/context_guard.py:657` | none | 1 |
| 29 | `thread-checkpoint` | "where did we leave off" | `modules/memory/thread_checkpoint.py:93` | `prior_block`, `transcript` | 1 |
| 30 | `calibration` | what Auto thinks it knows on day one | `services/calibration/prompt.py:40` | `max_lines`, `line_chars`, `offers`, `offer_chars`, `language` | 1 |
| 31 | `check-in-rules` | rules for Auto's and agents' check-ins | `services/proactive/prompts.py:43` | none | 1 |
| 32 | `memory-distill` | what Auto writes to memory from a turn | `consumers/chatbot/smart_memory.py:654` | `user_message`, `assistant_response` | 1 |
| 33 | `socials-compose` | the opening of a social post's draft | `modules/socials/compose.py:236` | none | 1 |

**33 prompts enter the store.** Seven of the 15 seeded slugs are kept and made real (rows 1-3, 14, 15, 17, 22); their names stay, their display name, description and placeholders follow the contract. **Eight are removed** with their seed entries and rows: `agent-selector`, `master-orchestrator`, `memory-injection`, `nl2sql-generator`, and the four `persona-*` slugs. `nl2sql-generator` goes because NL2SQL's rules (SELECT only, the dialect) are tied to its SQL check and it has its own benchmark (`modules/nl2sql/benchmarks/runner.py`). `modules/context/sections/custom.py` and its registry entry are removed (no mode includes it).

**Stays a code constant** (from the inventory's categories): output formats and JSON shapes the code parses; tool-loop nudges (`modules/tools/execution/nudges.py`), Composio hints, the tool catalogue; Knowledge Graph and RAG extraction prompts (parser-tied); the generation guard (`core/generation_guard.py:84`) and the theme and plugin scans (guardrails); per-turn system notes and hand-offs in `consumers/chatbot/`; Mission decomposition templates (`modules/coordination/templates.py`); the AI-identity rule; seeds that already become editable rows (personas, Playbook steps).

**The seven kept slugs on upgrade.** Their stored text is not what their call site sends today, and edits to it had no effect. On the first boot with the contracts, the seed adds the contract's `default` as a new live version with the reason "The code now reads this prompt: reset to the text it sends", recorded as by the system (§4.4). Earlier versions stay in the history.

### 4.3 A version is checked when it is saved (Wave 1)

- Save reads the `{name}` tokens in the text that are plain identifiers and compares them with the contract's placeholders. A version that drops a declared name, or adds one the contract does not know, is refused with a message naming it: "This version drops {agent_name}. It cannot be made live." / "This version adds {foo}, which the code does not fill in."
- Braces that are not a plain `{identifier}` are left alone and never refused (JSON examples).
- The same check runs on Make live, so a version saved before a contract changed cannot go live if it no longer fits.
- The routes answer the contract's names, so the screen shows them as chips (§4.8).
- Text has a maximum length (a named constant, sized from the longest default).

### 4.4 Versions, with a record (Wave 1)

- **States:** draft, live, archived. A new version is a draft. One version is live. Saving never makes a version live; the `?activate=true` shortcut goes.
- **Make live** and **Roll back** each take a one-line reason (required, at most 200 characters). Roll back takes the version to return to: any earlier version, not only the previous one. "Reset to default" saves the contract's `default` as a new version and makes it live, with a reason.
- **The record.** A new table, `system_prompt_changes` (prompt, version made live, version it replaced, action make_live|roll_back|reset|harness, reason, the person's `users.id` or system, time), is the prompt's own history, kept as long as the prompt; audit rows have a retention period (`services/audit_retention.py`). Each change also writes one `audit_logs` row through `services/admin_audit.record`, action `prompts:make_live` or `prompts:roll_back`, details: slug, from and to version numbers, reason. Never the text. If the audit row cannot be written, the change is rolled back with it (the rule `admin_audit` applies to a revocation lift): a prompt never goes live unrecorded.
- **One live version, held by the database.** The Alembic revision first leaves one active row per prompt (the highest-numbered; the others become archived), then adds a partial unique index on `system_prompt_versions (prompt_id) WHERE status = 'active'`, `IF NOT EXISTS`. Make live runs in one transaction.
- **Compare.** A route returns two versions' texts and a line diff; the screen marks what was added and removed. Any two versions, defaulting to the draft against the live one.
- **Deleting.** Only a draft can be deleted. Archived versions are history and stay.
- **Who.** Every route requires a system admin (`core/auth/roles.caller_is_admin`) signed in as a person. The person's `users.id` is stored with each version and change.
- **How fast a change applies.** The registry keeps its per-process cache, with its life cut from 60 to 5 seconds (a named constant), and the process that served the change clears the slug at once. Every process sends the new text within 5 seconds. A read is one indexed query per slug per process per 5 seconds. This follows the repo's own pattern for install-wide reads (`core/llm/install_credentials.py` keeps a TTL cache; `core/llm/unpriced_call.py` a 30-second one). Postgres NOTIFY, which the board uses, was considered: it needs a listener in every API process and worker, and 5 seconds does not justify that.
- **Which version served a call.** The registry returns the version number with the text, and the call site puts `prompt_versions: {slug: n}` on the `LLMUsage` row it already writes, so a reply can be traced to the version that shaped it. (Column or JSON field is the build's choice; a new column needs an Alembic revision.)

### 4.5 A draft is tested before it goes live (Wave 2)

**Cases.** A new table `system_prompt_test_cases`: prompt, name, input (JSON: the values the code fills in, or for a section of Auto's prompt, the chat message), and the checks: `must_contain` (list), `must_not_contain` (list), `expectation` (one sentence a judge reads), any of the three. An operator adds, edits and deletes cases on the screen.

**Starter cases.** Each of the 33 prompts ships with 3 to 6 written cases, seeded insert-if-absent into the table (`core/seeds/`, AGENTS.md: data lives in the database). They are examples written for the product, never taken from real use: the repo keeps gold sets and evaluation data from real use out of the public tree, and that holds.

**The run.** "Test" runs every case twice, once with the draft and once with the live version:
- The model is the one that call site really uses: the contract's `route`, resolved through `core/llm/call_map.manager_route` and called through `create_llm_manager` with the same service name and model, so the call goes where the call site's call goes. `request_type` is `prompt_test`, so its `LLMUsage` rows are counted and can be summed.
- The renderer builds the messages the call site builds, with the given text in place of the stored one. For a whole prompt (router, assessor, planner, judges, summarisers, calibration), the renderer is the call site's own builder. For a section of Auto's system prompt (rows 1-13), the renderer builds Auto's system prompt in the operator's workspace with that section's text replaced, and sends the case's message; tool calls in the answer are shown, never run.
- Checks: `must_contain` and `must_not_contain` are text checks. `expectation` is judged by the install's default model with a fixed judging prompt (a code constant, like the verifier's), answering pass or fail and one line why, read with `_extract_judge_json` (`verification.py:290`).
- The run is a background job, never on the request (§4.4's routes are plain `def`).

**What it reuses.** The judge reader and fixed-prompt pattern of `modules/coordination/verification.py`; `core/llm/call_map` for the route; the two-arm shape of `evals/memory_profiles.py` and the bars-over-cases shape of `evals/proactive/` (their command-line runners stay as they are; this is the in-product runner). Nothing in the repo already takes a prompt text and cases, so the runner is new: one module, the renderers in each contract.

**The result.** A new table `system_prompt_test_runs`: prompt, the exact draft version, the live version it was compared with, the model route used, who started it, when, state, totals, cost, and per case: both answers, pass or fail for each, and whether the answer changed. The screen shows: cases run, answers changed, passes and failures per version, each case side by side with what differs marked, and the cost (sum of the run's `LLMUsage.total_cost`). The estimated cost is shown before a run starts (D13).

**Make live after a test.** Make live shows the latest run on that exact version. Without one, the operator can still make it live by giving a reason (D18), which records "made live without a test" and its reason in the change row and the audit row.

**Alembic.** One revision adds the two tables (`IF NOT EXISTS`, indexes on prompt and version).

### 4.6 Re-test when the model changes (Wave 3)

- Each test run stores the route it used. A check compares, for each stored prompt with cases, the route `call_map.manager_route` gives now with the route of its latest run on the live version.
- The check runs: right after `restamp_after_settings_change` (queued, never run in the settings request); after any write to `system_llm`, `coordination.*` verifier keys or `memory.distill_model` through `api/system_settings.py` (the same three writers and the tool path); and once a day and at boot from the scheduler, which also catches changes by environment, policy or migration that no writer announces.
- A changed route queues a run of the prompt's cases against the live version on the new model. A failure, or more failed cases than on the old model, raises a ticket in Review for a person in the install's default workspace (`audit_workspace`), as HARNESS files its evidence ticket (`harness_grants.py` `EVIDENCE_STATUS` "review", `EVIDENCE_REVIEW_MODE` "human"), so it shows in Approvals. It names the prompt, the old and new model, the cases that failed, and links to the prompt's test result. Nothing waits on it (D14).
- No prompt changes on its own.

### 4.7 HARNESS can propose a prompt change (Wave 3)

A new apply kind, `prompt_change`, through HARNESS's existing loop:

- **Target.** A stored prompt (its slug), install-wide. A new target type beside `TARGET_AGENT`; `drop_reason` accepts a slug for this kind. The ledger gains `target_slug` (Alembic revision); the post-change check learns to judge rows by it.
- **Evidence.** A failed re-test (§4.6) or a prompt whose cases fail on its live version. Not COLLECT's counts, which are per agent.
- **Proposal.** HARNESS writes a draft with one model call, through a stored prompt of its own (`harness-prompt-draft`, a contract like the others), given the live text, the contract's placeholders and the failing cases. The draft is saved (it must pass §4.3), then tested (§4.5). The card carries the evidence, the diff and the test result.
- **Approval.** A card in Approvals, raised by `raise_cards` as for other kinds, for the person O1 names. One open card per prompt.
- **Apply.** On approval, the draft is made live with the reason "Proposed by HARNESS, approved by <person>" and a change row of action `harness`. The prior-value reader is the live version number (a drift check: if a person changed the prompt meanwhile, the card ends `drifted`).
- **Watch.** The post-change check's metric for this kind is the prompt's case pass rate, re-run weekly for `HARNESS_POST_CHANGE_MAX_WEEKS`; a fall below the version it replaced suggests a rollback, its own card, as for other kinds.
- **What is new, plainly.** HARNESS makes no model call today; this adds one, so its "no model call" rule (FR-12 in its docstrings) changes for this kind only. The target type, the ledger column, the evidence source, the metric and the approver are new. HARNESS's runs and modes are per workspace and a prompt is install-wide: the kind runs only for the install's default workspace, under that workspace's `propose` mode and `HARNESS_SELF_MANAGEMENT_ENABLED`. Size: about five stories (§5).

### 4.8 The screen (Wave 2)

Prompts is a section of Settings, under Platform (PRD-293). Drawn in the same design round as PRD-293's shell, on tokens only. Wave 1's removal and wiring change the existing tab and need no design.

- **The list.** Each prompt: its name, what uses it, the live version and when it went live, a mark when a draft exists, and the last test's result on the draft.
- **An open prompt.** The text in a large monospaced field; the names the code fills in as chips under it, a refused name in the error tone with the message of §4.3; versions newest first with number, who, when, state and reason. Actions: Save as draft, Test, Make live, Roll back to this, Reset to default, Compare.
- **Compare.** Two versions side by side, added and removed lines marked.
- **Test result.** The run's totals and cost, then each case: input, both answers side by side with differences marked, pass or fail per check.
- **Make live and Roll back** ask once, in one dialog, and want a reason; Make live shows the latest test on that version, or says there is none.
- **Who sees it.** System admins only (O1). The hosted edition gates it by edition and role as the rest of Platform settings does (PRD-293).
- **Removed.** The Assessments tab, the scoring toggle, the score panel and the optimiser apply path.

---

## 5. User stories and waves

Each story is one pull request of about 400 changed lines (not counting tests and fixtures), with tests that fail without it. **[A]** marks a story with an Alembic revision.

### Wave 1 — Remove, and make the store true (no design)

| Story | Acceptance |
|---|---|
| US-101 Scoring removed: backend **[A]** | The service, chat hook, three routes, schemas and fields are gone; the revision drops the table and the two columns with `IF EXISTS`; one head, both pins moved; route manifest and config surface regenerated; a test asserts the three routes answer 404 and the chat turn imports no scoring module. |
| US-102 Scoring removed: image, CI, config, docs | The worker folder, its lane, job, image entries, budget, Dependabot entry, deploy values and env examples are gone; the `REMOVED:` lists are unchanged; the two doc folders are deleted; PRDs 29 and 58 carry "Removed by PRD-294". CI's workflow lint passes. |
| US-103 Scoring removed: screen | `SystemPromptsTab.tsx` loses every scoring field, fetch and control; a vitest proves no request to the three routes is made. |
| US-104 Contracts and safe fill | The contract registry, the substitution (declared names only; `{"a": 1}` and `{{` pass through unchanged), the warning on a failed read with the default used. Tests for each. |
| US-105 Seeds from contracts | `PROMPT_MANIFEST` and `_HARDCODED_DEFAULTS` replaced; the eight slugs removed with their rows (data step, insert-if-absent for new ones); the seven kept slugs get the reset version of §4.2; `custom.py` removed. Tests: a fresh database has exactly the contracts' slugs; a second boot changes nothing. |
| US-106 Read at call site: routing | Rows 14-15 read from the store; the JSON line and `_ASSESSMENT_OUTPUT` appended by code. A test saves a version with a JSON example and proves the router sends it. |
| US-107 Read at call site: Auto, part 1 | Rows 1-8. A test per slug: a saved live version is the text in Auto's built system prompt. |
| US-108 Read at call site: Auto, part 2 | Rows 9-13; the AI-identity rule stays last. Same test shape. |
| US-109 Read at call site: agents and Missions | Rows 16-21. Same test shape; the planner's schema still appended. |
| US-110 Read at call site: reviewers and judges | Rows 22-26. Same test shape; judge answers still parsed. |
| US-111 Read at call site: summaries, memory, content | Rows 27-33. Same test shape; `{{` gone from the calibration default. |
| US-112 Save-time check | §4.3 on save and on Make live; the messages name the token; tests for drop, add, JSON braces untouched. |
| US-113 Reasons, record, any-version roll back **[A]** | `system_prompt_changes`; the one-live repair and partial unique index; Make live and Roll back need a reason and write a change row and an audit row, rolled back together if the audit write fails; roll back to any version; Reset to default; `?activate=true` removed; person-only system admin rule. |
| US-114 Compare | The compare route and its diff; tests on two versions. |
| US-115 Prompt changes apply fast | Cache life 5 seconds as a constant; the version number returned with the text and written on the call's usage row; a test with two registry instances proves the second sees a change within the life. **[A]** if a column is added. |

### Wave 2 — Test before live

| Story | Acceptance |
|---|---|
| US-201 Cases and runs tables **[A]** | The two tables, indexes, routes to list, add, edit and delete cases (system admin, person). |
| US-202 Starter cases | 3 to 6 seeded cases per stored prompt, insert-if-absent; a test that every contract has cases and none names a real customer. |
| US-203 The runner | Renders through the contract, calls the call site's route with `request_type="prompt_test"`, checks, judges, stores; a background job. Tests with a fake model: answers changed, pass and fail counts, cost summed from usage rows. |
| US-204 Auto's section renderer | Rows 1-13 render inside Auto's built system prompt in the operator's workspace; tool calls shown, not run. |
| US-205 Make live knows the test | Make live shows the latest run on that exact version; D18's rule enforced and recorded. |
| US-206 The screen: list and open prompt | §4.8's list, text field, chips, versions, actions, from the design handoff. |
| US-207 The screen: compare, test, dialogs | §4.8's compare, test result, cost before a run, the reason dialog. |
| US-208 Cost class | `prompt_test` added to `services/credits/classification.py` as overhead (D15); the call-site class test updated. |

### Wave 3 — The product keeps prompts current

| Story | Acceptance |
|---|---|
| US-301 Route fingerprint and the check | §4.6's comparison and its triggers (settings writers, tool path, daily, boot), queued off the request. |
| US-302 Re-test and the card | A changed route runs the cases; a failure files the Review ticket of §4.6 with its link; nothing is blocked (D14). |
| US-303 HARNESS target type **[A]** | `prompt_change` kind registered, slug target, `target_slug` on the ledger, the drift check; `drop_reason` tests. |
| US-304 HARNESS drafts | The `harness-prompt-draft` contract and the one model call; the draft saved, checked and tested before a card is raised. |
| US-305 HARNESS card and apply | The card with evidence, diff and test; apply makes the draft live with HARNESS's reason; tests for approve, deny, drifted. |
| US-306 HARNESS watch | The pass-rate metric in the post-change check; a fall raises a rollback card. |

---

## 6. Changes that need the maintainer's yes

Against AGENTS.md's list:

| Rule | Change |
|---|---|
| A migration that alters or drops existing data | US-101 drops `system_prompt_eval_runs` and its rows, and the columns `futureagi_eval_enabled` and `eval_scores`. US-105 deletes the rows of eight seeded slugs and their versions. US-113 archives any second active version before its index. |
| The removal of a public API route | `PATCH /api/admin/prompts/{id}/futureagi-toggle`, `GET /api/admin/prompts/{id}/assessment-runs`, `POST /api/admin/prompts/{id}/assess`; the `?activate=true` parameter of the create-version route; `POST /api/admin/prompts/{id}/rollback` changes to take a target version and a reason. |
| Permissions | Every `/api/admin/prompts` route requires a system admin signed in as a person (§4.4). The HARNESS approver for a prompt change (O1). |
| Anything that spends money | Test runs (§4.5), re-tests on a model change (§4.6) and HARNESS drafts and watches (§4.7) spend model tokens, as the install's overhead (D15). |
| A guardrail | HARNESS's "no model call" rule changes for one kind (§4.7). |
| A new dependency | None. The diff for Compare uses Python's `difflib` and a frontend diff already in the tree or written in the component; if neither fits, the build asks first. |

---

## 7. Decisions

**The owner's, 4 Dec 2026:**

| # | Decision |
|---|---|
| D1 | Editing a system prompt, with versions and roll back, stays. |
| D2 | The third-party scoring is removed, all of it. |
| D3 | Testing a prompt before it goes live is built, in this PRD. |
| D4 | This PRD is written and built alongside the Settings PRD (PRD-293), not after it. |
| D5 | The prompt work is part of HARNESS adjusting the product over time (§4.7). |

**Open, for the owner** (recommendation first):

| # | Question | Recommended | Alternatives |
|---|---|---|---|
| O1 | Who may edit prompts, and who approves a HARNESS prompt change? | A system admin (the operator). On the hosted edition that is Automatos's own staff; a workspace owner does not see Prompts. | Prompts can also be overridden for one workspace by its owner. What that takes: a workspace column on versions and a cache keyed by workspace and slug; every call site passes its workspace to the registry (most do not today); tests, re-tests and HARNESS run per workspace; the screen gains an "install default / this workspace" choice. About one extra wave. |

**The author's, standing unless the owner changes them:**

| # | Decision | Reason |
|---|---|---|
| D6 | The seven kept slugs keep their names. | A rename is a removal and an addition; history stays on one row. |
| D7 | Output formats, parser tokens and the AI-identity rule stay code, appended by the call site. | An edit can change wording, never break the parser or remove the rule. |
| D8 | The cache lives 5 seconds; no NOTIFY. | One small query per slug per process; no listener in every process. |
| D9 | The prompt's history is its own table as well as `audit_logs`. | Audit rows have retention; a prompt's history lasts as long as the prompt. |
| D10 | One live version is held by a partial unique index. | Code alone let two be active. |
| D11 | `system_prompt_eval_runs` is dropped, not reshaped for test runs. | Its columns (`run_type` evaluate/optimize/safety, `metadata`) describe the removed service; the test-run table is designed for its own fields. |
| D12 | The install-wide HARNESS kind runs for the install's default workspace only. | HARNESS runs per workspace; a prompt is install-wide. |
| D13 | A judged case is judged by the install's default model, and the estimated cost is shown before a run starts. | The operator already chose and pays for that model. The alternative is no judged cases, only must contain and must not contain. |
| D14 | A failed re-test after a model change raises a card in Approvals and blocks nothing. | HARNESS proposes and a person decides; holding a model change on a test would stop the product on a judge's opinion. The alternative holds the model change until the operator answers. |
| D15 | Test runs, re-tests and HARNESS drafts are overhead: the install's cost, never a workspace's credits (`services/credits/classification.py` `OVERHEAD_PURPOSES`). | The operator starts them for the whole install, as HARNESS's other work is classed. The alternative charges the workspace the operator acted from. |
| D16 | On upgrade, the code's text becomes a new live version of each of the seven kept slugs, with a recorded reason; the text saved before stays in the history (§4.2). | Edits to those slugs never took effect, so making the saved text live would change the product's behaviour on upgrade with nobody choosing it. The alternative keeps the saved text live. |
| D17 | The 33 prompts of §4.2's table enter the store. | The rule of §4.2: a prompt that shapes what a person sees or what the product decides is stored; plumbing tied to a parser stays code. The alternatives are the 15 seeded slugs only, which leaves most of what Auto says in code, or all 150 blocks, which puts parser-tied text where an edit can break it. |
| D18 | Make live wants a test run on that exact draft. The operator can make a version live without one by giving a reason, and the change row and the audit row say so. | A test should be the normal path and never the thing that stops an urgent fix. |

---

## 8. How we will know it worked

- For each of the 33 slugs, a test saves a version, makes it live, and finds that exact text in what the call site sends.
- A version with a JSON example is sent with its braces intact.
- A version that drops a placeholder cannot be saved or made live.
- Every Make live and Roll back has a reason, a person and a time in the prompt's history and one `audit_logs` row.
- Roll back reaches version 1 from version 5.
- A change made in one process is sent by another within 5 seconds.
- Test on a draft shows cases run, answers changed, pass and fail per case, and a cost equal to the run's usage rows.
- Changing `system_llm` re-runs the cases of the prompts it serves, and a failing case puts a card in Approvals.
- A HARNESS prompt proposal reaches Approvals with its test, applies on approval, and its watch can raise a rollback.
- A search of the repo for `futureagi` and `agent-opt-worker` finds only the `REMOVED:` package lists and the old PRD history.

---

## 9. Not checked

- Whether every call site in §4.2 can pass its values by name without reshaping its builder (read per story).
- How Auto's full system prompt is built for an operator who is not in the workspace the case needs (US-204); `modules/context/service.py` was not read for this.
- The verifiers' model depends on the executor's family (`_select_verifier_model`); which route a test of rows 22-24 should use for a case with no executor was not settled beyond the fallback model.
- How the local edition's operator is presented to `/api/admin/prompts` (its `auth_type`); the person-only rule must let the local operator through.
- Whether Approvals lists a Review ticket filed with no agent and no grant, as §4.6 assumes from HARNESS's evidence ticket.
- The `infrastructure/railway-manifest.json` service entry's removal effect on a deploy (deploys are the owner's).
- The exact number of Markdown files that need a word changed, beyond the 30 that mention the service.
- The screen in a browser.
