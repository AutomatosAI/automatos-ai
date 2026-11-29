# PRD-283: Google Antigravity CLI (`agy`) as a session CLI

> **Status:** DRAFT 2026-11-29 — ready for maintainer review before Wave 0 / Wave 1 implementation.
>
> **Grounded @** `automatos-ai` `origin/main` `29c98da7c` (`cli-host` `0.14.0`) and the CLI Runtime Adapter design rev 2 ([`docs/architecture/CLI-RUNTIME-ADAPTER-DESIGN.md`](../architecture/CLI-RUNTIME-ADAPTER-DESIGN.md)).
>
> **Empirically verified against:** **Google Antigravity CLI `1.5.20`** (`/opt/homebrew/bin/agy`, Homebrew cask `antigravity-cli`) on macOS, plus the official Antigravity docs (`hooks.md`, `permissions.md`, `sandbox.md`, `cli/reference.md`, `cli/headless.md`). Every lifecycle claim below — hook discovery via `--add-dir` plugin, `SessionStart` injection, `PreToolUse` `auto_approve` / `deny` / silent / `exit 2` fail-closed posture, `--resume` hook lifecycle, Streamable HTTP MCP bearer auth and `call_mcp_tool` payload shape, and `transcript_full.jsonl` token accounting — was verified in live spike runs against `agy 1.5.20`. Items still requiring verification on Linux/Windows or edge cases (rate-limit wording, worktree behaviour, hook timeout fail posture) are listed under *Verify at build*.
>
> **Corrects the design doc.** The Sep 2026 design doc's Antigravity row (§3.1, §5, §6.3, §14 Wave 3) was read from `munder-difflin` and assumed three sharp edges that no longer apply to `agy 1.5.20`:
> 1. **No global config write needed:** `--add-dir <session_dir>` discovers a per-session plugin at `<session_dir>/.agents/plugins/automatos/{plugin.json,hooks.json,mcp_config.json}`, and `--settings <session_dir>/settings.json` applies session-only settings that are never saved. Neither the operator's repository nor `~/.gemini/` is ever written.
> 2. **`allow_is_silence` is inverted under fail-closed headless mode:** under `toolPermission: "request-review"` in `-p`, empty stdout and `{"decision": "allow"}` both delegate to the default policy and **auto-deny**. Explicit `{"decision": "auto_approve"}` is the lift; silence, `"allow"`, and non-zero exit all fail closed.
> 3. **Event names arrive in the payload (`hookEventName`):** payloads use camelCase protojson and carry `hookEventName`, `conversationId`, `transcriptPath`, `cwd`, and nested `toolCall: {id, name, args}`.

---

## Framing (AGENTS.md §Before you write code)

**Extension.** The CLI Runtime Adapter seam (Claude Code, Codex, GitHub Copilot — PRD-234 → PRD-253) and the loopback MCP tools bridge (PRD-245) already run three subscription CLIs behind one hook bus and one policy gate. Antigravity follows the design doc's §10 checklist and changes nothing in `host.py`, `hook_server.py`, `policy.py`, the backend ticket lane, or the frontend picker.

What this PRD adds:
- **Wave 0 (small cross-CLI seam fixes exposed by `agy`):**
  1. camelCase `hookEventName` awareness + per-CLI offline-deny + explicit `{}` response pass-through in `hook_shim.py`;
  2. resumed-session gate proof + turn-context injection when a CLI skips `SessionStart` on `--resume` and opens on its first `PreInvocation` (verified live on `agy 1.5.20`);
  3. per-session nested credential paths (`.agents/plugins/automatos/mcp_config.json`) in `session_files.py` so they are shredded at turn end and excluded from deliverables;
  4. `authentication required` sign-in detection and Go-style `Error:` CLI usage detection in `turn_end.py`.
- **Wave 1 (Antigravity adapter & registry):**
  - one preset row (`services/cli-host/automatos_cli_host/presets.py`);
  - one adapter (`services/cli-host/automatos_cli_host/adapters/antigravity.py`, registered in `adapters/__init__.py`);
  - one backend registry row (`orchestrator/core/cli_presets.py`) and one frontend mirror row (`frontend/lib/session-clis.ts`);
  - one fake CLI (`services/cli-host/tests/fake_antigravity.py`) plus adapter, policy-neutrality, and end-to-end session tests.
- **Wave 2 (docs & live verification):**
  - update `services/cli-host/README.md`, `docs/getting-started/self-hosting.md`, and `docs/architecture/CLI-RUNTIME-ADAPTER-DESIGN.md`.

No database migration, no new API route, no new Python or npm dependency, and no frontend picker changes (the picker renders from the backend registry and paired hosts' `capabilities.clis`).

---

## What changed since the design doc (`agy 1.5.20` live spike)

| Design rev 2 (Sep 2026, from munder) | `agy 1.5.20` verified behaviour | How it was verified |
|---|---|---|
| Isolation: writes global `~/.gemini/config/hooks.json` + `antigravity-cli/hooks.json` | `--add-dir <session_dir>` loads `<session_dir>/.agents/plugins/automatos/{plugin.json,hooks.json,mcp_config.json}` and `--settings <session_dir>/settings.json` applies session-only settings (never saved). Zero writes to repo or `~/.gemini/`. | Live spike in clean workspace with no `.agents/` directory. |
| Event vocabulary: `hookEventName` absent; passed via argv | Every hook payload includes camelCase `hookEventName`, `conversationId`, `transcriptPath`, `cwd`, `workspacePaths`, `modelName`, `lastUserInput`. `--event` argv stays as a harmless fallback. | Live spike (`SessionStart`, `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`). |
| `PreToolUse` allow: `allow_is_silence: true` (empty stdout = allow) | Under `--settings` `agentMode: ""` + `toolPermission: "request-review"` in `-p`, empty stdout **and** `{"decision": "allow"}` both auto-deny (`denied_actions`). Only `{"decision": "auto_approve"}` allows; `{"decision": "deny", "reason": "..."}` and non-zero exit (`exit 2`) hard-block. | Live spike testing `auto_approve`, `allow`, `deny`, empty stdout, and `exit 2`. |
| Timeout literal: `0` (unverified) | `timeout` is in **seconds** (default `30`). Set `600` on `PreToolUse` (above the shim's `560 s` wait and host's `530 s` hold cap, per PRD-253 D4) and `60` on other events. | Official `hooks.md` + live spike. |
| Resume: unverified | `agy --resume <conversationId>` (aliases `--conversation`, `-r`) resumes cleanly and appends to the same `transcript_full.jsonl`, **but does NOT fire `SessionStart`** — it opens with `PreInvocation` (`invocationNum: 0`) and ends with `Stop`. | Live spike resuming `d5402abb-…` (turn 2). |
| Tool names & MCP: unverified | Live CLI emits `run_command` (`CommandLine`), `write_file` (`Path`), `read_file` (`Path`), `edit_file` (`Path`), `update_steps` (UI bookkeeping — must be `BENIGN`). Plugin MCP tools arrive as `call_mcp_tool` with `{"ServerName": "automatos_automatos", "ToolName": "<tool>", "Arguments": {...}}`, preceded by a schema `read_file` under `~/.gemini/antigravity-cli/mcp/automatos_automatos/<tool>.json`. | Live spike with mock Streamable HTTP MCP server (`Authorization: Bearer` verified). |
| Transcript & usage: unverified | `transcriptPath` points to `~/.gemini/antigravity-cli/brain/<conversationId>/.system_generated/logs/transcript_full.jsonl`. Each `type == "PLANNER_RESPONSE"` line carries `model`, `input_tokens`, `output_tokens`, `cache_read_tokens`, and final `content`. Sums match `agy --output-format json` `usage` identically. | Live spike comparing `transcript_full.jsonl` sums against `agy --output-format json`. |
| Turn end: `stop_hook` (interactive) | `-p "<prompt>"` fires all lifecycle hooks (`SessionStart`, `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`), enforces headless soft-deny on unapproved tools, accepts `--disable-slash-commands`, and exits when the turn ends (`turn_end = process_exit`, same posture as Copilot in PRD-253). | Live spike + `cli/headless.md`. |

---

## What exists today (`main @ 29c98da7c`)

- **Three served CLIs:** `claude` (native), `codex` (hooks), `copilot` (hooks) in `presets.py`, `adapters/__init__.py`, `orchestrator/core/cli_presets.py`, and `frontend/lib/session-clis.ts`.
- **Parity tests:** `orchestrator/tests/test_cli_presets_parity.py` asserts `CLI_PRESETS` matches `presets.py`, and `frontend/lib/__tests__/session-clis.test.ts` pins the frontend mirror.
- **Permission modes (PRD-253 Wave P):** Manual, Edit automatically, Plan, and Auto already work on every CLI without needing a CLI-specific plan tool (Plan runs as a read-only plan turn whose final message becomes the Plan card and `plan.md`).
- **Four small gaps `agy` exposes in the existing host:**
  1. `hook_shim.py` checks `payload.get("hook_event_name")` only (misses camelCase `hookEventName`), has no `"antigravity"` offline-deny shape, and drops `{}` answers (`if answer and answer != "{}"`) where Antigravity's `PostToolUse` / `Stop` contract specifies JSON `{}` on stdout.
  2. `session.py` (`_reply_for`) sets `session_started` and snapshots `_usage_before` only on `SessionStart`, and injects `_turn_context()` only on `UserPromptSubmit`. On `agy --resume`, `SessionStart` never fires — `PreInvocation` is the first hook of the turn.
  3. `session_files.py` (`HOST_OWNED_SESSION_FILES`, `CREDENTIAL_SESSION_FILES`) checks only top-level filenames (`mcp.json`) in `session_dir`, not nested plugin files (`.agents/plugins/automatos/mcp_config.json`).
  4. `turn_end.py` does not recognise Antigravity's `authentication required` sign-in failure text or Go-style `Error:` flag usage messages.

---

## Goals

- **Same runtime as Claude Code, Codex, and Copilot.** A `runtime: cli` agent with provider `antigravity` runs each ticket as the operator's own Antigravity CLI session under their Google account login — with the same policy gate, approvals inbox, questions, Automatos MCP tools, deliverables, four permission modes, and subscription usage booking.
- **Zero global or repository mutation.** No file is ever written to the operator's repository or to `~/.gemini/`. All hooks, session settings, and per-ticket MCP credentials live inside `~/.automatos/cli-host/sessions/<task_id>/`, and credentials are shredded at turn end.
- **Strict fail-closed gate:**
  - `--dangerously-skip-permissions` and `--mode auto` are forbidden;
  - `--settings` pins `agentMode: ""` and `toolPermission: "request-review"`, so any tool not explicitly returned `{"decision": "auto_approve"}` by Automatos's `PreToolUse` hook is auto-denied by `agy -p`;
  - a crashed shim (`exit 2`), silent stdout, unreachable host, or missing hook never runs a tool;
  - every run (new or resumed) proves the gate loaded before any output is reported (`ungated_exit` otherwise).
- **No borrowed credentials or API-key billing.** `GEMINI_API_KEY`, `GOOGLE_API_KEY`, and `GOOGLE_APPLICATION_CREDENTIALS` are stripped; API-key `modelProvider: "gemini"` setups are refused at preflight.
- **Operator's personal MCP servers stay out of reach.** Even if the operator has global MCP servers in `~/.gemini/config/mcp_config.json`, `call_mcp_tool` for any server other than our per-session Automatos server is classified `ToolClass.UNKNOWN` and denied by the gate (and blocked by `request-review` in `-p`).

---

## Decisions (adopted in this draft; each reversible in review)

- **D1 · Transport: `agy -p "<pointer>"` on the host's PTY (`turn_end = process_exit`).**
  Like Copilot (PRD-253 D1), Antigravity's `-p` mode fires all lifecycle hooks (`SessionStart`, `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`), exits cleanly at turn end, shows no interactive TUI dialogs, and fails closed on any unapproved tool under `toolPermission: "request-review"`. Interactive `agy` (with `--resume <id>`) is used for the operator's take-over terminal in the Runtime Canvas.
  - **Not chosen:** `agy acp` (adds a second transport protocol to the host), `agy --input-format stream-json` (multi-turn long-lived process; Automatos runs one process per ticket turn), and `google-antigravity` Python SDK (adds a compiled third-party dependency to a stdlib-only host). Recorded under O4.

- **D2 · Per-session ephemeral plugin via `--add-dir <session_dir>` + session-only `--settings`.**
  `AntigravityAdapter.prepare()` writes:
  - `<session_dir>/settings.json` (mode `0600`), passed with `--settings`:
    ```json
    {
      "agentMode": "",
      "toolPermission": "request-review",
      "enableTerminalSandbox": true,
      "artifactReviewPolicy": "always-proceed",
      "notifications": false,
      "showTips": false,
      "showFeedbackSurvey": false,
      "disableSlashCommands": true,
      "trustedWorkspaces": ["<cwd>", "<session_dir>", "...extra_dirs"]
    }
    ```
    When the host runs with `--no-session-sandbox`, `enableTerminalSandbox` is `false` and `--sandbox` is omitted.
    When sandboxed, `permissions.deny` additionally denies `read_file`/`write_file` on Automatos's `secret_roots` and `off_limits` (including `<host state_dir>` except `<session_dir>`), and `read_url` allows the host's configured allowed domains (`sandbox.py`).
  - `<session_dir>/.agents/plugins/automatos/plugin.json` (`{"name": "automatos"}`).
  - `<session_dir>/.agents/plugins/automatos/hooks.json` (mode `0600`) registering `SessionStart`, `PreInvocation`, `PreToolUse` (`matcher: "*"`), `PostToolUse` (`matcher: "*"`), and `Stop` pointing at `hook_command()` with `--event <BusName>` fallback.
  - `<session_dir>/.agents/plugins/automatos/mcp_config.json` (mode `0600`, only when `session_tools` is offered, shredded at turn end) with the Automatos Streamable HTTP MCP server (`url` + `headers: {"Authorization": "Bearer <token>"}`).
  - Because `session_dir` is already passed via `--add-dir`, `agy` discovers the plugin automatically without touching the repository or `~/.gemini/`.

- **D3 · Fail-closed PreToolUse contract: `auto_approve` is the only lift.**
  - `Reply.allow()` on `PreToolUse` renders `{"decision": "auto_approve"}` (NOT `"allow"`, which delegates back to `request-review` and auto-denies in `-p`).
  - `Reply.deny(reason)` renders `{"decision": "deny", "reason": reason}`.
  - `PostToolUse` and `Stop` render `{}`.
  - `hook_shim.py`'s offline deny for `antigravity` renders `{"decision": "deny", "reason": reason}`.
  - Forbidden flags: `--dangerously-skip-permissions`, `--mode auto`, `--mode accept-edits`, `--remote-control`, `--remote-agent`, `--continue`, `-c`, `-i`, `--prompt-interactive`, `--input-format`, `--output-format` (we rely on hooks + transcript, keeping stdout clean plain text or verified format — see O2), `acp`.

- **D4 · Prompt delivery and resume lifecycle (`SessionStart` + `PreInvocation`).**
  - `agy` has no `--append-system-prompt-file` flag (`system_prompt_flag = None`).
  - On a **new** session: `SessionStart` fires first → satisfies gate proof (`session_started`), records `conversationId` and `transcriptPath`, and sets `effective_cwd`; then `PreInvocation` (`invocationNum == 0`) fires → injects `_turn_context()` (soul + ticket) once via `{"injectSteps": [{"systemMessage": {"systemMessage": "..."}}]}`.
  - On a **resumed** session (`--resume <id>`): `SessionStart` does **not** fire; `PreInvocation` (`invocationNum == 0`) is the first event. Wave 0 updates `session.py` so a resumed turn's first `PreInvocation` (normalized as `UserPromptSubmit` with session metadata `session_id`, `transcript_path`, `cwd`) also satisfies `session_started`, snapshots `_usage_before` from `transcript_full.jsonl`, and injects the follow-up ticket context via `injectSteps`.
  - Subsequent `PreInvocation` calls (`invocationNum > 0`) return `{}` without re-injecting (respecting Antigravity's doc note that injected `systemMessage` steps persist in trajectory history).
  - Note: on a **resumed** turn, `Session._turn_context()` should only inject the new ticket (not re-inject the full system prompt, which is already in the conversation trajectory) — or rely on `_contract_injected` once per turn.

- **D5 · Hook timeouts sit above the host hold.**
  Antigravity's `timeout` field is in seconds (default `30`).
  - `PreToolUse`: `600` (`HELD_HOOK_TIMEOUT_SECONDS`), above the shim's `560 s` wait and host's `530 s` hold cap (PRD-253 D4).
  - `SessionStart`, `PreInvocation`, `PostToolUse`, `Stop`: `60`.

- **D6 · Auth probe: Google account login only, never API key.**
  - Strip `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `GOOGLE_APPLICATION_CREDENTIALS`, and `ANTIGRAVITY_*` / `AGY_*` session markers (preventing nested-session confusion when the CLI host is started inside Antigravity) while keeping `AGY_CLI_DISABLE_AUTO_UPDATE=true` via `extra_env`.
  - Preflight checks (never reading any secret value):
    1. `agy` binary exists on `PATH` (or `--cli-binary antigravity=…`);
    2. Version meets minimum floor (`1.5.20`, verified to support `--settings`, `--add-dir` plugin discovery, and fail-closed `PreToolUse` exit-2/silent behaviour);
    3. `~/.gemini/antigravity-cli/settings.json` does **not** set `modelProvider: "gemini"` (API-key mode is refused with a clear sentence);
    4. Operator has authenticated `agy` locally (verified via `~/.gemini/antigravity-cli/installation_id` + local session/state indicator, or cached non-spending probe — exact offline-safe login marker confirmed at build, see O1).

- **D7 · Native OS terminal sandbox (default on, opt-out via `--no-session-sandbox`).**
  - Pass `--sandbox` and `"enableTerminalSandbox": true` in `<session_dir>/settings.json` whenever `self.sandbox.enabled` is true.
  - Because `agy` executes `hooks.json` commands in the Language Server process outside the terminal sandbox (verified in live spike: `AUTOMATOS_SPIKE_TEST` and hook writes to `/tmp/agy-spike` succeeded while `--sandbox` was active), hooks reach `AUTOMATOS_HOST_SOCK` without needing to punch a hole in the command sandbox.
  - Preflight checks OS sandbox prerequisites (`sandbox-exec` on macOS; unprivileged user namespaces on Linux; Windows 11 24H2+ on Windows — or refuse with `antigravity_sandbox_unavailable`, matching Claude/Copilot).

- **D8 · Automatos MCP tools & schema-read allowlist.**
  - Live spike proved `agy 1.5.20` loads `<session_dir>/.agents/plugins/automatos/mcp_config.json` with `headers: {"Authorization": "Bearer <token>"}` and exposes tools under server name `automatos_automatos` (or `automatos_<server_key>`).
  - Before invoking an MCP tool, `agy` calls `read_file` on `~/.gemini/antigravity-cli/mcp/automatos_automatos/<tool>.json` to load the tool schema, then invokes `call_mcp_tool` with `{"ServerName": "automatos_automatos", "ToolName": "<tool>", "Arguments": {...}}`.
  - `AntigravityAdapter.tool_intent()` maps:
    - `call_mcp_tool` where `ServerName == "automatos_automatos"` → `ToolClass.PLATFORM` with `command = ToolName` (policy checks against `ticket.session_tools`);
    - `call_mcp_tool` for **any other `ServerName`** → `ToolClass.UNKNOWN` (denied — operator's personal global MCP servers are completely unreachable);
    - `read_file` / `view_file` whose resolved path is a direct `.json` child of `~/.gemini/antigravity-cli/mcp/automatos_automatos/` → `ToolClass.BENIGN` (equivalent to Claude Code's `ToolSearch`). Schema reads for any other MCP server remain `ToolClass.FILE_READ` outside session roots and are denied.
  - Additionally, reads/writes targeting `<session_dir>/.agents/` are denied so the session cannot read its own `mcp_config.json` bearer token or tamper with `hooks.json`.

- **D9 · Usage & result from `transcript_full.jsonl`.**
  - `transcriptPath` arrives on `SessionStart`, `PreInvocation`, and `Stop` pointing to `~/.gemini/antigravity-cli/brain/<conversationId>/.system_generated/logs/transcript_full.jsonl`.
  - `read_usage()` sums every `type == "PLANNER_RESPONSE"` record per `model`:
    - `input_tokens` → `input_tokens`
    - `output_tokens` → `output_tokens`
    - `cache_read_tokens` → `cache_read_input_tokens`
    - `cache_creation_input_tokens` → `0`
    - `total_tokens` = `input_tokens + output_tokens`
  - `last_text()` reads the last non-empty `content` from a `PLANNER_RESPONSE` record (falling back to stdout tail only if absent).
  - Resumed sessions use existing `usage_delta(after, before)` unchanged because `--resume` appends to the same `transcript_full.jsonl`.
  - Booked in `llm_usage` with `provider = "antigravity"`, `billing = "subscription"`, and no dollar cost.

- **D10 · All four permission modes via Wave P; no CLI worktree flag.**
  - Manual, Edit automatically, Plan (read-only plan turn → Plan card → Approve resumes in `edits`), and Auto all work through the existing host policy gate without using `agy --mode plan` or `agy --mode auto`.
  - `agy 1.5.20` has no built-in `--worktree` flag (`worktree_args = ()`). If git-worktree isolation per ticket is desired for Antigravity (and any future CLI without `--worktree`), that is tracked separately as O3 rather than inventing a new git-worktree manager inside one adapter.

---

## Stories

### Wave 0 — Small seam fixes `agy` exposes (one PR)

**S0.1 · `hook_shim.py` supports camelCase `hookEventName`, Antigravity offline deny, and explicit `{}` replies (S)**
- `_payload()` reads `payload.get("hook_event_name") or payload.get("hookEventName") or _argv_event(argv)`.
- `_OFFLINE_DENY` gains `"antigravity": _deny_decision_reason`, returning `{"decision": "deny", "reason": reason}` for `PreToolUse`.
- When `AUTOMATOS_CLI == "antigravity"` (or via a small per-CLI flag/set) and the host returns `{}` for a non-gated event (`PostToolUse`, `Stop`, `PreInvocation`), the shim writes `{}` to stdout so Antigravity's protojson parser always receives valid JSON.
- **Files:** `services/cli-host/automatos_cli_host/hook_shim.py`; `services/cli-host/tests/test_hooks_roundtrip.py`.
- **Acceptance:**
  - [ ] A camelCase `{"hookEventName": "PreToolUse", ...}` payload with host down outputs `{"decision": "deny", "reason": ...}` when `AUTOMATOS_CLI=antigravity`.
  - [ ] Claude, Codex, and Copilot shim tests pass untouched.
- **Editions:** local only.

**S0.2 · Resumed sessions whose CLI omits `SessionStart` prove the gate on their first `UserPromptSubmit` / `PreInvocation` (S)**
- In `session.py` (`_reply_for`), when `UserPromptSubmit` arrives with `session_id` / `transcript_path` / `cwd` on a resumed turn (`resume_session_id` set) and `session_started` is not yet set, record `session_started`, `reported_session_id`, `transcript_path`, `effective_cwd`, and snapshot `_usage_before` before returning `Reply.with_context(...)`.
- On a new (non-resumed) session, `SessionStart` remains mandatory so an ungated run still fails with `ungated_exit` / `no_session_start`.
- **Files:** `services/cli-host/automatos_cli_host/session.py`; `services/cli-host/tests/test_turn_end.py`, `services/cli-host/tests/test_session_fake_claude.py`.
- **Acceptance:**
  - [ ] A resumed `process_exit` fake that fires `PreInvocation` → `Stop` (no `SessionStart`) succeeds, snapshots `_usage_before`, injects the follow-up ticket, and reports delta usage only.
  - [ ] A new session that never fires `SessionStart` still fails as `ungated_exit`.
- **Editions:** local only.

**S0.3 · Nested session plugin files excluded from deliverables and shredded at turn end (S)**
- `session_files.py` supports relative paths in `CREDENTIAL_SESSION_FILES` (adding `.agents/plugins/automatos/mcp_config.json`) and excludes any path under `.agents/` from `session_deliverables` (and includes its files in `host_owned_blobs` so a copied token file can never be landed as a deliverable).
- **Files:** `services/cli-host/automatos_cli_host/session_files.py`, `services/cli-host/automatos_cli_host/session.py`; `services/cli-host/tests/test_units.py`.
- **Acceptance:**
  - [ ] `.agents/plugins/automatos/mcp_config.json` is deleted when the turn ends.
  - [ ] No file under `<session_dir>/.agents/` is ever copied to deliverables, by name or by content.
- **Editions:** local only.

**S0.4 · `turn_end.py` recognises Antigravity sign-in and CLI usage errors (S)**
- `_SIGN_IN_FAILED` adds `authentication required`.
- `usage_error()` recognises Go/Antigravity `Error: -p took ...` / `flag provided but not defined` lines.
- **Files:** `services/cli-host/automatos_cli_host/turn_end.py`; `services/cli-host/tests/test_turn_end.py`.
- **Acceptance:**
  - [ ] Unauthenticated `agy -p` output produces the preset's sign-in refusal message instead of `ungated_exit`.
  - [ ] A flag error produces `USAGE_REFUSED`.
- **Editions:** local only.

---

### Wave 1 — Antigravity runs, gated (two PRs: registry + preset, then adapter + tests)

**S1.1 · Preset row, backend registry row, and frontend mirror (S)**

```python
ANTIGRAVITY = CliPreset(
    id="antigravity",
    label="Antigravity",
    binary="agy",
    tier=TIER_HOOKS,
    turn_end=TURN_END_PROCESS_EXIT,
    startup_timeout_seconds=30,
    model_flag="--model",
    session_id_flag=None,                      # agy mints its own UUID; learned on SessionStart / PreInvocation
    resume_flag="--resume",                    # alias of --conversation
    add_dir_flag="--add-dir",                  # repeatable: session_dir (hosts ephemeral plugin) + deliverables dir
    mcp_config_flag=None,                      # MCP rides inside <session_dir>/.agents/plugins/automatos/mcp_config.json
    worktree_args=(),                          # agy 1.5.20 has no --worktree flag (O3)
    system_prompt_flag=None,                   # soul + ticket ride PreInvocation -> injectSteps (D4)
    initial_prompt=PROMPT_FLAG,
    initial_prompt_flag="-p",
    ungated_stance=(),                         # no allow flag; --settings pins toolPermission=request-review (D3)
    plan_stance=(),                            # Plan = Wave P read-only plan turn (D10)
    required_args=("--disable-slash-commands",),
    hook_events=frozenset({"SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop", TURN_FAILED_EVENT}),
    hook_timeouts={"*": 60, "PreToolUse": HELD_HOOK_TIMEOUT_SECONDS},
    config_home_scope=SCOPE_NONE,              # per-session --settings + --add-dir plugin; ~/.gemini never written (D2)
    strip_env=frozenset({
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS",
        "VERTEX_API_KEY", "GOOGLE_CLOUD_PROJECT",
    }),
    strip_env_prefixes=("ANTIGRAVITY_", "AGY_"),
    extra_env={"AGY_CLI_DISABLE_AUTO_UPDATE": "true"},
    forbidden_args=(
        "--dangerously-skip-permissions", "--mode auto", "--mode=auto", "--mode accept-edits", "--mode=accept-edits",
        "--remote-control", "--remote-agent", "--continue", "-c", "-i", "--prompt-interactive",
        "--input-format", "--output-format", "acp",
    ),
    auth_probe=AuthProbe(
        kind="antigravity_login",
        code="antigravity_not_logged_in",
        refusal="Antigravity CLI is not signed in with your Google account on this machine. Run `agy` once in your terminal and sign in, then retry.",
    ),
    install_hint="Antigravity CLI is not installed on this machine (no `agy` on your PATH). Install it and run `agy` to sign in.",
    docs_url="https://antigravity.google/docs/cli/reference",
)
```

**Backend (`orchestrator/core/cli_presets.py`):**
- `PROVIDER_ANTIGRAVITY = "antigravity"`, label `"Antigravity"`, usage slug `"antigravity"`.
- Permissive model regex (`^[a-z0-9][a-z0-9.\-]*$`), matching `agy models` slugs (`gemini-4-neon-high`, `gemini-4-carbon-medium`, `gemini-3.8-flash-medium`, `claude-opus-5-5-high`, `gpt-oss-120b-medium`).
- Hint: `"A model your Antigravity account offers (run `agy models`, e.g. gemini-4-neon-high or gemini-3.8-flash-medium). Blank = the CLI's default."`
- Takeover: `"agy --resume {session_id}"` (no `takeover_note` needed because conversations live in the operator's normal `~/.gemini/antigravity-cli/`).

**Frontend (`frontend/lib/session-clis.ts`):**
- Add `antigravity: { label: 'Antigravity', usageSlug: 'antigravity' }`.

- **Files:** `services/cli-host/automatos_cli_host/presets.py`, `orchestrator/core/cli_presets.py`, `frontend/lib/session-clis.ts`, `orchestrator/tests/test_cli_presets_parity.py`, `frontend/lib/__tests__/session-clis.test.ts`, `services/cli-host/tests/test_adapters.py`.
- **Acceptance:**
  - [ ] Parity tests in `orchestrator` and `frontend` pass.
  - [ ] Preset invariant tests enforce `forbidden_args`, `required_args`, `strip_env`, and timeout ordering (`600 > 560 > 530`).
- **Editions:** both (registry/labels render in both; session execution is local-only).

**S1.2 · `AntigravityAdapter`: preflight, prepare, launch, event/reply translation (M)**
Implement `services/cli-host/automatos_cli_host/adapters/antigravity.py` and register in `adapters/__init__.py`:
- **`preflight()`:** binary check → version floor (`1.5.20`) → refuse `modelProvider == "gemini"` (`antigravity_api_key_mode`) → verify Google sign-in state (O1) → verify OS sandbox prerequisites when `self.sandbox.enabled` (`antigravity_sandbox_unavailable`).
- **`prepare(ctx)`:**
  - Writes `<session_dir>/settings.json` (`0600`) per D2 and returns `args = ["--settings", str(settings_path)]` plus `"--sandbox"` when sandboxing is enabled, plus `--add-dir` for any `extra_dirs` beyond `session_dir`.
  - Writes `<session_dir>/.agents/plugins/automatos/{plugin.json, hooks.json}` (`0600`).
  - When `ctx.session_tools` is present, writes `<session_dir>/.agents/plugins/automatos/mcp_config.json` (`0600`, `os.O_CREAT | os.O_EXCL`, never chmod-after-write, matching `claude.py` / `copilot_home.py`).
- **`normalize_event(raw)`:**
  - Translates camelCase protojson → snake_case bus payload:
    - `SessionStart` → `SessionStart` (`session_id`, `transcript_path`, `cwd`).
    - `PreInvocation` (`invocationNum == 0`) → `UserPromptSubmit` (`session_id`, `transcript_path`, `cwd`); subsequent invocations (`invocationNum > 0`) → `None` (dropped, returns `{}`).
    - `PreToolUse` / `PostToolUse` → unpacks `toolCall.name` → `tool_name`, `toolCall.args` → `tool_input`, `stepIdx`, `error`.
    - `Stop` → if `terminationReason == "ERROR"` (or non-empty `error`), maps to `StopFailure` (`TURN_FAILED_EVENT`) with `error` + `error_details`; otherwise maps to `Stop`.
- **`render_response(event, reply)`:**
  - `PreToolUse`: `allow` → `{"decision": "auto_approve"}`; `deny` → `{"decision": "deny", "reason": reply.reason}`.
  - `UserPromptSubmit`: `context` → `{"injectSteps": [{"systemMessage": {"systemMessage": reply.context}}]}`.
  - `SessionStart` / `PostToolUse` / `Stop` / `none`: `{}`.
- **`terminal_args(...)`:** `agy [--resume <id>] [--model <m>]` for Runtime Canvas takeover.
- **Files:** `services/cli-host/automatos_cli_host/adapters/antigravity.py`, `services/cli-host/automatos_cli_host/adapters/__init__.py`; `services/cli-host/tests/test_antigravity_adapter.py`.
- **Acceptance:**
  - [ ] Operator `~/.gemini/` is byte-identical before and after a session.
  - [ ] Golden argv tests pass for new, resumed, model, sandboxed, unsandboxed, and extra-dir launches.
  - [ ] Bidirectional translation round-trip covers every event and decision (`auto_approve`, `deny`, `injectSteps`, `Stop`, `Stop` with `ERROR` → `StopFailure`).
- **Editions:** local only.

**S1.3 · Tool mapping (`tool_intent()`) and transcript reader (`read_usage()` / `last_text()`) (M)**

| `toolCall.name` | Input keys | `ToolIntent` |
|---|---|---|
| `run_command` | `CommandLine` | `SHELL` |
| `read_file`, `view_file`, `view_file_outline`, `view_code_item`, `list_dir` | `Path`, `AbsolutePath`, `DirectoryPath`, `File` | `FILE_READ` (except `~/.gemini/antigravity-cli/mcp/automatos_automatos/*.json` → `BENIGN`, D8; `<session_dir>/.agents/**` → denied) |
| `find_by_name`, `grep_search` | `SearchDirectory` / `SearchPath`; globs: `Pattern` / `Includes` | `FILE_READ` with `globs` |
| `write_file`, `write_to_file`, `edit_file`, `replace_file_content`, `multi_replace_file_content` | `Path`, `TargetFile` | `FILE_WRITE` (`<session_dir>/.agents/**` → denied) |
| `search_web`, `read_url_content` | `query`, `domain`, `Url` | `WEB` |
| `call_mcp_tool` (`ServerName == "automatos_automatos"`) | `ToolName` | `PLATFORM` (`command = ToolName`) |
| `call_mcp_tool` (any other `ServerName`) | — | `UNKNOWN` → deny |
| `update_steps`, `update_focus`, `list_permissions`, `ask_question`, `manage_task` (verify `manage_task` `send_input` — keep `manage_task` `UNKNOWN` unless read-only `list`/`status`) | — | `BENIGN` (for `update_steps`, `update_focus`, `list_permissions`) |
| `invoke_subagent`, `define_subagent`, `send_message`, `manage_subagents`, `swarm`, `run_workflow`, `schedule`, `ask_permission`, `generate_image`, `browser_*`, and anything else | — | `UNKNOWN` → deny |

- **`read_usage(transcript)` & `last_text(transcript)`:** parses `transcript_full.jsonl` `PLANNER_RESPONSE` records per D9.
- **Files:** `services/cli-host/automatos_cli_host/adapters/antigravity.py`; `services/cli-host/tests/test_antigravity_adapter.py`.
- **Acceptance:**
  - [ ] Re-running the existing `policy` test suite through `AntigravityAdapter.tool_intent` produces identical verdicts (policy neutrality).
  - [ ] `call_mcp_tool` to `automatos_automatos` allows listed ticket tools and denies unlisted ones; any other `ServerName` is denied.
  - [ ] Reading `<session_dir>/.agents/plugins/automatos/mcp_config.json` is denied.
  - [ ] Multi-model and resumed transcript fixtures compute exact per-model token totals and `usage_delta`.
- **Editions:** local only.

**S1.4 · `fake_antigravity.py` and end-to-end session tests (M)**
- Mirrors `fake_copilot.py`:
  - exits 64 on forbidden args or missing `-p` / `--settings`;
  - loads `<add_dir>/.agents/plugins/automatos/hooks.json` and verifies `mcp_config.json`;
  - fires camelCase `SessionStart` (new sessions only!), `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`;
  - enforces `request-review` fail-closed semantics (only `{"decision": "auto_approve"}` lets `run_command` execute; empty stdout, `{"decision": "allow"}`, `{"decision": "deny"}`, and non-zero exit all block);
  - writes `transcript_full.jsonl` with `PLANNER_RESPONSE` token counts and appends on `--resume <id>`.
- `tests/test_session_fake_antigravity.py` exercises full claim → gated calls → Approvals hold/approve/deny → all four permission modes (Manual, Edit automatically, Plan + Approve resume, Auto) → deliverables → usage → `done`.
- **Files:** `services/cli-host/tests/fake_antigravity.py`, `services/cli-host/tests/test_session_fake_antigravity.py`.
- **Acceptance:**
  - [ ] Green in `cli-host-tests` lane.
  - [ ] Resume test proves turn 2 succeeds without `SessionStart` and reports delta tokens only.
  - [ ] Missing hooks test ends as `ungated_exit` with empty result text.
- **Editions:** local only.

### Wave 2 — Docs & operational polish (one PR)

**S2.1 · Documentation & usage-limit detection (S)**
- Update `services/cli-host/README.md`, `docs/getting-started/self-hosting.md`, and `docs/architecture/CLI-RUNTIME-ADAPTER-DESIGN.md`.
- Add Antigravity quota/rate-limit phrases to `services/cli-host/automatos_cli_host/usage_limit.py` once observed live (see *Verify at build*).
- **Files:** `services/cli-host/automatos_cli_host/usage_limit.py`, `services/cli-host/README.md`, `docs/getting-started/self-hosting.md`, `docs/architecture/CLI-RUNTIME-ADAPTER-DESIGN.md`; `services/cli-host/tests/test_usage_limit.py`.

---

## Verify at build (not yet observed in the macOS spike)

1. **Hook timeout fail posture:** test a `PreToolUse` hook with `"timeout": 1` sleeping 3 s under `agy 1.5.20 -p` + `toolPermission: "request-review"` to confirm whether timeout fails closed (like `exit 2`) or falls through to `request-review` (which also auto-denies in `-p`).
2. **Offline login probe marker (O1):** confirm what file(s) exist in `~/.gemini/antigravity-cli/` after `agy /logout` vs signed-in (macOS Keychain, Linux Secret Service, Windows Credential Manager) so `logged_in()` never hits the network on every heartbeat and never reads credentials.
3. **Linux and Windows sandbox availability:** confirm `agy --sandbox` behaviour on Linux (unprivileged user namespaces) and native Windows (Windows 11 24H2+), and whether `agy` emits a clear error or silently disables sandbox when unavailable (official `sandbox.md` notes `--sandbox` is a no-op if unavailable in `v1.4.4+` — so preflight must check OS prerequisites itself, just like Claude/Copilot).
4. **Rate-limit / quota exhaustion wording:** capture exact `stderr` / `Stop.error` strings when an Antigravity account hits model quota so `usage_limit.py` pauses cleanly instead of failing tickets.
5. **Repo `.agents/hooks.json` precedence:** verify how `agy` merges a target repository's own `.agents/hooks.json` alongside our `--add-dir` plugin hooks (hooks merge sequentially; confirm a repo hook cannot disable or override our `PreToolUse` `deny`, and decide whether a repo with `enabled: false` on a same-named hook could collide — mitigate by using a unique hook key like `"automatos-session-gate"`).
6. **Live Docker E2E test:** run `make dev` + `make cli-host`, create an Antigravity session agent in Studio, assign a board ticket + Plan mode ticket + Approvals hold card + Automatos MCP tool call (`update_ticket` / `submit_report`) + Runtime Canvas takeover (`agy --resume <id>`).

---

## Open questions (for Gerard's review)

- **O1 · Offline auth probe vs cached `agy models`:** Antigravity stores OAuth tokens in the OS keyring (`~/.gemini/antigravity-cli/` holds `installation_id`, `jetski_state.pbtxt`, `settings.json`). Should `logged_in()` check local non-secret state files (fast, offline, zero network) with `turn_end.py` catching expired-token `authentication required`, or run a one-time cached probe on host startup? *Recommended:* local state check (`installation_id` + `settings.json` not in `modelProvider: "gemini"` API-key mode) plus `turn_end.py` catching `authentication required` at runtime, avoiding network calls during host startup/heartbeat.
- **O2 · Stdout format (`text` vs `json`):** Using default `--output-format text` matches Copilot and keeps `terminal.log` human-readable, while `transcript_full.jsonl` gives structured per-model token usage and final text. Using `--output-format json` additionally gives a structured `denied_actions` array and `status` envelope on stdout. *Recommended:* default `text` (consistent with Claude/Codex/Copilot; `transcript_full.jsonl` already has exact per-model tokens and `content`).
- **O3 · Worktrees for CLIs without `--worktree`:** `agy 1.5.20` has no `--worktree` flag. Should Antigravity run directly in `cwd` (setting `worktree_args = ()`) for Wave 1, or should `cli-host` manage `git worktree add` itself for any CLI with `worktree_args == ()`? *Recommended:* `worktree_args = ()` in Wave 1 (matches the design doc's single-concern rule), with host-managed git worktrees as a separate small PRD if needed.
- **O4 · Dev-box mode (`--dev-box`):** Should Antigravity remain non-dev-box initially (same as Codex and Copilot — Claude Code only today), or opt into dev-box later once sandbox network allowlisting (`read_url` rules for `github.com` / `api.github.com`) is verified? *Recommended:* Claude-only for Wave 1; revisit after live sandbox testing.
- **O5 · `manage_task` and `ask_question` tools:** Keep `manage_task` (`send_input`/`kill`) and `ask_question` (interactive TUI prompt) as `UNKNOWN` (denied) so questions go through Automatos's `ask_human` MCP tool and background tasks cannot bypass the shell gate. Confirm this matches expected UX.

---

## Risks

| Risk | Mitigation |
|---|---|
| Repo `.agents/hooks.json` uses the same top-level key and sets `"enabled": false` | Namespace our plugin hook key (e.g. `automatos-cli-host-gate`) and verify gate proof (`SessionStart` / first `PreInvocation`); without it, `ungated_exit` discards all output. |
| Antigravity CLI updates rename built-in tools (e.g. `write_to_file` vs `write_file`) | Map both the documented names (`hooks.md`) and observed `1.5.20` names in `AntigravityAdapter.tool_intent()`; any unrecognised tool fails closed (`ToolClass.UNKNOWN` → deny). |
| Operator's global `~/.gemini/config/mcp_config.json` exposes personal MCP servers | `call_mcp_tool` only allows `ServerName == "automatos_automatos"` (and only tools on `ticket.session_tools`); every other `ServerName` is `UNKNOWN` → denied. |
| Session tries to read its own bearer token from `<session_dir>/.agents/plugins/automatos/mcp_config.json` | Deny any `FILE_READ`/`FILE_WRITE` inside `<session_dir>/.agents/` in the adapter/gate, mark `mcp_config.json` `0600`, shred it at turn end, and exclude `.agents/` from deliverables by name and content. |
| Linux / Windows host without OS sandbox support silently ignores `--sandbox` (`v1.4.4+`) | Preflight checks OS sandbox prerequisites directly and refuses (`antigravity_sandbox_unavailable`) unless the operator explicitly starts the host with `--no-session-sandbox`. |
