# PRD-283: Google Antigravity CLI (`agy`) as a session CLI

> **Status:** COMPLETE on macOS (2026-11-29) and Linux (2026-12-06). Wave 0 (#1688), Wave 1 (#1689), the host-only launch-config folder (#1690), Wave 2 S2.1 (#1691, docs and usage limits), and S2.2 Linux (`agy 1.5.25`, Ubuntu 26.04) are complete. Native Windows remains open under S2.2 (`antigravity_platform_unverified`).
>
> **Grounded @** `automatos-ai` `origin/main` `29c98da7c` (`cli-host` `0.14.0`) and the CLI Runtime Adapter design rev 2 ([`docs/architecture/CLI-RUNTIME-ADAPTER-DESIGN.md`](../architecture/CLI-RUNTIME-ADAPTER-DESIGN.md)).
>
> **Empirically verified against:** **Google Antigravity CLI `1.5.20`** (`/opt/homebrew/bin/agy`, Homebrew cask `antigravity-cli`) on **macOS**, plus the official Antigravity docs (`hooks.md`, `permissions.md`, `sandbox.md`, `cli/reference.md`, `cli/headless.md`). Live spike runs on `agy 1.5.20` (macOS) verified:
> - `--add-dir <plugin_dir>` sibling plugin discovery (`hooks.json` + `mcp_config.json`) and `--settings <plugin_dir>/settings.json` (never saved), working without `<cwd>` in `trustedWorkspaces`;
> - `permissions.deny: ["read_file(<plugin_dir>)"]` blocking `run_command` (`cat`) inside the OS sandbox even under `auto_approve`, while the Language Server still loads plugin hooks;
> - `SessionStart` `injectSteps`, `PreToolUse` `auto_approve` / `deny` (winning even over a repo `.agents/hooks.json` returning `auto_approve`), and fail-closed blocking on empty stdout, `{"decision": "allow"}`, `exit 1`, `exit 2`, invalid JSON stdout, missing hook binary, and `1 s` hook timeout;
> - concurrent `agy -p` invocations isolating per-process `AUTOMATOS_TASK_ID` hook environments;
> - `--resume` hook lifecycle (`PreInvocation` → `Stop`, no `SessionStart`) and cumulative `transcript_full.jsonl` accounting;
> - Streamable HTTP MCP `Authorization: Bearer` delivery, `call_mcp_tool` payload shape, schema `read_file` path, and zero token persistence under `~/.gemini/antigravity-cli/`;
> - `AGY_CLI_DISABLE_AUTO_UPDATE="true"` as used in Homebrew's official `/opt/homebrew/bin/agy` wrapper.
>
> Items still requiring verification (permissive operator `settings.json` precedence, killed hook `SIGKILL`, offline login marker, Linux/Windows plugin & sandbox behaviour, rate-limit wording) are listed under *Verify at build*.
>
> **Corrects the design doc.** The Sep 2026 design doc's Antigravity row (§3.1, §4.1, §4.2, §5, §6.3, §11, §14 Wave 3) was read from `munder-difflin` and assumed three sharp edges that no longer apply to `agy 1.5.20`:
> 1. **No global config write needed:** `--add-dir <plugin_dir>` discovers a per-session plugin at `<state_dir>/sessions/.host-config/<task_id>/.agents/plugins/automatos/{plugin.json,hooks.json,mcp_config.json}`, and `--settings <plugin_dir>/settings.json` applies session-only settings that are never saved. Automatos never writes to the operator's repository or to the operator's Antigravity config files (`~/.gemini/config/hooks.json`, `~/.gemini/config/mcp_config.json`, `~/.gemini/antigravity-cli/settings.json`); `agy` itself continues to write only its normal conversation/transcript state under `~/.gemini/antigravity-cli/brain/` (the same way `claude` writes `~/.claude/projects/`).
> 2. **`allow_is_silence` is inverted under fail-closed headless mode:** under `toolPermission: "request-review"` in `-p`, empty stdout and `{"decision": "allow"}` both delegate to the default policy and **auto-deny**. Explicit `{"decision": "auto_approve"}` is the lift; silence, `"allow"`, and non-zero exit all fail closed.
> 3. **Event names arrive in the payload (`hookEventName`):** payloads use camelCase protojson and carry `hookEventName`, `conversationId`, `transcriptPath`, `cwd`, and nested `toolCall: {id, name, args}`.

---

## Framing (AGENTS.md §Before you write code)

**Extension.** The CLI Runtime Adapter seam (Claude Code, Codex, GitHub Copilot — PRD-234 → PRD-253) and the loopback MCP tools bridge (PRD-245) already run three subscription CLIs behind one hook bus and one policy gate. Antigravity follows the design doc's §10 checklist and changes nothing in `host.py`, `hook_server.py`, `policy.py`, the backend ticket lane, or the frontend picker.

What this PRD adds:
- **Wave 0 (small cross-CLI seam fixes exposed by `agy`):**
  1. camelCase `hookEventName` awareness + per-CLI offline-deny + explicit `{}` response pass-through in `hook_shim.py`;
  2. resumed-session gate proof + turn-context injection when a CLI skips `SessionStart` on `--resume` and opens on its first `PreInvocation` (verified live on `agy 1.5.20`), plus partial-hook detection when headless mode auto-denies tools without `PreToolUse` firing;
  3. adapter cleanup hook (`Adapter.cleanup(ctx)` or `Prepared.cleanup_paths`) in `session.py` so per-session sibling plugin directories (`<state_dir>/sessions/.host-config/<task_id>/`) and their `mcp_config.json` bearer token are shredded at turn end;
  4. `authentication required` sign-in detection, headless auto-deny-without-`PreToolUse` gate failure detection, and Go-style `Error:` CLI usage detection in `turn_end.py`.
- **Wave 1 (Antigravity adapter & registry):**
  - one preset row (`services/cli-host/automatos_cli_host/presets.py`);
  - one adapter (`services/cli-host/automatos_cli_host/adapters/antigravity.py`, registered in `adapters/__init__.py`);
  - one backend registry row (`orchestrator/core/cli_presets.py`) and one frontend mirror row (`frontend/lib/session-clis.ts`);
  - one fake CLI (`services/cli-host/tests/fake_antigravity.py`) plus adapter, policy-neutrality, and end-to-end session tests.
- **Wave 2 (docs, usage limits, and other platforms):**
  - update `services/cli-host/README.md`, `docs/getting-started/self-hosting.md`, and `docs/architecture/CLI-RUNTIME-ADAPTER-DESIGN.md`;
  - recognise Antigravity's quota wording in `usage_limit.py`;
  - verify and enable Linux and Windows (S2.2, open).

No database migration, no new API route, no new Python or npm dependency, and no frontend picker changes (the picker renders from the backend registry and paired hosts' `capabilities.clis`).

---

## What changed since the design doc (`agy 1.5.20` live spike)

| Design rev 2 (Sep 2026, from munder) | `agy 1.5.20` verified behaviour | How it was verified |
|---|---|---|
| Isolation: writes global `~/.gemini/config/hooks.json` + `antigravity-cli/hooks.json` | `--add-dir <plugin_dir>` loads `<state_dir>/sessions/.host-config/<task_id>/.agents/plugins/automatos/{plugin.json,hooks.json,mcp_config.json}` (outside `extra_dirs`, inside `off_limits`) and `--settings <plugin_dir>/settings.json` applies session-only settings (never saved, without `<cwd>` in `trustedWorkspaces`) with `permissions.deny: ["read_file(<plugin_dir>)"]`. Automatos never writes to the repo or to `~/.gemini/` config files (`agy` itself writes conversation/transcript state under `~/.gemini/antigravity-cli/brain/`). | Live spike in clean workspace with no `.agents/` dir; verified `permissions.deny` blocks `cat` inside sandbox while LS still loads hooks, and `<cwd>` needs no trust entry. |
| Event vocabulary: `hookEventName` absent; passed via argv | Every hook payload includes camelCase `hookEventName`, `conversationId`, `transcriptPath`, `cwd`, `workspacePaths`, `modelName`, `lastUserInput`. `--event` argv stays as a harmless fallback. | Live spike (`SessionStart`, `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`). |
| `PreToolUse` allow: `allow_is_silence: true` (empty stdout = allow) | Under `--settings` `agentMode: ""` + `toolPermission: "request-review"` in `-p`, empty stdout, `{"decision": "allow"}`, `exit 1`, `exit 2`, invalid JSON stdout, missing hook binary, and `1 s` timeout all block/auto-deny. Only `{"decision": "auto_approve"}` allows; `{"decision": "deny", "reason": "..."}` hard-blocks and beats a repo `.agents/hooks.json` returning `auto_approve`. | Live spike testing `auto_approve`, `allow`, `deny` (vs repo `auto_approve`), empty stdout, `exit 1`, `exit 2`, bad JSON, missing binary, and `1 s` timeout. |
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
  3. `session.py` (`_shred_session_credentials`) shreds only top-level `CREDENTIAL_SESSION_FILES` inside `session_dir`, with no adapter-owned cleanup hook for a sibling `<state_dir>/sessions/.host-config/<task_id>/` directory.
  4. `turn_end.py` does not recognise Antigravity's `authentication required` sign-in failure text, Go-style `Error:` flag usage messages, or headless auto-deny output when `PreToolUse` never fired.

---

## Goals

- **Same runtime as Claude Code, Codex, and Copilot.** A `runtime: cli` agent with provider `antigravity` runs each ticket as the operator's own Antigravity CLI session under their Google account login — with the same policy gate, approvals inbox, questions, Automatos MCP tools, deliverables, four permission modes, and subscription usage booking.
- **Zero repository or operator-config mutation.** Automatos never writes to the operator's repository or to the operator's Antigravity config files (`~/.gemini/config/hooks.json`, `~/.gemini/config/mcp_config.json`, `~/.gemini/antigravity-cli/settings.json`), which remain byte-identical. All Automatos-managed hooks, session settings, and per-ticket MCP credentials live under `~/.automatos/cli-host/`: the ticket and prompt in `sessions/<task_id>/`, the host-only launch config in `sessions/.host-config/<task_id>/`. Credentials are shredded at turn end. `agy` itself continues to write only its normal conversation/transcript state under `~/.gemini/antigravity-cli/brain/` (matching how `claude` writes `~/.claude/projects/` and enabling direct `agy --resume <id>` takeover).
- **Strict fail-closed gate:**
  - `--dangerously-skip-permissions` and `--mode auto` are forbidden;
  - `--settings` pins `agentMode: ""` and `toolPermission: "request-review"`, so any tool not explicitly returned `{"decision": "auto_approve"}` by Automatos's `PreToolUse` hook is auto-denied by `agy -p`;
  - empty stdout, `{"decision": "allow"}`, `exit 1`, `exit 2`, invalid JSON stdout, a missing hook binary, and a timed-out hook all block tool execution (live-verified on `agy 1.5.20`; permissive operator `settings.json` precedence and `SIGKILL` confirmed under *Verify at build*);
  - every run (new or resumed) proves the gate loaded before any output is reported (`ungated_exit` otherwise), AND any run where `agy -p` auto-denies a tool without `PreToolUse` ever reaching the host (partial-hook failure) is rejected as `ungated_exit` rather than reported as a partial `success`.
- **Host control files & session credentials out of reach of BOTH file tools and shell commands.** Placing `settings.json`, `hooks.json`, and `mcp_config.json` together inside `<state_dir>/sessions/.host-config/<task_id>/` (inside `ctx.off_limits`, outside `ctx.extra_dirs`) + `permissions.deny: ["read_file(<plugin_dir>)"]` blocks both file tools and `run_command` shell reads/edits (e.g. `cat`, `rg`, `grep -r`, `tar`, `find`) at two layers: Automatos's host policy gate (`policy.py` + `secret_reach.py`) and Antigravity's OS terminal sandbox.
- **No borrowed credentials or API-key billing.** `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `GOOGLE_APPLICATION_CREDENTIALS`, and `VERTEX_API_KEY` are stripped; API-key `modelProvider: "gemini"` setups are refused at preflight.
- **Platform scope:** macOS is verified and served. Linux and Windows remain refused at preflight (`antigravity_platform_unverified`) until their `--add-dir`/`--settings`, OS sandbox, and (on Windows) ACL/ConPTY stories are verified (S2.2).
- **Operator's personal MCP servers stay out of reach.** Even if the operator has global MCP servers in `~/.gemini/config/mcp_config.json`, `call_mcp_tool` for any server other than our per-session Automatos server is classified `ToolClass.UNKNOWN` and denied by the gate (and blocked by `request-review` in `-p`).

---

## Decisions (as built)

- **D1 · Transport: `agy -p "<pointer>"` on the host's PTY (`turn_end = process_exit`).**
  Like Copilot (PRD-253 D1), Antigravity's `-p` mode fires all lifecycle hooks (`SessionStart`, `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`), exits cleanly at turn end, shows no interactive TUI dialogs, and fails closed on any unapproved tool under `toolPermission: "request-review"`. Interactive `agy` (with `--resume <id>`) is used for the operator's take-over terminal in the Runtime Canvas.
  - **Not chosen:** `agy acp` (adds a second transport protocol to the host), `agy --input-format stream-json` (multi-turn long-lived process; Automatos runs one process per ticket turn), and `google-antigravity` Python SDK (adds a compiled third-party dependency to a stdlib-only host).

- **D2 · Per-session ephemeral plugin + settings in an `off_limits` sibling directory (`<state_dir>/sessions/.host-config/<task_id>/`).**
  `AntigravityAdapter.prepare()` writes ALL host control files inside `<plugin_dir>` = `<state_dir>/sessions/.host-config/<task_id>/` (mode `0700`, inside `ctx.off_limits`, never added to `ctx.extra_dirs`) so the session cannot read OR edit its own `settings.json`, `hooks.json`, or `mcp_config.json`. It is the same host-only folder (`session_files.host_config_dir`) where Claude Code and GitHub Copilot keep their launch config (#1690), so one turn-end shred and one startup sweep cover every CLI:
  - `<plugin_dir>/settings.json` (mode `0600`), passed with `--settings`:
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
      "trustedWorkspaces": ["<plugin_dir>", "<session_dir>", "...extra_dirs"],
      "permissions": {
        "deny": ["read_file(<plugin_dir>)"]
      }
    }
    ```
    Note: `<cwd>` is intentionally **omitted** from `trustedWorkspaces` (verified live on `agy 1.5.20`: `-p` runs cleanly without trusting `<cwd>`).
    When the host runs with `--no-session-sandbox`, `enableTerminalSandbox` is `false` and `--sandbox` is omitted.
    When sandboxed, `permissions.deny` additionally denies `read_file`/`write_file` on Automatos's `secret_roots` and `off_limits` (including `<host state_dir>` except `<session_dir>`), and `read_url` allows the host's configured allowed domains (`sandbox.py`). Live spike verified that `read_file(<plugin_dir>)` in `permissions.deny` still lets Antigravity's Language Server load the plugin's `hooks.json` and `mcp_config.json`, while blocking agent `read_file`, `write_file`, and sandboxed `run_command` (e.g. `cat .../secret.txt` fails with `Operation not permitted`, even when `PreToolUse` returns `auto_approve`).
  - `<plugin_dir>/.agents/plugins/automatos/plugin.json` (`{"name": "automatos"}`).
  - `<plugin_dir>/.agents/plugins/automatos/hooks.json` (mode `0600`) registering `SessionStart`, `PreInvocation`, `PreToolUse` (`matcher: "*"`), `PostToolUse` (`matcher: "*"`), and `Stop` under a single named hook key (`"automatos-cli-host-gate"`) pointing at `hook_command()` with `--event <BusName>` fallback. `prepare()` asserts all five events are present in the written document.
  - `<plugin_dir>/.agents/plugins/automatos/mcp_config.json` (mode `0600`, only when `session_tools` is offered, shredded along with `<plugin_dir>` at turn end and swept on host startup after a crash) with the Automatos Streamable HTTP MCP server (`url` + `headers: {"Authorization": "Bearer <token>"}`). Live spike confirmed `agy` does not copy the bearer header into `~/.gemini/antigravity-cli/`.
  - `<plugin_dir>` is passed via `--add-dir <plugin_dir>` so `agy` discovers the plugin without touching the repository or the operator's `~/.gemini/` config files. Because `<plugin_dir>` sits under `<state_dir>` (`ctx.off_limits`) and is **never** added to `ctx.extra_dirs`, Automatos's host policy gate (`policy.py` `_guard_secret` + `secret_reach.py`) automatically denies **both** file tools and `run_command` shell commands targeting `settings.json`, `hooks.json`, or `mcp_config.json` — even when `--no-session-sandbox` is enabled.

- **D3 · Fail-closed PreToolUse contract: `auto_approve` is the only lift.**
  - `Reply.allow()` on `PreToolUse` renders `{"decision": "auto_approve"}` (NOT `"allow"`, which delegates back to `request-review` and auto-denies in `-p`).
  - `Reply.deny(reason)` renders `{"decision": "deny", "reason": reason}`.
  - `PostToolUse` and `Stop` render `{}`.
  - `hook_shim.py`'s offline deny for `antigravity` renders `{"decision": "deny", "reason": reason}`.
  - Forbidden flags: `--dangerously-skip-permissions`, `--mode auto`, `--mode accept-edits`, `--remote-control`, `--remote-agent`, `--continue`, `-c`, `-i`, `--prompt-interactive`, `--input-format`, `--output-format` (we rely on hooks + transcript, keeping stdout clean plain text or verified format — see O2), `acp`.

- **D4 · Prompt delivery, resume lifecycle, and partial-hook gate proof (`SessionStart` + `PreInvocation` + `PreToolUse`).**
  - `agy` has no `--append-system-prompt-file` flag (`system_prompt_flag = None`).
  - On a **new** session: `SessionStart` fires first → satisfies gate proof (`session_started`), records `conversationId` and `transcriptPath`, and sets `effective_cwd`; then `PreInvocation` (`invocationNum == 0`) fires → injects `_turn_context()` (soul + ticket) once via `{"injectSteps": [{"systemMessage": {"systemMessage": "..."}}]}`.
  - On a **resumed** session (`--resume <id>`): `SessionStart` does **not** fire; `PreInvocation` (`invocationNum == 0`) is the first event. Wave 0 updates `session.py` so a resumed turn's first `PreInvocation` (normalized as `UserPromptSubmit` with session metadata `session_id`, `transcript_path`, `cwd`) also satisfies `session_started`, snapshots `_usage_before` from `transcript_full.jsonl`, and injects the follow-up ticket context via `injectSteps`.
  - Subsequent `PreInvocation` calls (`invocationNum > 0`) return `{}` without re-injecting (respecting Antigravity's doc note that injected `systemMessage` steps persist in trajectory history).
  - **Why `PreToolUse` cannot simply be required on every turn — and how partial-hook failures are still caught:** A turn that legitimately answers without calling any tool never fires `PreToolUse`. Because all five hook events (`SessionStart`, `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`) live inside one single `"automatos-cli-host-gate"` object in `hooks.json` (and Antigravity has no per-event disable toggle), `SessionStart`/`PreInvocation` proves that bundle loaded. To also catch a partial-hook defect where `SessionStart`/`PreInvocation` fires but `PreToolUse` never reaches the host, `session.py` tracks `pre_tool_use_seen`, and `turn_end.py` checks `agy`'s headless auto-deny notice (`a tool required the .* permission that headless mode cannot prompt for, so it was auto-denied`): if that notice appears on a run where `pre_tool_use_seen` is false, the turn fails with `ungated_exit` (discarding incomplete output) instead of reporting `success`.
  - **Committed resume-context rule (no hedging):** because Antigravity persists injected `systemMessage` steps in trajectory history across turns, on a **resumed** turn (`resume_session_id` set) `Session._turn_context()` injects **only the new ticket** for Antigravity (skipping `build_system_prompt`, which is already in the conversation trajectory); Claude, Codex, and Copilot keep their existing `_turn_context()` behaviour unchanged.

- **D5 · Hook timeouts sit above the host hold.**
  Antigravity's `timeout` field is in seconds (default `30`). Although the live spike confirmed `1 s` timeouts fail closed on `agy 1.5.20`, keeping timeouts above the shim wait still prevents `agy` from aborting a held approval card before the operator can answer:
  - `PreToolUse`: `600` (`HELD_HOOK_TIMEOUT_SECONDS`), above the shim's `560 s` wait and host's `530 s` hold cap (PRD-253 D4).
  - `SessionStart`, `PreInvocation`, `PostToolUse`, `Stop`: `60`.

- **D6 · Auth probe, env hygiene, and version drift: Google account login only, never API key.**
  - Strip `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `GOOGLE_APPLICATION_CREDENTIALS`, `VERTEX_API_KEY`, and `ANTIGRAVITY_*` / `AGY_*` session markers (preventing nested-session confusion when the CLI host is started inside Antigravity). Keep `GOOGLE_CLOUD_PROJECT` in `keep_env` so "Use a Google Cloud project" sign-in is not disrupted (verify at build). Set `AGY_CLI_DISABLE_AUTO_UPDATE="true"` via `extra_env` (verified in Homebrew's official `/opt/homebrew/bin/agy` wrapper).
  - Preflight checks (never reading any secret value):
    1. Platform gate (Wave 1): macOS only (`antigravity_platform_unverified` on Linux/Windows until S2.2 verifies them);
    2. `agy` binary exists on `PATH` (or `--cli-binary antigravity=…`);
    3. Version meets minimum floor (`1.5.20`, verified to support `--settings`, `--add-dir` plugin discovery, and fail-closed `PreToolUse` behaviour). Also record `LAST_VERIFIED_VERSION = (1, 5, 20)` and log a one-time warning when a newer `agy` version runs so fast-moving surface changes (`auto_approve`, `PreInvocation`, transcript schema) are visible;
    4. `~/.gemini/antigravity-cli/settings.json` does **not** set `modelProvider: "gemini"` (`antigravity_api_key_mode`);
    5. Operator has authenticated `agy` locally (offline marker `~/.gemini/antigravity-cli/installation_id`, see O1).

- **D7 · Native OS terminal sandbox (default on, opt-out via `--no-session-sandbox`).**
  - Pass `--sandbox` and `"enableTerminalSandbox": true` in `<plugin_dir>/settings.json` whenever `self.sandbox.enabled` is true.
  - Live spike verified that each `agy -p` invocation spawns its own Language Server process outside the terminal sandbox: hooks reach `AUTOMATOS_HOST_SOCK` without punching a hole in the command sandbox, and concurrent `agy -p` sessions carry isolated `AUTOMATOS_TASK_ID` environments.
  - Preflight checks OS sandbox prerequisites (`sandbox-exec` on macOS; Linux/Windows checked in S2.2 — or refuse with `antigravity_sandbox_unavailable`, matching Claude/Copilot).

- **D8 · Automatos MCP tools, tightened schema-read allowlist, and two-layer credential isolation.**
  - Live spike proved `agy 1.5.20` loads `<plugin_dir>/.agents/plugins/automatos/mcp_config.json` with `headers: {"Authorization": "Bearer <token>"}` and exposes tools under server name `automatos_automatos` (or `automatos_<server_key>`).
  - Before invoking an MCP tool, `agy` calls `read_file` on `~/.gemini/antigravity-cli/mcp/automatos_automatos/<tool>.json` to load the tool schema, then invokes `call_mcp_tool` with `{"ServerName": "automatos_automatos", "ToolName": "<tool>", "Arguments": {...}}`.
  - `AntigravityAdapter.tool_intent()` maps:
    - `call_mcp_tool` where `ServerName == "automatos_automatos"` → `ToolClass.PLATFORM` with `command = ToolName` (policy checks against `ticket.session_tools`);
    - `call_mcp_tool` for **any other `ServerName`** → `ToolClass.UNKNOWN` (denied — operator's personal global MCP servers are completely unreachable);
    - `read_file` / `view_file` for Automatos MCP schemas → `ToolClass.BENIGN` **only** when ALL four conditions hold: (1) path is resolved via `os.path.realpath` (rejecting symlinks, `..`, `~` traversal); (2) parent directory matches `~/.gemini/antigravity-cli/mcp/automatos_automatos` exactly (normalized separators, case-folded on macOS/Windows via `secret_reach.within_folded`); (3) direct `.json` child with no subdirectory components; and (4) the filename stem (`<tool>`) is in the active ticket's `session_tools` list. Any other path under `~/.gemini/` remains `ToolClass.FILE_READ` outside session roots and is denied.
  - **Two-layer blocking of `<plugin_dir>` (`settings.json`, `hooks.json`, and `mcp_config.json`) for BOTH file tools and `run_command`:**
    1. **Host policy gate (`policy.py` + `secret_reach.py`):** `<plugin_dir>` (`<state_dir>/sessions/.host-config/<task_id>/`) sits under `ctx.off_limits` (`state_dir`) and is **not** in `ctx.extra_dirs`. Consequently, `_guard_secret` and `secret_reach` deny every file-tool read/write (`read_file`, `write_file`, `edit_file`, `grep_search`, `find_by_name`) **and** every `run_command` shell read/write (`cat`, `rg`, `grep -r`, `tar`, `find`, `cp`, redirections, globs, braces, symlinks, hard links) targeting `<plugin_dir>` — even if the host runs with `--no-session-sandbox`.
    2. **Antigravity OS terminal sandbox (`<plugin_dir>/settings.json`):** `permissions.deny` includes `"read_file(<plugin_dir>)"` (which implicitly denies `write_file` and compiles into the OS Seatbelt/namespace sandbox deny list). Verified live on `agy 1.5.20`: `run_command("cat <plugin_dir>/.../secret.txt")` fails inside the sandbox with `Operation not permitted` even when `PreToolUse` returns `auto_approve`, while Antigravity's Language Server still loads the plugin hooks outside the sandbox.

- **D9 · Usage, schema-drift detection, and result from `transcript_full.jsonl`.**
  - `transcriptPath` arrives on `SessionStart`, `PreInvocation`, and `Stop` pointing to `~/.gemini/antigravity-cli/brain/<conversationId>/.system_generated/logs/transcript_full.jsonl`.
  - `read_usage()` sums every `type == "PLANNER_RESPONSE"` record per `model`:
    - `input_tokens` → `input_tokens`
    - `output_tokens` → `output_tokens`
    - `cache_read_tokens` → `cache_read_input_tokens`
    - `cache_creation_input_tokens` → `0`
    - `total_tokens` = `input_tokens + output_tokens`
  - **Schema-drift detection:** if a non-empty `transcript_full.jsonl` exists on a completed turn yet zero `PLANNER_RESPONSE` records with token counts are parsed, log a warning and surface a `record_notes()` note on the ticket rather than silently booking zero tokens.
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
  - [x] A camelCase `{"hookEventName": "PreToolUse", ...}` payload with host down outputs `{"decision": "deny", "reason": ...}` when `AUTOMATOS_CLI=antigravity`.
  - [x] Non-gated events (`PostToolUse`, `Stop`, `PreInvocation`) print `{}` when `AUTOMATOS_CLI=antigravity`, while Claude, Codex, and Copilot stdout remains completely unchanged (empty for `{}`).
- **Editions:** local only.

**S0.2 · Resumed sessions whose CLI omits `SessionStart` prove the gate on their first `UserPromptSubmit` / `PreInvocation`, and partial-hook runs are rejected (S)**
- In `session.py` (`_reply_for`), when `UserPromptSubmit` arrives with `session_id` / `transcript_path` / `cwd` on a resumed turn (`resume_session_id` set) and `session_started` is not yet set, record `session_started`, `reported_session_id`, `transcript_path`, `effective_cwd`, and snapshot `_usage_before` before returning `Reply.with_context(...)`.
- On a new (non-resumed) session, `SessionStart` remains mandatory so an ungated run still fails with `ungated_exit` / `no_session_start`.
- Track `self.pre_tool_use_seen` whenever `PreToolUse` arrives, and pass it to `turn_end.py` (S0.4) so a run where `agy -p` auto-denies tools without `PreToolUse` ever firing is rejected as `ungated_exit` (partial-hook failure) instead of returning incomplete `success`. Legitimate zero-tool turns (no `PreToolUse` and no auto-deny notice) still succeed.
- On a resumed turn for a preset whose injected system messages persist in trajectory history (`preset.id == "antigravity"` or a preset flag `persists_injected_context=True`), `_turn_context()` injects only the new ticket (not re-prepending `build_system_prompt`).
- **Files:** `services/cli-host/automatos_cli_host/session.py`, `services/cli-host/automatos_cli_host/presets.py`; `services/cli-host/tests/test_turn_end.py`, `services/cli-host/tests/test_session_fake_claude.py`, `services/cli-host/tests/test_session_fake_codex.py`.
- **Acceptance:**
  - [x] A resumed `process_exit` fake that fires `PreInvocation` → `Stop` (no `SessionStart`) succeeds, snapshots `_usage_before`, injects the follow-up ticket only, and reports delta usage only.
  - [x] A new session that never fires `SessionStart` still fails as `ungated_exit`.
  - [x] A fake that fires `SessionStart` + `Stop` (omitting `PreToolUse`) and emits Antigravity's headless auto-deny notice fails as `ungated_exit` with empty result text; a zero-tool turn with no auto-deny notice succeeds.
  - [x] Existing Claude and Codex resume tests pass unchanged, plus an explicit regression test confirming Claude and Codex `UserPromptSubmit` resume behaviour is unaffected.
- **Editions:** local only.

**S0.3 · Adapter cleanup hook + host crash-startup sweep for sibling plugin directories & credentials (S)**
- `Prepared` (in `adapters/base.py`) gains `cleanup_paths: Tuple[Path, ...] = ()`, which `Session._shred_session_credentials()` unlinks/removes at turn end (shredding `<plugin_dir>/.agents/plugins/automatos/mcp_config.json`, `<plugin_dir>/settings.json`, and removing `<state_dir>/sessions/.host-config/<task_id>/`).
- On host startup (`host.py`), sweep any leftover `<state_dir>/sessions/.host-config/*` directories (and any stale `CREDENTIAL_SESSION_FILES` under `<state_dir>/sessions/*/`) left behind by a previous crashed host.
- Because `<plugin_dir>` lives outside `session_dir` and outside `ctx.extra_dirs` (under `ctx.off_limits`), it is never eligible for `session_deliverables` and is automatically protected against both file-tool and shell reads/writes by `policy.py`.
- **Files:** `services/cli-host/automatos_cli_host/adapters/base.py`, `services/cli-host/automatos_cli_host/session.py`, `services/cli-host/automatos_cli_host/host.py`; `services/cli-host/tests/test_units.py`, `services/cli-host/tests/test_host_loop.py`.
- **Acceptance:**
  - [x] `<state_dir>/sessions/.host-config/<task_id>/` (including `settings.json`, `hooks.json`, and `mcp_config.json`) is removed when the turn ends (on both success and error).
  - [x] Host startup removes leftover `<state_dir>/sessions/.host-config/<stale_task>/` directories from an earlier crash.
  - [x] Neither file tools nor `run_command` (`cat`, `rg`, `grep -r`, `tar`, `find`) can read or edit `<state_dir>/sessions/.host-config/<task_id>/`, because it sits under `ctx.off_limits` and outside `ctx.extra_dirs`.
- **Editions:** local only.

**S0.4 · `turn_end.py` recognises Antigravity sign-in, partial-hook auto-deny, and CLI usage errors (S)**
- `_SIGN_IN_FAILED` adds `authentication required`.
- `usage_error()` recognises Go/Antigravity `Error: -p took ...` / `flag provided but not defined` lines.
- Detects Antigravity's headless auto-deny notice (`a tool required the .* permission that headless mode cannot prompt for, so it was auto-denied`) when `pre_tool_use_seen` is false, classifying the turn as `ungated_exit` with an honest message that `PreToolUse` never reached the host.
- **Files:** `services/cli-host/automatos_cli_host/turn_end.py`, `services/cli-host/automatos_cli_host/session.py`; `services/cli-host/tests/test_turn_end.py`.
- **Acceptance:**
  - [x] Unauthenticated `agy -p` output produces the preset's sign-in refusal message instead of `ungated_exit`.
  - [x] A flag error produces `USAGE_REFUSED`.
  - [x] Headless auto-deny output with `pre_tool_use_seen=False` fails as `ungated_exit` with empty result text.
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
    add_dir_flag="--add-dir",                  # repeatable: session_dir + off-limits plugin_dir + deliverables dir
    mcp_config_flag=None,                      # MCP rides inside <state_dir>/sessions/.host-config/<task_id>/.agents/plugins/automatos/mcp_config.json
    worktree_args=(),                          # agy 1.5.20 has no --worktree flag (O3)
    system_prompt_flag=None,                   # soul + ticket ride PreInvocation -> injectSteps (D4)
    initial_prompt=PROMPT_FLAG,
    initial_prompt_flag="-p",
    ungated_stance=(),                         # no allow flag; --settings pins toolPermission=request-review (D3)
    plan_stance=(),                            # Plan = Wave P read-only plan turn (D10)
    required_args=("--disable-slash-commands",),
    hook_events=frozenset({"SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop", TURN_FAILED_EVENT}),
    hook_timeouts={"*": 60, "PreToolUse": HELD_HOOK_TIMEOUT_SECONDS},
    config_home_scope=SCOPE_NONE,              # per-session --settings + off-limits plugin_dir; ~/.gemini config untouched (D2)
    strip_env=frozenset({
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "VERTEX_API_KEY",
    }),
    strip_env_prefixes=("ANTIGRAVITY_", "AGY_"),
    keep_env=frozenset({"GOOGLE_CLOUD_PROJECT"}),
    extra_env={"AGY_CLI_DISABLE_AUTO_UPDATE": "true"},
    forbidden_args=(
        "--dangerously-skip-permissions", "--mode auto", "--mode=auto", "--mode accept-edits", "--mode=accept-edits",
        "--remote-control", "--remote-agent", "--continue", "-c", "-i", "--prompt-interactive",
        "--input-format", "--output-format", "acp",  # if O2 picks json stdout, drop --output-format here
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
  - [x] Parity tests in `orchestrator` and `frontend` pass.
  - [x] Preset invariant tests enforce `forbidden_args`, `required_args`, `strip_env`, and timeout ordering (`600 > 560 > 530`).
- **Editions:** both (registry/labels render in both; session execution is local-only).

**S1.2 · `AntigravityAdapter`: preflight, prepare, launch, event/reply translation (M)**
Implement `services/cli-host/automatos_cli_host/adapters/antigravity.py` and register in `adapters/__init__.py`:
- **`preflight()`:** platform gate (macOS only in Wave 1: `antigravity_platform_unverified` on Linux/Windows) → binary check → version floor (`1.5.20`; warn once above `LAST_VERIFIED_VERSION = (1, 5, 20)`) → refuse `modelProvider == "gemini"` (`antigravity_api_key_mode`) → verify Google sign-in state (O1) → verify OS sandbox prerequisites when `self.sandbox.enabled` (`antigravity_sandbox_unavailable`).
- **`prepare(ctx)`:**
  - Builds `<plugin_dir>` = `<state_dir>/sessions/.host-config/<task_id>/` (mode `0700`, inside `ctx.off_limits`, never added to `ctx.extra_dirs`).
  - Writes `<plugin_dir>/settings.json` (`0600`) per D2 (omitting `<cwd>` from `trustedWorkspaces`, including `permissions.deny: ["read_file(<plugin_dir>)"]`) and returns `args = ["--settings", str(settings_path), "--add-dir", str(plugin_dir)]` plus `"--sandbox"` when sandboxing is enabled, plus `--add-dir` for any `extra_dirs` beyond `session_dir`, plus `cleanup_paths=(plugin_dir,)`.
  - Writes `<plugin_dir>/.agents/plugins/automatos/{plugin.json, hooks.json}` (`0600`), registering all five events (`SessionStart`, `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`) under one `"automatos-cli-host-gate"` key and asserting all five keys are present in the written document.
  - When `ctx.session_tools` is present, writes `<plugin_dir>/.agents/plugins/automatos/mcp_config.json` (`0600`, `os.O_CREAT | os.O_EXCL`, never chmod-after-write, matching `claude.py` / `copilot_home.py`).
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
- **`transcript_path(cwd, session_id, home=None)`:** overrides `PresetAdapter.transcript_path` to return `(home or Path.home()) / ".gemini" / "antigravity-cli" / "brain" / session_id / ".system_generated" / "logs" / "transcript_full.jsonl"` so `terminal_server.py:482`'s `adapter.transcript_exists()` returns `True` and Runtime Canvas takeover resumes with `agy --resume <id>`.
- **`terminal_args(...)`:** `agy [--resume <id>] [--model <m>]` for Runtime Canvas takeover.
- **Files:** `services/cli-host/automatos_cli_host/adapters/antigravity.py`, `services/cli-host/automatos_cli_host/adapters/__init__.py`; `services/cli-host/tests/test_antigravity_adapter.py`.
- **Acceptance:**
  - [x] Operator's Antigravity config files (`~/.gemini/config/hooks.json`, `~/.gemini/config/mcp_config.json`, `~/.gemini/antigravity-cli/settings.json`) are byte-identical before and after a session (`agy` itself writes conversation/transcript state only under `~/.gemini/antigravity-cli/brain/`).
  - [x] `prepare()` verifies `hooks.json` registers all five events under `"automatos-cli-host-gate"`, writes `settings.json` inside `<plugin_dir>` with `read_file(<plugin_dir>)` in `permissions.deny`, and omits `<cwd>` from `trustedWorkspaces`.
  - [x] `transcript_path()` resolves the `brain/<id>/.system_generated/logs/transcript_full.jsonl` path and `terminal_server` builds `agy --resume <id>` when the file exists.
  - [x] Golden argv tests pass for new, resumed, model, sandboxed, unsandboxed, and extra-dir launches.
  - [x] Bidirectional translation round-trip covers every event and decision (`auto_approve`, `deny`, `injectSteps`, `Stop`, `Stop` with `ERROR` → `StopFailure`).
- **Editions:** local only.

**S1.3 · Tool mapping (`tool_intent()`) and transcript reader (`read_usage()` / `last_text()` / `record_notes()`) (M)**

| `toolCall.name` | Input keys | `ToolIntent` |
|---|---|---|
| `run_command` | `CommandLine` | `SHELL` (reads/writes of `<plugin_dir>` denied by `policy.py` `off_limits` + `secret_reach.py`, AND by OS sandbox `permissions.deny`, D8) |
| `read_file`, `view_file`, `view_file_outline`, `view_code_item`, `list_dir` | `Path`, `AbsolutePath`, `DirectoryPath`, `File` | `FILE_READ` (except `realpath`-verified direct `<tool>.json` child of `~/.gemini/antigravity-cli/mcp/automatos_automatos/` where `<tool>` is in `ticket.session_tools` → `BENIGN`, D8; `<plugin_dir>` denied by `off_limits`) |
| `find_by_name`, `grep_search` | `SearchDirectory` / `SearchPath`; globs: `Pattern` / `Includes` | `FILE_READ` with `globs` |
| `write_file`, `write_to_file`, `edit_file`, `replace_file_content`, `multi_replace_file_content` | `Path`, `TargetFile` | `FILE_WRITE` (`<plugin_dir>` denied by `off_limits`) |
| `search_web`, `read_url_content` | `query`, `domain`, `Url` | `WEB` |
| `call_mcp_tool` (`ServerName == "automatos_automatos"`) | `ToolName` | `PLATFORM` (`command = ToolName`) |
| `call_mcp_tool` (any other `ServerName`) | — | `UNKNOWN` → deny |
| `update_steps`, `update_focus`, `list_permissions` | — | `BENIGN` |
| `ask_question`, `manage_task`, `invoke_subagent`, `define_subagent`, `send_message`, `manage_subagents`, `swarm`, `run_workflow`, `schedule`, `ask_permission`, `generate_image`, `browser_*`, and anything else | — | `UNKNOWN` → deny (O5) |

- **`read_usage(transcript)`, `last_text(transcript)`, `record_notes(transcript)`:** parses `transcript_full.jsonl` `PLANNER_RESPONSE` records per D9 and emits a schema-drift note if a non-empty transcript has zero parsed usage records.
- **Files:** `services/cli-host/automatos_cli_host/adapters/antigravity.py`; `services/cli-host/tests/test_antigravity_adapter.py`.
- **Acceptance:**
  - [x] Re-running the existing `policy` test suite through `AntigravityAdapter.tool_intent` produces identical verdicts (policy neutrality).
  - [x] `call_mcp_tool` to `automatos_automatos` allows listed ticket tools and denies unlisted ones; any other `ServerName` is denied.
  - [x] Schema `read_file` allowlist allows `~/.gemini/antigravity-cli/mcp/automatos_automatos/<listed_tool>.json` and denies unlisted tool names, symlinks, `..` traversals, and other MCP server folders.
  - [x] Both `read_file`/`write_file` AND `run_command` (`cat`, `grep -r`, `rg`, `tar`, `find`, redirections) targeting `<plugin_dir>/settings.json`, `hooks.json`, or `mcp_config.json` are denied by `policy.py` (`off_limits`).
  - [x] Multi-model, resumed, and schema-drift transcript fixtures compute exact per-model token totals, `usage_delta`, and drift note.
- **Editions:** local only.

**S1.4 · `fake_antigravity.py`, end-to-end session tests, and Wave 1 live-`agy` contract exit gate (M)**
- Mirrors `fake_copilot.py`:
  - exits 64 on forbidden args or missing `-p` / `--settings`;
  - loads `<plugin_dir>/.agents/plugins/automatos/hooks.json` and verifies `mcp_config.json`;
  - fires camelCase `SessionStart` (new sessions only!), `PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`;
  - enforces `request-review` fail-closed semantics (only `{"decision": "auto_approve"}` lets `run_command` execute; empty stdout, `{"decision": "allow"}`, `{"decision": "deny"}`, and non-zero exit all block; supports a partial-hook mode that fires `SessionStart` + `Stop` without `PreToolUse` and emits the headless auto-deny notice);
  - writes `transcript_full.jsonl` with `PLANNER_RESPONSE` token counts and appends on `--resume <id>`.
- `tests/test_session_fake_antigravity.py` exercises full claim → gated calls → Approvals hold/approve/deny → all four permission modes (Manual, Edit automatically, Plan + Approve resume, Auto) → deliverables → usage → `done`.
- **Wave 1 live-`agy` exit gate:** before flipping Wave 1 PR from draft to ready, run the manual live-`agy` contract checklist on macOS against `make dev` + `make cli-host` (board ticket, Approvals hold card, Plan + Approve resume, Automatos MCP tool call, Runtime Canvas `agy --resume <id>`, and permissive operator `settings.json` check).
- **Files:** `services/cli-host/tests/fake_antigravity.py`, `services/cli-host/tests/test_session_fake_antigravity.py`.
- **Acceptance:**
  - [x] Green in `cli-host-tests` lane.
  - [x] Resume test proves turn 2 succeeds without `SessionStart`, injects only the new ticket, and reports delta tokens only.
  - [x] Missing hooks test AND partial-hook test (`SessionStart` fires, `PreToolUse` skipped, headless auto-deny printed) both end as `ungated_exit` with empty result text.
  - [x] `<plugin_dir>` (`settings.json`, `hooks.json`, `mcp_config.json`) is deleted after turn end.
  - [x] Live-`agy` macOS contract checklist run and recorded in the Wave 1 PR description.
- **Editions:** local only.

### Wave 2 — Docs, usage limits, and Linux/Windows enablement

**S2.1 · Documentation & usage-limit detection (S) — done**
- Update `services/cli-host/README.md`, `docs/getting-started/self-hosting.md`, and `docs/architecture/CLI-RUNTIME-ADAPTER-DESIGN.md`.
- Add Antigravity quota/rate-limit phrases to `services/cli-host/automatos_cli_host/usage_limit.py` (see *Verify at build* #5).
- **Files:** `services/cli-host/automatos_cli_host/usage_limit.py`, `services/cli-host/README.md`, `docs/getting-started/self-hosting.md`, `docs/architecture/CLI-RUNTIME-ADAPTER-DESIGN.md`; `services/cli-host/tests/test_usage_limit.py`, `services/cli-host/tests/fake_antigravity.py`, `services/cli-host/tests/test_session_fake_antigravity.py`.
- **Acceptance:**
  - [x] `You have exhausted your quota on this model.` and the `*QUOTA_EXHAUSTED` reason codes (from the `agy` 1.5.20 binary's strings) pause the host for Antigravity; a turn whose `Stop` error says so ends as `usage_limit` with a 15-minute re-check (the host reads no reset time from `agy`).
  - [x] An organisation's empty prepaid balance and a tool's own quota (image generation) stay errors, not pauses.
  - [x] The README and self-hosting guide describe Antigravity as shipped on macOS without PRD wave names. The design doc's Antigravity rows give the shipped login probe and stripped variables, and the rollout row says it shipped.

**S2.2 · Linux and Windows platform verification & enablement (M) — Linux done; Windows open**
- **Linux (verified live 2026-12-06 on Ubuntu 26.04.1 LTS, `agy 1.5.25`):** verified `--add-dir` sibling plugin discovery, `--settings` (operator `settings.json` untouched), all 5 hooks, fail-closed `PreToolUse` (`auto_approve` / `deny` / empty stdout / `exit 1`), `--resume` (`PreInvocation` → `Stop`), Streamable HTTP MCP `Authorization: Bearer` with zero `~/.gemini/` persistence, `transcript_full.jsonl` parsing (`drift == []`), and `agy`'s built-in `exebox` unprivileged user-namespace sandbox (PID namespace isolation + empty read-only `tmpfs` overlays over `permissions.deny` paths). Preflight checks `user.max_user_namespaces` (failing closed if missing/unreadable or `<= 0`), `kernel.unprivileged_userns_clone`, and `kernel.apparmor_restrict_unprivileged_userns` (requiring a top-level AppArmor `userns` profile in `/etc/apparmor.d/` matching `os.path.realpath(binary)`). `LAST_VERIFIED_VERSION` moved to `(1, 5, 25)` from Linux verification (macOS was verified on `1.5.20`); runtime post-spawn `/proc/<pid>/attr/apparmor/current` verification is a follow-up.
- **Native Windows (open):** verify Windows 11 24H2+ AppContainer, ConPTY, `hook_command()` quoting, `%USERPROFILE%\.gemini` paths, and current-user-only Windows ACLs for `mcp_config.json` since POSIX `0600` is a no-op on Windows; add coverage alongside `services/cli-host/tests/test_session_on_windows.py` and lift `antigravity_platform_unverified` for Windows.

---

## Verify at build

What each item came to is noted after it in bold. The live results come from the macOS contract checklist recorded on #1689.

1. **Permissive operator `settings.json` precedence & `SIGKILL`:** run the fail-closed cases (`exit 1`, `exit 2`, killed hook `SIGKILL`, invalid JSON, missing binary, `1 s` timeout) while the operator's `~/.gemini/antigravity-cli/settings.json` sets `agentMode: "auto"` and broad `permissions.allow`, confirming `--settings` outranks user, workspace, and managed settings. **Verified live (#1689).** With the operator's file set to `agentMode: "auto"`, `toolPermission: "auto"` and `permissions.allow: ["run_command(*)"]`, `--settings` outranked it. `SIGKILL`, `exit 2` and empty `PreToolUse` stdout all failed closed. The other cases (`exit 1`, invalid JSON, missing binary, `1 s` timeout) were covered by the earlier macOS spike.
2. **Offline login probe marker (O1) & `GOOGLE_CLOUD_PROJECT`:** confirm what file(s) exist in `~/.gemini/antigravity-cli/` after `agy /logout` vs signed-in so `logged_in()` stays fast and offline without reading credentials, and confirm keeping `GOOGLE_CLOUD_PROJECT` does not interfere with Google sign-in. **Shipped:** the probe checks `installation_id` and refuses API-key mode. **Verified live (#1689):** keeping `GOOGLE_CLOUD_PROJECT` does not interfere with sign-in. Not recorded: the file list after `agy /logout`.
3. **Concurrent `agy -p` while interactive `agy` is open:** the spike proved two concurrent `agy -p` runs isolate `AUTOMATOS_TASK_ID`; also confirm an open interactive `agy` terminal does not share its Language Server process with `agy -p`. **Still open:** not recorded in the Wave 1 checklist.
4. **Repo `.agents/mcp_config.json` & same-key hook collision:** the spike proved our `deny` beats a repo `.agents/hooks.json` returning `auto_approve` and `<cwd>` needs no `trustedWorkspaces` entry; also verify a repo `.agents/hooks.json` setting `enabled: false` on `"automatos-cli-host-gate"` cannot disable our plugin hook, and that any repo MCP server stays blocked by `call_mcp_tool` `ServerName` allowlisting. **Verified live (#1689):** `enabled: false` on our hook key did not disable the gate. **Covered by tests:** any other `ServerName` is `UNKNOWN` and denied (`test_antigravity_adapter.py`, `test_session_fake_antigravity.py`).
5. **Rate-limit / quota exhaustion wording:** capture exact `stderr` / `Stop.error` strings when an Antigravity account hits model quota so `usage_limit.py` pauses cleanly instead of failing tickets. **Shipped (S2.1), from the `agy` 1.5.20 binary's strings:** the quota sentence `You have exhausted your quota on this model.` and the `*QUOTA_EXHAUSTED` reason codes are matched. The `MODEL_RATE_LIMITED` reason was already matched. `Your organization's prepaid balance is insufficient…` is left as an error. The bundled changelog says older `agy` also showed the quota sentence for an empty Enterprise prepaid wallet; 1.5.20 shows the prepaid message instead. **Still to see live:** whether those words arrive on `Stop.error`, on stderr, or on both, and whether the reset time the binary carries (`quotaResetTime`) is ever printed where the host could read it.
6. **Linux and Windows plugin & sandbox verification (S2.2):** verify `--add-dir` plugin discovery, `--settings`, OS sandbox prerequisites (`sandbox.md` notes `--sandbox` is a no-op if unavailable in `v1.4.4+`), and Windows ACLs/ConPTY before enabling `served` outside macOS. **Linux verified live (2026-12-06, Ubuntu 26.04, `agy 1.5.25`)**: confirmed `agy --sandbox` uses built-in `exebox` user namespaces and silently falls back to unsandboxed when `kernel.apparmor_restrict_unprivileged_userns = 1` without a matching AppArmor `userns` profile; preflight now enforces userns/AppArmor prerequisites before enabling Linux. **Native Windows still open (S2.2).**

---

## Open questions: how each was resolved

Each shipped with the recommended answer.

- **O1 · Offline auth probe vs cached `agy models`:** Antigravity stores OAuth tokens in the OS keyring (`~/.gemini/antigravity-cli/` holds `installation_id`, `jetski_state.pbtxt`, `settings.json`). Should `logged_in()` check local non-secret state files (fast, offline, zero network) with `turn_end.py` catching expired-token `authentication required`, or run a one-time cached probe on host startup? *Recommended:* local state check (`installation_id` + `settings.json` not in `modelProvider: "gemini"` API-key mode) plus `turn_end.py` catching `authentication required` at runtime, avoiding network calls during host startup/heartbeat. **Shipped as recommended:** `installation_id` plus the API-key-mode refusal, and `turn_end.py` catches `authentication required`.
- **O2 · Stdout format (`text` vs `json`):** Using default `--output-format text` matches Copilot and keeps `terminal.log` human-readable, while `transcript_full.jsonl` gives structured per-model token usage and final text. Using `--output-format json` additionally gives a structured `denied_actions` array and `status` envelope on stdout (if chosen, `--output-format` is removed from `ANTIGRAVITY.forbidden_args` in S1.1 and pinned to `--output-format json`). *Recommended:* default `text` (consistent with Claude/Codex/Copilot; `transcript_full.jsonl` already has exact per-model tokens and `content`). **Shipped as recommended:** `text`, with `--output-format` forbidden.
- **O3 · Worktrees for CLIs without `--worktree`:** `agy 1.5.20` has no `--worktree` flag. Should Antigravity run directly in `cwd` (setting `worktree_args = ()`) for Wave 1, or should `cli-host` manage `git worktree add` itself for any CLI with `worktree_args == ()`? *Recommended:* `worktree_args = ()` in Wave 1 (matches the design doc's single-concern rule), with host-managed git worktrees as a separate small PRD if needed. **Shipped as recommended:** `worktree_args = ()`.
- **O4 · Dev-box mode (`--dev-box`):** Should Antigravity remain non-dev-box initially (same as Codex and Copilot — Claude Code only today), or opt into dev-box later once sandbox network allowlisting (`read_url` rules for `github.com` / `api.github.com`) is verified? *Recommended:* Claude-only for Wave 1; revisit after live sandbox testing. **Shipped as recommended:** dev-box serves Claude Code only (`dev_box.DEV_BOX_CLIS`).
- **O5 · `manage_task` and `ask_question` tools:** Keep `manage_task` (`send_input`/`kill`) and `ask_question` (interactive TUI prompt) as `UNKNOWN` (denied) so questions go through Automatos's `ask_human` MCP tool and background tasks cannot bypass the shell gate. Confirm this matches expected UX. **Shipped as recommended:** both are `UNKNOWN` and denied (`test_antigravity_adapter.py`).

---

## Risks

| Risk | Mitigation |
|---|---|
| Repo `.agents/hooks.json` tries to override our gate (`auto_approve` or `"enabled": false`) | Live spike proved our `deny` beats repo `auto_approve` and `<cwd>` is omitted from `trustedWorkspaces`; unique hook key `"automatos-cli-host-gate"` + Verify #4; missing/partial hooks fail as `ungated_exit`. |
| Antigravity CLI updates rename built-in tools or change `transcript_full.jsonl` schema | Map both documented (`hooks.md`) and observed `1.5.20` names (unknown tools fail closed as `UNKNOWN`); warn above `LAST_VERIFIED_VERSION = (1, 5, 20)` and emit a `record_notes()` drift notice if a non-empty transcript yields zero parsed usage records. |
| Operator's global `~/.gemini/config/mcp_config.json` exposes personal MCP servers | `call_mcp_tool` only allows `ServerName == "automatos_automatos"` (and only tools on `ticket.session_tools`); every other `ServerName` is `UNKNOWN` → denied. |
| Session tries to read or edit its own `settings.json`, `hooks.json`, or `mcp_config.json` bearer token (via file tools OR `run_command`) | Two-layer isolation (D2, D8): ALL host control files live in `<plugin_dir>` (`<state_dir>/sessions/.host-config/<task_id>/`, inside `ctx.off_limits`, outside `ctx.extra_dirs`) so `policy.py` + `secret_reach.py` deny both file tools and shell commands; `<plugin_dir>/settings.json` also sets `permissions.deny: ["read_file(<plugin_dir>)"]` (enforced by OS sandbox, live-verified); removed at turn end and swept on host startup after a crash. |
| Linux / Windows host without verified plugin discovery, ACLs, or OS sandbox support | Wave 1 gates `served` to macOS (`antigravity_platform_unverified` elsewhere) until S2.2 verifies Linux/Windows sandboxes, paths, ConPTY, and Windows ACLs. |
