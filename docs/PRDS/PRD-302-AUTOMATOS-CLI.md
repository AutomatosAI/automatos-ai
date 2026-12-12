# PRD-302: Automatos CLI — driving a workspace from the command line alongside MCP

**Status:** Draft for review, 12 Dec 2026 (revised after re-review at `4fae912`). Decisions D1 to D14 (§8) carry recommendations and stand unless changed.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 286fec43a`, read on 12 Dec 2026. 302 is the next free number: 300 is on `main`, 301 is held by open pull requests `#1905` and `#1907`, and no open pull request, remote branch, or worktree holds 302.
**Labels:** **[T]** read in code at `286fec43a`; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-299` (Automatos over MCP — the server-key route, action catalogue, approvals, and `chat_with_agent`), `PRD-274` (server keys, scopes, rate limits, and keyed chat), `PRD-273` (workspace export/import API in `orchestrator/api/workspace_move.py` **[T]** and upcoming host-side `orchestrator/scripts/workspace_move.py` in open PR `#1903` **[I]**, distinct from this remote user/CI CLI), `PRD-64` (platform actions and dispatcher), `PRD-193` (confirmation gate and approval grants), `IDEA-023` (MCP both ways — command-line companion alongside MCP).
**Type:** Companion client + thin additive surface. `PRD-299` already built the hardened server-key execution boundary (`POST /api/v1/mcp`, 266 offered platform actions across 59 scopes, 3 scoped route tools, `find_action` / `run_action`, read-only guards, rate limits, and human-in-the-loop approvals). This PRD builds the `automatos` command-line client directly on top of that boundary, adds ergonomic domain commands and CI primitives (`--json`, `--quiet`, deterministic exit codes, `approvals wait`, idempotent `chat` resume keys), surfaces a shell-history-safe CLI setup snippet on Studio's key screen alongside MCP, and benchmarks CLI vs MCP schema token overhead for coding agents.

---

## 1. Introduction

`PRD-299` opened an Automatos workspace's full action catalogue to external AI clients over Streamable HTTP MCP (`POST /api/v1/mcp`). An owner can now connect Claude Code or another MCP client with a scoped server key to read the board, file tasks, trigger Playbooks, search documents, and chat with a lean agent.

Three important callers still cannot use MCP cleanly:

1. **Shell scripts, CI pipelines, and GitHub Actions.** Filing a board ticket when a build fails, triggering a Playbook after a release, or blocking a deploy job until a human grants an approval in Studio requires a composable command-line binary with deterministic exit codes and `--json` / `--quiet` output — not hand-crafted JSON-RPC `curl` payloads.
2. **Developers and operators working in a terminal.** Inspecting board state, listing pending approvals, searching workspace documents, or kicking off a Mission should be a one-line shell command without leaving the terminal or opening an AI chat client.
3. **Coding agents with shell access (Claude Code, Codex, Gemini CLI, Antigravity).** Over MCP, even `PRD-299`'s short default tool list adds ~3,900 schema tokens to every turn for a read-and-write key (and ~60,000 tokens with `?tools=all`). Driving the same workspace through a shell CLI with a compact `<= 250`-token skill snippet lets a coding agent pay near-zero per-turn schema overhead and pull action schemas only on demand.

Because `POST /api/v1/mcp` is stateless Streamable HTTP JSON-RPC 2.0 with live JSON Schema introspection (`?tools=all`), the `automatos` CLI does not need a second backend execution path, a second auth gate, or a duplicate permission model. It speaks directly to the same `PRD-299` endpoint using the same scoped server key, inheriting every security, rate-limit, approval, and audit invariant automatically.

---

## 2. What exists today

| | What is there | Where |
|---|---|---|
| Server-key MCP route | `POST /api/v1/mcp`. Stateless Streamable HTTP (POST-only; GET/DELETE answer 405). Off by default behind `MCP_SERVER_ENABLED`. Requires a server key with `mcp:connect` (missing `mcp:connect` or non-server key answers HTTP `403`; missing/unknown key answers `401`). Body cap `MAX_BODY_BYTES = 1 MiB`. Charges each `tools/call` after the first in a batch to the key's RPM limit. Present on `main` since `7b3c45f78` (`#1889`, after tag `v0.17.0`); no tagged release carries it yet | `orchestrator/api/mcp_server.py` **[T]** |
| Wire protocol & result rendering | JSON-RPC 2.0 answering `initialize`, notifications, `tools/list`, `tools/call`, and `ping` (protocol versions `2025-11-25` down to `2024-10-07`). `render_result` strips `success` and `tool` from good results, turns every tool failure (including missing area scopes: `"That action isn't available to this key."`) into bare plain text with `isError: true` (dropping `permission_denied` and other fields), and cuts text past `MAX_RESULT_CHARS = 40,000` mid-text with `\n…(truncated)` | `orchestrator/services/session_tools_rpc.py`, `services/session_tools.py` **[T]** |
| Live action catalogue & schemas | 266 offered platform actions in `SCOPE_OF` (164 own entries plus 102 merged from `ROUTE_SCOPE_OF`) across 59 scopes; 82 explicitly excluded in `EXCLUDED`. `tools/list` returns 12 default actions (`LISTED_BY_DEFAULT`) + scoped route tools + `find_action` & `run_action`; `?tools=all` returns every callable action with full `inputSchema`, `description`, and `annotations` (`readOnlyHint`, `destructiveHint`). `READS_THAT_WAIT` lists read actions (volume/sandbox) that still raise an approval on every call | `orchestrator/core/security/server_key_actions.py`, `server_key_route_actions.py`, `server_key_excluded.py`, `services/mcp_server/catalogue.py` **[T]** |
| Single execution & audit floor | `run_tool` runs inside `mcp_server_slot` (`MCP_SERVER_CONCURRENCY`, default 6) on `turn_surface(SERVER_KEY, scopes, key=...)`. Read actions run under `core.read_only_call`. Every call logs under `telemetry_source = "server_key"` with trace `mcp:{principal}:{name}` and no human actor. Resumed approved calls run via `resume_for_key` with no request headers | `orchestrator/services/mcp_server/runner.py` **[T]** |
| Human-in-the-loop approvals | Actions requiring confirmation or listed in `WAITS_FOR_A_PERSON` / `READS_THAT_WAIT` raise an approval card; after `render_result` strips `success`, the wire JSON payload is `{"waiting_on_a_person": true, "approval_id": <int>, "status": "pending", "action": "...", "message": "..."}`. `list_approvals` and `get_approval` (`approvals:read`) return `key_view`: `id`, `action`, `permission_level`, `status`, timestamps, and (outside rooms) `asked_by`, `yours`, plus when `yours` is `true`, `asked`, `outcome` (`null` until the resumed run finishes, then `{"success": true, "ran_at": ..., "result": {...}}` or `{"success": false, "ran_at": ..., "message": "..."}`), and question `answer` for question cards. No key tool decides an approval | `orchestrator/services/mcp_server/approvals.py`, `approval_reads.py`, `approval_views.py`, `route_tools.py` **[T]** |
| Keyed chat with lean agents | `chat_with_agent` (`agents:chat`) accepts `agent_id` (public id, lean agents only — never Auto), `message`, and optional `chat_id`, `model`, `end_user_id`, `idempotency_key` (no platform action accepts `idempotency_key`). Waits up to `TURN_WAIT_SECONDS = 90` (`MAX_CHAT_ARGUMENTS_CHARS = 100,000`). If still running after 90 s, it returns a tool `isError` text message telling the caller to repeat with the same arguments and `idempotency_key`. While the turn is in flight, repeating the same `idempotency_key` causes `_chat_turn` to refuse internally (HTTP 409 inside the handler), which `chat.py` turns into another tool `isError` text message immediately (never HTTP 409 on the MCP wire, and does not wait another 90 s). Changing arguments (such as adding `chat_id`) fails `request_hash` matching (`USED_FOR_ANOTHER`). Once saved, repeating with the exact same arguments replays the reply; repeating a *failed* turn or one past `INFLIGHT_TTL_S` (15 min) starts a new turn | `orchestrator/services/mcp_server/chat.py`, `api/chat_turn_keys.py`, `services/chat_turns.py` **[T]** |
| Argument size bounds | `MAX_ARGUMENTS_CHARS = 8,000` for reads / route tools; `MAX_WRITE_ARGUMENTS_CHARS = 200,000` for writes | `orchestrator/services/mcp_server/caller.py` **[T]** |
| Studio key creation screen | `GET /api/api-keys/scopes` returns scopes by category, actions per scope, presets, and `mcp: { enabled, path, scope }`. When a server key with `mcp:connect` is created, `ConnectClientLines` renders the MCP URL, a JSON config block, and a `claude mcp add` command once | `orchestrator/api/api_keys.py`, `services/key_scope_choices.py`, `frontend/components/settings/sections/api-keys/connect-client-lines.tsx` **[T]** |
| MCP token-cost measurement | `python -m scripts.mcp_tool_list_size [scope ...]` estimates schema tokens (compact JSON bytes / 4) for default vs `?tools=all` | `orchestrator/scripts/mcp_tool_list_size.py`, `docs/runbooks/connect-an-ai-client-over-mcp.md` **[T]** |
| HTTP client library in repo | `httpx>=0.27.0,<1.0.0` is already pinned in `orchestrator/requirements.in` | `orchestrator/requirements.in` **[T]** |
| Remote user/CI CLI | **None.** `services/cli-host/` is PRD-234's local host for Claude Code sessions, and `orchestrator/scripts/mcp_tool_list_size.py` is an internal script (and `orchestrator/scripts/workspace_move.py` is an upcoming host-side operator script in open PR `#1903` **[I]**). No remote `automatos` CLI package exists | repo root `main @ 286fec43a` **[T]** |

---

## 3. What stops a developer, CI pipeline, or shell agent today

1. **No installable `automatos` command.** Calling Automatos from a terminal or GitHub Actions requires writing raw JSON-RPC 2.0 `curl` commands by hand and parsing nested MCP `content[0].text` envelopes with `jq`.
2. **No safe local profile/key management.** Developers working across local, staging, and production workspaces have no standard host-bound config store (`0600` permissions, named profiles, env-var overrides) or connectivity check (`auth status`).
3. **No CI wait primitive for human approvals.** When a server-key call returns `waiting_on_a_person: true` with an `approval_id`, there is no built-in polling loop that waits not only for `status == "approved"` but also until `outcome` is recorded (preventing CI from proceeding before the resumed action actually ran), with rate-limit backoff and distinct exit codes.
4. **No ergonomic `idempotency_key` workflow for >90 s `chat_with_agent` turns.** Because `chat_with_agent` stops waiting after `TURN_WAIT_SECONDS = 90`, returns an `isError` text message on the wire, requires identical arguments (without adding `chat_id`) on repeat, and starts a new paid turn if repeated after failure, calling it cleanly from scripts needs automatic `idempotency_key` generation, a >90 s HTTP read timeout, and clear repeat instructions without unsafe blind auto-polling.
5. **No Studio setup snippet for CLI callers.** The "API Key Created" box shows MCP JSON and `claude mcp add`, leaving CLI and CI users to assemble their setup command themselves.
6. **Unverified token-cost comparison.** We know `PRD-299`'s MCP tool lists cost ~1,200–3,900 tokens/turn (default) or ~3,500–60,000 tokens/turn (`?tools=all`), but we have not yet measured the end-to-end token cost of driving the same multi-step workflow through a shell CLI.

---

## 4. Goals and non-goals

### Goals

- **One security boundary, zero drift (D1, D2).** The CLI calls `POST /api/v1/mcp` using the same PRD-274/PRD-299 server key (`mcp:connect` + area scopes). Every scope check, read-only guard, rate limit, concurrency cap, approval wait, and audit log rule enforced for MCP holds identically for the CLI.
- **No server upgrade beyond PRD-299.** Wave 1 and Wave 2 require zero backend changes and work immediately against any install built from the first release carrying PRD-299 Waves 1–5 (after `v0.17.0`; `main` since `7b3c45f78`) with `MCP_SERVER_ENABLED=true`.
- **100% action coverage + ergonomic everyday verbs (D6).** Ship curated domain subcommands (`tasks`, `approvals`, `agents`, `chat`, `playbooks`, `missions`, `docs`, `deliverables`, `memory`) alongside universal schema-driven discovery and execution (`find`, `actions list`, `actions describe`, `call`) so every one of the 266+ offered actions is reachable immediately and newly added actions work without waiting for a CLI release.
- **First-class CI/CD and shell composability (D10, D11).** Strict stdout/stderr separation, deterministic exit codes (`0`–`8` and `130`, with exit code `3` reserved for `waiting_on_a_person` and exit `8` for truncated responses), `--json`, `-q`/`--quiet`, `--raw`, `@file`/`-` stdin input, `approvals wait` (waiting for `outcome` to settle), and `--wait` on mutating calls.
- **Safe, host-bound local credential handling (D5).** Named profiles in `$XDG_CONFIG_HOME/automatos/config.toml` (`0600`), stored keys bound to their profile's URL origin, env-var overrides (`AUTOMATOS_URL`, `AUTOMATOS_API_KEY`), `--api-key-stdin` for secret-manager piping, hidden interactive prompts (no `--api-key` argv flag and no literal secret in shell-history snippets), refusal to read group/world-readable config files, and redaction of keys from logs and errors.
- **First-class coding-agent experience + measured token cost (Wave 4).** Ship a compact agent guide (`<= 250` tokens) and a reproducible benchmark comparing CLI vs MCP token usage against a concrete decision threshold (§9).
- **In-process contract and parameter parity testing in CI (D3, D4).** Run CLI tests directly against the real FastAPI `POST /api/v1/mcp` app via `httpx.ASGITransport`, and place a verb-and-parameter parity test in `orchestrator/tests/` so every backend PR fails CI if an action or parameter name referenced by a curated CLI verb changes.

### Non-goals (this PRD)

- **OAuth / interactive browser login.** Keys only here, matching `PRD-299` D5. Browser sign-in (OIDC/Clerk) waits on the same platform decision.
- **Talking to Auto or deciding approvals.** Strictly inherits `PRD-299` D2 (lean agents only) and D3 (keys list/wait on approvals; only a signed-in person grants or denies in Studio).
- **App tools (Composio / MCP-out) and admin/super-admin actions.** Strictly inherits `PRD-299` D9 and D12.
- **A second `/api/v1/cli` execution path or raw REST route wrappers.** All operations stay behind the single audited action catalogue (`PRD-299` D4).
- **Large binary uploads/downloads (>1 MiB).** `POST /api/v1/mcp` caps bodies at `1 MiB`. Full workspace archive export/import remains on `orchestrator/api/workspace_move.py` / Studio export **[T]** and the upcoming host-side `orchestrator/scripts/workspace_move.py` in open PR `#1903` **[I]**.
- **Interactive full-screen TUI / live dashboard viewer.** Plain tables, text, and JSON only.

---

## 5. Design

### 5.1 Transport and wire contract (Wave 1)

A thin, reusable Python client (`automatos_cli.client.McpClient`) handles all communication with `POST /api/v1/mcp`:

- **Endpoint normalization.** If the configured URL is a base API origin (e.g. `https://api.example.com` or `https://api.example.com/`), the client appends `/api/v1/mcp`. If it already ends with `/api/v1/mcp`, it is used as-is. Non-HTTPS URLs are refused unless the host is `localhost`, `127.0.0.1`, or `::1`, or `--allow-insecure-http` / `AUTOMATOS_ALLOW_INSECURE_HTTP=1` is set explicitly.
- **Headers.** Every request sends:
  - `Authorization: Bearer <server_key>`
  - `Content-Type: application/json`
  - `Accept: application/json`
  - `User-Agent: automatos-cli/<version>`
  - `X-Automatos-Client: cli/<version>`
- **Methods used:**
  - `ping` — liveness and auth verification (`automatos auth status` / `auth login`).
  - `tools/list` — fast check of key reachability and `get_approval` availability; `tools/list?tools=all` for `actions list`, `actions describe`, and schema lookup.
  - `tools/call` — invokes a scoped route tool (`list_approvals`, `get_approval`, `chat_with_agent`), `find_action`, `run_action`, or an offered action directly.
- **Response unwrapping and truncation handling.** `services/session_tools_rpc.py` wraps tool outputs in `result.content[0].text`, strips `success` and `tool` from good payloads (sending string results through as plain text), turns every tool failure into bare text with `result.isError = true`, and cuts text past `MAX_RESULT_CHARS = 40,000` with `\n…(truncated)` **[T]**. `McpClient`:
  - Checks `result.isError` first → raises `ActionError` (exit `1`; no string-matching of server error sentences).
  - Detects the `\n…(truncated)` suffix **only** → raises `TruncatedResponseError` (exit `8`), printing a clear diagnostic to `stderr` rather than emitting broken JSON under `--json` (under `--raw`, the verbatim text is written as requested). Non-truncated plain-text tool outputs (which several actions legitimately return) are **not** errors: they print as plain text on TTY and as a valid JSON string (`json.dumps(text)`) under `--json`.
  - Parses JSON payloads and checks `waiting_on_a_person is True` → returns a typed `WaitingApproval(approval_id, status, action, message)` result (exit `3` unless `--wait` is active).
  - Maps HTTP transport errors cleanly: `401` → `AuthError` (exit `2`), `403` → `PermissionError` (exit `2`, missing `mcp:connect` or non-server key), `404` / `405` → `RouteUnavailableError` (exit `2`, `MCP_SERVER_ENABLED` off or install predates `PRD-299`), `413` → `PayloadTooLargeError` (exit `1`), `429` / `5xx` → `TransientError` (exit `7`).
- **Client-side pre-flight bounds.** Before sending, `McpClient` enforces the server's documented limits (`MAX_BODY_BYTES = 1 MiB`, `MAX_WRITE_ARGUMENTS_CHARS = 200,000`, `MAX_CHAT_ARGUMENTS_CHARS = 100,000`) with actionable error messages rather than opaque `413` failures.
- **Safe retry rules (no duplicate approvals or double mutations).**
  - **HTTP `429` (request gate):** Safe to retry up to 3 times honoring `Retry-After` (capped at 30 s) on *any* call, because the rate-limit gate rejects the request before anything runs.
  - **HTTP `502`/`503`/`504` / transport timeouts:** Auto-retried (up to 3 times with backoff) **only** for strictly non-approval-raising protocol and read calls (`ping`, `tools/list`, `find_action`, `list_approvals`, `get_approval`). Other actions — including `READS_THAT_WAIT` (`workspace_read_file`, `sandbox_list`, etc., which raise an approval card on every call **[T]**) and all mutating calls — **never** auto-retry on `5xx`/timeout so a proxy `504` can never raise duplicate approval cards or run a mutation twice.
- **Testable transport injection.** `McpClient` accepts an optional `httpx.BaseTransport`, allowing tests to exercise the full CLI against FastAPI's real `POST /api/v1/mcp` route in-process via `httpx.ASGITransport`.

### 5.2 Package layout, language, and distribution (Wave 1)

- **Location:** `clients/automatos-cli/` inside `AutomatosAI/automatos-ai` (distinct from `services/cli-host/`, which is PRD-234's local Claude Code host and `cli-host-tests` CI lanes):
  ```text
  clients/automatos-cli/
    pyproject.toml
    README.md
    src/automatos_cli/
      __init__.py
      main.py           # Click root group, global flags (--json, -q, --raw, --profile, --url)
      config.py         # XDG config.toml loading/writing, 0600 guard, host-bound profile resolution
      client.py         # McpClient (JSON-RPC 2.0 over httpx, error/truncation/approval handling)
      output.py         # TTY table/text renderer, --json, --quiet, --raw, NO_COLOR, secret redaction
      exit_codes.py     # Canonical ExitCode IntEnum (0..8, 130)
      params.py         # Typed k=v, k:=<json>, @file, and stdin parameter parser
      waiting.py        # Approval outcome polling loop (backoff + Retry-After)
      verbs.py          # Stdlib-only declarative registry of curated verbs -> (action_name, param_names) for backend CI parity
      commands/
        auth.py         # auth login/status/logout, profile list/use/remove
        actions.py      # find, actions list/describe, call
        tasks.py        # tasks snapshot/list/get/create/update/move/assign
        approvals.py    # approvals list/get/wait
        agents.py       # agents list/get/status
        chat.py         # chat <agent_public_id> <message>
        playbooks.py    # playbooks list/get/run
        missions.py     # missions list/get/create
        knowledge.py    # docs list/search/read, deliverables list/get, memory search/store/profiles
        guide.py        # agent-guide (prints compact <=250-token coding-agent skill snippet)
    scripts/
      benchmark_cli_vs_mcp.py
    tests/
      ...
  ```
- **Runtime:** Python `>=3.10`. Minimal pure-Python dependencies: `httpx>=0.27,<1.0` and `click>=8.1,<9.0`, plus a tiny hand-written TOML profile writer (or `tomli-w`) and `tomli; python_version < "3.11"` (stdlib `tomllib` reads TOML on 3.11+). Zero native C extensions, fast cold start, trivial supply-chain audit.
- **Console script:** `automatos = "automatos_cli.main:cli"`. Shell completions for `bash`, `zsh`, and `fish` come out of the box via Click (`_AUTOMATOS_COMPLETE`).
- **PyPI package name:** `automatos-cli` (installable via `uvx --from automatos-cli automatos`, `pipx install automatos-cli`, `pip install automatos-cli`, or `pip install -e ./clients/automatos-cli` in development).
- **Code standards:** Every Python file in `clients/automatos-cli/src/` obeys `automatos-ai`'s existing shape and complexity gates (`<= 800` lines/file, `<= 50` code lines/function, nesting `<= 4`, Ruff `C901 <= 10`).

### 5.3 Authentication, configuration, and profiles (Wave 1)

- **Configuration path:** `$XDG_CONFIG_HOME/automatos/config.toml` (default `~/.config/automatos/config.toml` on macOS/Linux; `%APPDATA%\automatos\config.toml` on Windows).
  ```toml
  default_profile = "prod"

  [profiles.prod]
  url = "https://api.automatos.example.com"
  api_key = "atm_srv_..."

  [profiles.local]
  url = "http://localhost:8000"
  api_key = "atm_srv_..."
  allow_insecure_http = true
  ```
- **Strict precedence order (highest wins):**
  1. **CLI flags:** `--url`, `--profile`, `--timeout`, `--json` / `-q` / `--raw`.
  2. **Environment variables:** `AUTOMATOS_URL`, `AUTOMATOS_API_KEY`, `AUTOMATOS_PROFILE`, `AUTOMATOS_TIMEOUT`, `AUTOMATOS_OUTPUT`.
  3. **Selected named profile** in `config.toml` (chosen via `--profile` or `AUTOMATOS_PROFILE`).
  4. **`default_profile`** in `config.toml`.
- **Host-bound credential safety:**
  - Each profile's stored `api_key` is **bound to that profile's `url` origin** (scheme + host + port). If `--url` or `AUTOMATOS_URL` resolves to a different origin than the active profile's `url`, the CLI **refuses to send the profile's stored key** (exit `2`) and requires `AUTOMATOS_API_KEY` or `--api-key-stdin`. A mistyped `--url` or stray CI env var can never exfiltrate a stored production key to another host.
  - There is **no** `--api-key <secret>` command-line flag by default (prevents secrets leaking into shell history and `ps` listings). Interactive users paste into a hidden TTY prompt (`automatos auth login --url ...`); CI passes `AUTOMATOS_API_KEY` from a secret store; secret-manager pipes (`op read ... | automatos auth login --url ... --api-key-stdin`) use `--api-key-stdin`.
  - Config directory is created with mode `0700` and `config.toml` with mode `0600` on POSIX. If `config.toml` is readable by group or others (`mode & 0o077 != 0`), the CLI refuses to load keys and prints the exact `chmod 600` fix (bypassable only with `AUTOMATOS_ALLOW_INSECURE_CONFIG=1`).
  - Every key value is scrubbed from `--verbose` HTTP logs, error messages, and unhandled tracebacks.
- **Commands:**
  - `automatos auth login [--profile default] [--url <url>] [--api-key-stdin]` — prompts with hidden input (or reads stdin), verifies connectivity via `ping` + `tools/list` (giving a clear diagnostic on `404`/`405` if `MCP_SERVER_ENABLED` is off or the install predates `PRD-299`), and writes the profile atomically (`0600`).
  - `automatos auth status` — prints active profile, resolved endpoint URL, masked key prefix, server reachability (`ping`), and total callable tool count (from `tools/list?tools=all`), with a clear error message if `POST /api/v1/mcp` answers `401`, `403`, `404`, or `405`.
  - `automatos auth logout [--profile <name>]` — removes the profile's stored key.
  - `automatos profile list | use <name> | remove <name>` — manages multiple workspaces/environments cleanly.

### 5.4 Command surface: universal action layer + curated verbs (Waves 1 & 2)

The CLI mirrors `PRD-299`'s two-tier model so users get both concise everyday verbs and immediate 100% reach across the entire 266-action catalogue:

#### Tier 1 — Universal discovery and execution (Wave 1)

| Command | Underlying MCP call | Purpose |
|---|---|---|
| `automatos find "<query>" [--limit N]` | `find_action` | Semantic search over every action this key's scopes open; prints action name, summary, and required parameters |
| `automatos actions list [--read-only] [--category <prefix>]` | `tools/list?tools=all` | Lists every action and route tool callable by the active key, with `read` / `write` / `destructive` markers |
| `automatos actions describe <action>` | `tools/list?tools=all` | Prints full description, annotations, and JSON Schema (`inputSchema`) of one action (or raw JSON Schema with `--json`) |
| `automatos call <action> [-p k=v ...] [-p k:=<json> ...] [--input @file.json\|-] [--wait] [--timeout N]` | `run_action` (or scoped route tool) | Executes any offered action by name; supports typed parameters (`k=str`, `k:=123`, `k:=true`, `k:='["a","b"]'`), JSON file/stdin payload, and `--wait` for human approval |

#### Tier 2 — Curated domain commands (Wave 2)

Every curated command is a thin, declarative adapter defined in `automatos_cli.verbs` over a verified offered action or scoped route tool (never a custom backend route):

| Group | Subcommands | Underlying `PRD-299` action / route tool |
|---|---|---|
| `tasks` | `snapshot`, `list`, `get <id>`, `create`, `update <id>`, `move <id>`, `assign <id>` | `platform_board_snapshot`, `platform_list_tasks`, `platform_get_task`, `platform_create_task`, `platform_update_task`, `platform_update_task_status`, `platform_assign_task` **[T]** |
| `approvals` | `list [--status ...] [--mine] [--limit N]`, `get <id>`, `wait <id> [--timeout N] [--interval N]` | `list_approvals`, `get_approval` **[T]** |
| `agents` | `list`, `get <id>`, `status` | `platform_list_agents`, `platform_get_agent`, `platform_fleet_status` **[T]** |
| `chat` | `chat <agent_public_id> [<message>] [--chat-id ...] [--model ...] [--end-user ...] [--idempotency-key ...] [--timeout N] [--stdin]` | `chat_with_agent` **[T]** |
| `playbooks` | `list`, `get <id>`, `run <id> [-p k=v ...] [--input ...] [--wait]` | `platform_list_playbooks`, `platform_get_playbook`, `platform_execute_playbook` **[T]** |
| `missions` | `list`, `get <id>`, `create ...` | `platform_list_missions`, `platform_get_mission`, `platform_create_mission` **[T]** |
| `docs` | `list`, `search "<query>"`, `read <id>` | `platform_list_documents`, `platform_search_documents`, `platform_read_document` **[T]** |
| `deliverables` | `list`, `get <id>` | `platform_list_deliverables`, `platform_get_deliverable` **[T]** |
| `memory` | `search "<query>"`, `store "<fact>"`, `profiles` | `platform_search_memory`, `platform_store_memory`, `platform_list_memory_profiles` **[T]** |

Every action name above was verified in `core/security/server_key_actions.py` / `server_key_route_actions.py` at `286fec43a`. A parity test in `orchestrator/tests/test_prd302_cli_verb_parity.py` (US-302-10) loads `clients/automatos-cli/src/automatos_cli/verbs.py` directly by file path (`importlib.util.spec_from_file_location`, matching `scripts/ci/backend_test_plan.py`) — `verbs.py` imports **stdlib only** (no `click` or `httpx`), so the `orchestrator` CI job needs zero extra dependencies — and checks **both** that every verb's action name exists in `OFFERED` (or `scoped_route_tools()`) **and** that every parameter name each verb emits exists in that action's live `inputSchema["properties"]`.

#### Approval waiting (`--wait` and `automatos approvals wait <id>`)

1. **Upfront `approvals:read` pre-check.** Before executing **any call with `--wait`** (including both mutating calls and `READS_THAT_WAIT` reads) or running `approvals wait <id>`, the CLI checks `tools/list` for `get_approval`. If the active key does not hold `approvals:read`, the CLI refuses immediately with exit **`2`** *before* sending the call so a narrow CI key never raises an approval it cannot poll.
2. **Without `--wait`:** Any call returning `waiting_on_a_person: true` prints the approval payload (`stdout`, JSON if `--json`, `approval_id` only if `-q`), prints a concise notice to `stderr` (`Approval #<id> is waiting for a person in Studio. Run 'automatos approvals wait <id>' to wait for the decision.`), and exits with code **`3`**.
3. **With `--wait`** (or standalone `automatos approvals wait <id>`): polls `get_approval(approval_id=<id>)` starting at `--interval` (default `3 s`) with bounded backoff up to `10 s` (honoring `429 Retry-After` and `--timeout`, default `600 s`), reading `key_view` (`approval_views.py:170-187`) **[T]**:
   - **`status == "pending"`:** keep polling.
   - **`status == "approved"` when `yours is True`:**
     - For a question card (`kind == "question"`): keep polling if `answer` is `null`; once `answer` is non-null, print the view/answer and exit **`0`**.
     - For an action card: `status` turns `"approved"` when the person clicks Approve *before* the resumed action finishes writing `outcome` (`approvals.py:115`). Therefore, **keep polling while `outcome is None`** (up to `--timeout`). Once `outcome` is non-null: if `outcome["success"] is True`, print `outcome` (or full view under `--json`) and exit **`0`**; if `outcome["success"] is False`, print `outcome["message"]` to `stderr` and exit **`1`**.
   - **`status == "approved"` when `yours is False` (or `yours` omitted on a room card):** `key_view` intentionally hides `outcome` from non-asking keys; print a note to `stderr` (`Approval #<id> approved (outcome is hidden for approvals raised by another caller)`) and exit **`0`** meaning *"approved"* only.
   - **`status in ("denied", "revoked")`:** print status to `stderr` and exit **`4`**.
   - **`status == "expired"`:** print status to `stderr` and exit **`5`**.
   - **`--timeout` elapsed:** print timeout notice with `approval_id` to `stderr` and exit **`6`**.
4. The CLI never attempts to approve, deny, or revoke an approval (`PRD-299` D3).

#### Long-running `chat_with_agent` turns (no unsafe auto-poll in Waves 1–2)

- `automatos chat <agent_public_id> "<message>"` automatically generates a UUIDv4 `idempotency_key` unless the caller supplies `--idempotency-key`, and uses a per-request HTTP read timeout above `TURN_WAIT_SECONDS = 90` (default `120 s`, configurable via `--timeout`).
- **No auto-poll in Waves 1–2 (D9).** On today's server, both the 90 s still-running answer and an in-flight repeat arrive as `isError` plain text on the wire (requiring fragile string-matching that D11 forbids), and any repeat sent after a turn fails starts a brand-new turn and incurs a second spend (`chat_turn_keys.py:117-119`) **[T]**. Therefore, `automatos chat` makes **one** request and never silently re-invokes `chat_with_agent`:
  - If the server returns an `isError` result (exit `1`, including the 90 s still-running message) **or** a proxy/network read timeout or `504` occurs (exit `7`), `automatos chat` prints the `idempotency_key` to `stderr` so the caller can repeat knowingly.
  - The `stderr` guidance and runbook explicitly warn: **repeat with the exact same arguments and `--idempotency-key <key>`** (do *not* add `--chat-id`, which changes `request_hash` and is refused as `USED_FOR_ANOTHER`); repeating after success replays the saved reply, while repeating after a failed turn or past `INFLIGHT_TTL_S` (15 min) starts a new turn.
  - Safe automated polling is deferred until a future server addition adds a machine-readable turn state (`still_running` / `turn_failed`) and a read-only turn-status check (or `rerun: false`) that can never start a second turn.
- Supports `--stdin` (or `-` as message) so developers and scripts can pipe diffs, logs, or prompts straight into a lean agent (`git diff | automatos chat <agent_id> --stdin`).

### 5.5 Output formats and exit codes (Wave 1)

- **Stream discipline:** Primary data is written exclusively to `stdout`. Spinners, approval wait status lines, warnings, and error messages go exclusively to `stderr`.
- **Modes:**
  - **Default (TTY):** concise aligned tables or readable summaries; honors `NO_COLOR=1` and auto-disables color when `stdout` is not a TTY.
  - **`--json`** (or `AUTOMATOS_OUTPUT=json`): single valid JSON document on `stdout` (tool payload on success/waiting, `{"error": ..., "code": ...}` on failure). Never emits truncated/broken JSON (see exit `8`).
  - **`-q` / `--quiet`**: primary identifier(s) only, one per line, for shell substitution (`ID=$(automatos tasks create --title "Deploy" -q)`).
  - **`--raw`**: verbatim JSON-RPC / tool text result for debugging (even if truncated by the server).
- **Deterministic exit codes (D11):**

| Exit code | Name | Meaning |
|---:|---|---|
| `0` | `OK` | Command succeeded (or waited approval was granted and, for `yours: true`, its `outcome.success` was `true`) |
| `1` | `ACTION_ERROR` | Any tool `isError` result (including missing area scopes on Wave 1–2, without string-matching server text), failed resumed approval `outcome.success == false`, bad parameters, `413` payload too large, or unexpected internal CLI error |
| `2` | `AUTH_OR_USAGE` | CLI usage error, insecure config permissions, host-bound key mismatch, missing `approvals:read` pre-check on `--wait`, or HTTP `401` / `403` (missing `mcp:connect` or non-server key) / `404` / `405` (MCP route off or pre-PRD-299 install) |
| `3` | `WAITING_APPROVAL` | Action returned `waiting_on_a_person: true` and `--wait` was not specified |
| `4` | `APPROVAL_DENIED` | Approval was `denied` or `revoked` while waiting |
| `5` | `APPROVAL_EXPIRED` | Approval `expired` while waiting |
| `6` | `TIMEOUT` | Client `--timeout` elapsed while waiting on an approval or its `outcome` |
| `7` | `TRANSIENT_ERROR` | HTTP `429` rate limit or `5xx` / network timeout after bounded retries (for `chat`, prints `idempotency_key` to `stderr`) |
| `8` | `TRUNCATED_RESPONSE` | Server truncated tool text with `\n…(truncated)` at `MAX_RESULT_CHARS` (`40,000` chars) so the full payload was cut off (use narrower filters or `--raw`) |
| `130` | `INTERRUPTED` | Interrupted by `SIGINT` / Ctrl-C (`KeyboardInterrupt` / Click `Abort`) |

### 5.6 Thin additive server and Studio enhancements (Wave 3)

Wave 3 adds two small, backwards-compatible touches on top of `PRD-299`:

1. **CLI trace attribution (`orchestrator/api/mcp_server.py`, `orchestrator/services/mcp_server/runner.py`).**
   - Read optional `X-Automatos-Client` header, strictly validated against `^(cli|mcp)/[0-9A-Za-z._-]{1,32}$` (missing/invalid values default to `mcp`).
   - Use the validated client kind (`cli` or `mcp`) as the prefix of the backend trace string (`cli:{principal}:{name}` vs `mcp:{principal}:{name}`), while keeping `telemetry_source = "server_key"` unchanged so every existing analytics exclusion and safety invariant from `PRD-299` US-104 holds verbatim.
   - **Note on resumed approvals:** `resume_for_key` (`runner.py:122-146`) runs when a person clicks Approve in Studio with no CLI request headers, so resumed approved calls continue to log `mcp:{principal}:{name}` (only the initial CLI request logs `cli:`).
2. **Studio key creation snippet (`frontend/components/settings/sections/api-keys/connect-client-lines.tsx`, `connect-client-model.ts`, `copy.ts`).**
   - Inside `ConnectClientLines` (shown once on server-key creation when `mcp:connect` is ticked), add a third paste-ready copy block beside the JSON config and `claude mcp add` blocks that **does not put the key into shell history** (consistent with D5):
     ```sh
     automatos auth login --url "https://<your install's API>"
     ```
     followed by a one-line helper note: *"Paste the key above at the hidden prompt. For CI pipelines, set `AUTOMATOS_URL` and `AUTOMATOS_API_KEY` from your CI secret store."*
   - Update `CONNECT_TITLE` in `copy.ts` to `"Connect an AI client or CLI"` (noting that `CONNECT_TITLE` is shared by both the create-form checkbox in `connect-client-field.tsx` and the heading in `ConnectClientLines`, so both places and their Vitest assertions update together), keeping the underlying `mcp:connect` scope and `MCP_SERVER_ENABLED` gate unchanged.

### 5.7 Coding-agent guide and CLI-vs-MCP token benchmark (Wave 4)

- **`automatos agent-guide` & runbook (`docs/runbooks/automatos-cli.md`).** A concise `<= 250`-token instruction block that can be dropped into `CLAUDE.md`, `AGENTS.md`, or a coding-agent skill so the agent knows how to discover actions (`automatos find`, `automatos actions describe`), invoke them (`automatos call ... --json`), and interpret exit code `3` (waiting on human approval) and exit code `8` (truncated output).
- **Empirical token benchmark (`clients/automatos-cli/scripts/benchmark_cli_vs_mcp.py`).** Runs offline **in-process against the backend's `ActionRegistry` + `tools_for()`** (identical methodology to `orchestrator/scripts/mcp_tool_list_size.py`: compact JSON bytes / 4) across a canonical 5-turn developer workflow (board snapshot → create task → search documents → run playbook → inspect approval) comparing:
  1. MCP default short list (schema bytes/turn × 5 turns)
  2. MCP `?tools=all` (schema bytes/turn × 5 turns)
  3. `automatos` CLI + `agent-guide` (guide tokens × 5 turns + actual on-demand `find` / `describe` stdout sizes for the workflow's actions)
- Results are published in `docs/runbooks/automatos-cli.md` and evaluated against §9's decision thresholds.

---

## 6. Waves and user stories

### Wave 1 — Core CLI, client library, auth, universal actions, and exit codes

*Zero backend changes; works immediately against any install carrying PRD-299 Waves 1–5 (`main` after `7b3c45f78`).*

- **US-302-01 — Package skeleton and `McpClient` JSON-RPC transport.**
  - Create `clients/automatos-cli/` (`pyproject.toml`, `automatos` entry point, `McpClient` over `httpx`).
  - AC: URL normalization, HTTPS enforcement (with localhost/explicit opt-in), `Authorization: Bearer` + `X-Automatos-Client` headers, `ping`/`tools/list`/`tools/call` unwrapping, `\n…(truncated)` detection (exit `8`), client-side payload size guards, safe retry policy (429 everywhere; 5xx/timeout only on `ping`/`tools/list`/`find_action`/`list_approvals`/`get_approval`), and zero secret leakage in errors/logs.
- **US-302-02 — Host-bound profile config (`0600`) and `auth` / `profile` commands.**
  - Implement `auth login` (hidden TTY prompt + `--api-key-stdin`, immediate `ping` + `tools/list` check with clear diagnostic on `404`/`405`), `auth status`, `auth logout`, and `profile list|use|remove`, plus strict precedence (`flags > env > profile > default_profile`) and host-bound key guard.
  - AC: Refuses group/world-readable `config.toml` on POSIX; creates config dir `0700` and file `0600`; refuses to send a profile's stored key to a different `--url` / `AUTOMATOS_URL` origin; never accepts raw key in argv flags; masks key in `auth status`.
- **US-302-03 — Universal action discovery and execution (`find`, `actions`, `call`).**
  - Implement `automatos find`, `automatos actions list`, `automatos actions describe`, and `automatos call` with `-p k=v`, `-p k:=<json>`, and `--input @file.json|-`.
  - AC: Lists and calls any action the active key's scopes open; returns exit `1` on tool `isError` (without string-matching server sentences), exit `2` on HTTP `401`/`403`/`404`/`405`, exit `3` on `waiting_on_a_person`, and exit `8` on truncated output.
- **US-302-04 — Output formatting (`--json`, `--quiet`, `--raw`, TTY tables) and exit codes (`0`–`8`, `130`).**
  - AC: `stdout` contains only valid JSON under `--json`, only IDs under `-q`, and readable tables on TTY; all diagnostics/errors go to `stderr`; `SIGINT` maps to `130`; every exit code `0`–`8` and `130` covered by unit tests.
- **US-302-05 — In-process ASGI contract tests against real `POST /api/v1/mcp`.**
  - AC: Pytest suite drives `automatos` CLI commands via `httpx.ASGITransport` against the real FastAPI app, real Postgres, and real scoped server keys (verifying `404` when `MCP_SERVER_ENABLED=false`, `401`/`403`, scoped read/write calls, `isError` exit `1`, and `waiting_on_a_person` exit `3`).

### Wave 2 — Curated domain commands, approval waiting, and long-running chat

- **US-302-06 — Approvals commands and CI wait loop (`approvals list|get|wait` and `--wait`).**
  - AC: Pre-checks `tools/list` for `get_approval` before executing a `--wait` mutation (exits `2` upfront if `approvals:read` is missing). Polls `get_approval` with capped backoff and `Retry-After` handling; on `status == "approved"` with `yours: true`, keeps polling until `outcome` is non-null (or `answer` is non-null for questions), then exits `0` on `outcome.success == true` or `1` on `outcome.success == false`; exits `0` ("approved only") when `yours` is `false`/omitted; exits `4` on `denied`/`revoked`, `5` on `expired`, `6` on `--timeout`.
- **US-302-07 — Keyed chat with lean agents (`automatos chat`).**
  - AC: Calls `chat_with_agent` once with an auto-generated UUID `idempotency_key` (unless passed via `--idempotency-key`) and a default HTTP read timeout of `120 s` (`> TURN_WAIT_SECONDS = 90`); never auto-polls or silently re-runs; on `isError` (exit `1`) or transport timeout/`504` (exit `7`), prints the `idempotency_key` and exact-arguments repeat guidance (warning not to add `--chat-id`) to `stderr`; supports `--chat-id`, `--model`, `--end-user`, and `--stdin`.
- **US-302-08 — Curated Board, Agents, Playbooks, and Missions verbs.**
  - Implement `tasks` (`snapshot`, `list`, `get`, `create`, `update`, `move`, `assign`), `agents` (`list`, `get`, `status`), `playbooks` (`list`, `get`, `run`), and `missions` (`list`, `get`, `create`).
  - AC: Declaratively registered in `automatos_cli.verbs`, supports `--json` / `-q`, and passes in-process contract tests against real `POST /api/v1/mcp`.
- **US-302-09 — Curated Documents, Deliverables, and Memory verbs.**
  - Implement `docs` (`list`, `search`, `read`), `deliverables` (`list`, `get`), and `memory` (`search`, `store`, `profiles`).
  - AC: Passes in-process contract tests with scoped keys; missing scope fails with exit `1` (`isError`) and zero side effects.
- **US-302-10 — Backend CI verb-and-parameter parity test (`orchestrator/tests/test_prd302_cli_verb_parity.py`).**
  - AC: Lives in `orchestrator/tests/` so it runs on every backend PR, loading stdlib-only `clients/automatos-cli/src/automatos_cli/verbs.py` by file path via `importlib.util.spec_from_file_location` (zero extra deps in the orchestrator test environment). Asserts every action name in `verbs.py` exists in `core.security.server_key_actions.OFFERED` (or `scoped_route_tools()`), AND every parameter name each curated verb sends exists in that action's live `inputSchema["properties"]` (and required parameters are supplied).

### Wave 3 — Studio key screen snippet and CLI trace attribution

- **US-302-11 — Backend `X-Automatos-Client` trace prefix (`api/mcp_server.py`, `services/mcp_server/runner.py`).**
  - AC: Valid `X-Automatos-Client: cli/<version>` logs `cli:{principal}:{name}` on the request; missing/invalid header defaults to `mcp:{principal}:{name}`; `telemetry_source` stays `"server_key"`; resumed approved calls (`resume_for_key`, no request headers) remain `mcp:`; existing `PRD-299` tests remain 100% green.
- **US-302-12 — Studio shell-history-safe CLI setup block in `ConnectClientLines`.**
  - AC: Creating a server key with `mcp:connect` displays `automatos auth login --url "<address>"` (no literal secret in the copied shell command) plus the CI `AUTOMATOS_URL` / `AUTOMATOS_API_KEY` note alongside the JSON and `claude mcp add` blocks; covered by Vitest unit tests in `frontend/components/settings/sections/api-keys/__tests__/`.

### Wave 4 — Runbook, coding-agent skill, token benchmark, and PyPI publishing

- **US-302-13 — User & CI runbook + `automatos agent-guide`.**
  - Write `docs/runbooks/automatos-cli.md` (install via `uvx --from automatos-cli automatos` / `pipx` / `pip`, quickstart, GitHub Actions approval-gate example, exit code table, troubleshooting) and implement `automatos agent-guide`.
  - AC: Every command shown in the runbook is verified against `automatos --help` / subcommand `--help` in a test; `automatos agent-guide` output is asserted `<= 250` estimated tokens (`len(text) / 4`).
- **US-302-14 — Reproducible CLI-vs-MCP token benchmark (`clients/automatos-cli/scripts/benchmark_cli_vs_mcp.py`).**
  - AC: Runs offline in-process against `ActionRegistry` + `services.mcp_server.catalogue.tools_for()` (no live server required), prints the 5-turn comparison table (MCP default vs MCP `?tools=all` vs CLI + `agent-guide`), and records measured numbers in `docs/runbooks/automatos-cli.md`.
- **US-302-15 — CI test lane and PyPI OIDC release workflow.**
  - Add `automatos-cli-tests` job to `.github/workflows/test.yml` (Linux + Windows, following the existing `CLI host on Windows` lane pattern; unit + in-process ASGI contract + Ruff/shape checks) and `.github/workflows/release-cli.yml` (triggered on `cli-v*` tags, builds wheel/sdist, smoke-tests install in a clean venv, publishes `automatos-cli` to PyPI via OIDC Trusted Publishing).

---

## 7. Changes that need the maintainer's yes

- **New `clients/automatos-cli/` package and `.github/workflows/test.yml` lane (Wave 1 / Wave 4).** Introduces a small standalone Python package tested alongside `orchestrator/` (and `orchestrator/tests/test_prd302_cli_verb_parity.py` running on backend PRs).
- **Trace prefix in `orchestrator/api/mcp_server.py` and `orchestrator/services/mcp_server/runner.py` (Wave 3).** Small additive header parse (`X-Automatos-Client`); does not alter auth, scopes, or `telemetry_source`.
- **Key creation screen copy and CLI copy block in `frontend/components/settings/sections/api-keys/` (Wave 3).** Adds one shell-history-safe block inside `ConnectClientLines`.
- **PyPI package registration (`automatos-cli`) with GitHub OIDC Trusted Publishing (Wave 4).** One-time setup by repo/PyPI maintainer (currently unregistered on PyPI; should be claimed before Wave 4).

---

## 8. Decisions

| # | Decision | Recommended (stands unless changed) |
|---|---|---|
| D1 | Transport protocol | **Talk directly to `POST /api/v1/mcp` (JSON-RPC 2.0 over HTTPS).** Zero new server execution path, zero security drift, compatible with the first release carrying PRD-299 Waves 1–5 (after `v0.17.0`; `main` since `7b3c45f78`) |
| D2 | Scope and feature gate | **Reuse `mcp:connect` and `MCP_SERVER_ENABLED`.** A server key that can connect over MCP can connect from the CLI under the exact same area scopes; no migration or duplicate `cli:connect` scope |
| D3 | Language and runtime | **Python `>=3.10` with `httpx` + `click` (plus a tiny TOML writer and `tomli` only on 3.10).** Shares language, lint/shape gates, and CI with `orchestrator/`, enabling in-process FastAPI ASGI contract tests. A Go static binary can follow later if zero-Python container demand justifies a second toolchain |
| D4 | Repository location | **`clients/automatos-cli/` inside `AutomatosAI/automatos-ai`.** Avoids confusion with `services/cli-host/` (PRD-234) while keeping `orchestrator/tests/test_prd302_cli_verb_parity.py` and in-process contract tests atomic with backend changes |
| D5 | Auth and secret handling | **Server keys only, host-bound to profile origin** (`AUTOMATOS_API_KEY` env var, `0600` XDG `config.toml` profiles, hidden TTY prompt, `--api-key-stdin`). No `--api-key` argv flag; Studio snippet uses `automatos auth login --url ...` (zero shell-history leak). Optional OS keychain (`keyring`) deferred as a future enhancement; OAuth browser login waits on `PRD-299` D5 |
| D6 | Command design | **Two-tier:** curated verbs for the everyday 80% (`tasks`, `approvals`, `agents`, `chat`, `playbooks`, `missions`, `docs`, `deliverables`, `memory`) + universal schema-driven `find`, `actions`, and `call` for 100% of offered actions |
| D7 | Human-in-the-loop approvals | **Read and wait only** (inherits `PRD-299` D3). Upfront `approvals:read` pre-check on `--wait` (exit `2` if missing); exit `3` when waiting without `--wait`; `--wait` / `approvals wait` polls `get_approval` until `outcome` is non-null (`yours: true`) or terminal decision (`0`/`1`/`4`/`5`/`6`) |
| D8 | Auto vs lean agents | **Lean agents only** (inherits `PRD-299` D2). `automatos chat` calls `chat_with_agent` with a lean agent's public id; Auto remains a signed-in person's |
| D9 | Long-running `chat_with_agent` turns | **Automatic UUID `idempotency_key`, `120 s` HTTP read timeout, and no auto-poll in Waves 1–2.** On `isError` (exit `1`) or transport timeout/`504` (exit `7`), prints `idempotency_key` and exact-arguments repeat guidance so the caller repeats knowingly without string-matching server text or risking silent double-spend on failed turns. Automated polling waits for a future server-side read-only turn-status / `rerun: false` contract |
| D10 | Output streams and formats | **Strict stdout/stderr separation.** Human tables on TTY (respecting `NO_COLOR`), `--json` (never broken JSON — truncated responses exit `8`), `-q`/`--quiet` (ID-only), and `--raw` |
| D11 | Exit codes | **Deterministic contract `0`–`8` and `130`** (§5.5). Exit `2` covers HTTP `401`/`403`/`404`/`405` + usage/pre-checks; exit `1` covers all tool `isError` results (zero string-matching of server sentences); exit `8` covers `\n…(truncated)` responses; `130` covers `SIGINT` |
| D12 | Server-side client attribution | **Optional `X-Automatos-Client: cli/<version>` header** logging `cli:{principal}:{name}` in backend traces while keeping `telemetry_source = "server_key"` (resumed approved calls remain `mcp:`) |
| D13 | Large binary / workspace archive transfers | **Out of scope.** `POST /api/v1/mcp` caps bodies at `1 MiB`; archive export/import stays on `orchestrator/api/workspace_move.py` / Studio export **[T]** (and upcoming `orchestrator/scripts/workspace_move.py` in `#1903` **[I]**) |
| D14 | Package distribution | **PyPI `automatos-cli`** via GitHub OIDC Trusted Publishing (`uvx --from automatos-cli automatos`, `pipx install automatos-cli`, `pip install automatos-cli`). Homebrew formula deferred until post-adoption |

---

## 9. How we will know it worked

- **Developer workflow:** A developer installs `automatos-cli`, runs `automatos auth login --url ...`, lists board tasks, files a task with `-q` to capture its ID, searches documents, and chats with a lean agent — with Studio closed.
- **CI approval gate:** A GitHub Actions job files a ticket on build failure (`--json`) and another job gates deployment on a human approval in Studio (`automatos call ... --wait` / `automatos approvals wait <id>`), waiting until `outcome` is recorded and exiting `0` only on `outcome.success == true`, `1` on execution failure, and `4` on denial — never deciding the approval itself.
- **Scope & host-binding enforcement:** A key holding only `tasks:read` + `mcp:connect` sees only `tasks:read` actions in `automatos actions list`, fails with exit `1` (`isError`) on `tasks create` with zero side effects, and refuses `--wait` upfront with exit `2`. Pointing `--url` at a different origin refuses to send the profile's stored key (exit `2`).
- **Backend drift protection:** Renaming an action *or* any parameter referenced by a curated CLI verb fails `orchestrator/tests/test_prd302_cli_verb_parity.py` on the backend PR itself.
- **Schema-overhead sanity check & real-agent evaluation:** `benchmark_cli_vs_mcp.py` verifies the static schema-overhead sanity check (**>= 50% reduction** in estimated schema tokens over 5 turns vs MCP's default short list for a read-and-write key, **>= 90%** vs `?tools=all`). Settling `IDEA-023`'s full CLI-vs-MCP hypothesis (including extra discovery turns and tool calls) requires the live coding-agent evaluation noted in §10 (pass criterion: net total input tokens including discovery turns lower than MCP default on the same 5-task suite).
- **Adoption signal (post-release):** Weekly active workspaces making `cli:`-traced calls (via D12's trace prefix), tracked alongside MCP calls to measure real developer and CI uptake from `IDEA-023`.
- **Safety invariant:** Every `PRD-299` safety rule holds — no CLI call is ever recorded as an admin's or as directed by a person.

---

## 10. Not checked

- **Live end-to-end run against a deployed install.** Wave 1–2 tests verify the CLI in-process against the real FastAPI `POST /api/v1/mcp` app and Postgres; a live smoke run against a deployed HTTPS install (and behind a corporate HTTP proxy) will be checked during Wave 4 before tagging `cli-v0.1.0`.
- **PyPI package reservation.** `automatos-cli` returns `404` on PyPI as of 12 Dec 2026 (unregistered). A maintainer should register the package and bind GitHub OIDC Trusted Publishing before Wave 4 ships.
- **Windows terminal and config permissions.** POSIX `0600` permission checks do not apply identically on Windows NTFS ACLs; Windows path handling (`%APPDATA%`) and encoding will be verified on a Windows CI runner (following `.github/workflows/test.yml`'s existing `CLI host on Windows` lane) before GA.
- **Real coding-agent benchmark runs.** `benchmark_cli_vs_mcp.py` estimates tokens via `bytes / 4` (matching `PRD-299` §6) rather than running a paid model's live tokenizer; real end-to-end Claude Code / Codex turn-count and retry behaviour will be evaluated after Wave 4 ships.
