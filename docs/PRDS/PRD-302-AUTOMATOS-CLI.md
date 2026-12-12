# PRD-302: Automatos CLI — driving a workspace from the command line alongside MCP

**Status:** Draft for review, 12 Dec 2026. Decisions D1 to D14 (§8) carry recommendations and stand unless changed.
**Owner:** Dave · **Reviewer:** Gerard
**Grounded on:** `automatos-ai` `main @ 286fec43a`, read on 12 Dec 2026. 302 is the next free number: 300 is on `main`, 301 is held by open pull requests `#1905` and `#1907`, and no open pull request, remote branch, or worktree holds 302.
**Labels:** **[T]** read in code at `286fec43a`; **[I]** intended, to be confirmed during build; **[?]** open for decision.
**Relates to:** `PRD-299` (Automatos over MCP — the server-key route, action catalogue, approvals, and `chat_with_agent`), `PRD-274` (server keys, scopes, rate limits, and keyed chat), `PRD-273` (host-side `orchestrator/scripts/workspace_move.py`, distinct from this remote user/CI CLI), `PRD-64` (platform actions and dispatcher), `PRD-193` (confirmation gate and approval grants), `IDEA-023` (MCP both ways — command-line companion alongside MCP).
**Type:** Companion client + thin additive surface. `PRD-299` already built the hardened server-key execution boundary (`POST /api/v1/mcp`, 266 offered platform actions across 59 scopes, 3 scoped route tools, `find_action` / `run_action`, read-only guards, rate limits, and human-in-the-loop approvals). This PRD builds the `automatos` command-line client directly on top of that boundary, adds ergonomic domain commands and CI primitives (`--json`, `--quiet`, deterministic exit codes, `approvals wait`, long-running `chat` replay), surfaces CLI setup lines on Studio's key screen alongside MCP, and benchmarks CLI vs MCP token overhead for coding agents.

---

## 1. Introduction

`PRD-299` opened an Automatos workspace's full action catalogue to external AI clients over Streamable HTTP MCP (`POST /api/v1/mcp`). An owner can now connect Claude Code or another MCP client with a scoped server key to read the board, file tasks, trigger Playbooks, search documents, and chat with a lean agent.

Three important callers still cannot use MCP cleanly:

1. **Shell scripts, CI pipelines, and GitHub Actions.** Filing a board ticket when a build fails, triggering a Playbook after a release, or blocking a deploy job until a human grants an approval in Studio requires a composable command-line binary with deterministic exit codes and `--json` / `--quiet` output — not hand-crafted JSON-RPC `curl` payloads.
2. **Developers and operators working in a terminal.** Inspecting board state, listing pending approvals, searching workspace documents, or kicking off a Mission should be a one-line shell command without leaving the terminal or opening an AI chat client.
3. **Coding agents with shell access (Claude Code, Codex, Gemini CLI, Antigravity).** Over MCP, even `PRD-299`'s short default tool list adds ~3,900 schema tokens to every turn for a read-and-write key (and ~60,000 tokens with `?tools=all`). Driving the same workspace through a shell CLI with a compact ~200-token skill snippet lets a coding agent pay near-zero per-turn schema overhead and pull action schemas only on demand.

Because `POST /api/v1/mcp` is stateless Streamable HTTP JSON-RPC 2.0 with live JSON Schema introspection (`?tools=all`), the `automatos` CLI does not need a second backend execution path, a second auth gate, or a duplicate permission model. It speaks directly to the same `PRD-299` endpoint using the same scoped server key, inheriting every security, rate-limit, approval, and audit invariant automatically.

---

## 2. What exists today

| | What is there | Where |
|---|---|---|
| Server-key MCP route | `POST /api/v1/mcp`. Stateless Streamable HTTP (POST-only; GET/DELETE answer 405). Off by default behind `MCP_SERVER_ENABLED`. Requires a server key with `mcp:connect`. Body cap `MAX_BODY_BYTES = 1 MiB`. Charges each `tools/call` after the first in a batch to the key's RPM limit | `orchestrator/api/mcp_server.py` **[T]** |
| Wire protocol | JSON-RPC 2.0 answering `initialize`, notifications, `tools/list`, `tools/call`, and `ping`. Tool failures return `isError` results rather than protocol errors. Protocol versions `2025-11-25` down to `2024-10-07` | `orchestrator/services/session_tools_rpc.py` **[T]** |
| Live action catalogue & schemas | 266 offered platform actions across 59 scopes (`SCOPE_OF` 164 + `ROUTE_SCOPE_OF` 102; 82 explicitly excluded in `EXCLUDED`). `tools/list` returns 12 default actions (`LISTED_BY_DEFAULT`) + scoped route tools + `find_action` & `run_action`; `?tools=all` returns every callable action with full `inputSchema`, `description`, and `annotations` (`readOnlyHint`, `destructiveHint`) | `orchestrator/core/security/server_key_actions.py`, `server_key_route_actions.py`, `server_key_excluded.py`, `services/mcp_server/catalogue.py` **[T]** |
| Single execution & audit floor | `run_tool` runs inside `mcp_server_slot` (`MCP_SERVER_CONCURRENCY`, default 6) on `turn_surface(SERVER_KEY, scopes, key=...)`. Read actions run under `core.read_only_call`. Every call logs under `telemetry_source = "server_key"` with trace `mcp:{principal}:{name}` and no human actor | `orchestrator/services/mcp_server/runner.py` **[T]** |
| Human-in-the-loop approvals | Actions requiring confirmation or listed in `WAITS_FOR_A_PERSON` never execute immediately; the route returns `{"success": true, "waiting_on_a_person": true, "approval_id": <int>, "status": "pending", ...}`. `list_approvals` and `get_approval` (`approvals:read`) read status and `executed_result` once granted in Studio; no key tool decides an approval | `orchestrator/services/mcp_server/approvals.py`, `approval_reads.py`, `route_tools.py` **[T]** |
| Keyed chat with lean agents | `chat_with_agent` (`agents:chat`) accepts `agent_id` (public id, lean agents only — never Auto), `message`, and optional `chat_id`, `model`, `end_user_id`, `idempotency_key`. Waits up to `TURN_WAIT_SECONDS = 90`; if still running, replaying with the same `idempotency_key` reads the completed answer. Max arguments `100,000` chars | `orchestrator/services/mcp_server/chat.py` **[T]** |
| Argument size bounds | `MAX_ARGUMENTS_CHARS = 8,000` for reads / route tools; `MAX_WRITE_ARGUMENTS_CHARS = 200,000` for writes | `orchestrator/services/mcp_server/caller.py` **[T]** |
| Studio key creation screen | `GET /api/api-keys/scopes` returns scopes by category, actions per scope, presets, and `mcp: { enabled, path, scope }`. When a server key with `mcp:connect` is created, `ConnectClientLines` renders the MCP URL, a JSON config block, and a `claude mcp add` command once | `orchestrator/api/api_keys.py`, `services/key_scope_choices.py`, `frontend/components/settings/sections/api-keys/connect-client-lines.tsx` **[T]** |
| MCP token-cost measurement | `python -m scripts.mcp_tool_list_size [scope ...]` estimates schema tokens (compact JSON bytes / 4) for default vs `?tools=all` | `orchestrator/scripts/mcp_tool_list_size.py`, `docs/runbooks/connect-an-ai-client-over-mcp.md` **[T]** |
| HTTP client library in repo | `httpx>=0.27.0,<1.0.0` is already pinned in `orchestrator/requirements.in` | `orchestrator/requirements.in` **[T]** |
| Remote user/CI CLI | **None.** `orchestrator/scripts/workspace_move.py` (PRD-273) and `orchestrator/scripts/mcp_tool_list_size.py` are host-side admin scripts, not a remote CLI package. No `cli/` package or `automatos` binary exists | repo root `main @ 286fec43a` **[T]** |

---

## 3. What stops a developer, CI pipeline, or shell agent today

1. **No installable `automatos` command.** Calling Automatos from a terminal or GitHub Actions requires writing raw JSON-RPC 2.0 `curl` commands by hand and parsing nested MCP `content[0].text` envelopes with `jq`.
2. **No safe local profile/key management.** Developers working across local, staging, and production workspaces have no standard config store (`0600` permissions, named profiles, env-var overrides) or connectivity check (`auth status`).
3. **No CI wait primitive for human approvals.** When a server-key write returns `waiting_on_a_person: true` with an `approval_id`, there is no built-in polling loop with rate-limit backoff and distinct exit codes (`pending` vs `approved` vs `denied` vs `expired` vs `timeout`).
4. **No seamless handling of >90s `chat_with_agent` turns.** `chat_with_agent` stops waiting after `TURN_WAIT_SECONDS = 90` and instructs the caller to replay with the same `idempotency_key`; scripting that loop by hand is error-prone.
5. **No Studio setup snippet for CLI callers.** The "API Key Created" box shows MCP JSON and `claude mcp add`, leaving CLI and CI users to assemble `AUTOMATOS_URL` and `AUTOMATOS_API_KEY` themselves.
6. **Unverified token-cost comparison.** We know `PRD-299`'s MCP tool lists cost ~1,200–3,900 tokens/turn (default) or ~3,500–60,000 tokens/turn (`?tools=all`), but we have not yet measured the end-to-end token cost of driving the same multi-step workflow through a shell CLI.

---

## 4. Goals and non-goals

### Goals

- **One security boundary, zero drift (D1, D2).** The CLI calls `POST /api/v1/mcp` using the same PRD-274/PRD-299 server key (`mcp:connect` + area scopes). Every scope check, read-only guard, rate limit, concurrency cap, approval wait, and audit log rule enforced for MCP holds identically for the CLI.
- **Zero-upgrade compatibility on day one.** Wave 1 and Wave 2 require no backend changes and work immediately against any Automatos install with `MCP_SERVER_ENABLED=true`.
- **100% action coverage + ergonomic everyday verbs (D6).** Ship curated domain subcommands (`tasks`, `approvals`, `agents`, `chat`, `playbooks`, `missions`, `docs`, `deliverables`, `memory`) alongside universal schema-driven discovery and execution (`find`, `actions list`, `actions describe`, `call`) so every one of the 266+ offered actions is reachable immediately and newly added actions work without waiting for a CLI release.
- **First-class CI/CD and shell composability (D10, D11).** Strict stdout/stderr separation, deterministic exit codes (`0`–`7`, with exit code `3` reserved for `waiting_on_a_person`), `--json`, `-q`/`--quiet`, `--raw`, `@file`/`-` stdin input, `approvals wait`, and `--wait` on mutating calls.
- **Safe local credential handling (D5).** Named profiles in `$XDG_CONFIG_HOME/automatos/config.toml` (`0600`), env-var overrides (`AUTOMATOS_URL`, `AUTOMATOS_API_KEY`), `--api-key-stdin` for secret piping, refusal to read group/world-readable config files, and redaction of keys from logs and errors.
- **First-class coding-agent experience + measured token cost (Wave 4).** Ship a compact agent guide (`<= 250` tokens) and a reproducible benchmark comparing CLI vs MCP token usage across representative multi-step workflows.
- **In-process contract testing in CI (D3, D4).** Run CLI tests directly against the real FastAPI `POST /api/v1/mcp` app via `httpx.ASGITransport` and hold curated CLI verbs to `core/security/server_key_actions.py` in CI so action renames never silently break the CLI.

### Non-goals (this PRD)

- **OAuth / interactive browser login.** Keys only here, matching `PRD-299` D5. Browser sign-in (OIDC/Clerk) waits on the same platform decision.
- **Talking to Auto or deciding approvals.** Strictly inherits `PRD-299` D2 (lean agents only) and D3 (keys list/wait on approvals; only a signed-in person grants or denies in Studio).
- **App tools (Composio / MCP-out) and admin/super-admin actions.** Strictly inherits `PRD-299` D9 and D12.
- **A second `/api/v1/cli` execution path or raw REST route wrappers.** All operations stay behind the single audited action catalogue (`PRD-299` D4).
- **Large binary uploads/downloads (>1 MiB).** `POST /api/v1/mcp` caps bodies at `1 MiB`. Full workspace archive export/import remains in Studio and `orchestrator/scripts/workspace_move.py` (`PRD-273`).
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
  - `tools/list` — fast check of key reachability; `tools/list` with `?tools=all` for `actions list`, `actions describe`, and schema lookup.
  - `tools/call` — invokes either a scoped route tool (`list_approvals`, `get_approval`, `chat_with_agent`), `find_action`, `run_action`, or an offered action directly.
- **Response unwrapping.** `services/session_tools_rpc.py` wraps tool outputs inside MCP's `result.content[0].text` (JSON text) and marks failures with `result.isError = true` **[T]**. `McpClient` parses that JSON payload once, detects `waiting_on_a_person: true`, detects `isError` / `success: false`, and surfaces typed client exceptions (`AuthError`, `PermissionError`, `RouteDisabledError`, `RateLimitError`, `ApprovalRequired`, `ActionError`, `PayloadTooLargeError`).
- **Client-side pre-flight bounds.** Before sending, `McpClient` enforces the server's documented limits (`MAX_BODY_BYTES = 1 MiB`, `MAX_WRITE_ARGUMENTS_CHARS = 200,000`, `MAX_CHAT_ARGUMENTS_CHARS = 100,000`) with actionable error messages rather than opaque `413` failures.
- **Retries and rate limits.** Read-only calls (`ping`, `tools/list`, `find_action`, `list_approvals`, `get_approval`, and actions with `readOnlyHint: true`) retry transient `429` / `502` / `503` / `504` up to 3 times honoring `Retry-After` (capped at 30s). Mutating calls never auto-retry unless they carry an explicit `idempotency_key`.
- **Testable transport injection.** `McpClient` accepts an optional `httpx.BaseTransport`, allowing `cli/tests/` and `orchestrator/tests/` to exercise the full CLI against FastAPI's real `POST /api/v1/mcp` route in-process via `httpx.ASGITransport`.

### 5.2 Package layout, language, and distribution (Wave 1)

- **Location:** `cli/` at the root of `AutomatosAI/automatos-ai`:
  ```text
  cli/
    pyproject.toml
    README.md
    src/automatos_cli/
      __init__.py
      main.py           # Click root group, global flags (--json, -q, --raw, --profile, --url)
      config.py         # XDG config.toml loading, 0600 guard, profile resolution, env precedence
      client.py         # McpClient (JSON-RPC 2.0 over httpx, error/approval unwrapping, retries)
      output.py         # TTY table/text renderer, --json, --quiet, --raw, NO_COLOR, secret redaction
      exit_codes.py     # Canonical ExitCode IntEnum (0..7)
      params.py         # Typed k=v, k:=<json>, @file, and stdin parameter parser
      waiting.py        # Approval polling loop (backoff + Retry-After) & chat idempotency replay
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
    tests/
      ...
  ```
- **Runtime:** Python `>=3.10`. Two pure-Python runtime dependencies only: `httpx>=0.27,<1.0` and `click>=8.1,<9.0` (using stdlib `tomllib` on Python 3.11+ and optional `tomli` marker only for Python 3.10). Zero native C extensions, fast cold start, trivial supply-chain audit.
- **Console script:** `automatos = "automatos_cli.main:cli"`. Shell completions for `bash`, `zsh`, and `fish` come out of the box via Click (`_AUTOMATOS_COMPLETE`).
- **PyPI package name:** `automatos-cli` (installable via `uvx automatos-cli`, `pipx install automatos-cli`, `pip install automatos-cli`, or `pip install -e ./cli` in development).
- **Code standards:** Every Python file in `cli/src/` obeys `automatos-ai`'s existing shape and complexity gates (`<= 800` lines/file, `<= 50` code lines/function, nesting `<= 4`, Ruff `C901 <= 10`).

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
- **Resolution order (highest wins):**
  1. CLI flags (`--url`, `--profile`, `--timeout`) and environment variables (`AUTOMATOS_URL`, `AUTOMATOS_API_KEY`, `AUTOMATOS_PROFILE`, `AUTOMATOS_TIMEOUT`, `AUTOMATOS_OUTPUT`).
  2. Selected named profile in `config.toml`.
  3. `default_profile` in `config.toml`.
- **Credential safety:**
  - There is **no** `--api-key <secret>` command-line flag by default (prevents secrets leaking into shell history and `ps` process listings). Scripts and CI pass `AUTOMATOS_API_KEY` via environment variable or pipe the secret to `automatos auth login --url ... --api-key-stdin`.
  - Config directory is created with mode `0700` and `config.toml` with mode `0600` on POSIX. If `config.toml` is readable by group or others (`mode & 0o077 != 0`), the CLI refuses to load keys and prints the exact `chmod 600` fix (bypassable only with `AUTOMATOS_ALLOW_INSECURE_CONFIG=1`).
  - Every key value is scrubbed from `--verbose` HTTP logs, error messages, and unhandled tracebacks.
- **Commands:**
  - `automatos auth login [--profile default] [--url <url>] [--api-key-stdin]` — prompts with hidden input (or reads stdin), validates via `ping` + `tools/list`, writes profile atomically (`0600`).
  - `automatos auth status` — prints active profile, resolved endpoint URL, masked key prefix, server reachability (`ping`), whether the key can call actions, and total callable tool count (from `tools/list?tools=all`).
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

Every curated command is a thin, tested adapter over a specific offered action or scoped route tool (never a custom backend route):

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

Every action name above was verified in `core/security/server_key_actions.py` / `server_key_route_actions.py` at `286fec43a` and will be locked by a CI parity test (`test_cli_curated_verbs_exist_in_server_key_actions`) so no curated verb can drift from the backend registry.

#### Approval waiting (`--wait` and `automatos approvals wait <id>`)

1. Any mutating command (`call`, `tasks create`, `playbooks run`, etc.) inspects the parsed tool result for `waiting_on_a_person: true` and `approval_id`.
2. **Without `--wait`:** prints the approval payload (`stdout`, JSON if `--json`, `approval_id` only if `-q`), prints a concise notice to `stderr` (`Approval #<id> is waiting for a person in Studio. Run 'automatos approvals wait <id>' to wait for the decision.`), and exits with code **`3`**.
3. **With `--wait`** (or standalone `automatos approvals wait <id>`): polls `get_approval(approval_id=<id>)` starting at `--interval` (default `3s`) with bounded backoff up to `10s` (honoring `429 Retry-After` and `--timeout`, default `600s`):
   - `status == "approved"` → prints `executed_result` (if present and successful → exit `0`; if the resumed execution itself failed → print error to `stderr` and exit `1`).
   - `status in ("denied", "revoked")` → prints status to `stderr` and exits `4`.
   - `status == "expired"` → prints status to `stderr` and exits `5`.
   - `--timeout` elapsed → prints timeout notice with `approval_id` to `stderr` and exits `6`.
4. The CLI never attempts to approve, deny, or revoke an approval (`PRD-299` D3).

#### Long-running `chat_with_agent` turns

- `automatos chat <agent_public_id> "<message>"` automatically generates a UUIDv4 `idempotency_key` unless the caller supplies `--idempotency-key`.
- Because `services/mcp_server/chat.py` waits up to `TURN_WAIT_SECONDS = 90` per call and replays the saved reply when called again with the same `idempotency_key` **[T]**, the CLI detects the `"still running"` answer and transparently re-invokes `chat_with_agent` with the identical arguments + `idempotency_key` until the reply finishes or `--timeout` (default `300s`) elapses (exit `6`).
- Supports `--stdin` (or `-` as message) so developers and scripts can pipe diffs, logs, or prompts straight into a lean agent (`git diff | automatos chat <agent_id> --stdin`).

### 5.5 Output formats and exit codes (Wave 1)

- **Stream discipline:** Primary data is written exclusively to `stdout`. Spinners, approval wait status lines, warnings, and error messages go exclusively to `stderr`.
- **Modes:**
  - **Default (TTY):** concise aligned tables or readable summaries; honors `NO_COLOR=1` and auto-disables color when `stdout` is not a TTY.
  - **`--json`** (or `AUTOMATOS_OUTPUT=json`): single valid JSON document on `stdout` (tool payload on success/waiting, `{"error": ..., "code": ...}` on failure).
  - **`-q` / `--quiet`**: primary identifier(s) only, one per line, for shell substitution (`ID=$(automatos tasks create --title "Deploy" -q)`).
  - **`--raw`**: raw JSON-RPC response payload for debugging.
- **Deterministic exit codes (D11):**

| Exit code | Name | Meaning |
|---:|---|---|
| `0` | `OK` | Command succeeded (or waited approval was granted and its resumed execution succeeded) |
| `1` | `ACTION_ERROR` | Tool returned `isError` / `success: false`, bad parameters, or resumed approval run failed |
| `2` | `AUTH_OR_USAGE` | Invalid CLI usage, `401` invalid/missing key, `403` missing scope or `mcp:connect`, `404` MCP route disabled, or insecure config permissions |
| `3` | `WAITING_APPROVAL` | Action returned `waiting_on_a_person: true` and `--wait` was not specified |
| `4` | `APPROVAL_DENIED` | Approval was `denied` or `revoked` while waiting |
| `5` | `APPROVAL_EXPIRED` | Approval `expired` while waiting |
| `6` | `TIMEOUT` | Client `--timeout` elapsed while waiting on an approval or long-running `chat_with_agent` turn |
| `7` | `TRANSIENT_ERROR` | `429` rate limit or `5xx` / network failure after bounded retries |

### 5.6 Thin additive server and Studio enhancements (Wave 3)

Wave 3 adds two small, backwards-compatible touches on top of `PRD-299`:

1. **CLI trace attribution (`orchestrator/api/mcp_server.py`, `orchestrator/services/mcp_server/runner.py`).**
   - Read optional `X-Automatos-Client` header, strictly validated against `^(cli|mcp)/[0-9A-Za-z._-]{1,32}$` (invalid values silently default to `mcp`).
   - Use the validated client kind (`cli` or `mcp`) as the prefix of the backend trace string (`cli:{principal}:{name}` vs `mcp:{principal}:{name}`), while keeping `telemetry_source = "server_key"` unchanged so every existing analytics exclusion and safety invariant from `PRD-299` US-104 holds verbatim.
2. **Studio key creation snippet (`frontend/components/settings/sections/api-keys/connect-client-lines.tsx`, `connect-client-model.ts`, `copy.ts`).**
   - Inside `ConnectClientLines` (shown once on server-key creation when `mcp:connect` is ticked), add a third paste-ready copy block beside the JSON config and `claude mcp add` blocks for the CLI:
     ```sh
     printf '%s' '<the server key>' | automatos auth login --url "https://<your install's API>" --api-key-stdin
     ```
     (along with a one-line CI note mentioning `AUTOMATOS_URL` and `AUTOMATOS_API_KEY` env vars).
   - Update the section label copy to include the CLI (`"Connect an AI client or CLI"`), keeping the underlying `mcp:connect` scope and `MCP_SERVER_ENABLED` gate unchanged.

### 5.7 Coding-agent guide and CLI-vs-MCP token benchmark (Wave 4)

- **`automatos agent-guide` & runbook (`docs/runbooks/automatos-cli.md`).** A concise `<= 250`-token instruction block that can be dropped into `CLAUDE.md`, `AGENTS.md`, or a coding-agent skill so the agent knows how to discover actions (`automatos find`, `automatos actions describe`), invoke them (`automatos call ... --json`), and interpret exit code `3` (waiting on human approval).
- **Empirical token benchmark (`cli/scripts/benchmark_cli_vs_mcp.py`).** Counterpart to `orchestrator/scripts/mcp_tool_list_size.py`: measures estimated prompt tokens (`len(compact_json) / 4`, identical methodology to `PRD-299` §6) across a canonical 5-turn developer workflow (board snapshot → create task → search documents → run playbook → inspect approval) comparing:
  1. MCP default short list (`~3,900` schema tokens/turn × 5 turns)
  2. MCP `?tools=all` (`~60,000` schema tokens/turn × 5 turns)
  3. `automatos` CLI + `agent-guide` (`<= 250` tokens/turn + actual on-demand `find` / `describe` stdout)
- Results are published in `docs/runbooks/automatos-cli.md` and recorded against `IDEA-023`'s open token-cost hypothesis.

---

## 6. Waves and user stories

### Wave 1 — Core CLI, client library, auth, universal actions, and exit codes

*Zero backend changes; works immediately against `automatos-ai` `main @ 286fec43a`.*

- **US-302-01 — Package skeleton and `McpClient` JSON-RPC transport.**
  - Create `cli/` (`pyproject.toml`, `automatos` entry point, `McpClient` over `httpx`).
  - AC: URL normalization, HTTPS enforcement (with localhost/explicit opt-in), `Authorization: Bearer` + `X-Automatos-Client` headers, `ping`/`tools/list`/`tools/call` unwrapping, client-side payload size guards, bounded retry on read-only `429`/`5xx`, and zero secret leakage in errors/logs.
- **US-302-02 — Profile config (`0600`) and `auth` / `profile` commands.**
  - Implement `auth login` (TTY prompt + `--api-key-stdin`, immediate `ping` verification), `auth status`, `auth logout`, and `profile list|use|remove`, plus env-var precedence (`AUTOMATOS_URL`, `AUTOMATOS_API_KEY`, `AUTOMATOS_PROFILE`).
  - AC: Refuses group/world-readable `config.toml` on POSIX; creates config dir `0700` and file `0600`; never accepts raw key in argv flags; masks key in `auth status`.
- **US-302-03 — Universal action discovery and execution (`find`, `actions`, `call`).**
  - Implement `automatos find`, `automatos actions list`, `automatos actions describe`, and `automatos call` with `-p k=v`, `-p k:=<json>`, and `--input @file.json|-`.
  - AC: Lists and calls any action the active key's scopes open; refuses disallowed actions with server's refusal text and exit code `2` (or `1` on tool `isError`); surfaces `waiting_on_a_person` cleanly with exit code `3`.
- **US-302-04 — Output formatting (`--json`, `--quiet`, `--raw`, TTY tables) and exit codes (`0`–`7`).**
  - AC: `stdout` contains only valid JSON under `--json`, only IDs under `-q`, and readable tables on TTY; all diagnostics/errors go to `stderr`; every exit code `0`–`7` covered by unit tests.
- **US-302-05 — In-process ASGI contract tests against real `POST /api/v1/mcp`.**
  - AC: Pytest suite drives `automatos` CLI commands via `httpx.ASGITransport` against the real FastAPI app, real Postgres, and real scoped server keys (verifying `404` when `MCP_SERVER_ENABLED=false`, `401`/`403`, scoped read/write calls, and `waiting_on_a_person` exit code `3`).

### Wave 2 — Curated domain commands, approval waiting, and long-running chat

- **US-302-06 — Approvals commands and CI wait loop (`approvals list|get|wait` and `--wait`).**
  - AC: `approvals wait <id>` polls `get_approval` with capped backoff and `Retry-After` handling, returning exit `0` on `approved` (with `executed_result`), `4` on `denied`/`revoked`, `5` on `expired`, and `6` on `--timeout`. Passing `--wait` on `call` or any curated write seamlessly enters the same wait loop when `waiting_on_a_person: true`.
- **US-302-07 — Keyed chat with lean agents (`automatos chat`).**
  - AC: Calls `chat_with_agent`, auto-generates UUID `idempotency_key`, replays transparently past `TURN_WAIT_SECONDS = 90` until reply lands or `--timeout` elapses (exit `6`), supports `--chat-id`, `--model`, `--end-user`, and `--stdin`, and surfaces server refusals (e.g. Auto or unknown agent) cleanly.
- **US-302-08 — Curated Board, Agents, Playbooks, and Missions verbs.**
  - Implement `tasks` (`snapshot`, `list`, `get`, `create`, `update`, `move`, `assign`), `agents` (`list`, `get`, `status`), `playbooks` (`list`, `get`, `run`), and `missions` (`list`, `get`, `create`).
  - AC: Each command validates arguments cleanly, supports `--json` / `-q`, and passes in-process contract tests against real `POST /api/v1/mcp`.
- **US-302-09 — Curated Documents, Deliverables, and Memory verbs.**
  - Implement `docs` (`list`, `search`, `read`), `deliverables` (`list`, `get`), and `memory` (`search`, `store`, `profiles`).
  - AC: Passes in-process contract tests with scoped keys; missing scope fails with exit code `2` / refusal message.
- **US-302-10 — CI action-parity test for curated verbs.**
  - AC: Automated test asserts every action name referenced by a curated CLI verb exists in `core.security.server_key_actions.OFFERED` (or `services.mcp_server.route_tools.scoped_route_tools`), failing CI immediately if an action is renamed or removed.

### Wave 3 — Studio key screen snippet and CLI trace attribution

- **US-302-11 — Backend `X-Automatos-Client` trace prefix (`api/mcp_server.py`, `services/mcp_server/runner.py`).**
  - AC: Valid `X-Automatos-Client: cli/<version>` logs `cli:{principal}:{name}`; missing/invalid header defaults to `mcp:{principal}:{name}`; `telemetry_source` stays `"server_key"`; existing `PRD-299` tests remain 100% green.
- **US-302-12 — Studio CLI setup block in `ConnectClientLines`.**
  - AC: Creating a server key with `mcp:connect` displays the paste-ready CLI login block (and CI env-var note) with copy button alongside the JSON and `claude mcp add` blocks; covered by Vitest unit tests in `frontend/components/settings/sections/api-keys/__tests__/`.

### Wave 4 — Runbook, coding-agent skill, token benchmark, and PyPI publishing

- **US-302-13 — User & CI runbook + `automatos agent-guide`.**
  - Write `docs/runbooks/automatos-cli.md` (install via `uvx`/`pipx`/`pip`, quickstart, GitHub Actions approval-gate example, exit code table, troubleshooting) and implement `automatos agent-guide` (`<= 250` tokens).
- **US-302-14 — Reproducible CLI-vs-MCP token benchmark (`cli/scripts/benchmark_cli_vs_mcp.py`).**
  - AC: Runs offline against the live action catalogue, prints comparison table (MCP default vs MCP `?tools=all` vs CLI + `agent-guide`) over a 5-turn workflow, and records measured figures in `docs/runbooks/automatos-cli.md`.
- **US-302-15 — CI test lane and PyPI OIDC release workflow.**
  - Add `cli-tests` job to `.github/workflows/test.yml` (unit + in-process ASGI contract + Ruff/shape checks) and `.github/workflows/release-cli.yml` (triggered on `cli-v*` tags, builds wheel/sdist, smoke-tests install in clean venv, publishes to PyPI via Trusted Publishing).

---

## 7. Changes that need the maintainer's yes

- **New top-level `cli/` package and `.github/workflows/test.yml` lane (Wave 1 / Wave 4).** Introduces a small standalone Python package at repo root tested alongside `orchestrator/`.
- **Trace prefix in `orchestrator/api/mcp_server.py` and `orchestrator/services/mcp_server/runner.py` (Wave 3).** Small additive header parse (`X-Automatos-Client`); does not alter auth, scopes, or `telemetry_source`.
- **Key creation screen copy and CLI copy block in `frontend/components/settings/sections/api-keys/` (Wave 3).** Adds one block inside `ConnectClientLines`.
- **PyPI package registration (`automatos-cli`) with GitHub OIDC Trusted Publishing (Wave 4).** One-time setup by repo/PyPI maintainer.

---

## 8. Decisions

| # | Decision | Recommended (stands unless changed) |
|---|---|---|
| D1 | Transport protocol | **Talk directly to `POST /api/v1/mcp` (JSON-RPC 2.0 over HTTPS).** Zero new server execution path, zero security drift, immediate compatibility with `v0.17+` installs |
| D2 | Scope and feature gate | **Reuse `mcp:connect` and `MCP_SERVER_ENABLED`.** A server key that can connect over MCP can connect from the CLI under the exact same area scopes; no migration or duplicate `cli:connect` scope |
| D3 | Language and runtime | **Python `>=3.10` with `httpx` + `click` (2 pure-Python deps).** Shares language, lint/shape gates, and CI with `orchestrator/`, enabling in-process FastAPI ASGI contract tests. A Go static binary can follow later if zero-Python container demand justifies maintaining a second toolchain |
| D4 | Repository location | **`cli/` inside `AutomatosAI/automatos-ai`.** Keeps curated-verb parity tests and in-process contract tests atomic with backend action changes |
| D5 | Auth and secret handling | **Server keys only** (`AUTOMATOS_API_KEY` env var, `0600` XDG `config.toml` profiles, `--api-key-stdin`, hidden TTY prompt). No `--api-key` argv flag by default. OAuth browser login waits on `PRD-299` D5 |
| D6 | Command design | **Two-tier:** curated verbs for the everyday 80% (`tasks`, `approvals`, `agents`, `chat`, `playbooks`, `missions`, `docs`, `deliverables`, `memory`) + universal schema-driven `find`, `actions`, and `call` for 100% of offered actions |
| D7 | Human-in-the-loop approvals | **Read and wait only** (inherits `PRD-299` D3). Exit code `3` when an action is waiting; `--wait` and `approvals wait <id>` poll `get_approval` with capped backoff until `approved` (`0`), `denied`/`revoked` (`4`), `expired` (`5`), or timeout (`6`) |
| D8 | Auto vs lean agents | **Lean agents only** (inherits `PRD-299` D2). `automatos chat` calls `chat_with_agent` with a lean agent's public id; Auto remains a signed-in person's |
| D9 | Long-running `chat_with_agent` turns | **Automatic UUID `idempotency_key` + transparent replay** past `TURN_WAIT_SECONDS = 90` up to `--timeout` |
| D10 | Output streams and formats | **Strict stdout/stderr separation.** Human tables on TTY (respecting `NO_COLOR`), `--json`, `-q`/`--quiet` (ID-only), and `--raw` |
| D11 | Exit codes | **Deterministic contract `0`–`7`** (§5.5) so shell scripts and CI pipelines branch reliably without string-matching error text |
| D12 | Server-side client attribution | **Optional `X-Automatos-Client: cli/<version>` header** logging `cli:{principal}:{name}` in backend traces while keeping `telemetry_source = "server_key"` |
| D13 | Large binary / workspace archive transfers | **Out of scope.** `POST /api/v1/mcp` caps bodies at `1 MiB`; archive export/import stays in Studio and `orchestrator/scripts/workspace_move.py` (`PRD-273`) |
| D14 | Package distribution | **PyPI `automatos-cli`** via GitHub OIDC Trusted Publishing (`uvx automatos-cli`, `pipx install automatos-cli`, `pip install automatos-cli`). Homebrew formula deferred until post-adoption |

---

## 9. How we will know it worked

- A developer installs `automatos-cli`, runs `automatos auth login`, lists board tasks, files a task with `-q` to capture its ID, searches documents, and chats with a lean agent — with Studio closed.
- A GitHub Actions job files a ticket on build failure (`--json`) and another job gates deployment on a human approval in Studio (`automatos call ... --wait` / `automatos approvals wait <id>`), exiting `0` on grant and `4` on denial without ever deciding the approval itself.
- A key holding only `tasks:read` + `mcp:connect` sees only `tasks:read` actions in `automatos actions list`, fails with exit code `2` on `tasks create`, and leaves zero mutation side effects.
- Removing or renaming an action used by a curated CLI verb fails CI immediately (`US-302-10`).
- `benchmark_cli_vs_mcp.py` produces a reproducible, verified token-cost comparison for a 5-turn coding-agent workflow and settles `IDEA-023`'s open CLI-vs-MCP token hypothesis.
- Every `PRD-299` safety invariant holds: no CLI call is ever recorded as an admin's or as directed by a person.

---

## 10. Not checked

- **Live end-to-end run against a deployed install.** Wave 1–2 tests will verify the CLI in-process against the real FastAPI `POST /api/v1/mcp` app and Postgres; a live smoke run against a deployed HTTPS install (and behind a corporate HTTP proxy) will be checked during Wave 4 before tagging `cli-v0.1.0`.
- **PyPI package name availability.** `automatos-cli` on PyPI has not yet been checked or reserved by a maintainer.
- **Windows terminal and config permissions.** POSIX `0600` permission checks do not apply identically on Windows NTFS ACLs; Windows path handling (`%APPDATA%`) and encoding will be verified on a Windows runner before GA.
- **Real coding-agent benchmark runs.** `benchmark_cli_vs_mcp.py` estimates tokens via `bytes / 4` (matching `PRD-299` §6) rather than running a paid model's live tokenizer; real end-to-end Claude Code / Codex turn-count and retry behaviour will be evaluated after Wave 4 ships.
