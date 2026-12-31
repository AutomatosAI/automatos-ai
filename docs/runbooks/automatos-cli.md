# Runbook — Automatos CLI (`automatos`)

**Scope:** driving an Automatos workspace from a developer terminal, shell scripts, CI pipelines, or coding agents
using the `automatos` CLI. The CLI speaks directly to the existing server-key MCP route (`POST /api/v1/mcp`,
[PRD-299](../PRDS/PRD-299-AUTOMATOS-OVER-MCP.md)), enforcing the exact same `mcp:connect` scope, area scopes,
human-in-the-loop approvals, and audit guarantees. Full design and decisions live in
[PRD-302](../PRDS/PRD-302-AUTOMATOS-CLI.md); for MCP server setup see
[connect-an-ai-client-over-mcp.md](./connect-an-ai-client-over-mcp.md).

---

## 1. Prerequisites

1. **Enable the MCP route on your Automatos install:** set `MCP_SERVER_ENABLED=true` on the backend.
2. **Create a server key in Studio:** **Settings → API keys → Create API key → Server**, tick
   **Connect an AI client or CLI** (`mcp:connect`), and choose the narrowest scopes you need (for example,
   **Read everything** or **Read and write**).

---

## 2. Install

```sh
# macOS / Linux (Homebrew — recommended, manages its own Python)
brew install automatosai/tap/automatos

# Ephemeral run with uv (Python >= 3.10, no global install)
uvx --from automatos-cli automatos --help

# Isolated global CLI install with pipx (Python >= 3.10)
pipx install automatos-cli

# Or standard pip (Python >= 3.10)
pip install automatos-cli
```

---

## 3. Quickstart

### Sign in (shell-history safe)

Copy the `automatos auth login --url ...` line shown once in Studio when you create the server key. It prompts for the
key with hidden input (never put a server key in shell arguments) and stores it in a host-bound `0600` profile file.
Both the base API URL (`https://<your install's API>`) and the full MCP endpoint URL
(`https://<your install's API>/api/v1/mcp`) are accepted interchangeably for `--url` and `AUTOMATOS_URL`:

```sh
automatos auth login --url "https://<your install's API>/api/v1/mcp"
automatos auth status
```

For non-interactive scripts or CI, pass credentials via environment variables (or create a profile non-interactively
with `automatos auth login --url ... --api-key-stdin`):

```sh
export AUTOMATOS_URL="https://<your install's API>"
export AUTOMATOS_API_KEY="<from your secret store>"
automatos auth status --json
```

### Everyday workspace commands

```sh
# Board snapshot & tasks
automatos tasks snapshot
TASK_ID=$(automatos tasks create --title "Investigate flaky build" --description "See CI logs" --priority high -q)
automatos tasks move "$TASK_ID" --status blocked --blocked-reason "waiting on review" --json
automatos tasks list --json

# Agents, playbooks, documents, memory, deliverables
automatos agents list
automatos playbooks list
automatos docs search "onboarding" --json
automatos memory profiles --json
automatos deliverables list --json

# Dashboards: read, check, save, change (needs dashboards:read and dashboards:write)
automatos dashboards list
automatos dashboards guide page
automatos dashboards sources --json
automatos dashboards try-feed --feed @feed.json --json
automatos dashboards check --title "Orders" --document @orders.json --json
DASHBOARD_ID=$(automatos dashboards create --title "Orders" --document @orders.json -q)
automatos dashboards change "$DASHBOARD_ID" orders --kind line --width full
automatos dashboards get "$DASHBOARD_ID" --json > shown.json
BASE=$(jq -r .shown_version shown.json)
automatos dashboards get "$DASHBOARD_ID" --document > orders.json
automatos dashboards save "$DASHBOARD_ID" --document @orders.json --note "two more tiles" --base-version "$BASE"
automatos dashboards delete "$DASHBOARD_ID" --wait

# Lean agent chat (120s default timeout; auto-generates idempotency_key)
automatos chat <agent_public_id> "Summarize open blockers on the board"

# Universal discovery & execution (100% of offered actions your key's scopes open)
automatos find "create a mission" --json
automatos actions list --json
automatos actions describe platform_create_task --json
automatos call platform_board_snapshot --json
```

A dashboard that a key makes or changes is shown at once (on an Enterprise install that asks for approval it waits for
an owner or admin). A delete always waits for a person. No command prints a dashboard's figures: `get` and `check` say
how each feed went and the outline of its data. `dashboards guide` has five parts (`page`, `rules`, `components`,
`charts`, `example`); read them before writing a document. `get --document` prints the whole document, ready to edit and
save back.

### Managing profiles

```sh
automatos profile list
automatos profile use prod
automatos auth logout
```

### Human auth, connections & PDLC (`automatos connections`, `automatos pdlc`)

Human-only workspace routes (`connections`, `credentials`, `datasources`, `alerts`, and `pdlc`) require a human session signed in via
`--user` (server keys `ak_srv_` are never accepted on human endpoints):

```sh
automatos auth login --user --url "https://<your install's API>"
automatos auth status --user --json

# Unified external connections & Firebase Hosting OAuth status (PRD-322 / PRD-326)
automatos connections list --json
automatos connections list --category cloud_and_sandboxes --capability deploy_target --json
automatos connections firebase-oauth-status --json
automatos connections sync-composio --json

# PDLC apps, approval policy, GitHub link, Change Proofs, signed releases, and incident traceability
automatos pdlc status --json
automatos pdlc home --json
automatos pdlc approval-policy get --json
automatos pdlc approval-policy set separate_when_sensitive --json
automatos pdlc github-link get --json
automatos pdlc github-link set my-handle --json
automatos pdlc github-link delete --json
automatos pdlc apps list
automatos pdlc apps detect owner/repo --folder . --branch main --json
automatos pdlc apps open-changes <app_id> --json
automatos pdlc apps protection <app_id> --json
automatos pdlc apps verify-traceable <app_id> --json
automatos pdlc apps verify-releasable <app_id> --json
automatos pdlc changes list --limit 20 --offset 0 --json
automatos pdlc changes prove --pr-url "https://github.com/owner/repo/pull/42" --json
automatos pdlc changes send-back <run_id> --note "Please look at the reset." --json
automatos pdlc changes from-ticket 42 --app-id <app_id> --json
automatos pdlc changes release <run_id> --digest sha256:<64-hex> --json
automatos pdlc releases list --status released --json
automatos pdlc releases rollback <release_id> --proposal-id <proposal_id> --json
automatos pdlc incidents context --task-id 42 --json
automatos pdlc incidents link <release_id> --task-id 42 --reason "post-release regression" --json
automatos pdlc incidents unlink <release_id> <link_id> --json

# Reviews: the Sovereign PR Review Bot (PRD-323): start, wait for findings, list runs, inspect config
automatos pdlc review owner/repo#42 --json
automatos pdlc review "https://github.com/owner/repo/pull/42" --wait --timeout 180 --poll-interval 3 --json
automatos pdlc review-runs --repo owner/repo --limit 25 --json
automatos pdlc review-runs --quiet
automatos pdlc review-show <run_id> --json
automatos pdlc review-config owner/repo --json

# Living Specs & Progressive-Disclosure Context Packets (PRD-325)
automatos pdlc spec compile --message-id <uuid> --card-id <card_id> --app-id <app_id> --ticket-id 42 --commit-to-repo --json
automatos pdlc spec show <deliverable_id> --json
automatos pdlc spec amend <deliverable_id> --reason "Clarify timeout handling" --risk-tier standard --add-req "Timeout after 30s" --add-ac "Returns 504 on timeout" --json
automatos pdlc spec l0-bypass --ticket-id 42 --summary "Fix typo in error message" --files-count 1 --lines-count 4 --json
automatos pdlc context-packet preview --app-id <app_id> --touched-files "src/a.py,src/b.py" --spec-id <spec_id> --budget-tokens 12000 --json

# Verification Scorecard & SEC-08 Test Integrity (PRD-325 Wave 2)
automatos pdlc scorecard <run_id> --table
automatos pdlc scorecard <run_id> --json
automatos pdlc scorecard <run_id> --yaml

# Lessons: Compound Learning Queue & Academy Drills (PRD-325 Wave 3)
automatos pdlc compound list --status pending --decision SUPERSEDE_REQUIRED --kind invariant --app-id <app_id> --limit 25 --json
automatos pdlc compound show <learning_id> --json
automatos pdlc compound extract --app-id <app_id> --run-id <run_id> --source-type review_finding --emit-academy-drills --allow-capability-specs --require-nli --json
automatos pdlc compound approve-supersede <learning_id> --reason "Replaces legacy timeout guideline" --json
automatos pdlc compound propose-pr <learning_id> --target-artifact "AGENTS.md" --base-branch main --open-draft-pr --apply-to-memory --json
automatos pdlc compound reject <learning_id> --reason "Superseded by newer architecture decision" --json
automatos pdlc compound drill <learning_id> --json

# 3-Stage Environments, GitOps Promotion & Unified Change Timeline (PRD-326 Wave 1)
automatos pdlc envs list <app_id> --json
automatos pdlc envs apply-preset <app_id> --preset three_stage_k8s --json
automatos pdlc envs promote <app_id> prod --image-digest sha256:<64-hex> --commit-sha <40-hex> --source-run-id <run_id> --approval-grant-id 914 --json
automatos pdlc timeline <run_id> --json

# Cross-Island Automation Blueprints & Unified Pre-Prod Approval (PRD-326 Wave 2A)
automatos pdlc blueprint compose --app-id <app_id> --spec-id <spec_id> --trigger-event shipment.received --connector-action composio.gmail.gmail_send_email --webhook-profile ddef_hmac --allowlist ops-stg@example.com --redact-field recipient_email --secret-delivery external_secrets --source-run-id <run_id> --json
automatos pdlc blueprint show <blueprint_id> --json
automatos pdlc blueprint stage <blueprint_id> --confirm --connector-action composio.gmail.gmail_send_email --webhook-profile ddef_hmac --allowlist ops-stg@example.com --redact-field recipient_email --json
automatos pdlc blueprint approve-prod <blueprint_id> --image-digest sha256:<64-hex> --commit-sha <40-hex> --source-run-id <run_id> --approval-grant-id 914 --json

# Outbound Private Cluster Agents & Zero-Secret Helm Values (PRD-326 Wave 2B)
automatos pdlc cluster bootstrap-token --name "Prod k3s East" --cluster-slug prod-k3s-east --namespace acme-dev --namespace acme-prod --managed-secret automatos-managed-webhook --sandbox-namespace automatos-sandbox --json
automatos pdlc cluster list --json
automatos pdlc cluster jobs <cluster_id> --json
automatos pdlc cluster rotate-keys <cluster_id> --json
automatos pdlc cluster revoke <cluster_id> --json
automatos pdlc cluster helm-values --cluster-slug prod-k3s-east --namespace acme-dev --namespace acme-prod --managed-secret automatos-managed-webhook --control-plane-url https://api.automatos.app --sandbox-namespace automatos-sandbox

# End the human session when done
automatos auth logout --user
```

On `automatos pdlc review`, `--timeout` sets the total `--wait` polling budget (default `180` seconds), while `--http-timeout` sets the per-request HTTP timeout. When `--wait` is enabled, terminal `failed`, `stopped`, or `cancelled` runs still emit their payload and exit `1`; exceeding `--timeout` exits `6`.

---

## 4. Coding agents (`CLAUDE.md` / `AGENTS.md`)

Instead of loading dozens of MCP tool schemas on every turn, drop the compact (`<= 250`-token) guide into your
`CLAUDE.md`, `AGENTS.md`, or coding-agent skill:

```sh
automatos agent-guide
```

Agents can then discover schemas on demand (`automatos find` / `automatos actions describe`) and run curated verbs or
`automatos call ... --json`.

---

## 5. CI / GitHub Actions approval-gate example

Store `AUTOMATOS_URL` and `AUTOMATOS_API_KEY` (with `mcp:connect`, `tasks:write`, and `approvals:read` plus whichever
gated action scope you need) in GitHub Actions secrets.

```yaml
jobs:
  notify-and-gate:
    runs-on: ubuntu-latest
    env:
      AUTOMATOS_URL: ${{ secrets.AUTOMATOS_URL }}
      AUTOMATOS_API_KEY: ${{ secrets.AUTOMATOS_API_KEY }}
    steps:
      - name: Install Automatos CLI
        run: pip install automatos-cli

      - name: Run approval-gated action and wait for human decision in Studio
        run: |
          automatos call platform_configure_agent_heartbeat \
            -p agent_name="ops-bot" \
            -p enabled:=true \
            -p interval_minutes:=30 \
            --wait \
            --wait-timeout 600 \
            --json

      - name: File a tracking task if the deploy or gate fails
        if: failure()
        env:
          COMMIT_SHA: ${{ github.sha }}
          RUN_URL: ${{ github.server_url }}/${{ github.repository }}/actions/runs/${{ github.run_id }}
        run: |
          automatos tasks create \
            --title "CI failed on ${COMMIT_SHA}" \
            --description "Run: ${RUN_URL}" \
            --priority high \
            --json
```

If you prefer a two-step CI workflow, capture exit code `3` explicitly (since `set -e` aborts on non-zero exits),
then wait in a separate command:

```sh
rc=0
APPROVAL_ID=$(automatos call platform_configure_agent_heartbeat -p agent_name="ops-bot" -p enabled:=true -p interval_minutes:=30 -q) || rc=$?
if [ "$rc" -eq 3 ]; then
  automatos approvals wait "$APPROVAL_ID" --wait-timeout 600 --json
elif [ "$rc" -ne 0 ]; then
  exit "$rc"
fi
```

The CLI never approves or denies requests — a person always decides in Studio.

---

## 6. Exit codes

All structured data goes to `stdout`; diagnostics and errors go to `stderr`.

| Code | Name | Meaning |
|---:|---|---|
| `0` | `OK` | Action succeeded (or waited approval was granted and its executed `outcome.success` is `true`, or approved for another caller) |
| `1` | `ACTION_ERROR` | Tool returned `isError: true`, protocol error, or waited approval executed with `outcome.success == false` |
| `2` | `AUTH_OR_USAGE` | Missing/invalid credentials, HTTP `401`/`403`/`404`/`405`, missing `approvals:read` pre-check on `--wait`, host-bound key mismatch, bad `0600` config permissions, or invalid CLI flags |
| `3` | `WAITING_APPROVAL` | Action requires human approval in Studio (`waiting_on_a_person: true`) and `--wait` was not set |
| `4` | `APPROVAL_DENIED` | Waited approval was `denied` or `revoked` |
| `5` | `APPROVAL_EXPIRED` | Waited approval `expired` |
| `6` | `TIMEOUT` | `--wait` / `approvals wait` exceeded `--wait-timeout` |
| `7` | `TRANSIENT_ERROR` | Network failure, request timeout, HTTP `429`, or `5xx` after safe retry budget |
| `8` | `TRUNCATED_RESPONSE` | Server truncated tool text at `40,000` characters (`\n…(truncated)`); narrow filters or re-run with `--raw` |
| `130` | `INTERRUPTED` | Interrupted by `SIGINT` / Ctrl-C |

---

## 7. CLI vs MCP estimated token benchmark

Measured offline in-process against the live `ActionRegistry` and `services.mcp_server.catalogue.tools_for()` using
compact JSON `bytes / 4` (identical methodology to `orchestrator/scripts/mcp_tool_list_size.py`), across the canonical
5-turn developer workflow (board snapshot → create task → search documents → run playbook → inspect approval).

Reproduce locally:

```sh
PYTHONPATH=orchestrator:clients/automatos-cli/src \
  python3 clients/automatos-cli/scripts/benchmark_cli_vs_mcp.py
```

| Key preset | MCP default (tools / 5-turn est. tokens) | MCP `?tools=all` (tools / 5-turn est. tokens) | CLI + `agent-guide` (5 turns, curated) | CLI + `agent-guide` + on-demand `describe` (5 turns) | Reduction vs MCP default (with describe) | Reduction vs `?tools=all` |
|---|---|---|---|---|---|---|
| `read_everything` | 14 / 13,525 (2,705/turn) | 148 / 125,290 (25,058/turn) | 1,250 (250/turn) | 1,814 (+564 describe) | **86.6%** | **98.6%** |
| `read_and_write` | 17 / 19,490 (3,898/turn) | 271 / 302,075 (60,415/turn) | 1,250 (250/turn) | 2,772 (+1,522 describe) | **85.8%** | **99.1%** |

*Note:* measured with dashboards switched off. `automatos agent-guide` is `999` bytes (`250` estimated tokens, under the
`<= 250` token budget). These figures
measure static schema and instruction overhead; full end-to-end coding-agent turn-count comparisons require live agent
runs against a deployed install (PRD-302 §10).

---

## 8. Troubleshooting

- **Exit `2` with `404 Not Found`:** `MCP_SERVER_ENABLED` is off on the server, or `--url` points at the wrong host/path.
- **Exit `2` with `401` or `403`:** the server key is revoked/expired, is not a server key, or lacks `mcp:connect`.
- **Exit `2` with host-bound key mismatch:** passing `--url` or `AUTOMATOS_URL` targeting a different origin than the
  active profile refuses to forward the profile's stored key. Pass `AUTOMATOS_API_KEY` or log into a profile for that
  origin.
- **Exit `2` on POSIX config permissions:** run `chmod 600 ~/.config/automatos/config.toml` (and `chmod 700` on its
  directory).
- **Exit `2` on `--wait` without `approvals:read`:** `--wait` checks `tools/list` for `get_approval` *before* running
  the mutation so you never fire a side effect you cannot wait on. Grant `approvals:read` to the server key or omit
  `--wait`.
- **Exit `8` (truncated output):** the server caps tool output at `40,000` characters. Narrow your query/page filters,
  or re-run with `--raw` if you explicitly want the truncated text. A current server shortens a long list instead
  and says so under `shortened` in the answer, so this exit is an older server's. `tasks snapshot` asks for 50 open
  tickets unless `--limit` says otherwise (at most 200).
- **`automatos chat` exits `1`, `7`, `8`, or `130` while a turn may still be running:** `chat` never auto-polls or
  silently re-runs. Re-running with the printed `--idempotency-key` and the **exact same arguments and message source**
  (do not add `--chat-id`) replays only a turn that **completed** within the last 15 minutes. Repeating after a
  **failed** turn or after **15 minutes** starts and bills a **new** turn; if the turn is still in flight, the server
  returns `isError` immediately, so wait before retrying.

---

## 9. Maintainer pre-release checklist (PyPI OIDC)

Before pushing the first `cli-v*` tag (which triggers `.github/workflows/release-cli.yml`, gated on `main` ancestry):

1. Create GitHub environment **`pypi`** with required reviewers and a deployment tag policy matching `cli-v*`.
2. Add a GitHub tag ruleset restricting creation of `cli-v*` tags to release maintainers.
3. Register `automatos-cli` on PyPI with a GitHub OIDC Trusted Publisher bound to repository
   `AutomatosAI/automatos-ai`, workflow `release-cli.yml`, and environment **`pypi`**.
