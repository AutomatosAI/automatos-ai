# Automatos CLI (`automatos-cli`)

Command-line client for driving an Automatos workspace over `POST /api/v1/mcp` using the same scoped server key (`mcp:connect` + area scopes) as PRD-299 MCP clients.

## Install

```sh
# macOS / Linux (Homebrew — recommended)
brew install automatosai/tap/automatos

# Isolated Python CLI install (macOS / Linux / Windows)
pipx install automatos-cli

# Ephemeral run with uv (no global install)
uvx --from automatos-cli automatos --help

# Local editable checkout
pip install -e ./clients/automatos-cli
```

## Quickstart (MCP Server Key)

```sh
automatos auth login --url "https://api.example.com"
automatos auth status
automatos actions list
automatos find "open tasks on the board"
automatos call platform_board_snapshot --json
automatos dashboards list
```

## Human Auth (Credentials, Telemetry Datasources & Alerts — PRD-309)

Credential Store, Telemetry Datasource, and Workspace Alert routes require a human user session (never an `ak_srv_` server key):

```sh
# Enterprise OIDC brokered PKCE sign-in (or --pairing-code <CODE> on LOCAL_REMOTE_ACCESS=paired)
automatos auth login --user --url "https://api.example.com"
automatos auth whoami

# Register an encrypted credential or external AWS/Azure vault reference (zero secret copy)
printf '%s' "$PROM_TOKEN" | automatos credentials create --name "Prod Prom" --type telemetry_bearer_token --secret-stdin
automatos credentials add-vault-ref --name "Prod Prom Vault" --type telemetry_bearer_token \
  --source-kind aws_secrets_manager --secret-arn "arn:aws:secretsmanager:..." --role-arn "arn:aws:iam::..."

# Connect and probe a Prometheus / Loki datasource
automatos datasources create --name "Prod Prometheus" --engine prometheus \
  --base-url "https://prometheus.internal" --auth-mode bearer --credential-id 1 \
  --tenant-label namespace --tenant-value prod
automatos datasources test <datasource-id>

# Inspect firing/resolved workspace alerts and revoke session on logout
automatos alerts list --status firing
automatos auth logout --user
```

## Development & Tests

```sh
pip install -e "./clients/automatos-cli[dev]"
pytest -q clients/automatos-cli/tests
```

See `docs/PRDS/PRD-302-AUTOMATOS-CLI.md` for full design, exit codes (`0`–`8`, `130`), and security guarantees.
