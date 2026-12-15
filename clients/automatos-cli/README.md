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

## Quickstart

```sh
automatos auth login --url "https://api.example.com"
automatos auth status
automatos actions list
automatos find "open tasks on the board"
automatos call platform_board_snapshot --json
automatos dashboards list
```

## Development & Tests

```sh
pip install -e "./clients/automatos-cli[dev]"
pytest -q clients/automatos-cli/tests
```

See `docs/PRDS/PRD-302-AUTOMATOS-CLI.md` for full design, exit codes (`0`–`8`, `130`), and security guarantees.
