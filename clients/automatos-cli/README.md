# Automatos CLI (`automatos-cli`)

Command-line client for driving an Automatos workspace over `POST /api/v1/mcp` using the same scoped server key (`mcp:connect` + area scopes) as PRD-299 MCP clients.

## Install

```sh
pip install -e ./clients/automatos-cli
# Once published to PyPI:
# uvx --from automatos-cli automatos --help
# pipx install automatos-cli
```

## Quickstart

```sh
automatos auth login --url "https://api.example.com"
automatos auth status
automatos actions list
automatos find "open tasks on the board"
automatos call platform_board_snapshot --json
```

## Development & Tests

```sh
pip install -e "./clients/automatos-cli[dev]"
pytest -q clients/automatos-cli/tests
```

See `docs/PRDS/PRD-302-AUTOMATOS-CLI.md` for full design, exit codes (`0`–`8`, `130`), and security guarantees.
