"""PRD-293 Wave 2 (US-205): every stored thinking level becomes off. THIS CHANGES EXISTING DATA.

Until this release Auto's thinking level was saved and sent to no model, so no stored value was a
working choice: a fresh workspace was seeded ``medium`` and the screen showed it. From this release the
level reaches the model (``core.llm.reasoning_request``) and thinking raises what a call costs, so a
stored ``medium`` would switch thinking on, and raise spend, for every workspace on the day it merges.
Off is the default everywhere (PRD-293 D23); a workspace that wants thinking chooses a level on
Settings → Auto.

Two places hold the level, and both become ``off``:

1. ``workspaces.settings.orchestrator.thinking_level`` (the save route's copy);
2. ``agents.configuration.thinking_level`` on each workspace's own Auto row (a system agent whose slug
   is ``auto-<workspace_id>``: the copy activation reads). No other agent's level is read, so no other
   row is changed.

Each update is one statement with bound parameters (``jsonb_set`` on the stored JSON, cast back to the
column's own type: json or jsonb). Only a row holding a level other than ``off`` matches, so a second run
changes nothing; every other key is kept. A database without either table (one ``create_all`` never
built) is left as it is. No DDL.

The downgrade does nothing: the levels it replaced were never working choices, and putting ``medium``
back would switch thinking on for every workspace.

Revision ID: prd293_w2_thinking_off_20261205
Revises: prd293_w1_spend_limit_20261205
Create Date: 2026-12-05
"""
from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op

revision = "prd293_w2_thinking_off_20261205"
down_revision = "prd293_w1_spend_limit_20261205"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

TAG = "[prd293_w2_thinking_off]"
OFF = "off"
SETTINGS_PATH = "{orchestrator,thinking_level}"
CONFIGURATION_PATH = "{thinking_level}"

# {type} is the column's own JSON type, read from information_schema (``json`` or ``jsonb`` only).
SETTINGS_OFF = (
    "UPDATE workspaces SET settings = CAST(jsonb_set(CAST(settings AS jsonb), CAST(:path AS text[]), "
    "to_jsonb(CAST(:off AS text))) AS {type}) "
    "WHERE CAST(settings AS jsonb) -> 'orchestrator' ->> 'thinking_level' <> :off"
)
AUTO_SLUG_PREFIX = "auto-"  # a workspace's own Auto row: slug auto-<workspace_id> (services.orchestrator_auto_agent)
CONFIGURATION_OFF = (
    "UPDATE agents SET configuration = CAST(jsonb_set(CAST(configuration AS jsonb), CAST(:path AS text[]), "
    "to_jsonb(CAST(:off AS text))) AS {type}) "
    "WHERE CAST(configuration AS jsonb) ->> 'thinking_level' <> :off "
    "AND is_system_agent IS TRUE AND slug = :prefix || CAST(workspace_id AS text)"
)
_COLUMN_TYPE = sa.text(
    "SELECT data_type FROM information_schema.columns "
    "WHERE table_schema = current_schema() AND table_name = :table AND column_name = :column"
)


def _json_type(bind, table: str, column: str) -> str:
    """The column's SQL type: jsonb, or json (the models declare one, older DDL the other)."""
    row = bind.execute(_COLUMN_TYPE, {"table": table, "column": column}).first()
    return "jsonb" if row and row[0] == "jsonb" else "json"


def _turn_off(bind, table: str, column: str, statement: str, params: dict) -> int:
    """Every stored level in ``table.column`` other than off becomes off; the rows changed. A missing
    table changes nothing."""
    if not sa.inspect(bind).has_table(table):
        logger.info("%s no %s table: nothing to change", TAG, table)
        return 0
    sql = sa.text(statement.format(type=_json_type(bind, table, column)))
    return bind.execute(sql, {**params, "off": OFF}).rowcount or 0


def upgrade() -> None:
    bind = op.get_bind()
    workspaces = _turn_off(bind, "workspaces", "settings", SETTINGS_OFF, {"path": SETTINGS_PATH})
    agents = _turn_off(bind, "agents", "configuration", CONFIGURATION_OFF,
                       {"path": CONFIGURATION_PATH, "prefix": AUTO_SLUG_PREFIX})
    logger.info("%s thinking level set to off: %d workspace setting(s), %d agent configuration(s)",
                TAG, workspaces, agents)


def downgrade() -> None:
    """No-op: the replaced levels never reached a model (see the module docstring)."""
