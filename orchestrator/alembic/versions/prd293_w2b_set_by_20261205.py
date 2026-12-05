"""PRD-293 Wave 2b (US-209, US-210): a channel's last Test, and who set a workspace's secret and when.

Four nullable columns on ``channel_connections`` and two on ``user_api_keys``, as the models declare them
(``core.models.channels``, ``core.models.secret_set.SecretSetColumns``):

* ``channel_connections.set_at`` (``TIMESTAMP WITH TIME ZONE``) and ``set_by`` (``INTEGER``): when a person
  last set the channel's credentials, and that person's ``users.id`` (no foreign key).
* ``user_api_keys.set_at`` and ``set_by``: the same for a workspace's model key.
* ``channel_connections.last_test_at`` (``TIMESTAMP WITH TIME ZONE``) and ``last_test_ok`` (``BOOLEAN``):
  the time and outcome of the channel's last Test.

No back-fill: nothing recorded who set an existing secret, or when a channel was last tested, so every
existing row keeps the columns empty (unknown), and a read answers them as null.

The channel's ``status`` and ``mode`` defaults: a database ``create_all`` built took them from the model as
the quoted texts ``'inactive'`` and ``'webhook'``, quotes included, so a row given no value held the quotes
(a connect that stopped before it saved the mode). The upgrade sets both defaults to the plain words, as the
revisions that created the columns set them, and puts the plain word in any row that holds the quoted text.
Both are no-ops on a database the revisions built, and on a second run. The downgrade leaves them: the
quoted default was never a revision's.

Locks: adding a nullable column with no default is a catalogue change, but its ``ACCESS EXCLUSIVE`` lock is
held until the migration's transaction ends. The upgrade first sets ``lock_timeout`` (``LOCK_TIMEOUT``, for
this transaction only) and, as its last statement, sets it back to the default, so a later revision in the
same start-up is not bound by it.

A database ``create_all`` built already holds every column: ``ADD COLUMN IF NOT EXISTS`` keeps them, and a
second run changes nothing. The downgrade drops only the six columns this revision adds, with ``IF EXISTS``.

Revision ID: prd293_w2b_set_by_20261205
Revises: prd293_w1_spend_limit_20261205
Create Date: 2026-12-05
"""
from alembic import op

revision = "prd293_w2b_set_by_20261205"
down_revision = "prd293_w1_spend_limit_20261205"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"

# (table, column, type), in the order the upgrade adds them.
COLUMNS = (
    ("channel_connections", "set_at", "TIMESTAMP WITH TIME ZONE"),
    ("channel_connections", "set_by", "INTEGER"),
    ("channel_connections", "last_test_at", "TIMESTAMP WITH TIME ZONE"),
    ("channel_connections", "last_test_ok", "BOOLEAN"),
    ("user_api_keys", "set_at", "TIMESTAMP WITH TIME ZONE"),
    ("user_api_keys", "set_by", "INTEGER"),
)

# (column, its plain default word), on channel_connections.
CHANNEL_DEFAULTS = (("status", "inactive"), ("mode", "webhook"))

_ADDS = tuple(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {kind};" for table, column, kind in COLUMNS)
_DROPS = tuple(f"ALTER TABLE {table} DROP COLUMN IF EXISTS {column};" for table, column, _kind in COLUMNS)
_PLAIN_DEFAULTS = tuple(
    f"ALTER TABLE channel_connections ALTER COLUMN {column} SET DEFAULT '{word}';" for column, word in CHANNEL_DEFAULTS
)
_UNQUOTED_ROWS = tuple(
    f"UPDATE channel_connections SET {column} = '{word}' WHERE {column} = '''{word}''';"
    for column, word in CHANNEL_DEFAULTS
)

_UPGRADE = (_SET_LOCK_TIMEOUT, *_ADDS, *_PLAIN_DEFAULTS, *_UNQUOTED_ROWS, _DEFAULT_LOCK_TIMEOUT)
_DOWNGRADE = _DROPS


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
