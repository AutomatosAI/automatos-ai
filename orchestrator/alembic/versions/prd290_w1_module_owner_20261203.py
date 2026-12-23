"""A module's own agents and Playbooks: a third owner (3 Dec 2026).

PRD-290 Wave 1 (§5.2, US-102, D2). The ONE migration of the wave. A module's agent and Playbook documents
are written as source rows the module owns: ``owner_type`` ``module`` on ``agents`` and on the Playbooks'
table (``services.marketplace_bundles.resolve.MODULE_OWNER``). A database the 2026-01-31 and 2026-02-01
revisions built carries two rules that allow only ``workspace`` and ``marketplace``:
``ck_agents_owner_type`` and ``ck_recipes_owner_type``. Each widens to the third owner.

The models declare no such rule, so a database ``create_all`` built has neither: there, nothing is added and
nothing changes. Where a rule is there and does not already allow ``module`` (``pg_get_constraintdef``), it is
dropped and the wider one added ``NOT VALID`` in one ``ALTER TABLE``; a second run finds it wider and skips
it. Every row already there is a workspace's or the Marketplace's, which the wider rule admits.

Locks, as ``prd289_w4_room_mute_20261203``. In the upgrade's transaction only the swaps, whose ``NOT VALID``
rule reads no row. Each ``ALTER TABLE`` takes an ACCESS EXCLUSIVE lock until the transaction commits, so it
first sets ``lock_timeout`` (``LOCK_TIMEOUT``, for its transaction only) and sets it back to the default as
its last statement. Then, in an ``autocommit_block`` (that transaction committed, its locks released), each
rule not yet validated is validated in its own statement (SHARE UPDATE EXCLUSIVE: writes go on). A rule that
is not there, or is validated already, is left as it is.

No row is written by the upgrade.

The downgrade deletes no row. It puts each rule that is there back to the two owners ``NOT VALID``, in its
transaction, between the same bounded wait and its reset: a ``NOT VALID`` rule reads no row, so the module's source
rows (and every workspace's copy of one, linked to them) stay as they are, and only a new or changed row must be a
workspace's or the Marketplace's. Taking those rows away is an operator's decision, not a schema step's. Its
statements sit inside ``downgrade``.

Revision ID: prd290_w1_module_owner_20261203
Revises: prd289_w2_agent_asks_20261203
Create Date: 2026-12-03
"""
from alembic import op

revision = "prd290_w1_module_owner_20261203"
down_revision = "prd289_w2_agent_asks_20261203"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"
MODULE = "module"
RULES = (("agents", "ck_agents_owner_type"), ("workflow_recipes", "ck_recipes_owner_type"))
WIDER = "CHECK (owner_type IN ('workspace', 'marketplace', 'module'))"
NARROWER = "CHECK (owner_type IN ('workspace', 'marketplace'))"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"


def _the_rule(table: str, name: str) -> str:
    return f"SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass('{table}') AND conname = '{name}'"


def _widen(table: str, name: str) -> str:
    """The swap, run only while the rule is there and does not allow ``module``."""
    return (
        "DO $$ BEGIN "
        f"IF EXISTS ({_the_rule(table, name)} "
        f"AND strpos(pg_get_constraintdef(oid), '''{MODULE}''') = 0) THEN "
        f"ALTER TABLE {table} DROP CONSTRAINT {name}, ADD CONSTRAINT {name} {WIDER} NOT VALID; "
        "END IF; END $$;"
    )


def _validate(table: str, name: str) -> str:
    """The rule validated, only when it is there and not validated yet."""
    return (
        "DO $$ BEGIN "
        f"IF EXISTS ({_the_rule(table, name)} AND NOT convalidated) THEN "
        f"ALTER TABLE {table} VALIDATE CONSTRAINT {name}; "
        "END IF; END $$;"
    )


# In the upgrade's transaction: no statement here reads a row.
_UPGRADE = (_SET_LOCK_TIMEOUT, *(_widen(table, name) for table, name in RULES), _DEFAULT_LOCK_TIMEOUT)

# In the autocommit block, each its own statement (SHARE UPDATE EXCLUSIVE: writes go on).
_VALIDATE = tuple(_validate(table, name) for table, name in RULES)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)
    with op.get_context().autocommit_block():
        for statement in _VALIDATE:
            op.execute(statement)


def downgrade() -> None:
    for statement in (
        _SET_LOCK_TIMEOUT,
        *(
            "DO $$ BEGIN "
            f"IF EXISTS ({_the_rule(table, name)}) THEN "
            f"ALTER TABLE {table} DROP CONSTRAINT {name}, ADD CONSTRAINT {name} {NARROWER} NOT VALID; "
            "END IF; END $$;"
            for table, name in RULES
        ),
        _DEFAULT_LOCK_TIMEOUT,
    ):
        op.execute(statement)
