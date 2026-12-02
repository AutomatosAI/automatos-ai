"""A model name on a provider: once for the install, and once per workspace (2 Dec 2026).

PRD-285, your own model server, Wave 4 (§5.12, US-402). The ONE migration of the story:

* ``uq_llm_models_provider_model`` was unique on (``serving_provider``, ``model_id``): a name could be
  used once on an install, so two workspaces could not each add a model called ``llama3`` to their own
  model servers, and neither could reuse a name from the install's list (``OWN_MODEL_MODELS``). It
  becomes unique on (``serving_provider``, ``model_id``, ``workspace_id``) ``NULLS NOT DISTINCT``: one
  row per name where ``workspace_id`` is null (the install's row), and one per name and workspace where
  it is not (a workspace's own row). ``NULLS NOT DISTINCT`` (Postgres 15 and later) keeps two rows with
  no workspace a clash, as before.
* The constraint keeps its name, so the upserts that name it (``ON CONFLICT ON CONSTRAINT
  uq_llm_models_provider_model`` in ``core/seeds/seed_models.py`` and
  ``core/services/provider_catalog_sync.py``) still find it. Those insert rows with no workspace, so
  they conflict with the row of the same provider and name that has none.

**The upgrade refuses, changing nothing, when old data would become ambiguous.** Only ``own_server``
rows are meant to carry a workspace, and no code ever gave one to a row on another provider, but the
column has existed since February 2026 and such a row could have been written by hand. Under the old
rule it is the one row for its provider and name; under the new one the catalogue upserts would add
a row with no workspace beside it, and a reader by name would then find two. So before the rule
changes, a server-side block counts the rows with a workspace on a provider other than ``own_server``
and, when there are any, raises with the count and what to do: clear the workspace on those rows
(every reader already treats a row on another provider as the install's) or remove them, then run
the upgrade again. The migration itself writes no row.

No row is written or deleted, and no column or other index changes. Nothing references the constraint
(no foreign key points at these columns), so it drops without ``CASCADE``. A database ``create_all``
built already holds the new shape; the upgrade drops it if it exists and adds it again, so it ends in
the same place on any database and can run twice.

Locks: ``ACCESS EXCLUSIVE`` on ``llm_models`` from the ``LOCK TABLE`` to the end of the transaction,
while the check runs and the new unique index is built. The table holds hundreds to a few thousand
rows, so that is a short scan; reads and writes of ``llm_models`` wait for it. The API container runs
``alembic upgrade`` at start-up, every pending revision in one transaction, and the lock would queue
behind any open transaction that touched the table; so the upgrade first sets ``lock_timeout``
(``LOCK_TIMEOUT``, for this transaction only) and, as its last statement, sets it back to the default,
so a later revision in the same transaction is not bound by it. A start-up that cannot take the lock
in time fails, changing nothing, and the deploy's retry runs it again.

The downgrade puts the two-column rule back. It cannot hold while two rows share a provider and a name
(two workspaces' rows, or a workspace's and the install's), and it deletes or renames none of them: it
takes the same lock and, in a server-side block (so ``alembic downgrade --sql`` writes the check into
its script too), counts those names and, when there are any, raises with the counts, changing nothing.

Revision ID: prd285_w4_models_per_workspace_20261202
Revises: prd286_w2_added_to_disconnected_20261201
Create Date: 2026-12-02
"""
from alembic import op

revision = "prd285_w4_models_per_workspace_20261202"
down_revision = "prd286_w2_added_to_disconnected_20261201"
branch_labels = None
depends_on = None

LOCK_TIMEOUT = "10s"

_SET_LOCK_TIMEOUT = f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';"
_DEFAULT_LOCK_TIMEOUT = "SET LOCAL lock_timeout TO DEFAULT;"
_LOCK = "LOCK TABLE llm_models IN ACCESS EXCLUSIVE MODE;"
_DROP = "ALTER TABLE llm_models DROP CONSTRAINT IF EXISTS uq_llm_models_provider_model;"

# Server-side checks: they raise in the database, so they run the same online and in --sql scripts.
# Messages are joined with || (no format placeholders, no percent signs), and no apostrophe or colon
# followed by a word sits inside them (op.execute reads a string as text(), where :word is a parameter).
_REFUSE_WORKSPACE_ON_OTHER_PROVIDERS = (
    "DO $$ DECLARE stray bigint; BEGIN "
    "SELECT count(*) INTO stray FROM llm_models "
    "WHERE workspace_id IS NOT NULL AND serving_provider <> 'own_server'; "
    "IF stray > 0 THEN RAISE EXCEPTION USING MESSAGE = "
    f"'Cannot upgrade to {revision}: ' || stray || ' llm_models row(s) on a provider other than own_server "
    "carry a workspace (workspace_id). Under the new rule the catalogue would add a row with no workspace "
    "beside each, and a model would then have two rows. Nothing was changed. Clear the workspace_id of "
    "those rows (every reader already treats a row on another provider as install-wide) or remove them, "
    "then run the upgrade again.'; "
    "END IF; END $$;"
)
_REFUSE_SHARED_NAMES = (
    "DO $$ DECLARE names bigint; held_by bigint; BEGIN "
    "SELECT count(*), coalesce(sum(held), 0) INTO names, held_by FROM "
    "(SELECT count(*) AS held FROM llm_models GROUP BY serving_provider, model_id HAVING count(*) > 1) AS shared; "
    "IF names > 0 THEN RAISE EXCEPTION USING MESSAGE = "
    f"'Cannot downgrade {revision}: ' || names || ' model name(s) are each held by more than one llm_models "
    "row on the same provider (' || held_by || ' rows in all), and the rule before it allowed one row per "
    "provider and name. Nothing was changed. Remove the extra rows first (an own_server model of a workspace "
    "that shares its name with another workspace or with the install list), then run the downgrade again.'; "
    "END IF; END $$;"
)

_UPGRADE = (
    _SET_LOCK_TIMEOUT,
    _LOCK,
    _REFUSE_WORKSPACE_ON_OTHER_PROVIDERS,
    _DROP,
    "ALTER TABLE llm_models ADD CONSTRAINT uq_llm_models_provider_model "
    "UNIQUE NULLS NOT DISTINCT (serving_provider, model_id, workspace_id);",
    _DEFAULT_LOCK_TIMEOUT,
)
_DOWNGRADE = (
    _LOCK,
    _REFUSE_SHARED_NAMES,
    _DROP,
    "ALTER TABLE llm_models ADD CONSTRAINT uq_llm_models_provider_model UNIQUE (serving_provider, model_id);",
)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in _DOWNGRADE:
        op.execute(statement)
