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
  they conflict with the row of the same provider and name that has none. Only ``own_server`` rows
  carry a workspace (no writer gives one to a row on another provider), so for every other provider
  the rule holds as before.

No row is written or deleted, and no column or other index changes. Nothing references the constraint
(no foreign key points at these columns), so it drops without ``CASCADE``. A database ``create_all``
built already holds the new shape; the upgrade drops it if it exists and adds it again, so it ends in
the same place on any database and can run twice.

Locks: ``ACCESS EXCLUSIVE`` on ``llm_models`` from the first ``ALTER TABLE`` to the end of the upgrade's
one transaction, while the new unique index is built. The table holds hundreds to a few thousand rows,
so that is a short scan; reads and writes of ``llm_models`` wait for it.

The downgrade puts the two-column rule back. It cannot hold while two rows share a provider and a name
(two workspaces' rows, or a workspace's and the install's), and it deletes or renames none of them: it
takes the same lock, counts those names, and when there are any stops with a message that gives the
count and says to remove the extra rows first, changing nothing.

Revision ID: prd285_w4_models_per_workspace_20261202
Revises: prd286_w2_added_to_disconnected_20261201
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op

revision = "prd285_w4_models_per_workspace_20261202"
down_revision = "prd286_w2_added_to_disconnected_20261201"
branch_labels = None
depends_on = None

_DROP = "ALTER TABLE llm_models DROP CONSTRAINT IF EXISTS uq_llm_models_provider_model;"
_UPGRADE = (
    _DROP,
    "ALTER TABLE llm_models ADD CONSTRAINT uq_llm_models_provider_model "
    "UNIQUE NULLS NOT DISTINCT (serving_provider, model_id, workspace_id);",
)
_LOCK = "LOCK TABLE llm_models IN ACCESS EXCLUSIVE MODE;"
_SHARED_NAMES = (
    "SELECT count(*) AS names, CAST(coalesce(sum(held), 0) AS bigint) AS held_by "
    "FROM (SELECT count(*) AS held FROM llm_models GROUP BY serving_provider, model_id HAVING count(*) > 1) AS shared;"
)
_DOWNGRADE = (
    _DROP,
    "ALTER TABLE llm_models ADD CONSTRAINT uq_llm_models_provider_model UNIQUE (serving_provider, model_id);",
)
_CANNOT_DOWNGRADE = (
    "Cannot downgrade {revision}: {names} model name(s) are each held by more than one llm_models row on the "
    "same provider ({held_by} rows in all), and the rule before it allowed one row per provider and name. "
    "Nothing was changed. Remove the extra rows first (a workspace's own_server model that shares its name "
    "with another workspace's or with the install's list), then run the downgrade again."
)


def upgrade() -> None:
    for statement in _UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    op.execute(_LOCK)
    names, held_by = op.get_bind().execute(sa.text(_SHARED_NAMES)).one()
    if names:
        raise RuntimeError(_CANNOT_DOWNGRADE.format(revision=revision, names=names, held_by=held_by))
    for statement in _DOWNGRADE:
        op.execute(statement)
