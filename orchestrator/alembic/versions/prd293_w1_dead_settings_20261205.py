"""PRD-293 Wave 1 (US-101): the 50 seeded install-wide settings that nothing reads leave system_settings.

The seed (``core/seeds/seed_system_settings.py``, ``core/seeds/llm_tier_settings.py``) no longer
defines these rows, and no code reads them, by category and key or by key alone:

* ``general``: everything but ``coordinator_consistency_check_enabled`` and ``memory_store_max_chars``
  (the environment and the log level are read from the environment, through ``config.py``);
* ``orchestrator_llm`` and ``system_llm``: ``timeout_seconds`` and ``max_retries``;
* ``embeddings``: ``max_seq_length``, ``chunk_overlap`` and ``vector_store_type``;
* ``system_logging``: everything but ``log_level`` and ``log_format``;
* ``api_rate_limiting``: everything but the two per-minute rows (``requests_per_window``,
  ``window_seconds``);
* ``backend_api_keys``: everything but ``cohere_api_key``;
* ``llm_cost_audit``: ``enabled`` and ``log_every_call``;
* ``coordinator``: ``task_max_tool_iterations`` (its only reader, a config property, had no caller).

Each row goes with ``DELETE FROM system_settings WHERE category = :category AND key = :key``, bound
parameters, one pair at a time. A row that is already absent (a database ``create_all`` built and
never seeded, a second run) matches nothing, so the upgrade is safe to run again. No other row,
column or table is touched.

The downgrade does nothing, as for the other revisions that delete rows nothing reads
(``prd222_w2s5_drop_onboarding_agents``, ``auto_haiku_default_20261019``): the seed no longer defines
the rows and nothing reads them, so putting them back would only bring the dead fields back.

Revision ID: prd293_w1_dead_settings_20261205
Revises: prd291_w3_agents_unmapped_columns_20261203
Create Date: 2026-12-05
"""
from __future__ import annotations

import logging

import sqlalchemy as sa
from alembic import op

revision = "prd293_w1_dead_settings_20261205"
down_revision = "prd291_w3_agents_unmapped_columns_20261203"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

TABLE = "system_settings"
DELETE_ONE = "DELETE FROM system_settings WHERE category = :category AND key = :key"

REMOVED_SETTINGS = (
    ("general", "environment"),
    ("general", "log_level"),
    ("general", "deploy_host"),
    ("general", "deploy_port"),
    ("general", "deploy_user"),
    ("general", "deploy_key_path"),
    ("general", "deploy_enabled"),
    ("general", "nextauth_secret"),
    ("general", "nextauth_url"),
    ("general", "next_public_api_url"),
    ("orchestrator_llm", "timeout_seconds"),
    ("orchestrator_llm", "max_retries"),
    ("system_llm", "timeout_seconds"),
    ("system_llm", "max_retries"),
    ("embeddings", "max_seq_length"),
    ("embeddings", "chunk_overlap"),
    ("embeddings", "vector_store_type"),
    ("system_logging", "log_file_path"),
    ("system_logging", "log_max_size"),
    ("system_logging", "log_backup_count"),
    ("system_logging", "log_rotation_interval"),
    ("system_logging", "log_retention_days"),
    ("system_logging", "log_compress"),
    ("system_logging", "log_buffer_size"),
    ("system_logging", "log_flush_interval"),
    ("system_logging", "log_async"),
    ("system_logging", "log_queue_size"),
    ("api_rate_limiting", "enabled"),
    ("api_rate_limiting", "burst_limit"),
    ("api_rate_limiting", "recovery_time"),
    ("api_rate_limiting", "skip_successful_requests"),
    ("api_rate_limiting", "skip_failed_requests"),
    ("api_rate_limiting", "storage_backend"),
    ("api_rate_limiting", "cleanup_interval"),
    ("api_rate_limiting", "max_keys"),
    ("api_rate_limiting", "key_expiry"),
    ("backend_api_keys", "api_key"),
    ("backend_api_keys", "api_port"),
    ("backend_api_keys", "api_url"),
    ("backend_api_keys", "api_key_length"),
    ("backend_api_keys", "api_key_expiry"),
    ("backend_api_keys", "max_api_keys_per_user"),
    ("backend_api_keys", "api_key_prefix"),
    ("backend_api_keys", "api_timeout"),
    ("backend_api_keys", "api_retry_attempts"),
    ("backend_api_keys", "api_rate_limit_per_key"),
    ("backend_api_keys", "api_monitoring_enabled"),
    ("llm_cost_audit", "enabled"),
    ("llm_cost_audit", "log_every_call"),
    ("coordinator", "task_max_tool_iterations"),
)


def upgrade() -> None:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table(TABLE):
        logger.info("[prd293_w1_dead_settings] no %s table: nothing to delete", TABLE)
        return
    statement = sa.text(DELETE_ONE)
    deleted = 0
    for category, key in REMOVED_SETTINGS:
        deleted += bind.execute(statement, {"category": category, "key": key}).rowcount or 0
    logger.info("[prd293_w1_dead_settings] %d unread setting row(s) deleted", deleted)


def downgrade() -> None:
    """No-op: the rows are not put back (see the module docstring)."""
