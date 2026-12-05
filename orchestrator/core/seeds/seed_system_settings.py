"""
Seed System Settings
===================

Seeds the install-wide system settings from the settings register (PRD-293 §4.8, US-306):
one row for each register entry that carries ``seed`` (``core/settings_register/``), so a
setting cannot be seeded without an entry. To add a setting, add its entry there.

PRD-26: System Settings Configuration — comprehensive settings seed.
PRD-136: Collapsed 12 LLM silos to 3 tiers (Auto / System / Embeddings).

CRITICAL: This script NEVER overwrites existing user values, with ONE explicit
documented exception (PRD-284 US-102): when an active enterprise install model
lock renders an existing ``orchestrator_llm``, ``system_llm``, ``decision_engine``,
``embeddings``, or ``recipe.empty_completion_fallback_model`` row disallowed (or a
stored ``memory.distill_*`` / ``content_creation.blog_cover_*`` row, PRD-285),
the row is reconciled to the locked default, an admin audit-log entry records
previous and new values, and inheriting Auto agents are restamped after commit.
- If setting exists and is allowed: only updates default_value, description,
  validation, and required/sensitive flags. The user's chosen `value` is preserved.
- If setting doesn't exist: creates with default_value as the initial value.

The four caller settings of PRD-285 (``install_policy_seed.RECONCILED_CALLER_SETTINGS``) are seeded since
PRD-293 US-413, empty, as their readers treat a missing row. The loop leaves the lock out of them: a new
row stays empty under any lock (every lock allows empty), and ``reconcile_caller_settings`` reconciles a
stored value the lock refuses, after the loop, as it did before they were seeded.

Tooltip copy lives on each setting's `description` field — the frontend reads
it directly. Keep descriptions plain-English, no jargon.
"""

import copy
import logging
from typing import Any, Optional

from sqlalchemy.orm import Session

from core.models.system_settings import SystemSetting
from core.seeds.install_policy_seed import (
    RECONCILED_CALLER_SETTINGS,
    active_seed_policy,
    finalize_install_policy_reconciliation,
    locked_default_for,
    reconcile_caller_settings,
    reconciled_value_if_disallowed,
)
from core.settings_register.entry import SettingEntry
from core.settings_register.register import REGISTER

logger = logging.getLogger(__name__)


def seed_row(entry: SettingEntry) -> dict[str, Any]:
    """The seed row of a register entry: its category, key and default, and its seed fields.

    A secret is marked ``is_sensitive``; its default, which the register never holds, is empty.
    A NEW dict: the register's own mappings are never handed to the database session.
    """
    row: dict[str, Any] = {
        "category": entry.category,
        "key": entry.key,
        "default_value": entry.default if entry.default is not None else "",
        **copy.deepcopy(dict(entry.seed or {})),
    }
    if entry.secret:
        row["is_sensitive"] = True
    return row


def seed_rows() -> list[dict[str, Any]]:
    """Every row the seed writes, in register order: the entries that carry ``seed``."""
    return [seed_row(entry) for entry in REGISTER if entry.seed is not None]


def _refresh_existing(
    existing: SystemSetting, setting_data: dict, target_default: Optional[str], policy: Any, reconciled: list,
) -> bool:
    """Bring an existing row's metadata to the seed's, keeping its value unless the install's
    model lock refuses it (PRD-284 US-102). True when anything changed."""
    cat, key = setting_data["category"], setting_data["key"]
    metadata_changed = False
    if existing.default_value != target_default:
        existing.default_value = target_default
        metadata_changed = True
    if existing.description != setting_data.get("description"):
        existing.description = setting_data.get("description")
        metadata_changed = True
    if (existing.validation_rules or {}) != (setting_data.get("validation_rules") or {}):
        existing.validation_rules = setting_data.get("validation_rules") or {}
        metadata_changed = True
    if existing.is_required != setting_data.get("is_required", False):
        existing.is_required = setting_data.get("is_required", False)
        metadata_changed = True
    if existing.is_sensitive != setting_data.get("is_sensitive", False):
        existing.is_sensitive = setting_data.get("is_sensitive", False)
        metadata_changed = True
    replacement = reconciled_value_if_disallowed(cat, key, existing.value, target_default, policy)
    if replacement is not None:
        reconciled.append({"category": cat, "key": key, "previous": existing.value, "new": replacement})
        existing.value = replacement
        metadata_changed = True
    return metadata_changed


def _row_policy(category: str, key: str, policy: Any) -> Any:
    """The install lock the loop applies to one row: none for a caller setting
    ``reconcile_caller_settings`` reconciles after the loop (module docstring)."""
    return None if (category, key) in RECONCILED_CALLER_SETTINGS else policy


def _new_row(setting_data: dict, target_default: Optional[str]) -> SystemSetting:
    """A row the install does not hold yet, its value the default."""
    return SystemSetting(
        category=setting_data["category"],
        key=setting_data["key"],
        value=target_default,
        default_value=target_default,
        value_type=setting_data.get("value_type", "string"),
        description=setting_data.get("description"),
        is_sensitive=setting_data.get("is_sensitive", False),
        is_required=setting_data.get("is_required", False),
        validation_rules=setting_data.get("validation_rules"),
        created_by="system",
    )


def seed_system_settings(db: Session):
    """
    Seed the register's install-wide settings.

    CRITICAL: Never overwrites existing user values.
    """
    # PRD-137 Fix #1: removed _STALE_FIXES block.
    # The block was a one-time backfill that never had a termination flag,
    # so on every container restart it overwrote any orchestrator_llm value
    # not equal to the hardcoded default — defeating the Settings UI.

    policy = active_seed_policy()
    created_count = 0
    updated_count = 0
    preserved_count = 0
    reconciled: list[dict] = []

    for setting_data in seed_rows():
        cat, key = setting_data["category"], setting_data["key"]
        row_policy = _row_policy(cat, key, policy)
        target_default = locked_default_for(cat, key, setting_data.get("default_value"), row_policy)
        setting_data = {**setting_data, "default_value": target_default}
        existing = db.query(SystemSetting).filter(
            SystemSetting.category == cat,
            SystemSetting.key == key,
        ).first()

        if existing is None:
            db.add(_new_row(setting_data, target_default))
            created_count += 1
        elif _refresh_existing(existing, setting_data, target_default, row_policy, reconciled):
            updated_count += 1
        else:
            preserved_count += 1

    try:
        reconciled.extend(reconcile_caller_settings(db, policy))  # PRD-285 US-202: the caller settings the loop leaves to it
        if reconciled:
            db.flush()
            finalize_install_policy_reconciliation(db, policy, reconciled)
        db.commit()
        logger.info(
            "Seeded system settings: %d created, %d updated, %d preserved (%d reconciled)",
            created_count, updated_count, preserved_count, len(reconciled),
        )
        return created_count, updated_count
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to seed system settings: {e}")
        raise
