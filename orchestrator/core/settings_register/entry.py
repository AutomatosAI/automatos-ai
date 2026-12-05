"""PRD-293 §4.8 (US-306): one register entry, and the helper every section file builds its entries with.

An entry names one setting: an install-wide ``system_settings`` row (its category and key), or a
workspace setting (category ``workspace``, key the path in ``workspaces.settings``, such as
``orchestrator.heartbeat.enabled``). It says which Settings section draws it, who may change it,
which files read it, whether it is a secret, its default and the environment variable that can
also set it, and ``help``: one sentence a Settings row shows under its label, saying what the
setting does. An entry with ``seed`` is a row ``core/seeds/seed_system_settings.py`` seeds; the
mapping holds that row's other fields (type, description, whether required, validation). A row's
type and allowed values are read through ``core/settings_register/shape.py``.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Optional

# Who may change a setting. "environment": never editable on a screen (PRD-293 D12).
OPERATOR = "operator"
MANAGER = "manager"
ENVIRONMENT = "environment"
CHANGED_BY = (OPERATOR, MANAGER, "person", ENVIRONMENT)

# The category of a workspace setting; its key is the path in ``workspaces.settings``.
WORKSPACE_CATEGORY = "workspace"


@dataclass(frozen=True)
class SettingEntry:
    """One setting of the register (PRD-293 §4.8)."""

    category: str
    key: str
    section: str
    label: str
    changed_by: str
    readers: tuple[str, ...]
    secret: bool = False
    default: Optional[str] = None
    env: Optional[str] = None
    advanced: bool = False
    help: str = ""
    seed: Optional[Mapping[str, Any]] = None


def seed_fields(
    value_type: str,
    description: str,
    *,
    required: bool = False,
    rules: Optional[Mapping[str, Any]] = None,
) -> Mapping[str, Any]:
    """The seed row's other fields, read-only. ``rules`` left out means the row has no
    ``validation_rules`` field at all, which the seed stores differently from ``{}``."""
    fields: dict[str, Any] = {"value_type": value_type, "description": description, "is_required": required}
    if rules is not None:
        fields["validation_rules"] = rules
    return MappingProxyType(fields)


__all__ = ["CHANGED_BY", "ENVIRONMENT", "MANAGER", "OPERATOR", "WORKSPACE_CATEGORY", "SettingEntry", "seed_fields"]
