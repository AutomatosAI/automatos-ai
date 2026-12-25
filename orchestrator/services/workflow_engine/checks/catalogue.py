"""Every check that each workspace has, by the name a file uses. A workspace's own API packs add more: ``here``."""
from __future__ import annotations

from types import MappingProxyType
from typing import Dict, Mapping

from services.workflow_engine.checks import changes, github, tickets
from services.workflow_engine.checks.base import Check

_CHECKS: Dict[str, Check] = {
    "change.signed": changes.SIGNED,
    "github.pull-request": github.READ,
    "github.merge": github.MERGE,
    "ticket.read": tickets.READ,
    "ticket.file": tickets.FILE,
    "ticket.move": tickets.MOVE,
}

CATALOGUE: Mapping[str, Check] = MappingProxyType(_CHECKS)
