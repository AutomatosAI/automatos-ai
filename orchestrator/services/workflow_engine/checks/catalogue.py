"""Every check there is, by the name a file uses."""
from __future__ import annotations

from types import MappingProxyType
from typing import Dict, Mapping

from services.workflow_engine.checks import github, tickets
from services.workflow_engine.checks.base import Check
from services.workflow_engine.format.spec import CheckSpec

_CHECKS: Dict[str, Check] = {
    "github.pull-request": github.READ,
    "github.merge": github.MERGE,
    "ticket.read": tickets.READ,
    "ticket.file": tickets.FILE,
    "ticket.move": tickets.MOVE,
}
_SPECS: Dict[str, CheckSpec] = {name: check.spec for name, check in _CHECKS.items()}

CATALOGUE: Mapping[str, Check] = MappingProxyType(_CHECKS)
SPECS: Mapping[str, CheckSpec] = MappingProxyType(_SPECS)
