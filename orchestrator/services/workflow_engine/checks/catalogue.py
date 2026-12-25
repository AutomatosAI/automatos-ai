"""Every check that each workspace has, by the name a file uses. A workspace's own API packs add more: ``here``."""
from __future__ import annotations

from types import MappingProxyType
from typing import Dict, Mapping

from services.workflow_engine.checks import changes, github, pdlc, tickets
from services.workflow_engine.checks.base import Check

_CHECKS: Dict[str, Check] = {
    "app.check": pdlc.APP_CHECK,
    "app.risk": pdlc.APP_RISK,
    "change.signed": changes.SIGNED,
    "github.commit-check": pdlc.GITHUB_COMMIT_CHECK,
    "github.pull-request": github.READ,
    "github.merge": github.MERGE,
    "pdlc.approval-policy": pdlc.PDLC_APPROVAL_POLICY,
    "ticket.read": tickets.READ,
    "ticket.file": tickets.FILE,
    "ticket.move": tickets.MOVE,
}

CATALOGUE: Mapping[str, Check] = MappingProxyType(_CHECKS)
