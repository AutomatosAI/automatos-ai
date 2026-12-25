"""The checks that a workspace's API packs offer (US-303)."""
from __future__ import annotations

from typing import Mapping
from uuid import UUID

from sqlalchemy.orm import Session

from services.workflow_engine.checks.base import Check


def offered(db: Session, workspace_id: UUID) -> Mapping[str, Check]:
    return {}
