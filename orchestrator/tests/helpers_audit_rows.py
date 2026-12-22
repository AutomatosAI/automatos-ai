"""How a test makes audit rows fail, and how it removes the audit rows it made (PRD-313 §4.5): under the setting the retention job uses, since
nothing else may delete one. It is for cleaning up. A test of a purge or an erasure lets the app do it."""
from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import text

from core.workspaces.audit_maintenance import RETENTION, maintenance


def refuse_audit_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every row fails as it is saved, whoever writes it: for testing what a change does then."""
    def refuse(_details: Any) -> Any:
        raise ValueError("this row cannot be written")

    monkeypatch.setattr("core.workspaces.audit.clean_details", refuse)


def no_legal_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    """For a test whose database is a stand-in that cannot be asked. ``test_prd313_w3_holds.py`` tests the holds."""
    from services import audit_retention, audit_sealing, legal_holds

    for module in (legal_holds, audit_retention, audit_sealing):
        monkeypatch.setattr(module, "in_force", lambda *_, **_named: legal_holds.InForce())
        monkeypatch.setattr(module, "no_new_holds", lambda _db: None)


def remove_audit_rows(db: Any, where: str, **params: Any) -> None:
    """Delete the rows ``where`` finds, on ``db``'s own transaction: a session, or a connection."""
    with maintenance(db, RETENTION):
        db.execute(text(f"DELETE FROM audit_logs WHERE {where}"), params)


def remove_workspace_audit(db: Any, workspace_id: Any) -> None:
    """The workspace's rows, seals, receipts and holds."""
    ws = {"ws": str(workspace_id)}
    remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid)", **ws)
    with maintenance(db, RETENTION):
        db.execute(text("DELETE FROM audit_seal_rows WHERE seal_id IN "
                        "(SELECT id FROM audit_seals WHERE workspace_id = CAST(:ws AS uuid))"), ws)
        for table in ("audit_seals", "audit_receipts"):
            db.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:ws AS uuid)"), ws)  # noqa: S608 — two fixed names
    for table in ("legal_holds", "waiting_erasures", "audit_windows"):
        db.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:ws AS uuid)"), ws)  # noqa: S608 — three fixed names


def forget_every_seal() -> None:
    """After a test that signs: once an install has a signed seal it seals nothing without a key, and the next test
    may have none."""
    from core.database.database import engine

    with engine.begin() as conn, maintenance(conn, RETENTION):
        for table in ("audit_seal_rows", "audit_seals", "audit_receipts"):
            conn.execute(text(f"DELETE FROM {table}"))  # noqa: S608 — three fixed names
