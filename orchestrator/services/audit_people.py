"""PRD-313: what the database knows about a person, and the audit rows that they made or that name them.

``services.audit_names`` decides whether a row names somebody. This finds what they are called, and reads the rows.
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Mapping, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from services.audit_names import Named

# The first look: rows that may name them. ``Named.is_in`` decides.
_MAY_NAME = text(r"""
    SELECT id, workspace_id, user_id, action, resource_type, resource_id, resource_name, details, event_id, signature,
        content_digest FROM audit_logs
    WHERE (CAST(:ws AS uuid) IS NULL OR workspace_id = CAST(:ws AS uuid)) AND NOT content_erased
      AND (lower(resource_id) = ANY(CAST(:ids AS text[]))
           OR EXISTS (SELECT 1 FROM unnest(CAST(:said AS text[])) word
                      WHERE strpos(lower(concat_ws(' ', resource_id, resource_name, details::text)), lower(word)) > 0)
           OR EXISTS (SELECT 1 FROM unnest(CAST(:numbers AS text[])) number
                      WHERE details::text ~ ('\m' || regexp_replace(number, '\W', '\\\&', 'g') || '\M')))
""")
_MADE_BY = text("""
    SELECT id, workspace_id, user_id, action, resource_type, resource_id, resource_name, event_id, signature, actor_digest,
        CASE WHEN :whole THEN details ELSE '{}'::jsonb END AS details FROM audit_logs
    WHERE user_id = :person AND (CAST(:ws AS uuid) IS NULL OR workspace_id = CAST(:ws AS uuid))
""")


def rows_naming(db: Session, who: Named, workspace_id: Optional[Any] = None) -> Iterator[Mapping[str, Any]]:
    """The rows whose content names them and is still there, of one workspace or of all."""
    rows = db.execute(_MAY_NAME, {"ws": _said(workspace_id), "ids": [i.lower() for i in who.ids], "said": who.said,
                                  "numbers": who.numbers},
                      execution_options={"stream_results": True, "yield_per": 1000}).mappings()
    return (row for row in rows if who.is_in(row))


def rows_made_by(db: Session, account: Optional[int], workspace_id: Optional[Any] = None, *,
                 whole: bool = False) -> Iterator[Mapping[str, Any]]:
    """The rows that still say they were made by this account. Their ``details`` are empty unless ``whole``."""
    return iter(db.execute(_MADE_BY, {"ws": _said(workspace_id), "person": account, "whole": whole},
                           execution_options={"stream_results": True, "yield_per": 1000}).mappings())


def _said(workspace_id: Optional[Any]) -> Optional[str]:
    return str(workspace_id) if workspace_id is not None else None


def person(db: Session, user_id: int) -> Named:
    found = db.execute(text("SELECT * FROM users WHERE id = :id"), {"id": user_id}).mappings().first() or {}
    written = {column: str(found.get(column) or "").strip() for column in ("email", "clerk_user_id", "username", "name")}
    called = {column: value.lower() for column, value in written.items()}
    words = {word for column in ("email", "clerk_user_id") if (word := called[column])}
    names = {name for name in (called["username"], called["name"]) if name} - words
    return Named(words=frozenset(words | {name for name in names if "@" in name}), names=frozenset(names),
                 account=user_id, memberships=frozenset(_memberships(db, user_id)),
                 workspaces=frozenset(workspaces_of(db, user_id)), as_written=frozenset(filter(None, written.values())))


def workspaces_of(db: Session, user_id: int) -> List[str]:
    """Those they were part of: a member, now or before, or the owner, or somebody who did something there."""
    return list(db.execute(text(
        "SELECT CAST(workspace_id AS text) FROM workspace_members WHERE user_id = :id UNION "
        "SELECT CAST(id AS text) FROM workspaces WHERE owner_id = :id UNION "
        "SELECT CAST(workspace_id AS text) FROM audit_logs WHERE workspace_id IS NOT NULL AND (user_id = :id "
        "OR details->>'removed_user_id' = CAST(:id AS text))"), {"id": user_id}).scalars())


def _memberships(db: Session, user_id: int) -> List[str]:
    """The membership ids that rows know them by, those that have ended included."""
    return [str(member) for member in db.execute(text(
        "SELECT CAST(id AS text) FROM workspace_members WHERE user_id = :id UNION "
        "SELECT resource_id FROM audit_logs WHERE resource_type = 'member' AND resource_id IS NOT NULL "
        "AND details->>'removed_user_id' = CAST(:id AS text)"), {"id": user_id}).scalars()]


def accounts_of(db: Session, emails: set[str]) -> Dict[str, int]:
    if not emails:
        return {}
    return {email: account for email, account in db.execute(
        text("SELECT lower(email), id FROM users WHERE lower(email) = ANY(:emails)"), {"emails": sorted(emails)})}


__all__ = ["accounts_of", "person", "rows_made_by", "rows_naming", "workspaces_of"]
