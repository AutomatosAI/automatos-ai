"""PRD-316 §5: a change as people read it.

``summary_of`` is the row a ticket shows, and ``signing_part`` is what this person needs to sign it. The document goes
out as the text that was hashed: the browser shows that text and works the hash out from it again.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy.orm import Session

from core.models.change_proposals import ApproverKey, ChangeExecutor, ChangeProposal
from core.models.core import Agent, User
from services.changes import states
from services.changes.approvals import PAYLOAD_TYPE, approval_id, lifetime_for, subject_of
from services.changes.executors import is_quiet
from services.changes.keys import keys_of
from services.changes.signing import key_problem, signers_needed, why_not


def person_name(db: Session, user_pk: Optional[int]) -> Optional[str]:
    """What a person is called, or None when nobody is named."""
    row = db.query(User.name, User.email).filter(User.id == user_pk).first() if user_pk is not None else None
    return (row.name or row.email) if row is not None else None


def _named(db: Session, step: Mapping[str, Any]) -> Dict[str, Any]:
    """A step of the history with the person's name. A card records its people by their sign-in id, the rest by ours."""
    kind, _, who = str(step["by"]).partition(":")
    name = None
    if kind == "user":
        name = person_name(db, int(who)) if who.isdigit() else person_name(
            db, db.query(User.id).filter(User.clerk_user_id == who).scalar())
    return {**step, "name": name}


def _asked_by(db: Session, change: ChangeProposal) -> Dict[str, Any]:
    agent = None
    if change.asked_by_agent is not None:
        agent = (db.query(Agent.name)
                 .filter(Agent.id == change.asked_by_agent, Agent.workspace_id == change.workspace_id).scalar())
    return {"agent": agent, "person": person_name(db, change.asked_by_user)}


def executor_view(executor: Optional[ChangeExecutor], name: str, now: datetime) -> Dict[str, Any]:
    """The Executor a change is for: when it was last in touch, and whether that is too long ago."""
    if executor is None:
        return {"id": name, "last_seen_at": None, "quiet": True, "paused": False}
    return {"id": name, "last_seen_at": executor.last_seen_at.isoformat(), "quiet": is_quiet(executor, now),
            "paused": bool(executor.hello.get("paused"))}


def summary_of(db: Session, change: ChangeProposal, executor: Optional[ChangeExecutor], now: datetime) -> Dict[str, Any]:
    """A change's row on its ticket."""
    return {
        "id": str(change.id), "task_id": change.task_id, "state": change.state, "asked": change.asked,
        "asked_by": _asked_by(db, change), "executor": executor_view(executor, change.executor_id, now),
        "risk": change.risk, "hash": change.document_hash, "approval_grant_id": change.approval_grant_id,
        "signatures": [{name: signature[name] for name in ("keyid", "name", "at")} for signature in change.signatures],
        "signers_needed": signers_needed(change, executor),
        "approval_ends_at": change.approval_ends_at,
        "outcome": {"code": change.outcome_code, "detail": change.outcome_detail},
        "history": [_named(db, step) for step in change.history],
        "created_at": change.created_at.isoformat() if change.created_at else None,
    }


def _signing_key(change: ChangeProposal, executor: Optional[ChangeExecutor], key: ApproverKey) -> Dict[str, Any]:
    return {"keyid": key.keyid, "credential_id": key.credential_id, "name": key.name,
            "problem": key_problem(change, executor, key.keyid)}


def signing_part(db: Session, change: ChangeProposal, executor: Optional[ChangeExecutor], *, user_pk: Optional[int],
                 may_decide: bool, site: str, now: datetime) -> Optional[Dict[str, Any]]:
    """What the browser needs to build and sign the approval; None when nothing waits for a signature."""
    if change.state != states.DRAFTED or not may_decide or user_pk is None:
        return None
    limit = executor.hello.get("max_grant_ttl_seconds", 1) if executor is not None else 1
    return {
        "why_not": why_not(change, user_pk), "site": site, "payload_type": PAYLOAD_TYPE,
        "payload": change.payload,  # what the first person signed, for the second to sign
        "grant_id": approval_id(change.id), "audience": change.executor_id, "approver": subject_of(user_pk),
        "now": int(now.timestamp()), "lifetime_seconds": lifetime_for(limit),
        "keys": [_signing_key(change, executor, key) for key in keys_of(db, change.workspace_id, user_pk)],
    }


def key_view(key: ApproverKey, executors: List[ChangeExecutor], user_pk: int) -> Dict[str, Any]:
    """One of a person's own keys, and which Executors know it."""
    known = [e.executor_id for e in executors
             if any(k["keyid"] == key.keyid for k in e.hello.get("approver_keys", []))]
    return {"id": str(key.id), "keyid": key.keyid, "credential_id": key.credential_id, "name": key.name,
            "synced": key.synced, "public_key": key.public_key, "subject": subject_of(user_pk),
            "created_at": key.created_at.isoformat() if key.created_at else None,
            "last_used_at": key.last_used_at.isoformat() if key.last_used_at else None, "known_to": known}


def option_view(executor: ChangeExecutor, now: datetime) -> Mapping[str, Any]:
    """What can be asked of one Executor."""
    return {**executor_view(executor, executor.executor_id, now), "templates": executor.hello.get("templates", [])}
