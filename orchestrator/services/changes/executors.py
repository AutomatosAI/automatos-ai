"""PRD-316 §11.1: the Executors a workspace has, and what each last said it allows.

An Executor counts while the key it called with still works. Switching its module off revokes that key, so its
templates, its tool and its cards go with it.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Mapping, Optional

from pydantic import ValidationError
from sqlalchemy import or_
from sqlalchemy.orm import Session

from core.models.change_proposals import ChangeExecutor
from core.models.sdk_api_keys import SdkApiKey
from core.workspaces.audit import AuditService
from services.changes.canonical import CanonicalError
from services.changes.hello import Hello, digest_of
from services.changes.records import CONFLICT, FORBIDDEN, UNPROCESSABLE, ChangeProblem, as_uuid

QUIET_AFTER = timedelta(minutes=15)
HELLO_ACTION = "change:executor_hello"
MODULE_ACTOR = "module"
NONE_HERE = "No Executor is connected to this workspace, so no change can be asked for."
WHICH_ONE = "This workspace has more than one Executor. Say which: {names}."
NOT_KNOWN = "There is no Executor called {name} here."
ANOTHER_KEY = "Another key already speaks for the Executor {name}. Revoke that key first, or give this Executor another name."


def active_executors(db: Session, workspace_id: Any, *, now: datetime) -> List[ChangeExecutor]:
    """The workspace's Executors whose key still works, by name."""
    return (db.query(ChangeExecutor)
            .join(SdkApiKey, SdkApiKey.id == ChangeExecutor.api_key_id)
            .filter(ChangeExecutor.workspace_id == workspace_id, SdkApiKey.workspace_id == workspace_id,
                    SdkApiKey.is_active.is_(True), or_(SdkApiKey.expires_at.is_(None), SdkApiKey.expires_at > now))
            .order_by(ChangeExecutor.executor_id).all())


def executor_named(db: Session, workspace_id: Any, name: str, *, lock: bool = False) -> Optional[ChangeExecutor]:
    """The workspace's Executor called ``name``, whatever its key, or None."""
    query = db.query(ChangeExecutor).filter(ChangeExecutor.workspace_id == workspace_id,
                                            ChangeExecutor.executor_id == name)
    return (query.with_for_update() if lock else query).first()


def executor_for(db: Session, workspace_id: Any, name: Optional[str], *, now: datetime) -> ChangeExecutor:
    """The Executor a new change is for: the one named, or the only one there is."""
    here = active_executors(db, workspace_id, now=now)
    if not here:
        raise ChangeProblem(CONFLICT, NONE_HERE)
    if name:
        found = next((e for e in here if e.executor_id == name), None)
        if found is None:
            raise ChangeProblem(UNPROCESSABLE, NOT_KNOWN.format(name=name))
        return found
    if len(here) > 1:
        raise ChangeProblem(UNPROCESSABLE, WHICH_ONE.format(names=", ".join(e.executor_id for e in here)))
    return here[0]


def is_quiet(executor: ChangeExecutor, now: datetime) -> bool:
    """Whether it has not asked for work for longer than any timer it should be on."""
    return now - executor.last_seen_at > QUIET_AFTER


def _works(key: SdkApiKey, now: datetime) -> bool:
    return bool(key.is_active) and (key.expires_at is None or key.expires_at > now)


def seen(db: Session, executor: ChangeExecutor, api_key_id: Any, now: datetime) -> None:
    """It called, with this key. The key an Executor called with speaks for it until that key stops working, so another
    key in the workspace that may execute changes cannot answer for it."""
    calling = as_uuid(api_key_id)
    if executor.api_key_id is not None and executor.api_key_id != calling:
        held = (db.query(SdkApiKey)
                .filter(SdkApiKey.id == executor.api_key_id, SdkApiKey.workspace_id == executor.workspace_id).first())
        if held is not None and _works(held, now):
            raise ChangeProblem(FORBIDDEN, ANOTHER_KEY.format(name=executor.executor_id))
    executor.last_seen_at, executor.api_key_id = now, calling


def take_hello(db: Session, workspace_id: Any, body: Mapping[str, Any], *, api_key_id: Any, now: datetime) -> str:
    """Keep what an Executor says it allows, and answer the digest it will name it by."""
    try:
        said = Hello.model_validate(dict(body))
        digest = digest_of(body)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        raise ChangeProblem(UNPROCESSABLE, f"{where}: {first['msg']}") from exc
    except CanonicalError as exc:
        raise ChangeProblem(UNPROCESSABLE, str(exc)) from exc
    executor = executor_named(db, workspace_id, said.executor_id, lock=True)
    if executor is None:
        executor = ChangeExecutor(workspace_id=workspace_id, executor_id=said.executor_id)
        db.add(executor)
    executor.hello, executor.hello_digest = dict(body), digest
    seen(db, executor, api_key_id, now)
    AuditService(db).add(str(workspace_id), None, HELLO_ACTION, actor_type=MODULE_ACTOR, resource_type="change_executor",
                         resource_id=said.executor_id, resource_name=said.executor_id, details=_hello_facts(said, digest))
    return digest


def _hello_facts(said: Hello, digest: str) -> Dict[str, Any]:
    """What the audit row keeps of a hello: names and ids, enough to see what changed and when."""
    return {"digest": digest, "paused": said.paused, "templates": [t.name for t in said.templates],
            "keys": [k.keyid for k in said.approver_keys]}
