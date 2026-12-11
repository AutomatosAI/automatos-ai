"""PRD-299 wave 4: what a server key may do to its workspace's Deliverables, and the rule each call is put to.

Three actions, each asking a person in the registry (``requires_confirmation``), so on a server key's turn none runs
on the key's call: a person is asked in Studio, and the call runs once on their yes, on the key's turn again.

- ``platform_delete_deliverable`` (``deliverables:write``): the Deliverable leaves every page (``deleted_at``,
  ``DeliverableService.soft_delete``, as ``DELETE /api/deliverables/{id}``).
- ``platform_add_deliverable_to_knowledge`` (``documents:write``): its document becomes the owner's document, once
  (``services.owner_knowledge.add_deliverable``, as ``POST /api/deliverables/{id}/knowledge``).
- ``platform_remove_deliverable_from_knowledge`` (``documents:write``): that copy is deleted and the Deliverable
  stays (``owner_knowledge.remove_deliverable``, as ``DELETE /api/deliverables/{id}/knowledge``).

**Nobody is asked about a call the handler would refuse** (``key_rule``, which ``key_pre_ask`` puts a key's call to
before any approval; the wrapped handlers hold it again on the run after the yes, ``held_to_the_rule``):

- the call names its Deliverable by ``deliverable_id``, a UUID; a Deliverable of another workspace, or one already
  deleted, answers ``Deliverable not found``, as one that does not exist;
- a key deletes a Deliverable of the Deliverables page's own kinds: a blog post (``blog:write``'s) or an agent's
  report (the Reports page's) is refused by name;
- a key adds only a document the upload path reads (a PDF, Word, Excel, CSV, Markdown or text file), refused in
  ``owner_knowledge``'s own sentence otherwise;
- a key removes a copy only when every copy of that Deliverable is one it reads (no team limits it, no person keeps
  it: ``services.document_key_access``); otherwise the Deliverable answers as not found and nothing is removed. A
  Deliverable that is not in the knowledge base is refused, saying so.

A lookup that fails refuses the call (``RULE_UNREAD``): nobody is asked about what could not be looked up.

**What a key reads back.** A delete: its success and the Deliverable's id. An add: the Deliverable's id, the
document's id and whether it was already added. A removal: the Deliverable's id and how many copies went. A failure
the handler did not word reads as one fixed sentence (the detail is in the log).

**What a key makes is the key's.** The document an add files names the key (``sdk:<key id>``) as its uploader.

Every other turn runs the handlers as they are; the remove's reach rule holds in a room's turn too (it reads only
what no team limits and no person keeps).
"""
from __future__ import annotations

import functools
import logging
import os
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import text

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

DELETE = "platform_delete_deliverable"
ADD = "platform_add_deliverable_to_knowledge"
REMOVE = "platform_remove_deliverable_from_knowledge"
ACTIONS = (DELETE, ADD, REMOVE)
DELIVERABLE_ID = "deliverable_id"
NOT_THE_KEYS_KINDS = frozenset({"blog_post", "report"})

NEEDS_AN_ID = "deliverable_id is required: platform_list_deliverables gives each Deliverable's id."
NOT_AN_ID = "deliverable_id {said!r} is not a Deliverable's id: platform_list_deliverables gives each one's id."
NOT_FOUND = "Deliverable not found"
NOT_THE_KEYS_KIND = ("A key deletes the Deliverables page's own files: a blog post is deleted on the blog, and an "
                     "agent's report on the Reports page. Nothing was asked or deleted.")
NOT_IN_KNOWLEDGE = ("This Deliverable is not in the knowledge base, so there is nothing to remove. "
                    "Nothing was asked or removed.")
RULE_UNREAD = "The Deliverable could not be looked up just now, so nobody was asked. Try again later."
WRITE_FAILED = "The Deliverable could not be changed just now. Try again later."

_OUTPUT = text("SELECT id, title, artifact_type FROM v_workspace_outputs WHERE id = :id AND "
               "workspace_id = :ws AND deleted_at IS NULL")
_DELIVERABLE = text("SELECT id, title, file_name, file_path FROM deliverables WHERE id = CAST(:id AS uuid) AND "
                    "workspace_id = CAST(:ws AS uuid) AND deleted_at IS NULL")


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def deliverable_uuid(said: Any) -> Optional[str]:
    """The Deliverable id ``said`` names, as a canonical UUID text; None for anything that is not one."""
    if isinstance(said, bool) or not isinstance(said, (str, UUID)):
        return None
    try:
        return str(UUID(str(said).strip()))
    except ValueError:
        return None


def id_refusal(said: Any) -> Optional[str]:
    """Why ``said`` names no Deliverable at all (none given, or not a UUID); None when it is an id."""
    if said in (None, ""):
        return NEEDS_AN_ID
    return None if deliverable_uuid(said) else NOT_AN_ID.format(said=said)


def output_row(db: Any, workspace_id: Any, deliverable_id: str) -> Any:
    """The workspace's live Deliverable of any kind (the Deliverables feed, ``v_workspace_outputs``), or None."""
    return db.execute(_OUTPUT, {"id": deliverable_id, "ws": str(workspace_id)}).fetchone()


def deliverable_row(db: Any, workspace_id: Any, deliverable_id: str) -> Any:
    """The workspace's live Deliverable file (the ``deliverables`` table, what knowledge adds from), or None."""
    return db.execute(_DELIVERABLE, {"id": deliverable_id, "ws": str(workspace_id)}).fetchone()


def extension_of(row: Any) -> str:
    """The Deliverable file's extension, lower case (``.pdf``), as ``owner_knowledge`` reads it."""
    return os.path.splitext(row.file_name or row.file_path or "")[1].lower()


def knowledge_copies(db: Any, workspace_id: Any, deliverable_id: str) -> List[Any]:
    """The owner's documents the Deliverable was added as (tagged with it and ``added-by-owner``)."""
    from core.models.core import Document
    from services.owner_knowledge import DELIVERABLE_TAG, OWNER_TAG

    tag = DELIVERABLE_TAG.format(source_id=deliverable_id)
    return db.query(Document).filter(Document.workspace_id == UUID(str(workspace_id)), Document.tags.any(tag),
                                     Document.tags.any(OWNER_TAG)).order_by(Document.id).all()


def copies_out_of_reach(db: Any, workspace_id: Any, copies: List[Any]) -> bool:
    """Whether any of ``copies`` is one a team limits or a person keeps, on a turn that reads only what no team
    limits and no person keeps (a server key's, a room's); False on every other turn."""
    from core.security.surface import reads_only_the_shared

    if not copies or not reads_only_the_shared():
        return False
    from core.models.core import Document
    from services.document_key_access import reachable_clause

    ids = [copy.id for copy in copies]
    reached = db.query(Document.id).filter(Document.id.in_(ids), reachable_clause()).count()
    return reached != len(ids)


def _delete_refusal(db: Any, workspace_id: Any, deliverable_id: str) -> Optional[str]:
    row = output_row(db, workspace_id, deliverable_id)
    if row is None:
        return NOT_FOUND
    return NOT_THE_KEYS_KIND if row.artifact_type in NOT_THE_KEYS_KINDS else None


def _add_refusal(db: Any, workspace_id: Any, deliverable_id: str) -> Optional[str]:
    from services.owner_knowledge import KNOWLEDGE_EXTENSIONS, NOT_A_DOCUMENT

    row = deliverable_row(db, workspace_id, deliverable_id)
    if row is None:
        return NOT_FOUND
    return None if extension_of(row) in KNOWLEDGE_EXTENSIONS else NOT_A_DOCUMENT


def _remove_refusal(db: Any, workspace_id: Any, deliverable_id: str) -> Optional[str]:
    if deliverable_row(db, workspace_id, deliverable_id) is None:
        return NOT_FOUND
    copies = knowledge_copies(db, workspace_id, deliverable_id)
    if copies_out_of_reach(db, workspace_id, copies):
        return NOT_FOUND
    return None if copies else NOT_IN_KNOWLEDGE


_REFUSALS: Dict[str, Callable[[Any, Any, str], Optional[str]]] = {
    DELETE: _delete_refusal, ADD: _add_refusal, REMOVE: _remove_refusal,
}


def refusal(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[str]:
    """Why a key's call of ``action`` is refused (see the module), in the handler's own sentences; None when it may
    go on."""
    said = (params or {}).get(DELIVERABLE_ID)
    problem = id_refusal(said)
    if problem:
        return problem
    judge = _REFUSALS.get(action)
    return judge(db, workspace_id, deliverable_uuid(said)) if judge else None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule ``key_pre_ask`` puts a key's call of ``action`` to before anybody is asked: None when it may be asked
    about, else the refusal that is the call's answer. Fails closed."""
    from starlette.concurrency import run_in_threadpool

    try:
        said = await run_in_threadpool(refusal, db, workspace_id, action, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; fails closed: nobody is asked about what was not looked up
        logger.exception("[deliverables] a key's %s could not look up the Deliverable it names", action)
        return _failed(RULE_UNREAD)
    return _failed(said) if said else None


ANSWER_FIELDS: Dict[str, Tuple[str, ...]] = {
    DELETE: ("deliverable_id",),
    ADD: ("deliverable_id", "document_id", "already_added"),
    REMOVE: ("deliverable_id", "removed"),
}


def answer_as_a_key_reads(action: str, answer: Dict[str, Any], sentences: frozenset) -> Dict[str, Any]:
    """The handler's answer as a key reads it (see the module), in a new dict."""
    if answer.get("success"):
        return {"success": True, **{field: answer.get(field) for field in ANSWER_FIELDS[action]}}
    error = answer.get("error")
    return _failed(error if error in sentences else WRITE_FAILED)


def handler_sentences() -> frozenset:
    """The refusals the handlers word themselves, which a key reads as they are."""
    from services.owner_knowledge import ALREADY_IN_DOCUMENTS, FILE_UNREADABLE, NOT_A_DOCUMENT

    return frozenset({NEEDS_AN_ID, NOT_FOUND, NOT_THE_KEYS_KIND, NOT_IN_KNOWLEDGE, NOT_A_DOCUMENT, FILE_UNREADABLE,
                      ALREADY_IN_DOCUMENTS})


def held_to_the_rule(action: str) -> Callable[[Handler], Handler]:
    """Wrap ``action``'s handler: on a server key's turn the rule first (refused in its sentence, nothing changed),
    then the handler, its answer as a key reads it. Every other turn passes through."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            given = dict(params or {})
            if not _server_key_turn():
                return await handler(db, workspace_id, given)
            try:
                said = refusal(db, workspace_id, action, given)
            except Exception:  # noqa: BLE001 — logged; fails closed: nothing is changed
                logger.exception("[deliverables] a key's granted %s could not look up its Deliverable", action)
                return _failed(WRITE_FAILED)
            if said:
                return _failed(said)
            return answer_as_a_key_reads(action, await handler(db, workspace_id, given), handler_sentences())
        return wrapped
    return decorate


__all__ = ["ACTIONS", "ADD", "DELETE", "DELIVERABLE_ID", "NEEDS_AN_ID", "NOT_AN_ID", "NOT_FOUND", "NOT_IN_KNOWLEDGE",
           "NOT_THE_KEYS_KIND", "REMOVE", "RULE_UNREAD", "WRITE_FAILED", "answer_as_a_key_reads", "copies_out_of_reach",
           "deliverable_row", "deliverable_uuid", "extension_of", "held_to_the_rule", "id_refusal", "key_rule",
           "knowledge_copies", "output_row", "refusal"]
