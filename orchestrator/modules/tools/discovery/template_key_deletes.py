"""PRD-299 wave 4: ``platform_delete_template``, its handler, and the rule a server key's call is put to first.

The template leaves the workspace's templates (``is_active`` false), as ``DELETE /api/documents/templates/{id}`` does
(``DocumentTemplateService.delete_template``, scoped to the workspace); documents already made from it stay. It asks
a person in the registry for every caller, so on a server key's turn it runs only on a person's yes.

The call names the template by ``template_id``, a UUID. A template of another workspace, or one already deleted,
answers ``Template not found`` on every turn, and on a key's turn nobody is asked about it (``key_rule``, which
``key_pre_ask`` puts the call to). The handler finds the template again when it runs, since the world may have
changed. Its answer: ``deleted``, the template's id and its name. A failure it did not word reads as one fixed
sentence (the detail is in the log).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

DELETE_TEMPLATE = "platform_delete_template"
TEMPLATE_ID = "template_id"
NEEDS_AN_ID = "template_id is required: platform_list_templates gives each template's id."
NOT_AN_ID = "template_id {said!r} is not a template's id: platform_list_templates gives each one's id."
NOT_FOUND = "Template not found"
RULE_UNREAD = "The template could not be looked up just now, so nobody was asked. Try again later."
DELETE_FAILED = "The template could not be deleted just now. Try again later."


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def template_uuid(said: Any) -> Optional[UUID]:
    """The template id ``said`` names; None for anything that is not a UUID."""
    if isinstance(said, bool) or not isinstance(said, (str, UUID)):
        return None
    try:
        return UUID(str(said).strip())
    except ValueError:
        return None


def live_template(db: Any, workspace_id: Any, said: Any) -> Any:
    """The workspace's active template ``said`` names, or None."""
    from modules.documents.template_service import DocumentTemplateService

    ident = template_uuid(said)
    if ident is None:
        return None
    return DocumentTemplateService(db).get_template(ident, UUID(str(workspace_id)))


def template_refusal(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """Why the call names no template it may delete, in the handler's sentences; None when it names one."""
    said = (params or {}).get(TEMPLATE_ID)
    if said in (None, ""):
        return NEEDS_AN_ID
    if template_uuid(said) is None:
        return NOT_AN_ID.format(said=said)
    return None if live_template(db, workspace_id, said) is not None else NOT_FOUND


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's ``platform_delete_template`` call is put to before anybody is asked: None when it may be
    asked about, else the refusal that is the call's answer. Fails closed."""
    from starlette.concurrency import run_in_threadpool

    try:
        said = await run_in_threadpool(template_refusal, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; fails closed: nobody is asked about a template not looked up
        logger.exception("[templates] a key's delete could not look up the template it names")
        return _failed(RULE_UNREAD)
    return _failed(said) if said else None


async def delete_template(db: Any, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Soft-delete one template of the workspace (see the module)."""
    from modules.documents.template_service import DocumentTemplateService

    refused = template_refusal(db, workspace_id, params)
    if refused:
        return _failed(refused)
    template = live_template(db, workspace_id, params.get(TEMPLATE_ID))
    ident, name = template.id, template.name
    try:
        deleted = DocumentTemplateService(db).delete_template(ident, UUID(str(workspace_id)))
    except Exception:  # noqa: BLE001 — logged; the caller is told nothing was deleted
        db.rollback()
        logger.exception("[templates] template %s could not be deleted", ident)
        return _failed(DELETE_FAILED)
    if not deleted:
        return _failed(NOT_FOUND)
    return {"success": True, "deleted": True, "template_id": str(ident), "name": name}


__all__ = ["DELETE_TEMPLATE", "NEEDS_AN_ID", "NOT_AN_ID", "NOT_FOUND", "RULE_UNREAD", "delete_template",
           "key_rule", "live_template", "template_refusal", "template_uuid"]
