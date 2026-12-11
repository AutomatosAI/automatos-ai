"""A document template of the workspace named by its id, as the platform actions that take a ``template_id`` find it.

``platform_generate_document``'s rule and its approval card read a template the call names through ``live_template``:
an active template of the caller's workspace (``DocumentTemplateService.get_template``, scoped to the workspace), or
None for anything else, another workspace's template, a deleted one, or a value that is not a UUID.
"""
from __future__ import annotations

from typing import Any, Optional
from uuid import UUID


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


__all__ = ["live_template", "template_uuid"]
