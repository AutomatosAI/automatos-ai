"""Make a document from a template and file it as a Deliverable: the one path every caller takes (PRD-299 wave 4).

``POST /api/documents/generate`` (PRD-242 S4), the ``generate_document`` agent tool (PRD-63, PRD-167 S6) and the
``platform_generate_document`` action each rendered and then registered the document. They now call
``generate_and_register``: ``DocumentGenerationService.generate`` renders it, then ``register_as_deliverable`` files
it, with the caller's attribution (``source_type``, the card or run it came from, the agent that made it) and its
tags. Each caller words its own answer from what comes back (``Registered``): the route its response model, the
agent tool its links and the card's knowledge copy, the action what its caller may read.

A rendering failure is raised as the service raises it; a registration failure never fails the render (the
service logs it and answers None, and ``registration`` is then empty).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence
from uuid import UUID

DOCUMENT_SOURCE = "document"


@dataclass(frozen=True)
class Registered:
    """A rendered document, the service that rendered it, and its Deliverable's registration."""

    service: Any
    result: Any
    registration: Dict[str, Any] = field(default_factory=dict)

    @property
    def deliverable_id(self) -> Optional[str]:
        return self.registration.get("deliverable_id")


@dataclass(frozen=True)
class MadeBy:
    """Who the Deliverable is attributed to: what made it (``source_type`` and ``source_id``) and the agent."""

    source_type: str = DOCUMENT_SOURCE
    source_id: Optional[str] = None
    agent_id: Optional[int] = None
    agent_name: Optional[str] = None


async def generate_and_register(db: Any, workspace_id: UUID, *, title: str, format: str, data: Dict[str, Any],
                                template_id: Optional[UUID] = None, template_name: Optional[str] = None,
                                user_id: Optional[int] = None, tags: Sequence[str] = (),
                                made_by: MadeBy = MadeBy(), records_the_template_used: bool = True) -> Registered:
    """Render the document (``user_id`` fills ``{{user.*}}``; none: the workspace owner's) and register it as a
    Deliverable attributed to ``made_by``, with ``tags``. The Deliverable records the template the render used
    (the route's rule), or with ``records_the_template_used`` false the ``template_id`` asked for (the agent
    tool's)."""
    from modules.documents.generation_service import DocumentGenerationService

    service = DocumentGenerationService(db, workspace_id)
    asked = {"user_id": user_id} if user_id is not None else {}
    result = await service.generate(title=title, format=format, data=data, workspace_id=workspace_id,
                                    template_name=template_name, template_id=template_id, **asked)
    registration = service.register_as_deliverable(
        result,
        title=title,
        source_type=made_by.source_type,
        source_id=made_by.source_id,
        agent_id=made_by.agent_id,
        agent_name=made_by.agent_name,
        template_id=_template_uuid(result) if records_the_template_used else template_id,
        tags=tags,
    )
    return Registered(service, result, dict(registration or {}))


def _template_uuid(result: Any) -> Optional[UUID]:
    """The template the render used, as the Deliverable records it; None when it used none."""
    used = getattr(result, "template_id", None)
    if not used:
        return None
    try:
        return UUID(str(used))
    except (TypeError, ValueError):
        return None


__all__ = ["DOCUMENT_SOURCE", "MadeBy", "Registered", "generate_and_register"]
