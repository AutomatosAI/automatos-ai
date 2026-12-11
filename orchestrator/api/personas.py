"""
Persona API Endpoints (PRD-42: US-013)
======================================

Provides REST APIs for persona CRUD operations and agent persona assignment:
- List available personas (global + workspace-custom)
- Get persona details
- Create/update/delete workspace personas
- Set/get agent persona
"""

from __future__ import annotations

import logging
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_agent import workspace_agent_or_404
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services import agent_persona, personas
from services.agent_persona import agent_persona_view

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Personas"])

NOT_A_WORKSPACE_PERSONA = "Persona not found or not a workspace persona"


# ===================================================================
# Pydantic Models
# ===================================================================

class PersonaOut(BaseModel):
    id: str
    slug: str
    name: str
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    voice_description: Optional[str] = None
    category: Optional[str] = None
    tags: Optional[List[str]] = None
    suggested_temperature: float = 0.7
    suggested_models: Optional[List[str]] = None
    source: Optional[str] = None
    source_url: Optional[str] = None
    scope: str = "global"
    workspace_id: Optional[str] = None
    is_active: bool = True
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    class Config:
        from_attributes = True


class PersonaSummaryOut(BaseModel):
    id: str
    slug: str
    name: str
    description: Optional[str] = None
    voice_description: Optional[str] = None
    category: Optional[str] = None
    suggested_temperature: float = 0.7
    scope: str = "global"
    is_active: bool = True

    class Config:
        from_attributes = True


class CreatePersonaBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    voice_description: Optional[str] = Field(None, max_length=500)
    category: Optional[str] = Field(None, max_length=100)
    suggested_temperature: float = Field(0.7, ge=0.0, le=2.0)


class UpdatePersonaBody(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = None
    system_prompt: Optional[str] = None
    voice_description: Optional[str] = Field(None, max_length=500)
    category: Optional[str] = Field(None, max_length=100)
    suggested_temperature: Optional[float] = Field(None, ge=0.0, le=2.0)


class SetAgentPersonaBody(BaseModel):
    persona_id: Optional[UUID] = None
    custom_prompt: Optional[str] = None
    use_custom: bool = False


class AgentPersonaOut(BaseModel):
    agent_id: int
    persona_id: Optional[str] = None
    persona_name: Optional[str] = None
    persona_slug: Optional[str] = None
    system_prompt: Optional[str] = None
    voice_description: Optional[str] = None
    custom_persona_prompt: Optional[str] = None
    use_custom_persona: bool = False


# ===================================================================
# Helper
# ===================================================================

def _persona_to_out(p) -> PersonaOut:
    """Convert a Persona model instance to PersonaOut."""
    return PersonaOut(**personas.persona_out(p))


def _persona_to_summary(p) -> PersonaSummaryOut:
    """Convert a Persona model instance to PersonaSummaryOut."""
    return PersonaSummaryOut(**personas.persona_summary(p))


# ===================================================================
# Endpoints
# ===================================================================

@router.get("/personas", response_model=None)
def list_personas(
    category: Optional[str] = Query(None, description="Filter by category"),
    scope: Optional[str] = Query(None, description="Filter by scope: all, global, workspace"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List available personas (global + workspace-custom filtered by user's workspace)."""
    try:
        found = personas.list_personas(db, ctx.workspace_id, category, scope)
        return {
            "items": [_persona_to_summary(p).model_dump() for p in found],
            "total": len(found),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error listing personas: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/personas/{persona_id}", response_model=PersonaOut)
def get_persona(
    persona_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Get persona details including full system_prompt."""
    try:
        return _persona_to_out(personas.get_persona(db, ctx.workspace_id, persona_id))
    except personas.PersonaNotFound:
        raise HTTPException(status_code=404, detail="Persona not found") from None
    except personas.PersonaElsewhere:
        # Workspace personas only visible to that workspace
        raise HTTPException(status_code=403, detail="Access denied: workspace mismatch") from None
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error fetching persona %s: %s", persona_id, e)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/workspaces/{workspace_id}/personas", status_code=201, response_model=PersonaOut, dependencies=[Depends(require_workspace_permission("agents:create"))])
def create_workspace_persona(
    workspace_id: UUID,
    body: CreatePersonaBody,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Create a custom persona for a workspace."""
    if ctx.workspace_id != workspace_id:
        raise HTTPException(status_code=403, detail="Access denied: workspace mismatch")

    try:
        return _persona_to_out(personas.create_workspace_persona(db, workspace_id, body.model_dump()))
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error creating workspace persona: %s", e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.put("/workspaces/{workspace_id}/personas/{persona_id}", response_model=PersonaOut, dependencies=[Depends(require_workspace_permission("agents:update"))])
def update_workspace_persona(
    workspace_id: UUID,
    persona_id: UUID,
    body: UpdatePersonaBody,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Update a workspace persona. Only workspace-scoped personas can be updated."""
    if ctx.workspace_id != workspace_id:
        raise HTTPException(status_code=403, detail="Access denied: workspace mismatch")

    try:
        changed = personas.update_workspace_persona(db, workspace_id, persona_id, body.model_dump())
        return _persona_to_out(changed)
    except personas.PersonaNotFound:
        raise HTTPException(status_code=404, detail=NOT_A_WORKSPACE_PERSONA) from None
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error updating persona %s: %s", persona_id, e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/workspaces/{workspace_id}/personas/{persona_id}", dependencies=[Depends(require_workspace_permission("agents:delete"))])
def delete_workspace_persona(
    workspace_id: UUID,
    persona_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Delete a workspace persona. Only workspace-scoped personas can be deleted."""
    if ctx.workspace_id != workspace_id:
        raise HTTPException(status_code=403, detail="Access denied: workspace mismatch")

    try:
        deleted = personas.delete_workspace_persona(db, workspace_id, persona_id)
        return {
            "success": True,
            "message": f"Persona '{deleted.name}' deleted",
            "persona_id": str(persona_id),
        }
    except personas.PersonaNotFound:
        raise HTTPException(status_code=404, detail=NOT_A_WORKSPACE_PERSONA) from None
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error deleting persona %s: %s", persona_id, e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


def _agent_persona_out(db: Session, agent) -> AgentPersonaOut:
    """The agent's persona as the API returns it: the assigned persona's details, if any."""
    return AgentPersonaOut(**agent_persona_view(db, agent))


@router.put("/agents/{agent_id}/persona", response_model=AgentPersonaOut, dependencies=[Depends(require_workspace_permission("agents:update"))])
def set_agent_persona(
    agent_id: int,
    body: SetAgentPersonaBody,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Set the persona of one of the caller's workspace's agents: a predefined persona,
    a custom prompt, or none. Any other agent, a marketplace one included, is a 404:
    installs copy a marketplace agent's persona into every installing workspace."""
    try:
        agent = workspace_agent_or_404(db, agent_id, ctx.workspace_id)
        agent = agent_persona.set_agent_persona(db, ctx.workspace_id, agent, body.persona_id, body.custom_prompt,
                                                body.use_custom)
        return _agent_persona_out(db, agent)
    except personas.PersonaNotFound:
        raise HTTPException(status_code=404, detail="Persona not found") from None
    except personas.PersonaElsewhere:
        # Workspace personas only assignable to same workspace agents
        raise HTTPException(status_code=403, detail="Cannot assign workspace persona from another workspace") from None
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error setting persona for agent %s: %s", agent_id, e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/agents/{agent_id}/persona", response_model=AgentPersonaOut)
def get_agent_persona(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Get agent's current persona info."""
    try:
        from core.models.core import Agent

        agent = db.query(Agent).filter(Agent.id == agent_id).first()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")

        if agent.workspace_id and agent.workspace_id != ctx.workspace_id:
            raise HTTPException(status_code=403, detail="Access denied: workspace mismatch")

        return _agent_persona_out(db, agent)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error fetching persona for agent %s: %s", agent_id, e)
        raise HTTPException(status_code=500, detail="Internal server error")
