"""
Agent Plugin Assignment API Endpoints (PRD-42: US-012, US-016)
==============================================================

Provides REST APIs for agent builders to assign marketplace plugins to agents:
- List plugins assigned to an agent
- Update (replace) plugin assignments for an agent
- Get assembled agent context (persona + plugin skills + tools)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_agent import workspace_agent_or_404
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from services.agent_plugin_list import agent_plugins
from services.agent_plugin_set import PluginsNotEnabled, set_agent_plugins
from services.agent_plugin_set import answer as plugins_set_answer

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/agents", tags=["Agent Plugins"])


# ===================================================================
# Pydantic Models
# ===================================================================

class UpdateAgentPluginsBody(BaseModel):
    plugin_ids: List[UUID] = Field(..., description="List of plugin UUIDs to assign to the agent")


class AgentPluginOut(BaseModel):
    plugin_id: str
    slug: str
    name: str
    version: str
    description: Optional[str] = None
    skills_count: int = 0
    commands_count: int = 0
    token_estimate: int = 0
    priority: int = 0
    assigned_at: Optional[str] = None

    class Config:
        from_attributes = True


class AssembledContextOut(BaseModel):
    agent_id: int
    model: str
    temperature: float
    system_prompt: str
    persona: Dict[str, Any]
    plugins_loaded: List[str]
    tools: List[Dict[str, Any]]
    token_estimate: int


def caller_owns_agent(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> None:
    """Route dependency: 404 unless ``agent_id`` is one of the caller's workspace's agents.

    Installs copy a marketplace agent's plugin assignments and skills into every
    installing workspace (PRD-251 P251W1-RVW-1's class), so no workspace may change a
    marketplace or global agent's. It runs before the route body, whose own check
    lets a row with no workspace through.
    """
    workspace_agent_or_404(db, agent_id, ctx.workspace_id)


# ===================================================================
# Endpoints
# ===================================================================

@router.get("/{agent_id}/plugins", response_model=None)
def list_agent_plugins(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List plugins assigned to an agent (joined with marketplace_plugins for details)."""
    try:
        from core.models.core import Agent

        # Validate agent exists and belongs to authenticated user's workspace
        agent = db.query(Agent).filter(Agent.id == agent_id).first()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")

        if agent.workspace_id and agent.workspace_id != ctx.workspace_id:
            raise HTTPException(status_code=403, detail="Access denied: workspace mismatch")

        items = [AgentPluginOut(**item) for item in agent_plugins(db, agent_id)]

        return {"items": [item.model_dump() for item in items]}

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error listing agent plugins for agent %s: %s", agent_id, e)
        raise HTTPException(status_code=500, detail="Failed to list agent plugins")


def _update_agent_plugins_workspace(db, agent_id, ctx):
    """Check the agent exists and is the caller's workspace's; return the workspace its plugins are checked in."""
    from core.models.core import Agent

    # Validate agent exists and belongs to authenticated user's workspace
    agent = db.query(Agent).filter(Agent.id == agent_id).first()
    if not agent:
        raise HTTPException(status_code=404, detail="Agent not found")

    if agent.workspace_id and agent.workspace_id != ctx.workspace_id:
        raise HTTPException(status_code=403, detail="Access denied: workspace mismatch")

    return agent.workspace_id or ctx.workspace_id


@router.put(
    "/{agent_id}/plugins",
    response_model=None,
    dependencies=[Depends(require_workspace_permission("agents:update")), Depends(caller_owns_agent)],
)
def update_agent_plugins(
    agent_id: int,
    body: UpdateAgentPluginsBody,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Update plugin assignments for an agent. Replaces existing assignments."""
    try:
        workspace_id = _update_agent_plugins_workspace(db, agent_id, ctx)
        done = set_agent_plugins(db, workspace_id, agent_id, body.plugin_ids)
        db.commit()
        return plugins_set_answer(agent_id, done)

    except PluginsNotEnabled as refused:
        raise HTTPException(
            status_code=400,
            detail=f"Plugins not enabled for workspace: {', '.join(refused.not_enabled)}",
        ) from None
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error updating plugins for agent %s: %s", agent_id, e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Failed to update agent plugins")


@router.get("/{agent_id}/assembled-context", response_model=None)
async def get_assembled_context(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Return the fully assembled agent context including persona prompt,
    plugin skills, and tool definitions.  Used by AgentFactory at runtime."""
    try:
        from core.models.core import Agent
        from core.models.composio_cache import AgentAppAssignment, ComposioAppCache

        # ------------------------------------------------------------------
        # 1. Load agent & validate workspace
        # ------------------------------------------------------------------
        agent = db.query(Agent).filter(Agent.id == agent_id).first()
        if not agent:
            raise HTTPException(status_code=404, detail="Agent not found")

        if agent.workspace_id and agent.workspace_id != ctx.workspace_id:
            raise HTTPException(status_code=403, detail="Access denied: workspace mismatch")

        # ------------------------------------------------------------------
        # 2. Resolve model & temperature from agent model_config
        # ------------------------------------------------------------------
        model_cfg = agent.model_config or {}
        model_id = model_cfg.get("model_id") if isinstance(model_cfg, dict) else None
        if not model_id:
            raise HTTPException(400, "Agent has no model configured. Set a model in Agent > Model tab.")
        temperature = model_cfg.get("temperature", 0.7) if isinstance(model_cfg, dict) else 0.7

        # ------------------------------------------------------------------
        # 3. Build persona section
        # ------------------------------------------------------------------
        persona_info: Dict[str, Any] = {"name": None, "source": None}
        persona_prompt = ""

        if agent.use_custom_persona and agent.custom_persona_prompt:
            persona_prompt = agent.custom_persona_prompt
            persona_info = {"name": "Custom Persona", "source": "custom"}
        elif agent.persona_id:
            from core.models.personas import Persona
            persona = db.query(Persona).filter(Persona.id == agent.persona_id).first()
            if persona:
                persona_prompt = persona.system_prompt or ""
                temperature = persona.suggested_temperature or temperature
                persona_info = {
                    "name": persona.name,
                    "slug": persona.slug,
                    "source": persona.source,
                    "category": persona.category,
                    "voice_description": persona.voice_description,
                }

        # ------------------------------------------------------------------
        # 4. Load assigned plugin context via PluginContextService
        # ------------------------------------------------------------------
        from core.services.plugin_context_service import PluginContextService

        plugin_svc = PluginContextService(db)
        plugin_rows = plugin_svc.get_assigned_plugins(agent_id)
        plugins_loaded: List[str] = [p.slug for _, p in plugin_rows]

        tier1 = plugin_svc.build_tier1_summary(plugin_rows)
        tier2 = await plugin_svc.build_tier2_content(plugin_rows)

        # ------------------------------------------------------------------
        # 5. Assemble system_prompt
        # ------------------------------------------------------------------
        sections: List[str] = []

        if persona_prompt:
            sections.append(persona_prompt)

        if tier1:
            sections.append(tier1)
        if tier2:
            sections.append(tier2)

        system_prompt = "\n\n".join(sections)

        # ------------------------------------------------------------------
        # 6. Include tool definitions from agent_app_assignments
        # ------------------------------------------------------------------
        tools: List[Dict[str, Any]] = []
        assignments = (
            db.query(AgentAppAssignment)
            .filter(AgentAppAssignment.agent_id == agent_id, AgentAppAssignment.is_active == True)
            .all()
        )
        if assignments:
            app_names = [a.app_name.upper() for a in assignments if a.app_name]
            cache = {
                a.app_name: a
                for a in db.query(ComposioAppCache).filter(ComposioAppCache.app_name.in_(app_names)).all()
            }
            for assignment in assignments:
                app_name = (assignment.app_name or "").upper()
                cached = cache.get(app_name)
                tools.append({
                    "id": cached.id if cached else None,
                    "name": app_name,
                    "description": (cached.description if cached else "") or "",
                    "provider": "Composio" if cached else None,
                    "category": ((cached.categories or [None])[0] if cached else None),
                    "configuration": assignment.config or {},
                })

        # ------------------------------------------------------------------
        # 7. Estimate token count (rough: len / 4)
        # ------------------------------------------------------------------
        token_estimate = len(system_prompt) // 4

        return AssembledContextOut(
            agent_id=agent.id,
            model=model_id,
            temperature=temperature,
            system_prompt=system_prompt,
            persona=persona_info,
            plugins_loaded=plugins_loaded,
            tools=tools,
            token_estimate=token_estimate,
        ).model_dump()

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error assembling context for agent %s: %s", agent_id, e)
        raise HTTPException(status_code=500, detail="Failed to assemble agent context")
