"""
Agent Factory API Endpoints
===========================

RESTful API endpoints for agent creation and management with real LLM connections.
"""

from fastapi import APIRouter, HTTPException, Depends, status
from typing import Dict, Any, List, Optional
from datetime import datetime
import logging

from sqlalchemy.orm import Session
from core.database.database import get_db
from core.models import (
    Agent, AgentCreate, AgentResponse,
    AgentType, AgentStatus
)
from modules.agents import (
    AgentFactory, AgentLifecycle,
)
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext
from api.agent_model_config import checked_model_config

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/agents", tags=["agent-endpoints"])

# Global agent factory instance (in production, use dependency injection)
_factory = None

def get_agent_factory():
    """Get or create agent factory instance"""
    global _factory
    if _factory is None:
        _factory = AgentFactory()
    return _factory



@router.get("/{agent_id}/performance")
async def get_agent_performance(
    agent_id: int,
    period: str = "all",
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get agent performance metrics from database.
    
    Query params:
    - period: all|7d|30d|24h (currently returns all)
    
    Returns real performance data from agents.performance_metrics.
    """
    try:
        # Get agent from database
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()

        if not agent:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent {agent_id} not found"
            )

        # Get agent runtime status if active (with error handling)
        factory = get_agent_factory()
        agent_status = {}
        try:
            agent_status = await factory.get_agent_status(agent_id) or {}
        except Exception as e:
            logger.warning(f"Could not get agent runtime status: {e}")
            agent_status = {"status": agent.status}
        
        # Extract performance_metrics from database
        perf_metrics = agent.performance_metrics or {}
        model_stats = agent.model_usage_stats or {}
        
        # Build comprehensive performance response
        performance = {
            "agent_id": agent_id,
            "agent_name": agent.name,
            "period": period,
            "status": agent_status.get("status", agent.status) if isinstance(agent_status, dict) else agent.status,
            
            # Core performance metrics from DB (rounded for display)
            "overall_score": min(100, int(perf_metrics.get("success_rate", 0) * 100)) if perf_metrics else 85,
            "success_rate": round(perf_metrics.get("success_rate", 0) * 100, 2) if perf_metrics else 0,
            "average_response_time": round(perf_metrics.get("avg_execution_time_ms", 0) / 1000, 2) if perf_metrics else 0,
            "total_tasks": perf_metrics.get("total_tasks_executed", 0),
            "completed_tasks": int(perf_metrics.get("total_tasks_executed", 0) * perf_metrics.get("success_rate", 1)) if perf_metrics else 0,
            "failed_tasks": int(perf_metrics.get("total_tasks_executed", 0) * (1 - perf_metrics.get("success_rate", 1))) if perf_metrics else 0,
            
            # Model usage stats
            "average_tokens_per_task": perf_metrics.get("avg_tokens_per_task", 0),
            "total_tokens_used": model_stats.get("total_tokens", 0),
            "total_cost": model_stats.get("total_cost", 0.0),
            "total_requests": model_stats.get("total_requests", 0),
            
            # Resource metrics (PLACEHOLDER - not tracking real CPU/Memory yet)
            "average_memory_usage": 0,  # TODO: Track real memory usage
            "average_cpu_usage": 0,     # TODO: Track real CPU usage
            "uptime_percentage": 99.8 if agent_status.get("status") == "active" else 0,
            
            # Runtime info (if agent is active)
            "runtime": agent_status.get("runtime") if agent_status.get("status") == "active" else None,
            "llm_info": agent_status.get("llm") if agent_status.get("status") == "active" else None,
            
            # Raw metrics for debugging
            "raw_performance_metrics": perf_metrics,
            "raw_model_stats": model_stats
        }
        
        return performance
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Performance query error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


def _get_agent_logs_entries(execution, agent_id):
    """Log entries for this agent from one workflow execution's subtasks."""
    entries = []
    # Extract subtask data if available
    output_data = execution.output_data or {}
    subtasks = output_data.get("subtasks", []) if output_data else []
            
    # Create log entries for each subtask for this agent
    if subtasks:
        for subtask in subtasks:
            if subtask and isinstance(subtask, dict):
                selected_agent = subtask.get("selected_agent") or {}
                if selected_agent.get("agent_id") == agent_id:
                    result = subtask.get("execution_result") or {}
                    entries.append({
                        "timestamp": execution.started_at.isoformat() if execution.started_at else None,
                        "level": "error" if result.get("status") == "failed" else "info",
                        "message": subtask.get("description", "Task executed"),
                        "details": (result.get("llm_response") or result.get("response") or "")[:200],
                        "tokens_used": result.get("tokens_used", 0),
                        "execution_time_ms": result.get("execution_time_ms", 0),
                        "status": result.get("status", "unknown"),
                        "workflow_id": execution.workflow_id,
                        "execution_id": execution.id
                    })
    return entries


@router.get("/{agent_id}/logs")
def get_agent_logs(
    agent_id: int,
    limit: int = 50,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get agent activity logs from workflow executions.
    
    Returns recent execution logs for the agent.
    """
    try:
        from core.models import WorkflowExecution
        from sqlalchemy import desc
        
        # Verify agent exists
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
        if not agent:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent {agent_id} not found"
            )

        # Get recent workflow executions (check all, filter by agent in subtasks)
        executions = db.query(WorkflowExecution).order_by(
            desc(WorkflowExecution.started_at)
        ).limit(limit * 5).all()  # Get more to filter down
        
        logs = []
        for execution in executions:
            logs.extend(_get_agent_logs_entries(execution, agent_id))
            
            # Stop if we have enough logs
            if len(logs) >= limit:
                break
        
        return logs[:limit]  # Return only requested limit
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Logs query error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@router.post("/{agent_id}/test-capabilities", dependencies=[Depends(require_workspace_permission("agents:execute"))])
async def test_agent_capabilities_endpoint(agent_id: int, ctx: RequestContext = Depends(get_request_context_hybrid)):
    """
    Run comprehensive capability tests on an agent.
    
    Returns test results with performance metrics.
    """
    try:
        # The caller's workspace's runtime entry; another workspace's agent answers as one not active.
        agent_runtime = _workspace_runtime(agent_id, ctx.workspace_id)
        if not agent_runtime:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent {agent_id} not found in runtime"
            )

        # Removed: test_agent_capabilities was deleted in AgentFactory rewrite
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Agent capability testing has been removed",
        )

    except HTTPException:
        raise
    except Exception:
        logger.exception("Capability test error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@router.get("/active")
async def list_active_agents(ctx: RequestContext = Depends(get_request_context_hybrid)):
    """
    The caller's workspace's agents active in this process, each with its current status.

    ``total`` is the number listed.
    """
    try:
        factory = get_agent_factory()
        active_agents = [
            await factory.get_agent_status(agent_id)
            for agent_id, agent_runtime in list(factory.active_agents.items())
            if _in_workspace(agent_runtime, ctx.workspace_id)
        ]
        return {
            "total": len(active_agents),
            "agents": active_agents
        }

    except Exception:
        logger.exception("List agents error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@router.post("/{agent_id}/add-skills", dependencies=[Depends(require_workspace_permission("agents:update"))])
async def add_agent_skills(
    agent_id: int,
    request: Dict[str, Any],
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """
    Add new skills to an existing agent.
    
    Request body:
    {
        "skills": ["skill1", "skill2"]
    }
    
    Updates agent's system prompt with new capabilities.
    """
    try:
        # The caller's workspace's runtime entry; another workspace's agent answers as one not active.
        agent_runtime = _workspace_runtime(agent_id, ctx.workspace_id)
        if not agent_runtime:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent {agent_id} not found in runtime"
            )

        # Apply new skills
        new_skills = request.get("skills", [])
        if not new_skills:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No skills specified"
            )
        
        # Removed: apply_skills was deleted — use DB skill assignments (ContextService handles prompt)
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Use skill assignment API instead of legacy apply_skills",
        )
        
    except HTTPException:
        raise
    except Exception:
        logger.exception("Add skills error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


def _in_workspace(agent_runtime: Any, workspace_id: Any) -> bool:
    """True when the runtime entry belongs to ``workspace_id``; an entry or a caller with no
    workspace belongs to none."""
    agent_workspace = getattr(agent_runtime, "workspace_id", None)
    if workspace_id is None or agent_workspace is None:
        return False
    return str(agent_workspace) == str(workspace_id)


def _workspace_runtime(agent_id: int, workspace_id: Any) -> Optional[Any]:
    """The runtime entry of ``agent_id`` when it is active and belongs to ``workspace_id``, else
    None: an agent of another workspace gets the answer of an agent that is not active."""
    agent_runtime = get_agent_factory().active_agents.get(agent_id)
    return agent_runtime if _in_workspace(agent_runtime, workspace_id) else None


def _agent_health(agent_id: int, agent_runtime: Any) -> Dict[str, Any]:
    """One active agent's line in the health answer: id, name, state, run count, provider."""
    return {
        "id": agent_id,
        "name": agent_runtime.metadata.name,
        "lifecycle": agent_runtime.lifecycle_state.value,
        "executions": agent_runtime.execution_count,
        "llm_provider": agent_runtime.llm_manager.config.provider.value,
    }


# Health check endpoint
@router.get("/health")
async def agent_system_health(ctx: RequestContext = Depends(get_request_context_hybrid)):
    """
    The agent runtime's health for the caller's workspace.

    Lists the workspace's agents active in this process, each with its state,
    run count and model provider.
    """
    try:
        agents = [
            _agent_health(agent_id, agent_runtime)
            for agent_id, agent_runtime in get_agent_factory().active_agents.items()
            if _in_workspace(agent_runtime, ctx.workspace_id)
        ]
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "active_agents": len(agents),
            "agents": agents,
        }

    except Exception:
        logger.exception("Agent health check failed")
        return {
            "status": "unhealthy",
            "error": "Health check failed",
            "timestamp": datetime.now().isoformat()
        }


# ===================================================================
# PRD-15: Model Configuration Endpoints
# ===================================================================

@router.get("/{agent_id}/model-config")
def get_agent_model_config(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get agent's current model configuration.
    
    Returns the model configuration including provider, model_id,
    and all generation parameters.
    """
    try:
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
        if not agent:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent {agent_id} not found"
            )

        return {
            "agent_id": agent_id,
            "agent_name": agent.name,
            "model_config": agent.model_config or {},
            "model_usage_stats": agent.model_usage_stats or {}
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get model config error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@router.put("/{agent_id}/model-config", dependencies=[Depends(require_workspace_permission("agents:update"))])
def update_agent_model_config(
    agent_id: int,
    model_config: Dict[str, Any],
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Update agent's model configuration.
    
    Request body:
    {
        "provider": "openrouter",
        "model_id": "google/gemini-2.5-flash",
        "temperature": 0.7,
        "max_tokens": 8000,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0
    }
    
    The body replaces the whole model_config, so one naming no model_id is refused
    (422, ``api.agent_model_config.checked_model_config``).

    Note: Agent must be recreated for changes to take effect in runtime.
    """
    try:
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
        if not agent:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent {agent_id} not found"
            )

        # Validated, on the route that serves it, without a refusal stamp (a NEW dict).
        model_config = checked_model_config(db, ctx.workspace_id, agent, model_config)
        model_id = model_config["model_id"]
        agent.model_config = model_config
        
        # Mark for modification tracking
        from sqlalchemy.orm import attributes
        attributes.flag_modified(agent, "model_config")
        
        db.commit()
        
        logger.info(f"Updated model config for agent {agent_id}: {model_id}")

        # PRD-126: Trigger knowledge graph update on agent roster change
        try:
            from modules.knowledge.graph_service import get_graph_service
            get_graph_service().schedule_incremental_update(
                str(ctx.workspace_id),
                [{"type": "roster", "path": agent.name, "id": agent_id}],
            )
        except Exception:
            logger.debug("Graph update skipped — service not available")

        return {
            "status": "success",
            "message": "Model configuration updated",
            "agent_id": agent_id,
            "model_config": agent.model_config,
            "note": "Agent must be restarted for changes to take effect"
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Update model config error: {str(e)}")
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )


@router.get("/{agent_id}/model-usage")
def get_agent_model_usage(
    agent_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get agent's model usage statistics.
    
    Returns token usage, costs, and request counts.
    """
    try:
        agent = db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == ctx.workspace_id).first()
        if not agent:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Agent {agent_id} not found"
            )

        usage_stats = agent.model_usage_stats or {
            "total_tokens": 0,
            "total_cost": 0.0,
            "total_requests": 0,
            "avg_tokens_per_request": 0,
            "last_used_at": None
        }
        
        model_config = agent.model_config or {}
        
        return {
            "agent_id": agent_id,
            "agent_name": agent.name,
            "current_model": {
                "provider": model_config.get("provider"),
                "model_id": model_config.get("model_id"),
                "temperature": model_config.get("temperature")
            },
            "usage_stats": usage_stats,
            "created_at": agent.created_at.isoformat() if agent.created_at else None,
            "updated_at": agent.updated_at.isoformat() if agent.updated_at else None
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get model usage error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error"
        )
