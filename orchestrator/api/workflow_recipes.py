"""
Workflow Recipes API
====================

CRUD operations for workflow recipes that users can browse,
customize, and use to create workflows.
"""

import hashlib
import hmac
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Body, Request
from sqlalchemy.orm import Session
from sqlalchemy import or_, and_, func as sa_func
from sqlalchemy.exc import SQLAlchemyError
from core.database.database import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/workflow-recipes", tags=["workflow-recipes"])

# Import the model from main models file
from core.models import WorkflowTemplate as WorkflowRecipe  # Aliased for transition
from core.models import Agent
from core.models.core import RecipeExecution
from core.models.composio import TriggerSubscription, ComposioEntity
from core.auth.hybrid import get_request_context_hybrid
from core.auth.scopes import PLAYBOOKS_EXECUTE
from core.auth.server_key_gate import require_workspace_permission_or_server_key
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext
from api.playbook_address import edits_it_by_number_too, playbook_at, run_of
from api.playbook_run_start import (
    refuse_if_it_cannot_run, run_started, runnable_playbook, start_run_row, wait_request,
)
from services import webhook_dedup
from config import config


def _sync_cron_schedule(recipe: WorkflowRecipe):
    """Sync a playbook's cron schedule with the scheduler, through the helper Auto's
    tools use too (F132). A save never fails on it: the leader's reconcile tick
    registers a saved schedule within a minute."""
    try:
        from services.playbook_scheduler import sync_playbook_schedule
        sync_playbook_schedule(recipe)
    except Exception as e:
        logger.error(f"[_sync_cron_schedule] Playbook {recipe.id} is not scheduled: {e}")


def _creator_pk(db: Session, ctx) -> Optional[int]:
    """F133: the ``users.id`` of the person making a playbook, or None."""
    from core.auth.principal import resolve_user_pk

    return resolve_user_pk(db, ctx)


def _check_step_agents(db: Session, workspace_id, steps) -> None:
    """400 when a step names an agent that is not in the workspace, or one that is
    switched off (F135, B67/B87: a switched-off agent was saved onto a step, then ran it)."""
    agent_ids = [step.get('agent_id') for step in (steps or []) if step.get('agent_id')]
    if not agent_ids:
        return
    agents = db.query(Agent.id, Agent.name, Agent.status).filter(
        Agent.id.in_(agent_ids),
        Agent.workspace_id == workspace_id,
    ).all()
    found = {a.id for a in agents}
    missing = [aid for aid in agent_ids if aid not in found]
    if missing:
        logger.warning(f"[recipe agents] Agent IDs not found in workspace {workspace_id}: {missing}")
        raise HTTPException(status_code=400, detail=f"Agent IDs not found in workspace: {missing}")
    switched_off = [a for a in agents if (a.status or "active") != "active"]
    if switched_off:
        names = ", ".join(f"#{a.id} {a.name} ({a.status})" for a in switched_off)
        raise HTTPException(
            status_code=400,
            detail=f"Switched off: {names}. Switch the agent on, or give its steps another agent.")


def _explicit_schedule(recipe: WorkflowRecipe, db: Session, workspace_id) -> None:
    """The check a saved schedule passes on create and update. A type the scheduler
    does not know is a 422 that says how to turn a timer off (F271), a malformed one
    a 400. A cron saves with its zone named (the workspace's heartbeat timezone, else
    UTC); a cron or zone the scheduler cannot use is a 400, not a timer that never fires (F132)."""
    from core.playbook_schedule import schedule_problem, unknown_type_refusal
    from services.playbook_scheduler import SERVER_ZONE, cron_trigger, is_live_cron, with_explicit_zone

    refused = unknown_type_refusal(recipe.schedule_config)
    if refused:
        raise HTTPException(status_code=422, detail=refused)
    problem = schedule_problem(recipe.schedule_config)
    if problem:
        raise HTTPException(status_code=400, detail=f"Invalid schedule_config: {problem}")
    recipe.schedule_config = with_explicit_zone(recipe.schedule_config, db, workspace_id)
    sc = recipe.schedule_config
    if is_live_cron(sc):
        try:
            cron_trigger(sc["cron_expression"], sc.get("timezone") or SERVER_ZONE)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid schedule_config: {exc}")


def _auto_register_trigger(recipe: WorkflowRecipe, workspace_id, db: Session) -> Optional[str]:
    """
    If recipe.schedule_config is type=trigger with a Composio trigger,
    subscribe via Composio API and store TriggerSubscription.
    Returns the composio_subscription_id on success, None otherwise.

    Non-Composio triggers (custom webhooks) skip Composio registration entirely —
    they only need the webhook_id stored in schedule_config.
    """
    schedule = recipe.schedule_config
    if not schedule or schedule.get("type") != "trigger":
        return None

    trigger_config = schedule.get("trigger_config", {})

    # Only attempt Composio registration for composio-sourced triggers
    source = trigger_config.get("source", "")
    if source != "composio":
        logger.info("[trigger_auto] Non-Composio trigger (source=%s), skipping Composio registration for recipe %d", source, recipe.id)
        return None

    # Support both "trigger_name" (canonical) and "trigger" (UI shorthand)
    trigger_name = (
        trigger_config.get("trigger_name")
        or trigger_config.get("trigger")
    )
    if not trigger_name:
        logger.warning("[trigger_auto] No trigger_name in trigger_config: %s", trigger_config)
        return None

    # Check if a subscription already exists for this recipe
    existing = db.query(TriggerSubscription).filter(
        TriggerSubscription.workflow_id == recipe.id,
        TriggerSubscription.trigger_name == trigger_name,
        TriggerSubscription.is_active == True,
    ).first()
    if existing:
        logger.info("[trigger_auto] Subscription already exists for recipe %d trigger %s", recipe.id, trigger_name)
        return existing.composio_subscription_id

    from core.composio.app_triggers import TriggerTaken, subscribe_trigger
    try:
        from core.composio.client import get_composio_client
        from core.composio.entity_manager import EntityManager

        entity_manager = EntityManager(db)
        entity = entity_manager.get_or_create_entity(workspace_id)

        backend_url = config.BACKEND_URL or "http://localhost:8000"
        callback_url = f"{backend_url}/api/composio/webhook"

        # The caller commits; another target's active subscription is refused first
        saved = subscribe_trigger(db, get_composio_client(), entity, trigger_name, callback_url,
                                  workflow_id=recipe.id, commit=False)

        logger.info(
            "[trigger_auto] Registered trigger %s for recipe %d (subscription=%s)",
            trigger_name, recipe.id, saved.composio_subscription_id,
        )
        return saved.composio_subscription_id

    except TriggerTaken as taken:  # a second Playbook keeps today's outcome: not registered, not raised
        logger.warning("[trigger_auto] Trigger %s not registered for recipe %d: %s", trigger_name, recipe.id, taken)
        return None
    except Exception:
        logger.exception("[trigger_auto] Failed to auto-register trigger %s for recipe %d", trigger_name, recipe.id)
        return None


def _cleanup_trigger_subscriptions(recipe_id: int, db: Session) -> None:
    """Deactivate trigger subscriptions for a recipe."""
    subs = db.query(TriggerSubscription).filter(
        TriggerSubscription.workflow_id == recipe_id,
        TriggerSubscription.is_active == True,
    ).all()
    for sub in subs:
        sub.is_active = False
        logger.info("[trigger_auto] Deactivated subscription %d for recipe %d", sub.id, recipe_id)


def _enrich_steps_with_agents(steps: Optional[list], db: Session) -> Optional[list]:
    """Populate agent details for each step in the steps array."""
    if not steps:
        return steps

    # Collect unique agent_ids
    agent_ids = list({step.get('agent_id') for step in steps if step.get('agent_id')})
    if not agent_ids:
        return steps

    # Batch-fetch agents
    agents = db.query(Agent).filter(Agent.id.in_(agent_ids)).all()
    agent_map = {agent.id: agent for agent in agents}

    enriched = []
    for step in steps:
        step_copy = dict(step)
        agent_id = step_copy.get('agent_id')
        if agent_id and agent_id in agent_map:
            agent = agent_map[agent_id]
            model_cfg = agent.model_config or {}
            tool_count = len(agent.skills) if agent.skills else 0
            step_copy['agent'] = {
                'id': agent.id,
                'name': agent.name,
                'model': model_cfg.get('model_id', 'unknown'),
                'provider': model_cfg.get('provider', 'unknown'),
                'tool_count': tool_count,
                'status': agent.status,
            }
        else:
            step_copy['agent'] = None
        enriched.append(step_copy)

    return enriched


def _list_workflow_recipes_sorted(query, sort_by: str):
    """Apply the requested sort order to the recipe query."""
    if sort_by == 'popularity':
        return query.order_by(WorkflowRecipe.popularity.desc())
    if sort_by == 'created_at':
        return query.order_by(WorkflowRecipe.created_at.desc())
    if sort_by == 'use_count':
        return query.order_by(WorkflowRecipe.use_count.desc())
    if sort_by == 'average_rating':
        return query.order_by(WorkflowRecipe.average_rating.desc())
    if sort_by == 'name':
        return query.order_by(WorkflowRecipe.name.asc())
    return query


@router.get("")
def list_workflow_recipes(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    is_featured: Optional[bool] = None,
    is_public: Optional[bool] = True,
    search: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
    sort_by: str = Query('popularity', regex='^(popularity|created_at|use_count|average_rating|name)$'),
    db: Session = Depends(get_db)
):
    """
    List workflow recipes with filtering and pagination.

    Query Parameters:
    - is_featured: Show only featured recipes
    - is_public: Show only public recipes (default: true)
    - search: Search in name and description
    - skip: Number of records to skip for pagination
    - limit: Maximum number of records to return (1-100)
    - sort_by: Sort field (popularity, created_at, use_count, average_rating, name)
    """
    try:
        query = db.query(WorkflowRecipe).filter(
            WorkflowRecipe.owner_type == 'workspace',
            WorkflowRecipe.workspace_id == ctx.workspace_id
        )

        # Apply filters

        if is_featured is not None:
            query = query.filter(WorkflowRecipe.is_featured == is_featured)

        if is_public is not None:
            query = query.filter(WorkflowRecipe.is_public == is_public)

        if search:
            search_pattern = f"%{search}%"
            query = query.filter(
                or_(
                    WorkflowRecipe.name.ilike(search_pattern),
                    WorkflowRecipe.description.ilike(search_pattern)
                )
            )

        # Get total count before pagination
        total = query.count()

        # Apply sorting
        query = _list_workflow_recipes_sorted(query, sort_by)

        # Apply pagination
        recipes = query.offset(skip).limit(limit).all()

        return {
            "items": [recipe.to_dict() for recipe in recipes],
            "total": total,
            "skip": skip,
            "limit": limit
        }

    except Exception as e:
        logger.error(f"Error listing workflow recipes: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


def _get_recipe_stats_dashboard_executions(db: Session, recipe_ids: list):
    """Returns (total_executions, status_breakdown) for the given recipes."""
    # Execution stats
    total_executions = 0
    status_breakdown = {"completed": 0, "failed": 0, "running": 0, "pending": 0}
    if recipe_ids:
        exec_q = db.query(RecipeExecution).filter(
            RecipeExecution.recipe_id.in_(recipe_ids),
        )
        total_executions = exec_q.count()

        status_rows = db.query(
            RecipeExecution.status,
            sa_func.count(RecipeExecution.id),
        ).filter(
            RecipeExecution.recipe_id.in_(recipe_ids),
        ).group_by(RecipeExecution.status).all()

        for status_val, cnt in status_rows:
            if status_val in status_breakdown:
                status_breakdown[status_val] = cnt
    return total_executions, status_breakdown


def _get_recipe_stats_dashboard_top(base_q) -> list:
    """Top recipes by use_count."""
    top_recipes_orm = base_q.order_by(
        WorkflowRecipe.use_count.desc()
    ).limit(10).all()

    top_recipes = []
    for r in top_recipes_orm:
        top_recipes.append({
            "id": r.id,
            "template_id": r.template_id,
            "name": r.name,
            "use_count": r.use_count or 0,
            "success_rate": r.success_rate or 0.0,
            "quality_score": r.quality_score,
            "steps_count": len(r.steps) if r.steps else 0,
            "last_used_at": r.last_used_at.isoformat() if r.last_used_at else None,
        })
    return top_recipes


@router.get("/stats/dashboard")
def get_recipe_stats_dashboard(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Aggregate dashboard stats across all workspace recipes and their executions.
    Returns overview metrics, execution status breakdown, and top recipes by usage.
    """
    try:
        # Base query: workspace-scoped recipes
        base_q = db.query(WorkflowRecipe).filter(
            WorkflowRecipe.owner_type == 'workspace',
            WorkflowRecipe.workspace_id == ctx.workspace_id,
        )

        total_recipes = base_q.count()
        recipes_with_steps = base_q.filter(WorkflowRecipe.steps != None).count()

        # Aggregate quality_score and success_rate across recipes
        agg = db.query(
            sa_func.avg(WorkflowRecipe.quality_score),
            sa_func.avg(WorkflowRecipe.success_rate),
        ).filter(
            WorkflowRecipe.owner_type == 'workspace',
            WorkflowRecipe.workspace_id == ctx.workspace_id,
        ).first()
        avg_quality = round(float(agg[0] or 0), 2)
        avg_success = round(float(agg[1] or 0), 1)

        # Recipe IDs for execution queries
        recipe_ids = [r.id for r in base_q.with_entities(WorkflowRecipe.id).all()]

        # Execution stats
        total_executions, status_breakdown = _get_recipe_stats_dashboard_executions(db, recipe_ids)

        # Top recipes by use_count
        top_recipes = _get_recipe_stats_dashboard_top(base_q)

        return {
            "overview": {
                "total_recipes": total_recipes,
                "total_executions": total_executions,
                "avg_quality_score": avg_quality,
                "avg_success_rate": avg_success,
            },
            "status_breakdown": status_breakdown,
            "top_recipes": top_recipes,
        }

    except Exception as e:
        logger.error(f"Error getting recipe dashboard stats: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{recipe_id}")
def get_workflow_recipe(
    recipe_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Get a single workflow recipe by its template_id, or by the number the list
    shows (F277). Returns recipe data with agent details populated for each step."""
    try:
        recipe = playbook_at(db, ctx.workspace_id, recipe_id)
        result = recipe.to_dict()
        # Enrich steps with agent details (each step says its order, F292)
        result['steps'] = _enrich_steps_with_agents(result['steps'], db)
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting recipe {recipe_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


def _create_workflow_recipe_build(db: Session, ctx: RequestContext, recipe_data: Dict[str, Any]) -> WorkflowRecipe:
    """Build (not persist) the recipe from the request body, applying defaults."""
    # Apply execution_config defaults if not provided
    # Timeouts in seconds (executor normalises legacy ms values automatically)
    execution_config = recipe_data.get('execution_config') or {
        'mode': 'sequential',
        'max_retries': 1,
        'timeout_per_step': 300,
        'total_timeout': 600,
        'auto_learning': True,
    }

    # Ensure webhook_id in schedule_config for trigger/webhook types
    schedule_config = recipe_data.get('schedule_config')
    if schedule_config and schedule_config.get('type') in ('trigger', 'webhook'):
        if 'webhook_id' not in schedule_config:
            schedule_config['webhook_id'] = uuid4().hex

    # Create recipe (validation happens after assignment)
    recipe = WorkflowRecipe(
        workspace_id=ctx.workspace_id,
        template_id=recipe_data['template_id'],
        name=recipe_data['name'],
        description=recipe_data['description'],
        template_definition=recipe_data['template_definition'],
        tags=recipe_data.get('tags', []),
        steps=recipe_data['steps'],
        inputs=recipe_data.get('inputs'),
        outputs=recipe_data.get('outputs'),
        execution_config=execution_config,
        schedule_config=schedule_config,
        recommended_agents=recipe_data.get('recommended_agents', []),
        required_tools=recipe_data.get('required_tools', []),
        is_public=recipe_data.get('is_public', True),
        is_featured=recipe_data.get('is_featured', False),
        is_system=False,  # User-created recipes are never system recipes
        preview_image=recipe_data.get('preview_image'),
        documentation_url=recipe_data.get('documentation_url'),
        version=recipe_data.get('version', '1.0'),
        created_by=recipe_data.get('created_by', ctx.user.email if ctx.user and ctx.user.email else "anonymous"),
        # F133: the person who made it; its later edits are checked against them.
        created_by_user_id=_creator_pk(db, ctx),
    )
    return recipe


@router.post("", dependencies=[Depends(require_workspace_permission("playbooks:create"))])
def create_workflow_recipe(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    recipe_data: Dict[str, Any] = Body(...),
    db: Session = Depends(get_db)
):
    """
    Create a new workflow recipe.

    Required fields:
    - template_id: Unique identifier (e.g., "my-custom-recipe")
    - name: Display name
    - description: Description of what the recipe does
    - template_definition: JSON structure with steps, agents, config
    - steps: Array of step definitions (required, each step needs step_id, order, agent_id, prompt_template)

    Optional fields:
    - tags: Array of tags
    - inputs: Input schema
    - outputs: Output schema
    - execution_config: Runtime behavior config (defaults provided if omitted)
    - schedule_config: Scheduling configuration
    - recommended_agents: Array of agent type names
    - required_tools: Array of tool names
    - is_public: Boolean (default: true)
    - is_featured: Boolean (default: false)
    """
    try:
        # Validate required fields
        required_fields = ['template_id', 'name', 'description', 'template_definition', 'steps']

        for field in required_fields:
            if field not in recipe_data:
                raise HTTPException(status_code=400, detail=f"Missing required field: {field}")

        # Check if template_id already exists
        existing = db.query(WorkflowRecipe).filter(
            WorkflowRecipe.workspace_id == ctx.workspace_id,
            WorkflowRecipe.template_id == recipe_data['template_id']
        ).first()

        if existing:
            raise HTTPException(
                status_code=400,
                detail=f"Recipe with ID '{recipe_data['template_id']}' already exists"
            )

        recipe = _create_workflow_recipe_build(db, ctx, recipe_data)

        # Validate steps structure
        is_valid, error = recipe.validate_steps()
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Invalid steps: {error}")

        # Validate execution_config structure
        is_valid, error = recipe.validate_execution_config()
        if not is_valid:
            raise HTTPException(status_code=400, detail=f"Invalid execution_config: {error}")

        _explicit_schedule(recipe, db, ctx.workspace_id)

        _check_step_agents(db, ctx.workspace_id, recipe.steps)

        db.add(recipe)
        db.commit()
        db.refresh(recipe)

        # Auto-register Composio trigger if schedule_config is trigger type
        trigger_sub_id = _auto_register_trigger(recipe, ctx.workspace_id, db)
        if trigger_sub_id:
            db.commit()

        # Sync cron scheduler
        _sync_cron_schedule(recipe)

        logger.info(f"Created workflow recipe: {recipe.template_id}")

        return {
            "message": "Recipe created successfully",
            "recipe": recipe.to_dict()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating workflow recipe: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


def _update_workflow_recipe_fields(recipe: WorkflowRecipe, recipe_id: str, recipe_data: Dict[str, Any],
                                   db: Session, ctx: RequestContext) -> None:
    """Set the edit's fields on the recipe, validating steps, execution and schedule as they change."""
    # Ensure webhook_id in schedule_config for trigger/webhook types
    if 'schedule_config' in recipe_data:
        sc = recipe_data['schedule_config']
        if sc and sc.get('type') in ('trigger', 'webhook') and 'webhook_id' not in sc:
            # Preserve existing webhook_id on update — generating a new one
            # breaks any external automation (JIRA, GitHub, etc.) already
            # configured to POST to the old URL.
            existing_wh = (recipe.schedule_config or {}).get('webhook_id')
            sc['webhook_id'] = existing_wh or uuid4().hex

    # Update fields if provided
    updatable_fields = [
        'name', 'description', 'tags',
        'template_definition', 'steps', 'inputs', 'outputs',
        'execution_config', 'schedule_config',
        'recommended_agents', 'required_tools',
        'is_public', 'is_featured',
        'preview_image', 'documentation_url', 'version', 'changelog'
    ]

    for field in updatable_fields:
        if field in recipe_data:
            setattr(recipe, field, recipe_data[field])

    # Validate steps if updated
    if 'steps' in recipe_data:
        is_valid, error = recipe.validate_steps()
        if not is_valid:
            logger.warning(f"[update_recipe] Steps validation failed for {recipe_id}: {error}")
            raise HTTPException(status_code=400, detail=f"Invalid steps: {error}")

        _check_step_agents(db, ctx.workspace_id, recipe.steps)

    # Validate execution_config if updated
    if 'execution_config' in recipe_data:
        is_valid, error = recipe.validate_execution_config()
        if not is_valid:
            logger.warning(f"[update_recipe] execution_config validation failed for {recipe_id}: {error} | data: {recipe_data.get('execution_config')}")
            raise HTTPException(status_code=400, detail=f"Invalid execution_config: {error}")

    # Validate schedule_config if updated
    if 'schedule_config' in recipe_data:
        _explicit_schedule(recipe, db, ctx.workspace_id)


def _update_workflow_recipe_trigger(recipe: WorkflowRecipe, db: Session, ctx: RequestContext) -> None:
    """Register the edited schedule's trigger; old subscriptions go only once the new one exists."""
    new_sub_id = _auto_register_trigger(recipe, ctx.workspace_id, db)
    if new_sub_id:
        # New subscription created — deactivate old ones (except the new one)
        _cleanup_trigger_subscriptions(recipe.id, db)
        # Re-activate the newly created one (cleanup may have caught it)
        new_sub = db.query(TriggerSubscription).filter(
            TriggerSubscription.composio_subscription_id == new_sub_id,
            TriggerSubscription.workflow_id == recipe.id,
        ).first()
        if new_sub:
            new_sub.is_active = True
    db.commit()


@router.put("/{recipe_id}", dependencies=[Depends(require_workspace_permission("playbooks:update"))])
@edits_it_by_number_too  # F292: by the number the list shows, steps as the read gives them
def update_workflow_recipe(
    recipe_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    recipe_data: Dict[str, Any] = Body(...),
    db: Session = Depends(get_db)
):
    """
    Update an existing workflow recipe.
    System recipes cannot be modified.
    """
    try:
        logger.info(f"[update_recipe] PUT {recipe_id} - fields: {list(recipe_data.keys())}")

        recipe = db.query(WorkflowRecipe).filter(
            WorkflowRecipe.owner_type == 'workspace',
            WorkflowRecipe.workspace_id == ctx.workspace_id,
            WorkflowRecipe.template_id == recipe_id
        ).first()

        if not recipe:
            raise HTTPException(status_code=404, detail=f"Recipe '{recipe_id}' not found")

        if recipe.is_system:
            raise HTTPException(
                status_code=403,
                detail="System recipes cannot be modified"
            )

        _update_workflow_recipe_fields(recipe, recipe_id, recipe_data, db, ctx)

        recipe.updated_at = datetime.now()
        db.commit()
        db.refresh(recipe)

        # Re-register trigger if schedule_config changed
        # Only deactivate old subscriptions if new registration succeeds
        if 'schedule_config' in recipe_data:
            _update_workflow_recipe_trigger(recipe, db, ctx)

        # Sync cron scheduler
        _sync_cron_schedule(recipe)

        logger.info(f"Updated workflow recipe: {recipe_id}")

        from services.playbook_engine import next_run_note

        return {
            "message": "Recipe updated successfully." + next_run_note(db, recipe.id),
            "recipe": recipe.to_dict()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating recipe {recipe_id}: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/{recipe_id}", dependencies=[Depends(require_workspace_permission("playbooks:delete"))])
async def delete_workflow_recipe(
    recipe_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Delete a workflow recipe, by its template id or its number (F277).
    System recipes cannot be deleted.
    """
    try:
        recipe = playbook_at(db, ctx.workspace_id, recipe_id)
        if recipe.is_system:
            raise HTTPException(status_code=403, detail="System recipes cannot be deleted")

        # Unschedule cron job if any
        if config.RECIPE_SCHEDULER_ENABLED:
            try:
                from services.playbook_scheduler import get_playbook_scheduler
                get_playbook_scheduler().unschedule_playbook(recipe.id)
            except Exception:
                pass

        # Cleanup trigger subscriptions before deleting
        _cleanup_trigger_subscriptions(recipe.id, db)

        # Cleanup Mem0 memories scoped to this recipe via UnifiedMemoryService
        try:
            from modules.memory.unified_memory_service import get_unified_memory_service, MemoryNamespace

            memory_service = get_unified_memory_service()
            template_id = recipe.template_id or str(recipe.id)
            ns = MemoryNamespace(workspace_id=str(ctx.workspace_id))
            recipe_scope = ns.recipe(template_id)
            # Delete all memories under the recipe scope
            all_mems = await memory_service.get_all_memories_scoped(
                user_id=recipe_scope, limit=200
            )
            mem_ids = [str(m["id"]) for m in all_mems if isinstance(m, dict) and m.get("id")]
            deleted = mem_ids and await memory_service.delete_memories_scoped(
                mem_ids, recipe_scope, str(ctx.workspace_id)
            )
            deleted_count = len(mem_ids) if deleted else 0
            if deleted_count:
                logger.info(f"[delete_recipe] Cleaned up {deleted_count} memories for scope {recipe_scope}")
        except Exception as e:
            logger.info(f"[delete_recipe] Memory cleanup skipped: {e}")

        db.delete(recipe)
        db.commit()

        logger.info(f"Deleted workflow recipe: {recipe_id}")

        return {
            "message": "Recipe deleted successfully",
            "recipe_id": recipe_id
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting recipe {recipe_id}: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/{recipe_id}/use", dependencies=[Depends(require_workspace_permission("playbooks:update"))])
def record_recipe_usage(
    recipe_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Record that a recipe was used to create a workflow.
    Updates use_count and last_used_at.
    """
    try:
        recipe = playbook_at(db, ctx.workspace_id, recipe_id)
        recipe.use_count = (recipe.use_count or 0) + 1
        recipe.last_used_at = datetime.now()
        db.commit()

        return {
            "message": "Recipe usage recorded",
            "recipe_id": recipe_id,
            "use_count": recipe.use_count
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error recording recipe usage for {recipe_id}: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/categories/list")
def list_recipe_categories(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Get list of all unique tags used across workspace recipes"""
    try:
        recipes = db.query(WorkflowRecipe.tags).filter(
            WorkflowRecipe.owner_type == 'workspace',
            WorkflowRecipe.workspace_id == ctx.workspace_id,
            WorkflowRecipe.is_public == True
        ).all()

        # Aggregate tags across all recipes
        tag_counts: dict = {}
        for (tags,) in recipes:
            if tags:
                for tag in tags:
                    tag_counts[tag] = tag_counts.get(tag, 0) + 1

        return {
            "categories": [
                {"name": name, "count": count}
                for name, count in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True)
            ]
        }

    except Exception as e:
        logger.error(f"Error listing recipe categories: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/featured/list")
def list_featured_recipes(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    limit: int = Query(10, ge=1, le=50),
    db: Session = Depends(get_db)
):
    """Get featured workflow recipes"""
    try:
        recipes = db.query(WorkflowRecipe).filter(
            WorkflowRecipe.owner_type == 'workspace',
            WorkflowRecipe.workspace_id == ctx.workspace_id,
            WorkflowRecipe.is_featured == True,
            WorkflowRecipe.is_public == True
        ).order_by(
            WorkflowRecipe.popularity.desc()
        ).limit(limit).all()

        return {
            "items": [recipe.to_dict() for recipe in recipes],
            "total": len(recipes)
        }

    except Exception as e:
        logger.error(f"Error listing featured recipes: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/{recipe_id}/execute")
async def execute_recipe(
    recipe_id: str,
    ctx: RequestContext = Depends(require_workspace_permission_or_server_key("playbooks:execute", PLAYBOOKS_EXECUTE)),
    body: Dict[str, Any] = Body(default={}),
    db: Session = Depends(get_db)
):
    """
    Execute a recipe directly — step by step, no 9-stage pipeline.

    Creates a RecipeExecution record and launches execute_recipe_direct()
    as an async task. Each step calls its assigned agent with filtered
    Composio actions. Results stored in RecipeExecution.step_results.

    Body (optional):
    - input_data: Dict matching the recipe's inputs schema
    - wait_for_me: true or false. This run's card waits for the owner's check in
      Review, or closes itself (F242). Left out, the playbook's own setting decides.

    ``recipe_id`` is the playbook's template id or its number (F277). A playbook
    with a step that has no agent is refused before anything runs (F270).
    """
    try:
        logger.info(f"[execute_recipe] Starting direct execution for recipe_id={recipe_id}, workspace={ctx.workspace_id}")
        recipe = runnable_playbook(db, ctx.workspace_id, recipe_id)
        wants = wait_request(body)

        # F182 (night 6): a declared default fills in a missing input, and ''
        # never does. A required input still missing stops the run before step 1,
        # which asks the owner for it (api.recipe_executor).
        from core.services.playbook_inputs import contract_of, with_defaults

        input_data = with_defaults(contract_of(recipe), body.get('input_data') or {})

        # Concurrency guard — reject with 429 if workspace is at capacity
        from services.concurrency_guard import check_concurrency
        concurrency = await check_concurrency(ctx.workspace_id, db)
        if not concurrency.allowed:
            logger.warning(
                "[execute_recipe] Concurrency limit reached for workspace %s: %s",
                ctx.workspace_id, concurrency.reason,
            )
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "concurrency_limit",
                    "detail": concurrency.refusal,
                    "limits": concurrency.limits,
                },
            )

        # The run's row (with the owner's "wait for me", F242) and the usage stats
        recipe_execution_id = start_run_row(db, ctx, recipe, input_data, wants)
        logger.info(f"[execute_recipe] Created execution {recipe_execution_id}, launching direct executor")

        # PRD-142 W3-S12: launches go via the consolidated PlaybookEngine
        # seam (services/playbook_engine.py). Crash-safety still lives in
        # launch_recipe_task; the engine is the strangler-fig — see
        # services/playbook_engine.py docstring + tests/test_playbook_launch_parity.py.
        from services.playbook_engine import get_playbook_engine
        get_playbook_engine().launch(
            recipe_execution_id=recipe_execution_id,
            recipe_id=recipe.id,
            workspace_id=ctx.workspace_id,
            input_data=input_data,
        )

        return {
            "recipe_execution_id": recipe_execution_id,
            "recipe_id": recipe_id,
            "status": "started",
            "total_steps": len(recipe.steps),
            **run_started(db, recipe, recipe_execution_id),  # F294: the card the run works on, by number
        }

    except HTTPException as he:
        logger.warning(f"[execute_recipe] HTTPException: status={he.status_code}, detail={he.detail}")
        raise
    except Exception as e:
        logger.error(f"[execute_recipe] Unhandled error: {e}", exc_info=True)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


def _rerun_reply(outcome: Any, rerun_of: str, recipe_id: str, step_overrides: Any) -> Dict[str, Any]:
    """The rerun route's answer: the rerun started, or it waits for an approval."""
    if outcome.launched:
        return {
            "recipe_execution_id": outcome.execution_id,
            "rerun_of": rerun_of,
            "recipe_id": recipe_id,
            "status": "started",
            "step_overrides_applied": bool(step_overrides),
            "approval": outcome.decision.audit_snapshot(),
            "message": outcome.message,
        }
    return {
        "recipe_execution_id": None,
        "rerun_of": rerun_of,
        "recipe_id": recipe_id,
        "status": "awaiting_approval",
        "grant_id": outcome.grant_id,
        "approval": outcome.decision.audit_snapshot(),
        "message": outcome.message,
    }


@router.post(
    "/{recipe_id}/executions/{execution_id}/rerun",
    dependencies=[Depends(require_workspace_permission("playbooks:execute"))],
)
async def rerun_recipe_execution(
    recipe_id: str,
    execution_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    body: Dict[str, Any] = Body(default={}),
    db: Session = Depends(get_db),
):
    """PRD-204 S7: rerun a prior execution -- the platform's rerun primitive.

    Creates a NEW RecipeExecution copying the original's input_data
    (retry_of lineage, attempt_count+1) with optional per-execution
    step_overrides; the shared playbook definition is never mutated.

    Routed through the workspace approval policy with the ORIGINAL run's
    llm_usage dollar sum as the estimate: auto path launches immediately;
    ask path parks a durable ApprovalGrant (approvals inbox) and returns
    202-shaped JSON. A live watch on the original execution follows the
    rerun (same watch, one verdict).

    Body (optional):
    - step_overrides: {step_id: {"prompt_template": "..."}}

    The playbook and the run are found by id or by number (F277); a playbook
    with a step that has no agent is refused before anything changes (F270).
    """
    try:
        from services.watch_rerun import TRIGGERED_BY_HUMAN, request_rerun, validate_step_overrides

        recipe = playbook_at(db, ctx.workspace_id, recipe_id)
        original = run_of(db, recipe, execution_id)
        refuse_if_it_cannot_run(recipe)

        step_overrides, err = validate_step_overrides(recipe, body.get("step_overrides"))
        if err:
            raise HTTPException(status_code=422, detail=err)

        # Same admission guard as a fresh execute.
        from services.concurrency_guard import check_concurrency
        concurrency = await check_concurrency(ctx.workspace_id, db)
        if not concurrency.allowed:
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "concurrency_limit",
                    "detail": concurrency.refusal,
                    "limits": concurrency.limits,
                },
            )

        # A live watch on the original execution follows the rerun.
        from services.watch_service import WatchService
        watch = WatchService.find_live_watch(
            db,
            workspace_id=ctx.workspace_id,
            target_type="playbook_execution",
            target_id=original.execution_id,
        )

        outcome = await request_rerun(
            db,
            workspace_id=ctx.workspace_id,
            recipe=recipe,
            original=original,
            step_overrides=step_overrides,
            triggered_by=TRIGGERED_BY_HUMAN,
            watch=watch,
        )
        db.commit()  # ask-path rows (grant / watch park) are flush-only
        return _rerun_reply(outcome, original.execution_id, recipe_id, step_overrides)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[rerun_recipe_execution] Unhandled error: {e}", exc_info=True)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{recipe_id}/executions/{execution_id}")
def get_recipe_execution_detail(
    recipe_id: str,
    execution_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get detailed status of a specific recipe execution.

    Returns step-level results, current progress, and overall status.
    Used by frontend for polling execution progress.
    """
    try:
        # F277: the playbook by its template id or by its number
        recipe = playbook_at(db, ctx.workspace_id, recipe_id)

        # The run by its execution id, or by its number
        execution = run_of(db, recipe, execution_id)

        total_steps = len(recipe.steps or [])
        step_results = execution.step_results or []

        return {
            "execution_id": execution.execution_id,
            "recipe_id": recipe_id,
            "recipe_name": recipe.name,
            "status": execution.status,
            "current_step": execution.current_step or 0,
            "total_steps": total_steps,
            "step_results": step_results,
            "input_data": execution.input_data,
            "output_data": execution.output_data,
            "error_message": execution.error_message,
            "started_at": execution.started_at.isoformat() if execution.started_at else None,
            "completed_at": execution.completed_at.isoformat() if execution.completed_at else None,
            "triggered_by": execution.triggered_by,
            "execution_metadata": execution.execution_metadata,
            "total_duration_ms": (
                execution.output_data.get("total_duration_ms")
                if execution.output_data else None
            ),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting execution detail: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# CANCEL EXECUTION
# ===================================================================

@router.post("/{recipe_id}/executions/{execution_id}/cancel", dependencies=[Depends(require_workspace_permission("playbooks:execute"))])
def cancel_execution(
    recipe_id: str,
    execution_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Cancel a running or pending execution."""
    try:
        execution = db.query(RecipeExecution).filter(
            RecipeExecution.execution_id == execution_id,
            RecipeExecution.workspace_id == ctx.workspace_id,
        ).first()

        if not execution:
            raise HTTPException(status_code=404, detail="Execution not found")

        if execution.status in ("completed", "failed", "cancelled"):
            return {"status": execution.status, "message": "Execution already finished"}

        # F245: the run stops (its executor checks before every step and model
        # call; on this worker its task is cancelled at once), and its card and
        # its session step tickets (F116; their sessions stop, F224) end
        # Cancelled, saying who.
        from services.board_consent import actor_ref
        from services.run_cancel import cancel_playbook_run

        cancel_playbook_run(db, execution, by=actor_ref(ctx), reason="Cancelled by user")
        return {"status": "cancelled", "execution_id": execution_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error cancelling execution: {e}")
        raise HTTPException(status_code=500, detail="Failed to cancel execution")


# ===================================================================
# STEP LOG ENDPOINT (Lazy-load full logs from S3)
# ===================================================================

@router.get("/{recipe_id}/executions/{execution_id}/steps/{step_order}/logs")
def get_step_full_logs(
    recipe_id: str,
    execution_id: str,
    step_order: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Fetch full verbose step log from S3 on demand.

    The DB stores only compact summaries. This endpoint fetches the
    full agent output, tool call results, and message history from S3.
    """
    try:
        # F277: the playbook by its template id or by its number
        recipe = playbook_at(db, ctx.workspace_id, recipe_id)

        # The run by its execution id, or by its number
        execution = run_of(db, recipe, execution_id)

        # Check if step result has a log_url
        step_results = execution.step_results or []
        from core.playbook_review_gate import result_shown

        shown = result_shown(step_results, lambda order: order == step_order)  # PRD-298: a looped step's latest
        log_url = shown.get("log_url") if shown else None

        if not log_url:
            raise HTTPException(
                status_code=404,
                detail=f"No S3 log found for step {step_order}"
            )

        # Fetch from S3 (F321: the reader Auto's platform_get_playbook_execution uses too)
        from services.playbook_run_result import read_step_log

        log_data = read_step_log(log_url)

        return {
            "step_order": step_order,
            "execution_id": execution_id,
            "log_url": log_url,
            "log_data": log_data,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching step logs: {e}")
        raise HTTPException(status_code=500, detail=f"Error fetching step logs: {str(e)}")


# ===================================================================
# SELF-LEARNING ENDPOINTS (Learn, Quality, Suggestions, Executions)
# ===================================================================

@router.post("/{recipe_id}/learn", dependencies=[Depends(require_workspace_permission("playbooks:update"))])
def analyze_execution_learning(
    recipe_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    body: Dict[str, Any] = Body(...),
    db: Session = Depends(get_db)
):
    """
    Trigger learning analysis on a completed recipe execution (Stage 6).

    Body:
    - execution_id: The execution_id to analyze (required)

    Returns patterns, suggestions, and performance_metrics.
    """
    try:
        execution_id = body.get('execution_id')
        if not execution_id:
            raise HTTPException(status_code=400, detail="execution_id is required")

        # F277: the playbook by its template id or by its number
        recipe = playbook_at(db, ctx.workspace_id, recipe_id)

        # The run by its execution id, or by its number
        execution = run_of(db, recipe, execution_id)

        from core.services.playbook_learning_service import PlaybookLearningService
        service = PlaybookLearningService(db=db)
        result = service.analyze_execution(execution.execution_id)

        return result

    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"Execution analysis resource not found for recipe {recipe_id}: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Execution or recipe not found")
    except Exception as e:
        logger.error(f"Error analyzing execution for recipe {recipe_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/{recipe_id}/assess-quality", dependencies=[Depends(require_workspace_permission("playbooks:update"))])
def assess_execution_quality(
    recipe_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    body: Dict[str, Any] = Body(...),
    db: Session = Depends(get_db)
):
    """
    Trigger quality assessment on a recipe execution (Stage 7).

    Body:
    - execution_id: The execution_id to assess (required)
    - learnings: Optional learnings dict from /learn endpoint for reliability scoring

    Returns quality_score, breakdown, grade, and bottlenecks.
    """
    try:
        execution_id = body.get('execution_id')
        if not execution_id:
            raise HTTPException(status_code=400, detail="execution_id is required")

        # F277: the playbook by its template id or by its number
        recipe = playbook_at(db, ctx.workspace_id, recipe_id)

        # The run by its execution id, or by its number
        execution = run_of(db, recipe, execution_id)

        learnings = body.get('learnings')

        from core.services.playbook_quality_service import PlaybookQualityService
        service = PlaybookQualityService(db=db)
        result = service.assess_quality(execution.execution_id, learnings=learnings)

        return result

    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"Quality assessment resource not found for recipe {recipe_id}: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Execution or recipe not found")
    except Exception as e:
        logger.error(f"Error assessing quality for recipe {recipe_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{recipe_id}/suggestions")
def get_recipe_suggestions(
    recipe_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get improvement suggestions from the recipe's learning_data.

    Returns latest suggestions, patterns, and performance metrics
    extracted from previous learning analyses.
    """
    try:
        # F277: the playbook by its template id or by its number
        recipe = playbook_at(db, ctx.workspace_id, recipe_id)

        learning_data = recipe.learning_data or {}

        return {
            "recipe_id": recipe_id,
            "quality_score": recipe.quality_score,
            "suggestions": learning_data.get("latest_suggestions", []),
            "patterns": learning_data.get("latest_patterns", []),
            "performance_metrics": learning_data.get("latest_performance"),
            "last_analyzed_at": learning_data.get("last_analyzed_at"),
            "analysis_count": len(learning_data.get("analyses", [])),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting suggestions for recipe {recipe_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{recipe_id}/executions")
def list_recipe_executions(
    recipe_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    status: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    """
    List executions for a recipe with optional status filter.

    Query Parameters:
    - status: Filter by execution status (pending, running, completed, failed, cancelled)
    - skip: Pagination offset
    - limit: Pagination limit (1-100, default 20)

    Returns list of executions with quality scores.
    """
    try:
        # F277: the playbook by its template id or by its number
        recipe = playbook_at(db, ctx.workspace_id, recipe_id)

        query = db.query(RecipeExecution).filter(
            RecipeExecution.recipe_id == recipe.id
        )

        if status:
            query = query.filter(RecipeExecution.status == status)

        total = query.count()

        executions = query.order_by(
            RecipeExecution.started_at.desc()
        ).offset(skip).limit(limit).all()

        return {
            "items": [ex.to_dict() for ex in executions],
            "total": total,
            "skip": skip,
            "limit": limit,
            "recipe_id": recipe_id,
            "recipe_quality_score": recipe.quality_score,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing executions for recipe {recipe_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


def _submit_recipe_user_id(db: Session, ctx: RequestContext) -> Optional[int]:
    """Database user id of the submitter (by Clerk id, else email), or None."""
    from core.auth.clerk_person import clerk_person_query
    from core.models.core import User as UserModel
    user_id_int = None
    if ctx.user and ctx.user.id:
        user = clerk_person_query(db, UserModel, ctx.user.id).first()
        if not user and ctx.user.email:
            user = db.query(UserModel).filter(UserModel.email == ctx.user.email).first()
        if user:
            user_id_int = user.id
    return user_id_int


def _submit_recipe_trust(db: Session, user_id_int: Optional[int]):
    """Returns (total_approved, is_trusted): trusted after 5+ approved marketplace agents or recipes."""
    # Check if user is trusted (5+ approved marketplace items - agents OR recipes)
    from core.models.core import Agent
    approved_agent_count = db.query(Agent).filter(
        Agent.original_creator_id == user_id_int,
        Agent.owner_type == 'marketplace',
        Agent.is_approved == True
    ).count() if user_id_int else 0

    approved_recipe_count = db.query(WorkflowRecipe).filter(
        WorkflowRecipe.original_creator_id == user_id_int,
        WorkflowRecipe.owner_type == 'marketplace',
        WorkflowRecipe.is_approved == True
    ).count() if user_id_int else 0

    total_approved = approved_agent_count + approved_recipe_count
    is_trusted = total_approved >= 5
    return total_approved, is_trusted


def _submit_recipe_clone(
    workspace_recipe: WorkflowRecipe,
    recipe_data: Dict[str, Any],
    ctx: RequestContext,
    user_id_int: Optional[int],
    is_trusted: bool,
) -> WorkflowRecipe:
    """Marketplace copy of the workspace recipe (not yet persisted)."""
    marketplace_recipe = WorkflowRecipe(
        template_id=f"marketplace-{workspace_recipe.template_id}-{datetime.now().timestamp()}",
        name=workspace_recipe.name,
        description=workspace_recipe.description,
        template_definition=workspace_recipe.template_definition,
        tags=workspace_recipe.tags,
        steps=workspace_recipe.steps,
        inputs=workspace_recipe.inputs,
        outputs=workspace_recipe.outputs,
        execution_config=workspace_recipe.execution_config,
        schedule_config=None,  # a listing carries no trigger address, signing secret or schedule
        recommended_agents=workspace_recipe.recommended_agents,
        required_tools=workspace_recipe.required_tools,
        preview_image=workspace_recipe.preview_image,
        documentation_url=workspace_recipe.documentation_url,
        version=workspace_recipe.version or '1.0',

        # Marketplace ownership
        owner_type='marketplace',
        owner_id='marketplace',
        workspace_id=None,

        # Creator tracking
        original_creator_id=user_id_int,
        created_by_user_id=user_id_int,
        cloned_from_id=workspace_recipe.id,

        # Approval
        is_approved=is_trusted,
        marketplace_category=recipe_data.get('category') or (workspace_recipe.tags[0] if workspace_recipe.tags else 'General'),
        marketplace_icon=recipe_data.get('icon') or workspace_recipe.marketplace_icon,

        # Visibility
        is_public=True,
        is_featured=False,
        is_system=False,

        # Stats
        install_count=0,
        use_count=0,

        created_by=(ctx.user.email if ctx.user and ctx.user.email else "system")
    )
    return marketplace_recipe


# ===================================================================
# MARKETPLACE ENDPOINTS
# ===================================================================

@router.post("/submit", dependencies=[Depends(require_workspace_permission("playbooks:create"))])
def submit_recipe_to_marketplace(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    recipe_data: Dict[str, Any] = Body(...),
    db: Session = Depends(get_db)
):
    """
    Submit a workspace recipe to the marketplace for approval.
    Trusted users (5+ approved items) auto-publish; others go to approval queue.

    Required fields:
    - recipe_id: ID of the workspace recipe to submit (template_id)
    - category: Optional marketplace category (uses recipe category if not provided)
    - icon: Optional marketplace icon URL
    """
    try:
        recipe_id = recipe_data.get('recipe_id')
        if not recipe_id:
            raise HTTPException(status_code=400, detail="recipe_id is required")

        # Get workspace recipe
        workspace_recipe = db.query(WorkflowRecipe).filter(
            WorkflowRecipe.template_id == recipe_id,
            WorkflowRecipe.workspace_id == ctx.workspace_id,
            WorkflowRecipe.owner_type == 'workspace'
        ).first()

        if not workspace_recipe:
            raise HTTPException(status_code=404, detail=f"Recipe '{recipe_id}' not found in workspace")

        # Look up database user ID
        user_id_int = _submit_recipe_user_id(db, ctx)

        # Check if user is trusted (5+ approved marketplace items - agents OR recipes)
        total_approved, is_trusted = _submit_recipe_trust(db, user_id_int)

        logger.info(f"User approval status - User ID: {user_id_int}, Approved items: {total_approved}, Is trusted: {is_trusted}")

        # Check if recipe already exists in marketplace
        existing = db.query(WorkflowRecipe).filter(
            WorkflowRecipe.name == workspace_recipe.name,
            WorkflowRecipe.owner_type == 'marketplace'
        ).first()

        if existing:
            raise HTTPException(
                status_code=400,
                detail=f"A marketplace recipe with name '{workspace_recipe.name}' already exists"
            )

        # Clone to marketplace
        marketplace_recipe = _submit_recipe_clone(workspace_recipe, recipe_data, ctx, user_id_int, is_trusted)

        db.add(marketplace_recipe)
        db.commit()
        db.refresh(marketplace_recipe)

        logger.info(f"Marketplace recipe created - ID: {marketplace_recipe.id}, Name: {marketplace_recipe.name}, Approved: {marketplace_recipe.is_approved}")

        message = "Recipe published to marketplace successfully" if is_trusted else "Recipe submitted for marketplace approval"

        return {
            "success": True,
            "message": message,
            "item_id": marketplace_recipe.id,
            "auto_approved": is_trusted
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error submitting recipe to marketplace: {e}")
        import traceback
        logger.error(traceback.format_exc())
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


def _approved_marketplace_recipe(db: Session, recipe_id: int):
    """The approved marketplace Playbook with this id, or None."""
    return db.query(WorkflowRecipe).filter(
        WorkflowRecipe.id == recipe_id,
        WorkflowRecipe.owner_type == 'marketplace',
        WorkflowRecipe.is_approved == True
    ).first()


def _installed_recipe_name(db: Session, ctx: RequestContext, marketplace_recipe) -> str:
    """The installed copy's name: the Playbook's own, or "<name> (Copy)" when the workspace has one by that name."""
    # Check if recipe name already exists in workspace
    name_exists = db.query(WorkflowRecipe).filter(
        WorkflowRecipe.name == marketplace_recipe.name,
        WorkflowRecipe.workspace_id == ctx.workspace_id,
        WorkflowRecipe.owner_type == 'workspace'
    ).first() is not None

    return f"{marketplace_recipe.name} (Copy)" if name_exists else marketplace_recipe.name


def _clone_recipe_row(db: Session, ctx: RequestContext, marketplace_recipe, recipe_name: str,
                      user_id_int: Optional[int]):
    """Add the workspace's copy of a marketplace Playbook and flush it so it has an id."""
    # Generate unique template_id: unique across every workspace, not per workspace.
    from services.package_installer import free_template_id

    base_template_id = marketplace_recipe.template_id.replace('marketplace-', '')
    template_id = free_template_id(db, base_template_id, ctx.workspace_id)

    # Clone recipe to workspace
    cloned_recipe = WorkflowRecipe(
        template_id=template_id,
        name=recipe_name,
        description=marketplace_recipe.description,
        template_definition=marketplace_recipe.template_definition,
        tags=marketplace_recipe.tags,
        steps=marketplace_recipe.steps,
        inputs=marketplace_recipe.inputs,
        outputs=marketplace_recipe.outputs,
        execution_config=marketplace_recipe.execution_config,
        schedule_config=None,  # an install starts with no trigger or schedule of its own
        recommended_agents=marketplace_recipe.recommended_agents,
        required_tools=marketplace_recipe.required_tools,
        preview_image=marketplace_recipe.preview_image,
        documentation_url=marketplace_recipe.documentation_url,
        version=marketplace_recipe.version,

        # Ownership swap
        owner_type='workspace',
        owner_id=str(ctx.workspace_id),
        workspace_id=ctx.workspace_id,
        created_by_user_id=user_id_int,

        # Tracking
        cloned_from_id=marketplace_recipe.id,
        original_creator_id=marketplace_recipe.original_creator_id,

        # Visibility
        is_public=True,
        is_featured=False,
        is_system=False,
        is_approved=True,

        # Stats
        install_count=0,
        use_count=0,

        created_by=(ctx.user.email if ctx.user and ctx.user.email else "system")
    )

    db.add(cloned_recipe)
    db.flush()
    return cloned_recipe


def _record_recipe_install(db: Session, marketplace_recipe, cloned_recipe,
                           user_id_int: Optional[int]) -> tuple[str, ...]:
    """One marketplace_installs row, in a savepoint; on failure, log it and return the warning to show."""
    # Record installation in marketplace_installs using a savepoint so
    # failures don't roll back the main recipe install.
    from sqlalchemy import text
    install_query = text("""
        INSERT INTO marketplace_installs (item_id, user_id, marketplace_recipe_id, cloned_recipe_id, version, installed_at)
        VALUES (:item_id, :user_id, :marketplace_recipe_id, :cloned_recipe_id, :version, NOW())
        ON CONFLICT DO NOTHING
    """)

    try:
        with db.begin_nested():
            db.execute(install_query, {
                "item_id": marketplace_recipe.id,
                "user_id": user_id_int,
                "marketplace_recipe_id": marketplace_recipe.id,
                "cloned_recipe_id": cloned_recipe.id,
                "version": marketplace_recipe.version
            })
    except SQLAlchemyError as e:
        # If marketplace_installs table doesn't have recipe columns yet, log warning
        logger.warning(f"Could not record recipe install in marketplace_installs: {e}")
        return ("Install tracking not available for recipes yet",)
    return ()


@router.post("/install/{recipe_id}", dependencies=[Depends(require_workspace_permission("playbooks:create"))])
async def install_recipe_from_marketplace(
    recipe_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Install a marketplace recipe to the user's workspace.
    Automatically clones the recipe and handles name collisions.
    Optionally auto-clones referenced agents if available in marketplace.
    """
    try:
        # Get the marketplace recipe
        marketplace_recipe = _approved_marketplace_recipe(db, recipe_id)

        if not marketplace_recipe:
            raise HTTPException(status_code=404, detail="Marketplace recipe not found")

        cloned_items = []
        installed_dependencies = []
        warnings = []

        # Look up database user ID
        user_id_int = _submit_recipe_user_id(db, ctx)

        recipe_name = _installed_recipe_name(db, ctx, marketplace_recipe)

        cloned_recipe = _clone_recipe_row(db, ctx, marketplace_recipe, recipe_name, user_id_int)

        cloned_items.append({
            "type": "recipe",
            "name": recipe_name,
            "id": cloned_recipe.id,
            "template_id": cloned_recipe.template_id
        })

        # Cascade: auto-clone referenced agents and their dependencies
        from modules.tools.discovery.cascade_installer import cascade_recipe_dependencies

        cascade_result = await cascade_recipe_dependencies(
            db=db,
            workspace_id=ctx.workspace_id,
            marketplace_recipe=marketplace_recipe,
            cloned_recipe=cloned_recipe,
            user_id_int=user_id_int,
        )
        cloned_items.extend(cascade_result.cloned_items)
        installed_dependencies = cascade_result.installed_dependencies
        warnings.extend(cascade_result.warnings)

        # Increment marketplace recipe install count
        marketplace_recipe.install_count = (marketplace_recipe.install_count or 0) + 1

        warnings.extend(_record_recipe_install(db, marketplace_recipe, cloned_recipe, user_id_int))

        db.commit()

        return {
            "success": True,
            "message": f"{marketplace_recipe.name} installed successfully",
            "cloned_items": cloned_items,
            "installed_dependencies": installed_dependencies,
            "warnings": warnings
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error installing marketplace recipe {recipe_id}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# RECIPE WEBHOOK ENDPOINT (no auth — URL is the secret)
# ===================================================================

webhook_router = APIRouter(prefix="/api/webhooks", tags=["webhooks"])


@webhook_router.get("/recipe/{webhook_id}")
def recipe_webhook_verify(
    webhook_id: str,
    db: Session = Depends(get_db),
):
    """Verification endpoint — Jira/GitHub/Slack send GET to validate the URL exists."""
    recipe = db.query(WorkflowRecipe).filter(
        WorkflowRecipe.schedule_config["webhook_id"].astext == webhook_id,
        WorkflowRecipe.owner_type == "workspace",
    ).first()

    if not recipe:
        raise HTTPException(status_code=404, detail="Unknown webhook")

    return {"status": "ok", "recipe": recipe.name}


@webhook_router.post("/recipe/{webhook_id}")
async def recipe_webhook(
    webhook_id: str,
    request: Request,
    db: Session = Depends(get_db),
):
    """
    Trigger a recipe execution via webhook.

    The webhook_id is a persistent secret stored in the recipe's
    schedule_config.webhook_id — the URL is the credential floor. When a
    webhook secret is configured, a valid HMAC signature is also mandatory.

    Body (optional):
    - Any JSON payload — passed as input_data to the recipe executor.
    - Also accepts form-encoded payloads (GitHub ping events).
    """
    import json as _json

    # Parse body from any content type
    content_type = request.headers.get("content-type", "")
    try:
        if "application/json" in content_type:
            body = await request.json()
        elif "form" in content_type:
            form = await request.form()
            # GitHub form-encoded wraps JSON in a "payload" field
            payload_str = form.get("payload", "{}")
            body = _json.loads(payload_str) if isinstance(payload_str, str) else {}
        else:
            # Try JSON first, fall back to empty dict
            raw = await request.body()
            try:
                body = _json.loads(raw) if raw else {}
            except (ValueError, _json.JSONDecodeError):
                body = {"raw": raw.decode("utf-8", errors="replace")}
    except Exception:
        body = {}

    # Look up recipe by webhook_id in schedule_config
    recipe = db.query(WorkflowRecipe).filter(
        WorkflowRecipe.schedule_config["webhook_id"].astext == webhook_id,
        WorkflowRecipe.owner_type == "workspace",
    ).first()

    if not recipe:
        raise HTTPException(status_code=404, detail="Unknown webhook")

    # Verify HMAC signature — mandatory when a webhook secret is configured:
    # missing header or mismatch ⇒ 401 (P2-13).
    webhook_secret = (recipe.schedule_config or {}).get("webhook_secret") or config.WEBHOOK_SECRET
    if webhook_secret:
        sig_header = (
            request.headers.get("x-hub-signature-256")
            or request.headers.get("x-composio-signature")
            or request.headers.get("x-webhook-signature")
        )
        if not sig_header:
            logger.warning("[webhook] Rejected recipe webhook %s: secret configured but no signature header", webhook_id)
            raise HTTPException(status_code=401, detail="Missing webhook signature")
        raw_body = await request.body()
        expected_sig = sig_header.removeprefix("sha256=")
        computed = hmac.new(
            webhook_secret.encode("utf-8"),
            raw_body,
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(computed, expected_sig):
            logger.warning("[webhook] HMAC signature mismatch for recipe webhook %s", webhook_id)
            raise HTTPException(status_code=401, detail="Invalid webhook signature")

    # Replay guard + event dedup (PRD-194 S2, P2-13): a redelivered event
    # (same webhook-id header / body event_id) must not create a second
    # RecipeExecution. A stale provider timestamp is a replay ⇒ 401. No
    # event id ⇒ nothing to dedup on ⇒ process normally (URL-as-secret
    # callers that send no id keep working).
    if webhook_dedup.timestamp_is_stale(request.headers.get("webhook-timestamp")):
        logger.warning(
            "[webhook] Rejected recipe webhook %s: stale webhook-timestamp (replay guard)",
            webhook_id,
        )
        raise HTTPException(status_code=401, detail="Stale webhook timestamp")
    dedup_event_id = request.headers.get("webhook-id") or (
        body.get("event_id") if isinstance(body, dict) else None
    )
    if await webhook_dedup.seen_before(f"recipe:{webhook_id}", dedup_event_id):
        logger.info(
            "[webhook] Duplicate recipe webhook event %s — no-op ack", dedup_event_id
        )
        return {"status": "duplicate", "event_id": str(dedup_event_id)}

    if not recipe.steps:
        raise HTTPException(status_code=400, detail="Recipe has no steps")

    # Concurrency guard — reject with 429 if workspace is at capacity
    from services.concurrency_guard import check_concurrency
    concurrency = await check_concurrency(recipe.workspace_id, db)
    if not concurrency.allowed:
        logger.warning(
            "[webhook] Concurrency limit reached for workspace %s: %s",
            recipe.workspace_id, concurrency.reason,
        )
        raise HTTPException(
            status_code=429,
            detail={
                "error": "concurrency_limit",
                "detail": concurrency.refusal,
                "limits": concurrency.limits,
            },
        )

    execution_id = f"webhook-{uuid4().hex[:12]}"
    execution = RecipeExecution(
        execution_id=execution_id,
        recipe_id=recipe.id,
        workspace_id=recipe.workspace_id,
        status="pending",
        input_data=body,
        triggered_by="webhook",
        execution_metadata={
            "execution_type": "webhook",
            "webhook_id": webhook_id,
            "total_steps": len(recipe.steps),
        },
    )
    db.add(execution)
    recipe.use_count += 1
    recipe.last_used_at = datetime.now()
    db.commit()

    logger.info("[webhook] Recipe %d (%s) triggered via webhook %s, execution=%s",
                recipe.id, recipe.name, webhook_id, execution_id)

    # PRD-142 W3-S12: webhook door launches via the consolidated engine seam.
    from services.playbook_engine import get_playbook_engine
    get_playbook_engine().launch(
        recipe_execution_id=execution_id,
        recipe_id=recipe.id,
        workspace_id=recipe.workspace_id,
        input_data=body,
    )

    return {
        "status": "started",
        "execution_id": execution_id,
        "recipe_name": recipe.name,
        "total_steps": len(recipe.steps),
    }
