"""Governance handlers — blueprints CRUD, agent validation, budget checks."""

import logging
from typing import Any, Dict, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.governance_key_view import agent_named_by_scope, budget_read_by_a_key
from modules.tools.discovery.governance_key_writes import CREATE, UPDATE, a_keys_blueprint_write
from .blueprint_rules import rules_refusal

logger = logging.getLogger(__name__)

LIST_FAILED = "The blueprints could not be listed. Try again."
GET_FAILED = "The blueprint could not be read. Try again."
VALIDATE_FAILED = "The agent could not be checked against the blueprint. Try again."
BUDGET_FAILED = "The mission budget could not be checked. Try again."
CREATE_FAILED = "The blueprint could not be created. Try again."
UPDATE_FAILED = "The blueprint could not be updated. Try again."


def _parse_uuid(value: Any) -> Optional[UUID]:
    """``value`` as a UUID, or None when it is not one."""
    try:
        return UUID(str(value))
    except ValueError:
        return None


def _parse_agent_id(value: Any) -> Optional[int]:
    """``value`` as a whole-number agent id, or None when it is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdigit():
        return int(value)
    return None


async def list_blueprints(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List all blueprints for the workspace."""
    from core.models.blueprints import AgentBlueprint

    try:
        rows = (
            db.query(AgentBlueprint)
            .filter(AgentBlueprint.workspace_id == workspace_id)
            .order_by(AgentBlueprint.created_at.desc())
            .all()
        )

        return {
            "success": True,
            "blueprints": [
                {
                    "id": str(bp.id),
                    "name": bp.name,
                    "description": bp.description,
                    "rules": bp.rules or {},
                    "is_default": bp.is_default,
                    "created_at": bp.created_at.isoformat() if bp.created_at else None,
                }
                for bp in rows
            ],
            "total": len(rows),
        }
    except Exception as e:
        db.rollback()
        logger.error("list_blueprints failed: %s", e, exc_info=True)
        return {"success": False, "error": LIST_FAILED}


async def get_blueprint(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Get a single blueprint by ID."""
    from core.models.blueprints import AgentBlueprint

    if not params.get("blueprint_id"):
        return {"success": False, "error": "blueprint_id is required"}
    bp_id = _parse_uuid(params["blueprint_id"])
    if bp_id is None:
        return {"success": False, "error": "blueprint_id must be a UUID."}

    try:
        bp = (
            db.query(AgentBlueprint)
            .filter(
                AgentBlueprint.id == bp_id,
                AgentBlueprint.workspace_id == workspace_id,
            )
            .first()
        )

        if not bp:
            return {"success": False, "error": "Blueprint not found"}

        return {
            "success": True,
            "blueprint": {
                "id": str(bp.id),
                "name": bp.name,
                "description": bp.description,
                "rules": bp.rules or {},
                "is_default": bp.is_default,
                "created_at": bp.created_at.isoformat() if bp.created_at else None,
                "updated_at": bp.updated_at.isoformat() if bp.updated_at else None,
            },
        }
    except Exception as e:
        db.rollback()
        logger.error("get_blueprint failed: %s", e, exc_info=True)
        return {"success": False, "error": GET_FAILED}


@a_keys_blueprint_write(CREATE)  # PRD-299: a key's blueprint is asked about, and never sets an owner's limit
async def create_blueprint(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Create a new blueprint."""
    from core.models.blueprints import AgentBlueprint

    try:
        name = params.get("name")
        if not name:
            return {"success": False, "error": "name is required"}
        if (refusal := rules_refusal(params)) is not None:
            return refusal

        rules = params.get("rules", {})
        is_default = params.get("is_default", False)

        # If setting as default, unset existing default
        if is_default:
            db.query(AgentBlueprint).filter(
                AgentBlueprint.workspace_id == workspace_id,
                AgentBlueprint.is_default == True,  # noqa: E712
            ).update({"is_default": False})

        bp = AgentBlueprint(
            workspace_id=workspace_id,
            name=name,
            description=params.get("description"),
            rules=rules,
            is_default=is_default,
        )
        db.add(bp)
        db.commit()
        db.refresh(bp)

        return {
            "success": True,
            "blueprint": {
                "id": str(bp.id),
                "name": bp.name,
                "rules": bp.rules,
                "is_default": bp.is_default,
            },
        }
    except Exception as e:
        db.rollback()
        logger.error("create_blueprint failed: %s", e, exc_info=True)
        return {"success": False, "error": CREATE_FAILED}


def _update_refusal(params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal for an update with no blueprint id, an id that is not a UUID, or bad rules."""
    if not params.get("blueprint_id"):
        return {"success": False, "error": "blueprint_id is required"}
    if _parse_uuid(params["blueprint_id"]) is None:
        return {"success": False, "error": "blueprint_id must be a UUID."}
    return rules_refusal(params)


@a_keys_blueprint_write(UPDATE)  # PRD-299: as above; the workspace's default blueprint is the owner's
async def update_blueprint(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Update an existing blueprint."""
    from core.models.blueprints import AgentBlueprint

    if (refusal := _update_refusal(params)) is not None:
        return refusal
    bp_id = _parse_uuid(params["blueprint_id"])

    try:
        bp = (
            db.query(AgentBlueprint)
            .filter(
                AgentBlueprint.id == bp_id,
                AgentBlueprint.workspace_id == workspace_id,
            )
            .first()
        )

        if not bp:
            return {"success": False, "error": "Blueprint not found"}

        if "name" in params:
            bp.name = params["name"]
        if "description" in params:
            bp.description = params["description"]
        if "rules" in params:
            bp.rules = params["rules"]
        if "is_default" in params:
            if params["is_default"]:
                # Unset other defaults
                db.query(AgentBlueprint).filter(
                    AgentBlueprint.workspace_id == workspace_id,
                    AgentBlueprint.id != bp.id,
                    AgentBlueprint.is_default == True,  # noqa: E712
                ).update({"is_default": False})
            bp.is_default = params["is_default"]

        db.commit()
        db.refresh(bp)

        return {
            "success": True,
            "blueprint": {
                "id": str(bp.id),
                "name": bp.name,
                "rules": bp.rules,
                "is_default": bp.is_default,
            },
        }
    except Exception as e:
        db.rollback()
        logger.error("update_blueprint failed: %s", e, exc_info=True)
        return {"success": False, "error": UPDATE_FAILED}


@agent_named_by_scope  # PRD-299: a server key reads the agent's name only with agents:read
async def validate_agent_handler(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate an agent against a blueprint."""
    from services.blueprint_validator import validate_agent

    if not params.get("agent_id"):
        return {"success": False, "error": "agent_id is required"}
    agent_id = _parse_agent_id(params["agent_id"])
    if agent_id is None:
        return {"success": False, "error": "agent_id must be a whole number."}
    blueprint_id = _parse_uuid(params["blueprint_id"]) if params.get("blueprint_id") else None
    if params.get("blueprint_id") and blueprint_id is None:
        return {"success": False, "error": "blueprint_id must be a UUID."}

    try:
        result = validate_agent(
            db=db,
            workspace_id=workspace_id,
            agent_id=agent_id,
            blueprint_id=blueprint_id,
        )

        return {"success": True, **result}
    except Exception as e:
        db.rollback()
        logger.error("validate_agent_handler failed: %s", e, exc_info=True)
        return {"success": False, "error": VALIDATE_FAILED}


@budget_read_by_a_key  # PRD-299: a key reads a Mission's spend and state, never its ceilings
async def check_budget_handler(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Check mission budget status."""
    from services.blueprint_validator import check_mission_budget

    if not params.get("run_id"):
        return {"success": False, "error": "run_id is required"}
    run_id = _parse_uuid(params["run_id"])
    if run_id is None:
        return {"success": False, "error": "run_id must be a UUID."}

    try:
        result = check_mission_budget(
            db=db,
            workspace_id=workspace_id,
            run_id=run_id,
        )

        return {"success": True, **result}
    except Exception as e:
        db.rollback()
        logger.error("check_budget_handler failed: %s", e, exc_info=True)
        return {"success": False, "error": BUDGET_FAILED}
