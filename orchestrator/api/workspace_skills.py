"""
Workspace Skill Enablement API Endpoints (PRD-71)
==================================================

Provides REST APIs for workspace owners to manage skills:
- List skills available to a workspace (forked + enabled marketplace)
- Enable a marketplace skill for a workspace
- Disable a skill for a workspace (cascades to agent assignments)
- Browse all marketplace skills (for adding)
- Create a workspace-owned skill from pasted/uploaded content
- Edit a workspace skill (forks marketplace skills on first edit)
- Delete a workspace-owned skill

All edits run plugin_security_scanner.quick_scan() — critical findings block,
high findings warn-and-confirm.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import and_, func
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.workspaces.audit_capture import changes_to

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/workspaces", tags=["Workspace Skills"])

# Severity levels that block save unless explicitly acknowledged.
_BLOCKING_SEVERITIES = {"critical"}
_WARNING_SEVERITIES = {"high"}


def _is_admin(ctx: RequestContext) -> bool:
    """System admins can operate on any workspace (mirrors admin_plugins.py)."""
    # PRD-174 F043: shared admin check — super_admin ⊇ admin when the plane is on.
    from core.auth.roles import caller_is_admin
    return caller_is_admin(ctx.user)


def _assert_workspace_access(ctx: RequestContext, workspace_id: UUID) -> None:
    """Allow own workspace or system admin; otherwise 403."""
    if ctx.workspace_id != workspace_id and not _is_admin(ctx):
        raise HTTPException(status_code=403, detail="Access denied: workspace mismatch")


# ===================================================================
# Pydantic Models
# ===================================================================

class EnableSkillBody(BaseModel):
    skill_id: int = Field(..., description="ID of the marketplace skill to enable")


class ScannerFinding(BaseModel):
    """A single security finding surfaced to the UI."""
    type: str
    severity: str
    line: int
    description: str
    matched_text: str


class CreateSkillBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1, description="SKILL.md content (frontmatter + body)")
    description: Optional[str] = None
    category: Optional[str] = None
    tags: Optional[List[str]] = None
    skill_type: Optional[str] = Field(None, description="cognitive | technical | communication")
    acknowledge_warnings: bool = Field(False, description="Allow save when only 'high'-severity findings exist.")


class UpdateSkillBody(BaseModel):
    content: str = Field(..., min_length=1)
    description: Optional[str] = None
    category: Optional[str] = None
    tags: Optional[List[str]] = None
    acknowledge_warnings: bool = False
    expected_version: Optional[int] = None


class MarketplaceSkillOut(BaseModel):
    """Skill available in the marketplace (workspace_id IS NULL)."""
    id: int
    name: str
    description: Optional[str] = None
    category: Optional[str] = None
    skill_version: Optional[str] = None
    tags: Optional[List[str]] = None
    estimated_tokens: int = 0
    skill_source: Optional[str] = None
    is_enabled: bool = False

    class Config:
        from_attributes = True


# ===================================================================
# Endpoints
# ===================================================================

@router.get("/{workspace_id}/skills", response_model=None)
def list_workspace_skills(
    workspace_id: UUID,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    List all skills available to a workspace:
    - Marketplace skills enabled via junction (origin='marketplace', read-only)
    - Workspace-owned skills (origin='workspace', editable — forked or user-created)
    """
    _assert_workspace_access(ctx, workspace_id)

    try:
        # The list platform_list_workspace_skills reads too (services.workspace_skill_listing): the
        # assignment counts per skill, the owned skills, the switched-on Marketplace skills a fork does not
        # shadow, and the Marketplace's size, so the UI renders "Marketplace (Enabled) X of Y".
        from services.workspace_skill_listing import workspace_skills

        return workspace_skills(db, workspace_id)

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error listing workspace skills for %s: %s", workspace_id, e)
        raise HTTPException(status_code=500, detail="Internal server error")


def _list_available_skills_items(all_skills: list, enabled_ids: set) -> list:
    """Marketplace skill rows with their enabled flag, and their tokens estimated from the content's length."""
    from modules.agents.services.skill_portability import tag_list

    items = []
    for skill in all_skills:
        items.append(MarketplaceSkillOut(
            id=skill.id,
            name=skill.name,
            description=skill.description,
            category=skill.category,
            skill_version=skill.skill_version,
            tags=tag_list(skill.tags),
            estimated_tokens=(skill.content_length or 0) // 4,
            skill_source=skill.skill_source,
            is_enabled=skill.id in enabled_ids,
        ))
    return items


@router.get("/{workspace_id}/skills/available", response_model=None)
def list_available_skills(
    workspace_id: UUID,
    q: Optional[str] = Query(None, description="Search query"),
    category: Optional[str] = Query(None, description="Filter by category"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """List marketplace skills available to enable (workspace_id IS NULL, is_active=True)."""
    _assert_workspace_access(ctx, workspace_id)

    try:
        from core.models.core import Skill
        from core.models.marketplace_plugins import WorkspaceEnabledSkill

        # Get all marketplace/global skills: the columns listed, and how long each one's content is, never the content
        query = db.query(
            Skill.id, Skill.name, Skill.description, Skill.category, Skill.skill_version, Skill.tags,
            Skill.skill_source, func.length(Skill.prompt_template).label("content_length"),
        ).filter(
            Skill.workspace_id.is_(None),
            Skill.is_active == True,
        )

        if q:
            search = f"%{q}%"
            query = query.filter(
                (Skill.name.ilike(search)) | (Skill.description.ilike(search))
            )

        if category:
            query = query.filter(Skill.category == category)

        all_skills = query.order_by(Skill.name).all()

        # Check which are already enabled for this workspace
        enabled_ids = set(
            row[0] for row in
            db.query(WorkspaceEnabledSkill.skill_id)
            .filter(WorkspaceEnabledSkill.workspace_id == workspace_id)
            .all()
        )

        items = _list_available_skills_items(all_skills, enabled_ids)

        return {
            "items": [item.model_dump() for item in items],
            "total": len(items),
            "enabled_count": sum(1 for i in items if i.is_enabled),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error listing available skills for %s: %s", workspace_id, e)
        raise HTTPException(status_code=500, detail="Internal server error")


def _enable_skill_resolve_user(ctx: RequestContext) -> Optional[int]:
    """Numeric id of the enabling user, or None when the id is not an integer."""
    # Resolve user id
    enabled_by = None
    user_id_str = getattr(ctx.user, "id", None)
    if user_id_str:
        try:
            enabled_by = int(user_id_str)
        except (ValueError, TypeError):
            enabled_by = None
    return enabled_by


@router.post("/{workspace_id}/skills", status_code=201, dependencies=[Depends(require_workspace_permission("agents:update"))])
def enable_skill(
    workspace_id: UUID,
    body: EnableSkillBody,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Enable a marketplace skill for a workspace."""
    _assert_workspace_access(ctx, workspace_id)

    try:
        from core.models.core import Skill
        from core.models.marketplace_plugins import WorkspaceEnabledSkill

        # Validate skill exists, is marketplace/global, and is active
        skill = db.query(Skill).filter(
            Skill.id == body.skill_id,
            Skill.workspace_id.is_(None),
            Skill.is_active == True,
        ).first()

        if not skill:
            raise HTTPException(
                status_code=404,
                detail="Skill not found or not available in marketplace",
            )

        # Check if already enabled
        existing = db.query(WorkspaceEnabledSkill).filter(
            WorkspaceEnabledSkill.workspace_id == workspace_id,
            WorkspaceEnabledSkill.skill_id == body.skill_id,
        ).first()

        if existing:
            raise HTTPException(status_code=409, detail="Skill is already enabled for this workspace")

        # Resolve user id
        enabled_by = _enable_skill_resolve_user(ctx)

        junction = WorkspaceEnabledSkill(
            workspace_id=workspace_id,
            skill_id=body.skill_id,
            enabled_by=enabled_by,
        )
        db.add(junction)
        db.commit()

        return {
            "success": True,
            "message": f"Skill '{skill.name}' enabled for workspace",
            "skill_id": skill.id,
            "workspace_id": str(workspace_id),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error enabling skill for workspace %s: %s", workspace_id, e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/{workspace_id}/skills/{skill_id}", dependencies=[Depends(require_workspace_permission("agents:update"))])
def disable_skill(
    workspace_id: UUID,
    skill_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """Disable a skill for a workspace. Also removes agent assignments."""
    _assert_workspace_access(ctx, workspace_id)

    try:
        # The switch platform_uninstall_skill turns off too (services.workspace_skill_switch).
        from services.workspace_skill_switch import disable_skill as switch_off

        switched_off = switch_off(db, workspace_id, skill_id)
        if switched_off is None:
            raise HTTPException(status_code=404, detail="Skill is not enabled for this workspace")
        return {"success": True, "message": "Skill disabled for workspace", **switched_off}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error disabling skill %s for workspace %s: %s", skill_id, workspace_id, e)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


# ===================================================================
# Workspace Skill Editor: View / Create / Update (fork-on-edit) / Delete
# ===================================================================

def _classify_findings(findings: list) -> Dict[str, Any]:
    """Bucket scanner findings by severity and decide whether to block."""
    blocking = [f for f in findings if f.severity in _BLOCKING_SEVERITIES]
    warnings = [f for f in findings if f.severity in _WARNING_SEVERITIES]
    return {
        "blocking": blocking,
        "warnings": warnings,
        "all": findings,
    }


def _findings_to_payload(findings: list) -> List[Dict[str, Any]]:
    """Serialize StaticFinding list to the UI-facing shape."""
    return [
        {
            "type": f.type,
            "severity": f.severity,
            "line": f.line,
            "description": f.description,
            "matched_text": f.matched_text,
        }
        for f in findings
    ]


def _resolve_user_id(ctx: RequestContext, db: Session) -> Optional[int]:
    """Look up the integer users.id for the current Clerk user (or None)."""
    from core.models.core import User as UserModel
    from core.auth.clerk_person import clerk_person_query
    clerk_id = getattr(ctx.user, "id", None)
    if not clerk_id:
        return None

    # ctx.user.id may itself already be a numeric DB id depending on auth path
    try:
        return int(clerk_id)
    except (TypeError, ValueError):
        pass

    user = clerk_person_query(db, UserModel, clerk_id).first()
    if not user and getattr(ctx.user, "email", None):
        user = db.query(UserModel).filter(UserModel.email == ctx.user.email).first()
    return user.id if user else None


def _invalidate_skill_cache(skill_id: int, db: Session) -> None:
    """Clear SkillLoader caches so updated content is served immediately."""
    try:
        from modules.agents.services.skill_loader import get_skill_loader
        loader = get_skill_loader(db)
        loader.invalidate_skill(skill_id)
    except Exception:  # SkillLoader not initialized — nothing to clear
        pass


def _scan_or_raise(content: str, filename: str, acknowledge_warnings: bool) -> List[Any]:
    """
    Run the static scanner. Raises 422 with findings on critical issues, or on
    high-severity issues unless the caller has acknowledged them.
    """
    from core.services.plugin_security_scanner import quick_scan

    findings = quick_scan(content, filename=filename)
    bucketed = _classify_findings(findings)

    if bucketed["blocking"]:
        raise HTTPException(
            status_code=422,
            detail={
                "status": "blocked",
                "message": "Skill contains critical security issues. Please remove the flagged patterns and try again.",
                "findings": _findings_to_payload(findings),
            },
        )

    if bucketed["warnings"] and not acknowledge_warnings:
        raise HTTPException(
            status_code=422,
            detail={
                "status": "warnings",
                "message": "Skill contains high-severity findings. Review and resubmit with acknowledge_warnings=true to save anyway.",
                "findings": _findings_to_payload(findings),
            },
        )

    return findings


def _field_value(sent: Optional[str], in_file: Optional[str], stored: Optional[str]) -> Optional[str]:
    """The value sent, empty included (that is how a field is cleared); else the file's, else the stored one."""
    return sent if sent is not None else (in_file or stored)


def _apply_frontmatter(skill, content: str, body: Any) -> str:
    """
    Parse SKILL.md frontmatter and overlay onto the skill record.
    Body fields (description / category / tags) override frontmatter when sent, empty included.
    Returns the raw markdown body to store in prompt_template.
    """
    from modules.agents.services.skill_loader import parse_yaml_frontmatter
    from modules.agents.services.skill_portability import tag_list

    yaml_data, markdown_body = parse_yaml_frontmatter(content)
    yaml_data = yaml_data or {}

    # Frontmatter sets defaults; explicit body fields win.
    skill.description = _field_value(body.description, yaml_data.get("description"), skill.description)
    skill.category = _field_value(body.category, yaml_data.get("category"), skill.category)
    incoming_tags = body.tags if body.tags is not None else tag_list(yaml_data.get("tags"))
    if incoming_tags is not None:
        skill.tags = incoming_tags

    if yaml_data.get("version"):
        skill.skill_version = str(yaml_data["version"])

    # Persist parsed metadata for downstream consumers (skill_loader.load_skill_metadata)
    existing_metadata = skill.skill_metadata if isinstance(skill.skill_metadata, dict) else {}
    skill.skill_metadata = {**existing_metadata, **{k: v for k, v in yaml_data.items() if k != "forked_from_skill_id"}}
    # Restore lineage if it was already there
    if "forked_from_skill_id" in existing_metadata:
        skill.skill_metadata["forked_from_skill_id"] = existing_metadata["forked_from_skill_id"]

    # Store the full SKILL.md (frontmatter + body) — that's what skill_loader expects
    return content


@router.get("/{workspace_id}/skills/{skill_id}/content")
def get_workspace_skill_content(
    workspace_id: UUID,
    skill_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Return the raw SKILL.md content for a workspace skill (forked or enabled marketplace).
    Used by the editor modal to populate the textarea.
    """
    _assert_workspace_access(ctx, workspace_id)

    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill
    from modules.agents.services.skill_portability import tag_list

    skill = db.query(Skill).filter(Skill.id == skill_id, Skill.is_active == True).first()
    if not skill:
        raise HTTPException(status_code=404, detail="Skill not found")

    # Authorization: workspace can read its own skill, or any marketplace skill it has enabled.
    if skill.workspace_id is not None and skill.workspace_id != workspace_id:
        raise HTTPException(status_code=403, detail="Skill does not belong to this workspace")

    if skill.workspace_id is None:
        enabled = db.query(WorkspaceEnabledSkill).filter(
            WorkspaceEnabledSkill.workspace_id == workspace_id,
            WorkspaceEnabledSkill.skill_id == skill_id,
        ).first()
        if not enabled:
            raise HTTPException(status_code=403, detail="Skill is not enabled for this workspace")

    metadata = skill.skill_metadata if isinstance(skill.skill_metadata, dict) else {}
    return {
        "skill_id": skill.id,
        "name": skill.name,
        "description": skill.description,
        "category": skill.category,
        "tags": tag_list(skill.tags) or [],
        "skill_version": skill.skill_version,
        "lock_version": skill.lock_version or 1,
        "skill_source": skill.skill_source,
        "content": skill.prompt_template or "",
        "origin": "workspace" if skill.workspace_id is not None else "marketplace",
        "forked_from_skill_id": metadata.get("forked_from_skill_id"),
        "editable": skill.workspace_id is not None,
    }


@router.post("/{workspace_id}/skills/create", status_code=201, dependencies=[Depends(require_workspace_permission("agents:create"))])
def create_workspace_skill(
    workspace_id: UUID,
    body: CreateSkillBody,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Create a new workspace-owned skill from pasted or uploaded SKILL.md content.
    Runs the security scanner; 422 if blocked.
    """
    _assert_workspace_access(ctx, workspace_id)

    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill

    findings = _scan_or_raise(body.content, filename=f"{body.name}.md", acknowledge_warnings=body.acknowledge_warnings)

    # Reject duplicate names within the same workspace
    duplicate = db.query(Skill).filter(
        Skill.workspace_id == workspace_id,
        Skill.name == body.name,
        Skill.is_active == True,
    ).first()
    if duplicate:
        raise HTTPException(status_code=409, detail=f"A skill named '{body.name}' already exists in this workspace")

    user_id = _resolve_user_id(ctx, db)

    skill = Skill(
        name=body.name,
        description=body.description or "",
        skill_type=body.skill_type or "cognitive",
        category=body.category,
        tags=body.tags,
        prompt_template=body.content,
        skill_source="workspace-user",
        skill_version="1.0.0",
        workspace_id=workspace_id,
        is_active=True,
        created_by=str(user_id) if user_id else None,
        skill_metadata={},
    )
    _apply_frontmatter(skill, body.content, body)

    db.add(skill)
    db.flush()

    # Auto-enable for the workspace so it shows up in the listing immediately
    db.add(WorkspaceEnabledSkill(
        workspace_id=workspace_id,
        skill_id=skill.id,
        enabled_by=user_id,
    ))
    db.commit()

    logger.info("Created workspace skill '%s' (id=%d) for workspace %s", skill.name, skill.id, workspace_id)

    return {
        "success": True,
        "skill_id": skill.id,
        "name": skill.name,
        "warnings": _findings_to_payload([f for f in findings if f.severity in _WARNING_SEVERITIES]),
    }


def _update_workspace_skill_migrate(db: Session, workspace_id: UUID, target_id: int, fork_id: int) -> int:
    """Move agent_skills assignments (agents of this workspace) from the marketplace skill to the fork. Each
    keeps its priority, so the agent's skills stay in the order they were in. Answers how many moved."""
    from core.models.core import Agent, agent_skills as agent_skills_table

    workspace_agent_ids = [
        a.id for a in db.query(Agent.id).filter(Agent.workspace_id == workspace_id).all()
    ]
    if not workspace_agent_ids:
        return 0
    with changes_to(db, "agent_skills", agent_id=workspace_agent_ids, skill_id=[target_id, fork_id]):
        moved = db.execute(
            agent_skills_table.update()
            .where(and_(
                agent_skills_table.c.agent_id.in_(workspace_agent_ids),
                agent_skills_table.c.skill_id == target_id,
            ))
            .values(skill_id=fork_id)
        )
    return moved.rowcount


def _update_workspace_skill_fork(
    db: Session, workspace_id: UUID, target, body: "UpdateSkillBody", user_id, findings: list
) -> Dict[str, Any]:
    """Fork-on-edit: clone the marketplace skill into the workspace with the new content."""
    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill
    from modules.agents.services.skill_portability import tag_list

    # Fork-on-edit
    fork = Skill(
        name=target.name,
        description=target.description,
        skill_type=target.skill_type,
        category=target.category,
        tags=tag_list(target.tags),
        prompt_template=body.content,
        skill_source="workspace-fork",
        skill_version=target.skill_version,
        workspace_id=workspace_id,
        is_active=True,
        created_by=str(user_id) if user_id else None,
        skill_metadata={"forked_from_skill_id": target.id},
    )
    _apply_frontmatter(fork, body.content, body)
    db.add(fork)
    db.flush()

    # Migrate existing agent_skills assignments to the fork (within this workspace)
    migrated = _update_workspace_skill_migrate(db, workspace_id, target.id, fork.id)

    # Replace marketplace junction with fork-aware view: drop the old junction so
    # listing surfaces the fork instead. (Listing already hides marketplace skills
    # whose ids are forked_from_skill_id of a workspace skill — but dropping the
    # junction is cleaner and ensures the user can re-enable the original later.)
    db.query(WorkspaceEnabledSkill).filter(
        WorkspaceEnabledSkill.workspace_id == workspace_id,
        WorkspaceEnabledSkill.skill_id == target.id,
    ).delete()

    db.commit()
    _invalidate_skill_cache(fork.id, db)
    logger.info(
        "Forked marketplace skill %d -> workspace skill %d (name=%s, %d agent assignments migrated)",
        target.id, fork.id, fork.name, migrated,
    )
    return {
        "success": True,
        "skill_id": fork.id,
        "lock_version": int(fork.lock_version or 1),
        "forked": True,
        "forked_from_skill_id": target.id,
        "agents_migrated": migrated,
        "warnings": _findings_to_payload([f for f in findings if f.severity in _WARNING_SEVERITIES]),
    }


def _authorize_and_lock_skill(
    db: Session,
    workspace_id: UUID,
    skill_id: int,
    body: UpdateSkillBody,
    if_match: Optional[str],
):
    """Authorize access to ``skill_id`` before acquiring FOR UPDATE on workspace-owned skills."""
    from core.models.core import Skill
    from core.models.marketplace_plugins import WorkspaceEnabledSkill
    from services.optimistic_lock import assert_lock_version, first_for_update, parse_expected_version

    target = db.query(Skill).filter(Skill.id == skill_id, Skill.is_active == True).first()
    if not target:
        raise HTTPException(status_code=404, detail="Skill not found")
    if target.workspace_id is not None and target.workspace_id != workspace_id:
        raise HTTPException(status_code=403, detail="Skill does not belong to this workspace")
    if target.workspace_id is None:
        enabled = db.query(WorkspaceEnabledSkill).filter(
            WorkspaceEnabledSkill.workspace_id == workspace_id,
            WorkspaceEnabledSkill.skill_id == skill_id,
        ).first()
        if not enabled:
            raise HTTPException(status_code=403, detail="Skill is not enabled for this workspace")
        return target

    locked = first_for_update(
        db.query(Skill).filter(
            Skill.id == skill_id,
            Skill.workspace_id == workspace_id,
            Skill.is_active == True,
        )
    )
    if not locked:
        raise HTTPException(status_code=404, detail="Skill not found")
    expected_version = parse_expected_version(body.expected_version, if_match)
    assert_lock_version(
        locked.lock_version,
        expected_version,
        resource=f"Skill '{locked.name}'",
        updated_by=None,
        updated_at=locked.updated_at,
    )
    return locked


@router.patch("/{workspace_id}/skills/{skill_id}", dependencies=[Depends(require_workspace_permission("agents:update"))])
def update_workspace_skill(
    workspace_id: UUID,
    skill_id: int,
    body: UpdateSkillBody,
    if_match: Optional[str] = Header(None, alias="If-Match"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Update a workspace skill's content.

    If the target is a marketplace skill (workspace_id IS NULL), this performs
    fork-on-edit: clones the skill into the workspace, records lineage in
    skill_metadata.forked_from_skill_id, migrates any existing agent_skills
    assignments to the fork, and disables the marketplace junction.

    Returns the (possibly new) skill_id of the workspace-owned record.
    """
    _assert_workspace_access(ctx, workspace_id)
    target = _authorize_and_lock_skill(db, workspace_id, skill_id, body, if_match)

    findings = _scan_or_raise(body.content, filename=f"{target.name}.md", acknowledge_warnings=body.acknowledge_warnings)

    user_id = _resolve_user_id(ctx, db)

    if target.workspace_id is None:
        return _update_workspace_skill_fork(db, workspace_id, target, body, user_id, findings)

    # In-place update (already workspace-owned)
    target.prompt_template = body.content
    _apply_frontmatter(target, body.content, body)
    target.lock_version = int(target.lock_version or 1) + 1
    db.commit()
    _invalidate_skill_cache(target.id, db)
    logger.info("Updated workspace skill %d (name=%s)", target.id, target.name)
    return {
        "success": True,
        "skill_id": target.id,
        "lock_version": target.lock_version,
        "forked": False,
        "warnings": _findings_to_payload([f for f in findings if f.severity in _WARNING_SEVERITIES]),
    }


@router.delete("/{workspace_id}/skills/{skill_id}/owned", dependencies=[Depends(require_workspace_permission("agents:delete"))])
def delete_workspace_owned_skill(
    workspace_id: UUID,
    skill_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
):
    """
    Delete a workspace-owned skill (forked or user-created). Refuses to delete
    marketplace skills — use the existing DELETE /skills/{skill_id} (disable) for those.
    """
    _assert_workspace_access(ctx, workspace_id)

    from core.models.core import Agent, Skill, agent_skills as agent_skills_table
    from core.models.marketplace_plugins import WorkspaceEnabledSkill
    from sqlalchemy import and_, delete

    skill = db.query(Skill).filter(Skill.id == skill_id).first()
    if not skill:
        raise HTTPException(status_code=404, detail="Skill not found")
    if skill.workspace_id != workspace_id:
        raise HTTPException(status_code=403, detail="Skill is not workspace-owned")

    # Drop agent assignments first (FK)
    workspace_agent_ids = [
        a.id for a in db.query(Agent.id).filter(Agent.workspace_id == workspace_id).all()
    ]
    if workspace_agent_ids:
        db.execute(delete(agent_skills_table).where(
            and_(
                agent_skills_table.c.agent_id.in_(workspace_agent_ids),
                agent_skills_table.c.skill_id == skill_id,
            )
        ))

    # Drop junction (auto-enabled on create)
    db.query(WorkspaceEnabledSkill).filter(
        WorkspaceEnabledSkill.workspace_id == workspace_id,
        WorkspaceEnabledSkill.skill_id == skill_id,
    ).delete()

    name = skill.name
    db.delete(skill)
    db.commit()
    _invalidate_skill_cache(skill_id, db)

    logger.info("Deleted workspace-owned skill %d (name=%s) for workspace %s", skill_id, name, workspace_id)
    return {"success": True, "skill_id": skill_id}
