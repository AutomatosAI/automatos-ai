"""
System Settings API
==================

FastAPI routes for managing system-wide configuration settings.
Replaces .env file with database-backed settings management.
"""

from fastapi import APIRouter, Depends, HTTPException, status, Request
from fastapi.exceptions import RequestValidationError
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging
import uuid
import json

from core.database.database import get_db
from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission
from core.llm import auto_model_sync
from core.llm.model_policy_install import DisallowedModelError, enforce_system_setting_write
from core.models.system_settings import (
    SystemSetting, SystemSettingResponse, SystemSettingUpdate, 
    SystemSettingCreate, SystemSettingsByCategory, SystemSettingsStats,
    SettingCategory
)
from pydantic import BaseModel
from services.mobile.edition_change import RESERVED_SETTING_CATEGORIES

class BulkUpdateItem(BaseModel):
    """Single item in bulk update request"""
    id: int
    value: str



logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/system-settings", tags=["system-settings"])


def _require_admin(ctx: RequestContext) -> None:
    """Require admin role for mutations; allow API key auth (service-to-service)."""
    if ctx.auth_type == "api_key":
        return
    if ctx.user and getattr(ctx.user, "system_role", "user") in ("admin", "super_admin"):
        return
    raise HTTPException(status_code=403, detail="Admin access required")


# Categories only the install itself writes (PRD-277 US-601: what it last started as). This API never
# lists, reads, changes, deletes or resets one; a row in one is answered as a setting that does not exist.
RESERVED_CATEGORIES = RESERVED_SETTING_CATEGORIES
SETTING_NOT_FOUND = "Setting not found"
RESERVED_CATEGORY_MESSAGE = "Settings in this category are written by the install itself."


def _settings(db: Session):
    """The settings this API shows and changes: every category but the reserved ones."""
    return db.query(SystemSetting).filter(SystemSetting.category.notin_(RESERVED_CATEGORIES))


def _setting(db: Session, setting_id: int) -> SystemSetting:
    """One setting this API may act on, by id; 404 when there is none (or it is the install's own)."""
    setting = _settings(db).filter(SystemSetting.id == setting_id).first()
    if not setting:
        raise HTTPException(status_code=404, detail=SETTING_NOT_FOUND)
    return setting


def _enforce_setting_policy(
    category: str,
    key: str,
    value: Optional[str],
    *,
    operation: str = "write",
) -> None:
    """Single PRD-284 write chokepoint: raise HTTP 422 on install-policy violation."""
    try:
        enforce_system_setting_write(category, key, value, operation=operation)
    except DisallowedModelError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# The Auto restamp on a change of the platform default (core/llm/auto_model_sync):
# the keys it watches, and what the admin is told when the move fails.
ORCHESTRATOR_ROUTE_KEYS = auto_model_sync.ORCHESTRATOR_ROUTE_KEYS
RESTAMP_UNDONE = auto_model_sync.RESTAMP_UNDONE
RESTAMP_FAILED = auto_model_sync.RESTAMP_FAILED

Changed = auto_model_sync.Changed  # (setting, its value before)


def _moves_auto_default(setting: SystemSetting, old_value: Optional[str]) -> bool:
    """Did this update change the provider or model of the platform's default Auto model?"""
    return auto_model_sync.changes_platform_default(setting.category, setting.key, old_value, setting.value)


def _restamp_auto_models(db: Session, changed: Changed) -> Dict[str, Any]:
    """Move the Auto rows still on the platform default to the one just saved, in
    this request (auto_model_sync.restamp_after_settings_change). If the move fails,
    the saved settings in ``changed`` are put back and the admin gets a 500 saying so."""
    try:
        return auto_model_sync.restamp_after_settings_change(db, changed)
    except auto_model_sync.AutoRestampError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/", response_model=List[SystemSettingResponse])
def list_system_settings(
    category: Optional[str] = None,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """List all system settings, optionally filtered by category"""
    _require_admin(ctx)
    try:
        query = _settings(db)
        if category:
            query = query.filter(SystemSetting.category == category)

        settings = query.order_by(SystemSetting.category, SystemSetting.key).all()
        return settings
    except Exception as e:
        logger.error(f"Failed to list system settings: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/categories", response_model=List[str])
def list_setting_categories(db: Session = Depends(get_db), ctx: RequestContext = Depends(get_request_context_hybrid)):
    """List all available setting categories"""
    _require_admin(ctx)
    try:
        categories = db.query(SystemSetting.category).filter(
            SystemSetting.category.notin_(RESERVED_CATEGORIES)).distinct().all()
        return [cat[0] for cat in categories]
    except Exception as e:
        logger.error(f"Failed to list categories: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/by-category", response_model=List[SystemSettingsByCategory])
def get_settings_by_category(db: Session = Depends(get_db), ctx: RequestContext = Depends(get_request_context_hybrid)):
    """Get all settings grouped by category"""
    _require_admin(ctx)
    try:
        settings = _settings(db).order_by(SystemSetting.category, SystemSetting.key).all()

        # Group by category
        categories = {}
        for setting in settings:
            if setting.category not in categories:
                categories[setting.category] = []
            categories[setting.category].append(setting)
        
        result = []
        for category, category_settings in categories.items():
            result.append(SystemSettingsByCategory(
                category=category,
                settings=category_settings,
                total_count=len(category_settings)
            ))
        
        return result
    except Exception as e:
        logger.error(f"Failed to get settings by category: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/stats", response_model=SystemSettingsStats)
def get_settings_stats(db: Session = Depends(get_db), ctx: RequestContext = Depends(get_request_context_hybrid)):
    """Get system settings statistics"""
    _require_admin(ctx)
    try:
        total_settings = _settings(db).count()

        # Count by category
        categories = {}
        category_counts = db.query(
            SystemSetting.category,
            func.count(SystemSetting.id)
        ).filter(SystemSetting.category.notin_(RESERVED_CATEGORIES)).group_by(SystemSetting.category).all()

        for category, count in category_counts:
            categories[category] = count

        sensitive_settings = _settings(db).filter(SystemSetting.is_sensitive == True).count()
        required_settings = _settings(db).filter(SystemSetting.is_required == True).count()
        
        return SystemSettingsStats(
            total_settings=total_settings,
            categories=categories,
            sensitive_settings=sensitive_settings,
            required_settings=required_settings
        )
    except Exception as e:
        logger.error(f"Failed to get settings stats: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/{setting_id}", response_model=SystemSettingResponse)
def get_system_setting(
    setting_id: int,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """Get a specific system setting"""
    _require_admin(ctx)
    try:
        return _setting(db, setting_id)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get system setting {setting_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.put("/{setting_id}", response_model=SystemSettingResponse, dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def update_system_setting(
    setting_id: int,
    update_data: SystemSettingUpdate,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """Update a system setting. A plain ``def`` (AGENTS.md: no sync session on the
    event loop): FastAPI runs it, and the Auto restamp it may trigger, in its threadpool."""
    _require_admin(ctx)

    try:
        setting = _setting(db, setting_id)
        _enforce_setting_policy(setting.category, setting.key, update_data.value)
        old_value = setting.value
        setting.value = update_data.value
        if update_data.description is not None:
            setting.description = update_data.description
        
        db.commit()
        if _moves_auto_default(setting, old_value):
            _restamp_auto_models(db, [(setting, old_value)])
        db.refresh(setting)

        _val = "****" if setting.is_sensitive else setting.value
        logger.info(f"Updated system setting {setting.key} = {_val}")
        return setting
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to update system setting {setting_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/", response_model=SystemSettingResponse, dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def create_system_setting(
    setting_data: SystemSettingCreate,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """Create a new system setting"""
    _require_admin(ctx)

    try:
        if setting_data.category in RESERVED_CATEGORIES:
            raise HTTPException(status_code=400, detail=RESERVED_CATEGORY_MESSAGE)
        _enforce_setting_policy(setting_data.category, setting_data.key, setting_data.value)
        # Check if setting already exists
        existing = db.query(SystemSetting).filter(
            SystemSetting.category == setting_data.category,
            SystemSetting.key == setting_data.key
        ).first()
        
        if existing:
            raise HTTPException(
                status_code=400, 
                detail=f"Setting {setting_data.category}.{setting_data.key} already exists"
            )
        
        setting = SystemSetting(**setting_data.dict())
        db.add(setting)
        db.commit()
        db.refresh(setting)
        
        logger.info(f"Created system setting {setting.category}.{setting.key}")
        return setting
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create system setting: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/{setting_id}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def delete_system_setting(
    setting_id: int,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """Delete a system setting"""
    _require_admin(ctx)

    try:
        setting = _setting(db, setting_id)
        _enforce_setting_policy(setting.category, setting.key, setting.value, operation="delete")
        # Don't allow deletion of required settings
        if setting.is_required:
            raise HTTPException(
                status_code=400, 
                detail="Cannot delete required setting"
            )
        
        db.delete(setting)
        db.commit()
        
        logger.info(f"Deleted system setting {setting.category}.{setting.key}")
        return {"message": "Setting deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete system setting {setting_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


def _resolve_and_validate_bulk_updates(
    db: Session,
    updates: List[BulkUpdateItem],
) -> List[tuple[Optional[SystemSetting], BulkUpdateItem]]:
    """Resolve every bulk-update target and enforce install policy atomically before mutation."""
    resolved = [(_settings(db).filter(SystemSetting.id == item.id).first(), item) for item in updates]
    for setting, item in resolved:
        if setting is not None:
            _enforce_setting_policy(setting.category, setting.key, item.value)
    return resolved


def _apply_bulk_updates(
    resolved_updates: List[tuple[Optional[SystemSetting], BulkUpdateItem]],
) -> tuple[List[SystemSetting], Changed, bool]:
    """Mutate resolved settings in memory and return ``(updated, changed, moves_auto_default)``."""
    updated_settings: List[SystemSetting] = []
    changed: Changed = []
    moves_auto_default = False
    for setting, update in resolved_updates:
        if setting is None:
            logger.warning("Setting %s not found", update.id)
            continue
        old_value, new_value = setting.value, update.value
        setting.value = new_value
        setting.updated_at = datetime.utcnow()
        updated_settings.append(setting)
        changed.append((setting, old_value))
        moves_auto_default = moves_auto_default or _moves_auto_default(setting, old_value)
        _old = "****" if setting.is_sensitive else old_value
        _new = "****" if setting.is_sensitive else new_value
        logger.info("Updated setting %s.%s: '%s' -> '%s'", setting.category, setting.key, _old, _new)
    return updated_settings, changed, moves_auto_default


@router.post("/bulk-update", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def bulk_update_settings(
    request: Request,
    updates: List[BulkUpdateItem] = None,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """Bulk update multiple settings (a plain ``def``, as update_system_setting)."""
    _require_admin(ctx)

    try:
        if updates is None:
            raise HTTPException(status_code=422, detail="No updates provided")

        logger.info(f"Received bulk update request with {len(updates)} items")
        resolved_updates = _resolve_and_validate_bulk_updates(db, updates)
        updated_settings, changed, moves_auto_default = _apply_bulk_updates(resolved_updates)
        updated_count = len(updated_settings)

        if updated_count > 0:
            db.commit()
            for setting in updated_settings:
                db.refresh(setting)
            logger.info(f"Bulk updated {updated_count} system settings")
        else:
            logger.info("No settings were updated (all values unchanged)")

        response: Dict[str, Any] = {"message": f"Updated {updated_count} settings successfully"}
        if moves_auto_default:
            response["auto_models"] = _restamp_auto_models(db, changed)
        return response
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to bulk update settings: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/reset-to-defaults", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def reset_settings_to_defaults(
    category: Optional[str] = None,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """Reset settings to their default values. A reset that moves the platform
    default for Auto restamps the Auto rows on it, as an update does (a plain
    ``def``, as update_system_setting)."""
    _require_admin(ctx)

    try:
        query = _settings(db)
        if category:
            query = query.filter(SystemSetting.category == category)
        settings = query.filter(SystemSetting.default_value.isnot(None)).all()
        for setting in settings:
            _enforce_setting_policy(setting.category, setting.key, setting.default_value)

        changed: Changed = [(setting, setting.value) for setting in settings]
        for setting in settings:
            setting.value = setting.default_value
        db.commit()

        logger.info(f"Reset {len(settings)} settings to defaults")
        response: Dict[str, Any] = {"message": f"Reset {len(settings)} settings to default values"}
        if any(_moves_auto_default(setting, old_value) for setting, old_value in changed):
            response["auto_models"] = _restamp_auto_models(db, changed)
        return response
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to reset settings to defaults: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
