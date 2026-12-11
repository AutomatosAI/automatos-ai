"""Design Canvas API routes (IDEA-040 / EXP-008 spike).

Exposes:
- ``GET /api/design-canvas/brand-md`` — live workspace Brand Kit v2 rendered as ``DESIGN.md``
- ``POST /api/design-canvas/chat`` — governed chat turn that controls the interactive canvas
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from modules.documents.brand_system import brand_kit_view
from services.design_canvas_service import brand_kit_to_design_md, run_design_canvas_turn

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/design-canvas", tags=["design-canvas"])


class CanvasHistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class DesignCanvasChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    current_code: str = Field(..., max_length=200_000)
    file_path: str = Field(default="App.jsx", min_length=1, max_length=120)
    pinned_anchor: Optional[Dict[str, Any]] = None
    tweaks: Optional[Dict[str, Any]] = None
    brand_md: Optional[str] = Field(default=None, max_length=16_000)
    history: List[CanvasHistoryTurn] = Field(default_factory=list, max_length=16)


class DesignCanvasChatResponse(BaseModel):
    reply: str
    code: str
    file_path: str
    changed: bool
    used_llm: bool
    model: Optional[str] = None
    note: Optional[str] = None


class DesignCanvasBrandMdResponse(BaseModel):
    brand_md: str
    workspace_name: str
    has_brand_kit: bool


@router.get("/brand-md", response_model=DesignCanvasBrandMdResponse)
async def get_design_canvas_brand_md(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> DesignCanvasBrandMdResponse:
    """Return the active workspace's Brand Kit v2 formatted as Google DESIGN.md."""
    workspace_name = getattr(ctx, "workspace_name", None) or "Automatos Workspace"
    kit: Optional[Dict[str, Any]] = None
    try:
        kit = brand_kit_view(db, ctx.workspace_id)
    except Exception:
        logger.debug("[design-canvas] Brand kit unavailable for workspace %s", ctx.workspace_id, exc_info=True)
    has_kit = bool(kit and isinstance(kit, dict) and (kit.get("palette") or kit.get("font_family")))
    return DesignCanvasBrandMdResponse(
        brand_md=brand_kit_to_design_md(kit, workspace_name=workspace_name),
        workspace_name=workspace_name,
        has_brand_kit=has_kit,
    )


@router.post("/chat", response_model=DesignCanvasChatResponse)
async def chat_design_canvas(
    payload: DesignCanvasChatRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> DesignCanvasChatResponse:
    """Run one governed chat turn to create or edit the active canvas prototype."""
    brand_md = payload.brand_md
    if not brand_md:
        try:
            kit = brand_kit_view(db, ctx.workspace_id)
            brand_md = brand_kit_to_design_md(kit, workspace_name="Automatos Workspace")
        except Exception:
            brand_md = None

    result = await run_design_canvas_turn(
        workspace_id=ctx.workspace_id,
        message=payload.message,
        current_code=payload.current_code,
        file_path=payload.file_path,
        pinned_anchor=payload.pinned_anchor,
        tweaks=payload.tweaks,
        brand_md=brand_md,
        history=[{"role": h.role, "content": h.content} for h in payload.history],
    )
    return DesignCanvasChatResponse(**result)
