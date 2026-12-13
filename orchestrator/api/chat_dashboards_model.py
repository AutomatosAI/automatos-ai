"""PRD-300: a chat turn sent from the Dashboards page answers on the workspace's model for dashboards.

The setting is one of Auto's (Settings > Auto, ``services.dashboards_model_setting``): a provider and a model, or
nothing ("Same as Auto"). ``POST /api/chat`` reads it here (``api.chat_dispatch.on_the_dashboards_model``), while
the request's own session is open, and the turn carries the model it names (``TurnLane.dashboards_model``) to
``consumers.chatbot.spoken_model.TurnAgents``, which moves the turn onto it through ``runtime_on``, held to Auto's
seat, keeping Auto's thinking level.

The turn names the model for dashboards when ALL hold:

* dashboards are switched on (``DASHBOARDS_ENABLED``): with them off there is no Dashboards page to send from;
* Auto answers it: the request chose no agent (``agentId``);
* the turn's sanitised page context says the Dashboards page (``DASHBOARDS_PAGE``, its key in the page manifest);
* the person driving it may change dashboards: a workspace owner or admin (``workspace:manage``, the permission
  the dashboards routes are changed with). The page key comes from the client, so it alone never moves a turn onto
  a model that costs more; a server key never may;
* a model for dashboards is stored for the workspace.

Then, in ``TurnAgents``, a lean request's model and a spoken turn's model keep their precedence; and a model that
cannot be used (its policy, no row on the model server, no key, the workspace's own key) leaves the turn on Auto's
model, said once at info. Nothing here changes the factory or Auto's row.
"""
from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.orm import Session

from api.dashboards_common import MANAGE
from config import config
from consumers.chatbot.lean_request import TurnModel
from core.auth.workspace_permission import workspace_permission_granted
from core.models.workspaces import Workspace
from services.dashboards_model_setting import turn_model_of
from services.page_context import page_key_of

# The Dashboards page's key in the page manifest (orchestrator/contracts/page-manifest.json).
DASHBOARDS_PAGE = "dashboards"


def dashboards_turn_model(db: Session, ctx: Any, request: Any, page_context: Any) -> Optional[TurnModel]:
    """The model for dashboards this turn answers on, or None when the turn stays on Auto's (see the module)."""
    if not config.DASHBOARDS_ENABLED or getattr(request, "agentId", None):
        return None
    if page_key_of(page_context) != DASHBOARDS_PAGE:
        return None
    if not workspace_permission_granted(db, ctx, MANAGE):
        return None
    workspace = db.query(Workspace).get(ctx.workspace_id)
    return turn_model_of(workspace.settings) if workspace is not None else None


__all__ = ["DASHBOARDS_PAGE", "dashboards_turn_model"]
