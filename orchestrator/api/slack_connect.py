"""Add to Slack: start and callback (PRD-314 §4.2).

* ``POST /api/channels/slack/oauth/start``: Slack's authorise address, with a single-use state.
* ``POST /api/channels/slack/oauth/callback``: the ``code`` and ``state`` the web page Slack returned to was
  given; exchanges the code and saves the connection.

Both take a signed-in person who may manage the workspace and signed in recently (step-up); a server key is
refused first. Step-up is checked before the callback's body is used, so a person asked to confirm it is
them comes back with the same code and state. The bot token is never answered, logged or put in an error.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from api.dashboards_common import committing_work, refuse_key_credential
from channels.slack_app import oauth
from channels.slack_app.audit import record_connect
from channels.slack_app.connections import SavedConnection, SlackTeamTaken, save_connection
from channels.slack_app.state import SlackStateError, consume_state, issue_state
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import resolve_user_pk
from core.auth.server_key_gate import SDK_KEY_AUTH_TYPE
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/channels/slack/oauth", tags=["channels"])

SERVER_KEY_REFUSED = "A server key cannot connect Slack. Sign in and use Add to Slack in Settings, Channels."
NO_PERSON = "Sign in to connect Slack."


def refuse_server_key(ctx: RequestContext = Depends(get_request_context_hybrid)) -> RequestContext:
    """403 with a sentence for a request made with any key: no person is behind it."""
    if ctx.auth_type in (SDK_KEY_AUTH_TYPE, "api_key"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SERVER_KEY_REFUSED)
    return ctx


GATES = [
    Depends(refuse_key_credential(SERVER_KEY_REFUSED)),  # read from the credential, before anyone is signed in
    Depends(refuse_server_key),
    Depends(require_workspace_permission("workspace:manage")),
    Depends(require_step_up(config.STEP_UP_MAX_AGE_MINUTES)),
]


class SlackCallback(BaseModel):
    """What Slack gave the web page it returned to."""

    code: str = Field(..., min_length=1, max_length=2000)
    state: str = Field(..., min_length=8, max_length=500)


def person_of(ctx: RequestContext) -> str:
    """The signed-in person a state is bound to; 401 when the request has none."""
    user = getattr(ctx, "user", None)
    person = str(getattr(user, "id", None) or getattr(user, "email", None) or "").strip()
    if not person:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=NO_PERSON)
    return person


@router.post("/start", dependencies=GATES)
def start_slack_connect(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, str]:
    """The Slack page to send the person to."""
    person = person_of(ctx)
    try:
        oauth.require_ready()
    except oauth.SlackConnectError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    return {"authorize_url": oauth.authorize_url(issue_state(db, ctx.workspace_id, person))}


def _save(db: Session, ctx: RequestContext, install: oauth.SlackInstall) -> SavedConnection:
    """Saves the connection and its audit record."""
    user_pk = resolve_user_pk(db, ctx)
    saved = save_connection(db, ctx.workspace_id, install, user_pk)
    record_connect(db, ctx.workspace_id, user_pk, saved.channel_id, team_id=saved.team_id,
                   reconnected=saved.reconnected)
    return saved


@router.post("/callback", dependencies=GATES)
async def finish_slack_connect(
    payload: SlackCallback,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Uses up the state, exchanges the code, checks Slack's answer and saves the connection."""
    person = person_of(ctx)
    work = committing_work(db)
    try:
        await work(consume_state, payload.state, ctx.workspace_id, person)
        install = await oauth.exchange_code(payload.code)
        saved = await work(_save, ctx, install)
    except SlackStateError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    except SlackTeamTaken as exc:
        logger.info("[slack-app] workspace %s asked for a Slack team already connected", ctx.workspace_id)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None
    except oauth.SlackConnectError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    return {"id": saved.channel_id, "platform": "slack", "status": "active", "team": saved.team_name,
            "reconnected": saved.reconnected}
