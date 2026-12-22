"""Slack's side of "Add to Slack" (PRD-314 §4.2, §4.5): the authorise address, the exchange and the revoke.

The three settings are the shared app's (``SLACK_CLIENT_ID``, ``SLACK_CLIENT_SECRET``,
``SLACK_SIGNING_SECRET``); without all three the button is not shown and nothing here runs.

Slack's answer to the exchange is checked before anything is saved: a bot token for one Slack team, the
app and team ids, and every scope asked for. What fails is a ``SlackConnectError`` whose message is for the
person; Slack's own error code goes to the log, the code and the token never do.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping
from urllib.parse import urlencode

import httpx

from config import config

logger = logging.getLogger(__name__)

AUTHORIZE_URL = "https://slack.com/oauth/v2/authorize"
EXCHANGE_URL = "https://slack.com/api/oauth.v2.access"
REVOKE_URL = "https://slack.com/api/auth.revoke"
#: Mentions and direct messages, their files, and sending. Never whole channels (PRD-314 D2).
SCOPES = ("app_mentions:read", "chat:write", "im:history", "files:read")
#: The web page Slack returns to; the same path is in the app manifest (docs/runbooks/slack-app.md).
CALLBACK_PATH = "/tools/slack/callback"

_TIMEOUT_SECONDS = 10.0
_TEAM_ID = re.compile(r"^T[A-Z0-9]{2,62}$")
_APP_ID = re.compile(r"^A[A-Z0-9]{2,62}$")
_USER_ID = re.compile(r"^[UW][A-Z0-9]{2,62}$")
_LOGGED_CODE = re.compile(r"[^a-z0-9_]")
# auth.revoke's answers that mean the token already does nothing.
_ALREADY_REVOKED = frozenset({"token_revoked", "invalid_auth", "account_inactive", "token_expired"})
_CODE_REFUSED = frozenset({"invalid_code", "code_expired", "code_already_used"})

NOT_SET_UP = "Add to Slack is not set up on this install."
NEEDS_HTTPS = "Slack only returns to an https address. Set FRONTEND_URL to this install's https address."
UNREACHABLE = "Slack could not be reached. Try again in a moment."
CODE_REFUSED = "Slack did not accept this sign-in. Press Add to Slack to start again."
REFUSED = "Slack refused the connection. Ask whoever runs this install to check its Slack app settings."
UNEXPECTED = "Slack's answer was not what Automatos expects, so nothing was saved. Try again."
WHOLE_ORG = "Install Automatos in one Slack workspace, not in a whole Slack organisation."
MISSING_SCOPES = "Slack did not give Automatos everything it needs to answer, so nothing was saved. Try again."


class SlackConnectError(RuntimeError):
    """The connection could not be made. The message is for the person and holds no secret."""


@dataclass(frozen=True)
class SlackInstall:
    """A checked answer of ``oauth.v2.access``. The token is kept out of the repr."""

    team_id: str
    team_name: str
    app_id: str
    bot_user_id: str
    installer_id: str  # the person who pressed Allow; empty when Slack does not name them
    token: str = field(repr=False)


def is_configured() -> bool:
    """Whether the shared app's three settings are all set."""
    return bool(config.SLACK_CLIENT_ID and config.SLACK_CLIENT_SECRET and config.SLACK_SIGNING_SECRET)


def redirect_uri() -> str:
    """The exact address Slack returns to, from ``FRONTEND_URL``."""
    return str(config.FRONTEND_URL or "").strip().rstrip("/") + CALLBACK_PATH


def require_ready() -> None:
    """``SlackConnectError`` when this install cannot send a person to Slack."""
    if not is_configured():
        raise SlackConnectError(NOT_SET_UP)
    if not redirect_uri().startswith("https://"):
        raise SlackConnectError(NEEDS_HTTPS)


def authorize_url(state: str) -> str:
    """Slack's page where the person picks a Slack workspace and presses Allow."""
    query = {"client_id": config.SLACK_CLIENT_ID, "scope": ",".join(SCOPES), "redirect_uri": redirect_uri(),
             "state": state}
    return f"{AUTHORIZE_URL}?{urlencode(query)}"


def _json_object(response: httpx.Response) -> Dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _logged(code: Any) -> str:
    """Slack's error code as a log line may carry it: its own alphabet, and short."""
    return _LOGGED_CODE.sub("", str(code or "none"))[:64]


async def exchange_code(code: str) -> SlackInstall:
    """Exchanges the one-time ``code`` for the bot's token and checks the answer."""
    require_ready()
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            response = await client.post(
                EXCHANGE_URL, data={"code": code, "redirect_uri": redirect_uri()},
                auth=(config.SLACK_CLIENT_ID, config.SLACK_CLIENT_SECRET),
            )
    except httpx.HTTPError as exc:
        logger.warning("[slack-app] the code exchange did not reach Slack (%s)", type(exc).__name__)
        raise SlackConnectError(UNREACHABLE) from None
    if response.status_code != 200:
        logger.warning("[slack-app] the code exchange answered HTTP %s", response.status_code)
        raise SlackConnectError(UNREACHABLE)
    return install_from(_json_object(response))


def _text(value: Any, key: str) -> str:
    found = value.get(key) if isinstance(value, Mapping) else None
    return found.strip() if isinstance(found, str) else ""


def install_from(data: Mapping[str, Any]) -> SlackInstall:
    """The install a successful answer describes; ``SlackConnectError`` for any other."""
    if data.get("ok") is not True:
        error = _logged(data.get("error"))
        logger.warning("[slack-app] Slack refused the code exchange: %s", error)
        raise SlackConnectError(CODE_REFUSED if error in _CODE_REFUSED else REFUSED)
    if data.get("is_enterprise_install"):
        raise SlackConnectError(WHOLE_ORG)
    missing = set(SCOPES) - {scope.strip() for scope in _text(data, "scope").split(",")}
    if missing:
        logger.warning("[slack-app] the install lacks scopes: %s", ", ".join(sorted(missing)))
        raise SlackConnectError(MISSING_SCOPES)
    return _checked_install(data)


def _checked_install(data: Mapping[str, Any]) -> SlackInstall:
    team = data.get("team")
    installer = _text(data.get("authed_user"), "id")
    install = SlackInstall(
        team_id=_text(team, "id"), team_name=_text(team, "name"), app_id=_text(data, "app_id"),
        bot_user_id=_text(data, "bot_user_id"), installer_id=installer if _USER_ID.match(installer) else "",
        token=_text(data, "access_token"),
    )
    shaped = (_TEAM_ID.match(install.team_id), _APP_ID.match(install.app_id), _USER_ID.match(install.bot_user_id))
    # A token that expires would need refreshing, which the app's manifest turns off.
    rotates = bool(data.get("refresh_token") or data.get("expires_in"))
    if not all(shaped) or not install.token or data.get("token_type") != "bot" or rotates:
        logger.warning("[slack-app] the code exchange's answer failed its checks (rotating token: %s)", rotates)
        raise SlackConnectError(UNEXPECTED)
    return install


async def revoke(token: str) -> bool:
    """Asks Slack to revoke ``token``. True when it no longer works; False when Slack could not say so."""
    if not token:
        return False
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            response = await client.post(REVOKE_URL, headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError as exc:
        logger.warning("[slack-app] the revoke did not reach Slack (%s)", type(exc).__name__)
        return False
    data = _json_object(response)
    if data.get("ok") is True and data.get("revoked") is True:
        return True
    error = _logged(data.get("error"))
    if error in _ALREADY_REVOKED:
        return True
    logger.warning("[slack-app] Slack did not revoke the token (HTTP %s, %s)", response.status_code, error)
    return False


__all__ = [
    "CALLBACK_PATH", "SCOPES", "SlackConnectError", "SlackInstall", "authorize_url", "exchange_code", "install_from",
    "is_configured", "redirect_uri", "require_ready", "revoke",
]
