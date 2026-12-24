"""Test pressed on a GitHub App that was marked expired: ask GitHub again and say what it answers.

The mark is set when GitHub refuses a token, and while it is there the workspace's GitHub
browsing, cloning and pull request merging skip the App. The refusal may since have been put
right (an installation unsuspended, a key replaced in the vault), so the stored one is not repeated.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Mapping

import httpx

from core.credentials.drivers.github_app import (
    ACCEPTED_AGAIN_MESSAGE,
    GitHubAppError,
    GitHubAppRevokedError,
    check_installation,
)
from core.models.credentials import CredentialTestResponse

logger = logging.getLogger(__name__)


async def recheck_github_app(fields: Mapping[str, Any], *, source_kind: str) -> CredentialTestResponse:
    """``not_tested`` (so usable again) when GitHub accepts the App; otherwise still ``expired``, with why."""
    accepted, message = False, ACCEPTED_AGAIN_MESSAGE
    try:
        await check_installation(fields)
        accepted = True
    except GitHubAppRevokedError as exc:
        message = str(exc)
    except GitHubAppError as exc:
        message = f"Still marked as expired: {exc}"
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("GitHub App recheck got no usable answer: %s", type(exc).__name__)
        message = "Still marked as expired: GitHub could not be reached. Try again."
    return CredentialTestResponse(
        success=accepted,
        status="not_tested" if accepted else "expired",
        message=message,
        details={"source_kind": source_kind, "sign_in_tested": accepted},
        tested_at=datetime.utcnow(),
    )
