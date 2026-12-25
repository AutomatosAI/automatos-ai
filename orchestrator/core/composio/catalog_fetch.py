"""Composio's paged REST lists, read whole or not at all.

The catalogue sync removes the stored actions Composio no longer lists, so a list
that stops half way must never pass for the whole of it: a page that cannot be read
raises :class:`CatalogFetchError`, and the sync job ends ``failed`` with the stored
catalogue as it was. A busy or briefly broken Composio is asked again first.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Iterator

import requests

from core.composio.key_rejection import raise_if_key_rejected

logger = logging.getLogger(__name__)

# Seconds before the second and the third try of one page.
RETRY_DELAYS_SECONDS = (1.0, 5.0)
# Answers worth another try: too many requests, and Composio's own failures.
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
# A list longer than this is a cursor that never ends.
MAX_PAGES = 1000


class CatalogFetchError(RuntimeError):
    """One of Composio's lists could not be read to its end."""


def fetch_pages(
    url: str, api_key: str, *, listing: str, page_size: int, timeout: float, max_pages: int = MAX_PAGES,
) -> Iterator[Dict[str, Any]]:
    """Each page of one Composio list, following its cursor to the end.

    ``listing`` names the list in the log and the error. A rejected API key raises
    ``ComposioAuthError``; a page that still fails after the retries, and a list with
    more pages than ``max_pages``, raise :class:`CatalogFetchError`.
    """
    cursor = None
    for number in range(1, max_pages + 1):
        params = {"limit": page_size, **({"cursor": cursor} if cursor else {})}
        page = _read_page(url, api_key, params, label=f"{listing}, page {number}", timeout=timeout)
        yield page
        cursor = page.get("next_cursor") or page.get("nextCursor")
        if not cursor:
            return
    raise CatalogFetchError(f"Composio's list of {listing} did not end after {max_pages} pages")


def _read_page(url: str, api_key: str, params: Dict[str, Any], *, label: str, timeout: float) -> Dict[str, Any]:
    """One page, asked for again when Composio is busy, failing or out of reach."""
    reason = ""
    for delay in (0.0, *RETRY_DELAYS_SECONDS):
        if delay:
            logger.warning("Composio's list of %s failed (%s); trying again in %ss", label, reason, delay)
            time.sleep(delay)
        try:
            response = requests.get(url, headers={"x-api-key": api_key}, params=params, timeout=timeout)
            raise_if_key_rejected(response.status_code)
            if response.status_code == 200:
                return response.json() or {}
        except (requests.RequestException, ValueError) as exc:  # ValueError: a body that is not JSON
            reason = type(exc).__name__
            continue
        reason = f"HTTP {response.status_code}"
        if response.status_code not in RETRY_STATUS_CODES:
            break
    raise CatalogFetchError(f"Composio's list of {label} could not be read: {reason}")
