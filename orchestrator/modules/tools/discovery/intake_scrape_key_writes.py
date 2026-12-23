"""PRD-299 Wave 4 (onboarding): what ``platform_scrape_intake_pages`` reads of a business site, on every turn and on
a server key's.

The action reads chosen pages of a site an intake scan has already mapped: each is crawled through the install's
outside crawler (Firecrawl, on the install's own account, so each page spends its credits), read into the
workspace's documents and Knowledge Graph and turned into the business profile, in the background.

On every turn the pages are held to the scan's map (``pages_refusal``): a profile of the workspace whose map found
pages and whose pages are not being read already (a second read would start a second pipeline over the same
profile, spending the crawler's credits twice); at least one page and at most the install's pages-per-scan limit (``FIRECRAWL_MAX_PAGES_PER_SCAN``); each a
text of at most ``PAGE_MAX_CHARS`` characters, named once, that the map found. With no crawler set up nothing is
read.

On a server key's turn every call waits for a person (``WAITS_FOR_A_PERSON``), and nobody is asked about one
``key_rule`` refuses (run by ``key_pre_ask`` before the ask, and again by the handler on the run after the yes):
the rule above, and each page an https address on the profile's own site (its host, with any ``www.``, is the
profile's domain), and that site passes the address rule a key's scan passes (``intake_key_writes.host_named``
and ``core.security.web_access``). The pipeline the read starts is the workspace's own later work
(``modules.intake.wizard_steps.start_selected_scrape``). A read that does not start reads
``intake_key_view.SCAN_NOT_STARTED``. The card a person decides on names the site, how many pages and the first
``PAGES_NAMED`` of them (``card_targets``).
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Dict[str, Any]]]
Targets = Tuple[List[Any], List[Any]]

SCRAPE = "platform_scrape_intake_pages"
PROFILE_ID, PAGES = "profile_id", "pages"
PAGE_MAX_CHARS = 2_048
PAGES_NAMED = 20
PAGE_SHOWN = 120  # characters of a page's address on the card
HTTPS = "https"
WWW = "www."

PROFILE_NOT_FOUND = "intake profile not found"  # handlers_intake's own words
NO_MAP = ("This profile's site has not been mapped yet, so there are no pages to choose from: scan it first with "
          "platform_scan_business_site. Nothing was read.")
PAGES_REQUIRED = "Name at least one page from the scan's map in pages. Nothing was read."
TOO_MANY = "Name at most {most} pages: this install reads that many in one go. Nothing was read."
NOT_A_PAGE = f"Each page is a page address of at most {PAGE_MAX_CHARS:,} characters. Nothing was read."
NAMED_TWICE = "A page is named more than once. Name each page once. Nothing was read."
OFF_THE_MAP = ("A page is not one the scan's map found for this profile. Name pages from the map (its addresses "
               "as the scan found them). Nothing was read.")
OFF_THE_SITE = "A server key reads only https pages of the profile's own site. Nothing was asked."
NO_CRAWLER = "This install cannot read a site's pages: no crawler is set up. Nothing was read."
STILL_SCRAPING = ("This profile's pages are still being read, so no second read was started. Follow it with "
                  "platform_get_intake_status. Nothing was read.")
RULE_UNREAD = "The pages could not be checked just now, so nothing was asked. Try again later."
SITE_NOUN = "business site"
SITE_CALLED = "business site, its chosen pages to be crawled and read into the workspace's knowledge"
PAGES_CALLED = "{count} pages: {pages}"
MORE_PAGES = " and {count} more"


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _on_a_keys_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _pages_shape_refused(pages: Any) -> Optional[str]:
    from config import config

    if not isinstance(pages, list) or not pages:
        return PAGES_REQUIRED
    if len(pages) > config.FIRECRAWL_MAX_PAGES_PER_SCAN:
        return TOO_MANY.format(most=config.FIRECRAWL_MAX_PAGES_PER_SCAN)
    if not all(isinstance(page, str) and 0 < len(page) <= PAGE_MAX_CHARS for page in pages):
        return NOT_A_PAGE
    return NAMED_TWICE if len(set(pages)) != len(pages) else None


def pages_refusal(profile: Any, pages: Any) -> Optional[str]:
    """Why reading ``pages`` of ``profile`` is refused on any turn, or None (see the module)."""
    from config import config
    from modules.intake.wizard_steps import SCRAPING

    if profile is None:
        return PROFILE_NOT_FOUND
    if profile.status == SCRAPING:
        return STILL_SCRAPING
    mapped = profile.raw_map_urls if isinstance(profile.raw_map_urls, list) else []
    if not mapped:
        return NO_MAP
    refused = _pages_shape_refused(pages)
    if refused:
        return refused
    if not set(pages) <= {page for page in mapped if isinstance(page, str)}:
        return OFF_THE_MAP
    return None if config.FIRECRAWL_API_KEY else NO_CRAWLER


def _on_the_site(page: str, host: str) -> bool:
    """``page`` is an https address whose host, with any ``www.``, is ``host``."""
    parsed = urlparse(page)
    try:
        port = parsed.port
    except ValueError:  # a port that is not a number names no page of the site
        return False
    named = (parsed.hostname or "").lower().removeprefix(WWW)
    return parsed.scheme == HTTPS and named == host and port is None


async def _refusal(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Optional[str]:
    """Why a key's read is refused (see the module), or None."""
    from core.security.web_access import resolve_outbound_async
    from modules.intake.wizard_steps import find_profile
    from modules.tools.discovery.intake_key_writes import ADDRESS_PURPOSE, ADDRESS_REFUSED, host_named

    profile = await run_in_threadpool(find_profile, db, params.get(PROFILE_ID), workspace_id)
    pages = params.get(PAGES)
    refused = pages_refusal(profile, pages)
    if refused:
        return refused
    host = host_named(profile.domain)
    if host is None:
        return ADDRESS_REFUSED
    if not all(_on_the_site(page, host) for page in pages):
        return OFF_THE_SITE
    target = await resolve_outbound_async(f"https://{host}", purpose=ADDRESS_PURPOSE, enforce_switch=False)
    return None if target.ok else ADDRESS_REFUSED


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's read meets before anyone is asked, and again before it runs: None when it may go on,
    otherwise its refusal in a plain sentence. Fails closed."""
    if action != SCRAPE:
        return _failed(RULE_UNREAD)
    try:
        said = await _refusal(db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; fails closed with a plain sentence
        logger.exception("[intake-scrape-key-rule] the pages could not be checked for workspace %s", workspace_id)
        said = RULE_UNREAD
    return _failed(said) if said else None


def _pages_called(pages: List[str]) -> str:
    shown = [page if len(page) <= PAGE_SHOWN else f"{page[:PAGE_SHOWN]}…" for page in pages[:PAGES_NAMED]]
    extra = len(pages) - PAGES_NAMED
    return PAGES_CALLED.format(count=len(pages), pages=", ".join(shown)) + (
        MORE_PAGES.format(count=extra) if extra > 0 else "")


def card_targets(db: Any, workspace_id: Any, params: Any, action: Optional[str]) -> Targets:
    """``(found, missing)`` the card of a key's read names: the site by its host name, and the pages (how many,
    the first ``PAGES_NAMED``). Empty on every other turn and for every other action."""
    if action != SCRAPE or not _on_a_keys_turn() or not isinstance(params, dict):
        return [], []
    from modules.intake.wizard_steps import find_profile
    from modules.tools.discovery.intake_key_writes import host_named
    from modules.tools.execution.subject_targets import NAME_CHARS, Target

    profile = find_profile(db, params.get(PROFILE_ID), workspace_id)
    host = host_named(profile.domain) if profile is not None else None
    pages = params.get(PAGES)
    if host is None or not isinstance(pages, list):
        return [], [Target(PROFILE_ID, params.get(PROFILE_ID), SITE_NOUN, why=PROFILE_NOT_FOUND)]
    listed = [str(page) for page in pages]
    return [Target(PROFILE_ID, host, SITE_NOUN, host[:NAME_CHARS], SITE_CALLED),
            Target(PAGES, len(listed), PAGES, label=_pages_called(listed))], []


def held_to_the_keys_rule(handler: Handler) -> Handler:
    """Wrap the read's handler: on a server key's turn the call meets ``key_rule`` again before it runs, and a
    read that does not start reads ``SCAN_NOT_STARTED``. Any other turn runs the handler as it is."""
    from modules.tools.discovery.intake_key_view import scan_answer_as_a_key_reads_it

    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if not _on_a_keys_turn():
            return await handler(db, workspace_id, params)
        refusal = await key_rule(db, workspace_id, SCRAPE, dict(params or {}))
        if refusal is not None:
            return refusal
        return scan_answer_as_a_key_reads_it(await handler(db, workspace_id, params))
    return wrapped


__all__ = ["NAMED_TWICE", "NOT_A_PAGE", "NO_CRAWLER", "NO_MAP", "OFF_THE_MAP", "OFF_THE_SITE", "PAGES_REQUIRED",
           "PAGE_MAX_CHARS", "PROFILE_NOT_FOUND", "RULE_UNREAD", "STILL_SCRAPING", "TOO_MANY", "card_targets", "held_to_the_keys_rule",
           "key_rule", "pages_refusal"]
