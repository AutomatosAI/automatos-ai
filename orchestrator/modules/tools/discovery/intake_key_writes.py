"""PRD-299 Wave 3 (onboarding): what a server key holding ``onboarding:write`` asks for through
``platform_scan_business_site``.

A scan maps a business's site through an outside crawler (Firecrawl, on the install's own account, so each scan
spends its credits), then a background pipeline reads the picked pages into the workspace's documents and
Knowledge Graph. On a server key's turn every scan waits for a person (``WAITS_FOR_A_PERSON``), and nobody is
asked about one this rule refuses (``key_rule``, run by ``key_pre_ask`` before the ask, and again by the handler
on the run after the yes, as the world may have changed):

- the call names a well-formed public host name: the domain, normalised as the wizard normalises it
  (``api.wizard._normalize_domain``), is letters, digits and hyphens in dot-separated labels ending in a name
  (``HOST_NAME``): no address written as numbers, no port, no path, no name without a dot such as ``localhost``;
- that host passes the address rule ``platform_web_fetch`` passes (``core.security.web_access``: not on the
  server's denylist, and no address it resolves to in a local, private, link-local or metadata range);
- the install can scan at all: with no crawler set up a key's scan is refused, as nothing could run.

On the run after the yes, the pipeline the scan starts is the workspace's own later work: ``api.wizard`` starts it
inside ``core.security.surface.as_the_workspaces_own``. A scan that does not start reads one fixed sentence
(``intake_key_view.SCAN_NOT_STARTED``). The card a person decides on names the site (``card_targets``).

Every other turn is unchanged: the rule and the card's name speak on a server key's turn only.
"""
from __future__ import annotations

import functools
import logging
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

Handler = Callable[..., Awaitable[Dict[str, Any]]]

SCAN = "platform_scan_business_site"
DOMAIN = "domain"
# A public host name: dot-separated labels of letters, digits and inner hyphens, ending in a name (or an
# internationalised one, xn--), at most 253 characters.
HOST_NAME = re.compile(
    r"(?=.{1,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:[a-z]{2,63}|xn--[a-z0-9-]{1,59})")
ADDRESS_PURPOSE = "fetch"  # the purpose platform_web_fetch resolves its addresses under
DOMAIN_REQUIRED = "Name the business's site: domain, a host name such as example.com."
NOT_A_HOST_NAME = ("The domain must be a public host name such as example.com: no address written as numbers, "
                   "no port and no path.")
ADDRESS_REFUSED = ("That site is not one this install scans: its name is refused here or leads to a local or "
                   "private address. Nothing was asked.")
NO_CRAWLER = "This install cannot scan a site: no crawler is set up. Nothing was asked."
RULE_UNREAD = "The scan could not be checked just now, so nothing was asked. Try again later."
SITE_NOUN = "business site"
SITE_CALLED = "business site, to be crawled and read into the workspace's knowledge"


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _on_a_keys_turn() -> bool:
    """The turn is a server key's (PRD-299)."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def host_named(domain: Any) -> Optional[str]:
    """The host ``domain`` names, normalised as the wizard normalises it, when it is a well-formed public host
    name; None otherwise."""
    if not isinstance(domain, str):
        return None
    from api.wizard import _normalize_domain

    host = _normalize_domain(domain)
    return host if HOST_NAME.fullmatch(host) else None


async def _refusal(params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Why the scan ``params`` ask for is refused for a key, or None (see the module)."""
    from config import config
    from core.security.web_access import resolve_outbound_async

    domain = params.get(DOMAIN)
    if not isinstance(domain, str) or not domain.strip():
        return _failed(DOMAIN_REQUIRED)
    host = host_named(domain)
    if host is None:
        return _failed(NOT_A_HOST_NAME)
    if not config.FIRECRAWL_API_KEY:
        return _failed(NO_CRAWLER)
    target = await resolve_outbound_async(f"https://{host}", purpose=ADDRESS_PURPOSE, enforce_switch=False)
    return None if target.ok else _failed(ADDRESS_REFUSED)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """PRD-299 Wave 3: the rule a key's scan meets before anyone is asked, and again before it runs. None when the
    call may go on; otherwise its refusal, in a plain sentence. Reads no record; fails closed."""
    if action != SCAN:
        return _failed(RULE_UNREAD)
    try:
        return await _refusal(params)
    except Exception:
        logger.exception("[intake-key-rule] the scan's rule could not be read for workspace %s", workspace_id)
        return _failed(RULE_UNREAD)


def card_targets(action: str, params: Any) -> List[Any]:
    """On a server key's turn, what the card for a key's scan names: the site, as its host name. Empty on every
    other turn, for any other action, and for a call that names no host name."""
    if action != SCAN or not _on_a_keys_turn() or not isinstance(params, dict):
        return []
    from modules.tools.execution.subject_targets import NAME_CHARS, Target

    host = host_named(params.get(DOMAIN))
    return [Target(DOMAIN, host, SITE_NOUN, host[:NAME_CHARS], SITE_CALLED)] if host else []


def held_to_the_keys_rule(handler: Handler) -> Handler:
    """Wrap ``handler`` (the scan) so that, on a server key's turn, the call meets ``key_rule`` again before it
    runs and its answer is read by ``intake_key_view.scan_answer_as_a_key_reads_it``. Any other turn runs the
    handler as it is."""
    from modules.tools.discovery.intake_key_view import scan_answer_as_a_key_reads_it

    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        if not _on_a_keys_turn():
            return await handler(db, workspace_id, params)
        refusal = await key_rule(db, workspace_id, SCAN, params)
        if refusal is not None:
            return refusal
        return scan_answer_as_a_key_reads_it(await handler(db, workspace_id, params))
    return wrapped


__all__ = ["ADDRESS_REFUSED", "DOMAIN_REQUIRED", "NOT_A_HOST_NAME", "NO_CRAWLER", "RULE_UNREAD", "card_targets",
           "held_to_the_keys_rule", "host_named", "key_rule"]
