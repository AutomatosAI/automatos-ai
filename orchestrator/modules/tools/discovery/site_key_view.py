"""PRD-299 Wave 4 (widgets): what a server key holding ``widgets:read`` reads of the workspace's Sites.

A Site is a storefront the chat widget runs on (``core.models.sites``). ``platform_list_sites``,
``platform_get_site`` and the Site writes answer each Site as ``services.sites.public_site_dict`` gives it (never
its secrets), with ``is_default`` marking the Site the widget is served from. On a server key's turn each Site
is read through ``SITE_FIELDS``, an allowlist: its id, type, store id, name, status, capabilities, times and
``is_default``. Its ``settings`` are narrowed to the widget's documented blocks (``settings_as_a_key_reads_them``):

- the visitor blocks the browser receives as stored (``api.widgets.config.STORED_PUBLIC_WIDGET_CONFIG_KEYS``),
  but the callback block (``widget_key_view.CALLBACK``): where a visitor's callback goes, a webhook address or a
  chat's id, is the owner's, as ``platform_get_widget_config`` withholds it;
- the AI notice's stored line (``ai_disclosure``'s ``line``) alone;
- no other settings key.

A failure the handler did not word reads as ``SITES_UNREAD``. Every other turn reads each Site, settings whole,
as the route gives any member. Pure: new dicts, built from the answer given.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Mapping

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

SITE_FIELDS = ("id", "type", "external_id", "display_name", "status", "capabilities", "created_at", "updated_at",
               "is_default")
SETTINGS = "settings"
SITE, SITES = "site", "sites"
# The handlers' own refusals of a read (handlers_sites), which every turn reads as they are.
SITE_NOT_FOUND = "Site not found"
SITE_ID_NOT_A_UUID = "site_id must be a Site's id, as platform_list_sites gives it."
READ_SENTENCES = frozenset({SITE_NOT_FOUND, SITE_ID_NOT_A_UUID})
SITES_UNREAD = "The workspace's Sites could not be read just now. Try again later."


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def widget_blocks() -> tuple:
    """The stored widget blocks a key reads: the browser's stored keys but the callback."""
    from api.widgets.config import STORED_PUBLIC_WIDGET_CONFIG_KEYS
    from modules.tools.discovery.widget_key_view import CALLBACK

    return tuple(key for key in STORED_PUBLIC_WIDGET_CONFIG_KEYS if key != CALLBACK)


def settings_as_a_key_reads_them(settings: Any) -> Dict[str, Any]:
    """A Site's settings as a server key reads them (see the module), in a new dict."""
    from modules.policy.ai_disclosure import LINE_FIELD, SETTINGS_KEY

    if not isinstance(settings, Mapping):
        return {}
    seen = {key: settings[key] for key in widget_blocks() if key in settings}
    notice = settings.get(SETTINGS_KEY)
    line = notice.get(LINE_FIELD) if isinstance(notice, Mapping) else None
    return {**seen, SETTINGS_KEY: {LINE_FIELD: line}} if isinstance(line, str) else seen


def site_as_a_key_reads_it(site: Mapping[str, Any]) -> Dict[str, Any]:
    """One Site as a server key reads it: ``SITE_FIELDS`` and its narrowed settings, in a new dict."""
    seen = {field: site.get(field) for field in SITE_FIELDS}
    return {**seen, SETTINGS: settings_as_a_key_reads_them(site.get(SETTINGS))}


def answer_as_a_key_reads(answer: Mapping[str, Any], worded: FrozenSet[str] = READ_SENTENCES) -> Dict[str, Any]:
    """A Site action's answer as a server key reads it: each Site (``site`` or ``sites``) through
    ``site_as_a_key_reads_it``; a failure in a sentence of ``worded`` as it is, any other as ``SITES_UNREAD``."""
    if not answer.get("success"):
        return dict(answer) if answer.get("error") in worded else {"success": False, "error": SITES_UNREAD}
    seen = dict(answer)
    if isinstance(answer.get(SITE), Mapping):
        seen[SITE] = site_as_a_key_reads_it(answer[SITE])
    if isinstance(answer.get(SITES), list):
        seen[SITES] = [site_as_a_key_reads_it(site) for site in answer[SITES] if isinstance(site, Mapping)]
    return seen


def read_as_a_key_reads_it(handler: Handler) -> Handler:
    """Wrap a Site read: on a server key's turn its answer as ``answer_as_a_key_reads`` gives it; every other
    turn's answer as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        answer = await handler(db, workspace_id, params)
        if not _server_key_turn() or not isinstance(answer, Mapping):
            return answer
        return answer_as_a_key_reads(answer)
    return wrapped


__all__ = ["READ_SENTENCES", "SITES_UNREAD", "SITE_FIELDS", "SITE_ID_NOT_A_UUID", "SITE_NOT_FOUND", "answer_as_a_key_reads", "read_as_a_key_reads_it",
           "settings_as_a_key_reads_them", "site_as_a_key_reads_it", "widget_blocks"]
