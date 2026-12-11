"""PRD-299 wave 4 (marketplace): what ``platform_get_marketplace_plugin``, ``platform_list_marketplace_categories``
and ``platform_list_marketplace_updates`` take, and what a server key holding ``marketplace:read`` reads of them.

Every turn: a plugin is named by exactly one of ``plugin_id`` (a well-formed id) or ``plugin_slug`` (text of at
most ``MAX_SLUG`` characters), and only an approved, active plugin is read; ``include_content`` is true or false;
a categories call names its ``kind``.

On a server key's turn:

- a plugin is read without ``source_url`` (the address it was fetched from) and ``original_author`` (a person's
  name, R3);
- a plugin's files are given only for a plugin the key's own workspace switched on, and each file's text sits
  inside the platform's mark for outside text (``modules.tools.untrusted_output``): a plugin's author wrote it;
- an update's installed copy is named only with the scope that reads its kind: an agent copy's name with
  ``agents:read`` (R2), a Playbook copy's with ``playbooks:read``; otherwise the copy is listed by its id and
  version.

Pure: each function returns a new value. Every other turn reads each answer as the handler gives it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from modules.tools.discovery.catalogue_key_lookups import well_formed_id

GET_PLUGIN = "platform_get_marketplace_plugin"
PLUGIN_ID, PLUGIN_SLUG, INCLUDE_CONTENT = "plugin_id", "plugin_slug", "include_content"
MAX_SLUG = 100
KINDS = ("plugins", "widgets")
HIDDEN_PLUGIN_FIELDS = ("source_url", "original_author")
PLUGIN_SOURCE = "marketplace_plugin"
NAME_READ_BY = {"agent": "agents:read", "playbook": "playbooks:read"}

NAME_ONE_PLUGIN = "Provide plugin_id or plugin_slug, not both: platform_browse_marketplace_plugins gives each."
BAD_PLUGIN_ID = "plugin_id is a plugin's id (a UUID), as platform_browse_marketplace_plugins gives it."
BAD_SLUG = "plugin_slug is text of at most 100 characters."
NOT_TRUE_OR_FALSE = "include_content is true or false."
PLUGIN_NOT_FOUND = ("No approved, active Marketplace plugin has that plugin_id or plugin_slug. "
                    "platform_browse_marketplace_plugins lists them.")
FILES_NOT_SWITCHED_ON = ("A plugin's files are given to a server key only once the workspace has switched the plugin "
                         "on.")
FILES_UNREAD = "The plugin's files could not be read."
PLUGIN_UNREAD = "The Marketplace's plugins could not be read just now. Try again later."
UNKNOWN_KIND = "kind is 'plugins' or 'widgets'."
CATEGORIES_UNREAD = "The Marketplace's categories could not be read just now. Try again later."
UPDATES_UNREAD = "This workspace's Automatos Cloud updates could not be read just now. Try again later."


def plugin_refusal(params: Mapping[str, Any]) -> Optional[str]:
    """Why a plugin call is refused before any query; None when it may run."""
    plugin_id, slug = params.get(PLUGIN_ID), params.get(PLUGIN_SLUG)
    if (plugin_id is None) == (slug is None):
        return NAME_ONE_PLUGIN
    if plugin_id is not None and (not isinstance(plugin_id, str) or well_formed_id(plugin_id) is None):
        return BAD_PLUGIN_ID
    if slug is not None and (not isinstance(slug, str) or not slug or len(slug) > MAX_SLUG):
        return BAD_SLUG
    content = params.get(INCLUDE_CONTENT)
    return None if content is None or isinstance(content, bool) else NOT_TRUE_OR_FALSE


def kind_refusal(params: Mapping[str, Any]) -> Optional[str]:
    """Why a categories call is refused; None for a kind the action reads."""
    return None if params.get("kind") in KINDS else UNKNOWN_KIND


def plugin_as_a_key_reads(plugin: Mapping[str, Any]) -> Dict[str, Any]:
    """A plugin's detail without what a key does not read (module docstring), in a new dict."""
    return {key: value for key, value in plugin.items() if key not in HIDDEN_PLUGIN_FIELDS}


def files_as_a_key_reads(files: Mapping[str, str]) -> Dict[str, str]:
    """Each file's text inside the mark for outside text, by its path."""
    from modules.tools.untrusted_output import fence_external_tool_output

    return {path: fence_external_tool_output(text, source=PLUGIN_SOURCE, tool_name=GET_PLUGIN)
            for path, text in files.items()}


def _copy_as_a_key_reads(kind: str, copy: Mapping[str, Any]) -> Dict[str, Any]:
    from core.security.surface import key_reads

    scope = NAME_READ_BY.get(kind)
    if scope is not None and key_reads(scope):
        return dict(copy)
    return {key: value for key, value in copy.items() if key != "name"}


def updates_as_a_key_reads(updates: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Each update with its installed copies named only as the key's scopes read them (module docstring)."""
    return [{**update, "installed": [_copy_as_a_key_reads(str(update.get("kind")), copy)
                                     for copy in update.get("installed") or []]}
            for update in updates]


__all__ = ["BAD_PLUGIN_ID", "BAD_SLUG", "CATEGORIES_UNREAD", "FILES_NOT_SWITCHED_ON", "FILES_UNREAD", "GET_PLUGIN",
           "HIDDEN_PLUGIN_FIELDS", "KINDS", "MAX_SLUG", "NAME_ONE_PLUGIN", "NOT_TRUE_OR_FALSE", "PLUGIN_NOT_FOUND",
           "PLUGIN_SOURCE", "PLUGIN_UNREAD", "UNKNOWN_KIND", "UPDATES_UNREAD", "files_as_a_key_reads",
           "kind_refusal", "plugin_as_a_key_reads", "plugin_refusal", "updates_as_a_key_reads"]
