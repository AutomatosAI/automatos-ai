"""PRD-299 wave 4 (modules): what a server key holding ``modules:read`` reads of the Modules screen's rows.

``platform_list_modules`` and ``platform_get_module`` give each module's row as ``services/module_host/rows.
module_row`` builds it for a viewer who does not manage the workspace, on every turn: so no row carries the module's
key (its id and prefix) or ``newer_defaults`` (the workspace's agents' prompts and steps), whoever asks. On a
server key's turn the viewer holds no role (``KEYS_VIEWER``), so ``visible`` is false, and besides:

- ``contact`` is null: the install's ``MODULES_CONTACT`` may be a person's email (R3);
- an open install request reads ``{"open": true}``: its ticket's id and board number only for a key that also
  holds ``tasks:read``, as for every card number (``OPEN_REQUEST``).

A read that fails reads ``MODULES_UNREAD``, never the failure's own text. Every other turn reads the rows as built.
Pure: new dicts, built from the ones given.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

OPEN_REQUEST = {"open": True}
MODULES_UNREAD = "The modules could not be read just now. Try again later."
UNKNOWN_MODULE = "This install does not know that module."  # api/modules.py's own sentence for an unknown id
NOT_A_MODULE_ID = "module_id must be a module's id, <namespace>.<slug>; it was {said!r}."


def row_as_a_key_reads(row: Mapping[str, Any], reads_tasks: bool) -> Dict[str, Any]:
    """A module's row as a server key reads it (see the module), in a new dict."""
    request = row.get("install_request")
    shown_request = request if (request is None or reads_tasks) else dict(OPEN_REQUEST)
    return {**row, "key": None, "newer_defaults": [], "contact": None, "install_request": shown_request}


__all__ = ["MODULES_UNREAD", "NOT_A_MODULE_ID", "OPEN_REQUEST", "UNKNOWN_MODULE", "row_as_a_key_reads"]
