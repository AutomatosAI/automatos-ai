"""PRD-299 wave 4: what a server key's ``platform_save_mission_as_playbook`` may do, under ``playbooks:write``.

Saving a Mission as a Playbook makes a Playbook and runs nothing, sets no timer and deletes nothing, so a key's
call does not wait for a person (as ``platform_create_playbook`` does not). On a server key's turn:

- **It also needs ``missions:read``** (``NEEDS_MISSIONS_READ``): the Playbook's steps are the Mission's step texts,
  so saving one gives the key those words to read back.
- **The Mission is named by its id**; by its card's number or its title only for a key that also holds
  ``tasks:read`` (a card is the board's), as a key's Mission read takes them (``handlers_mission_playbook``).
- **What it sends is bounded** as a key's Playbook is (``playbook_key_fields``): the name at most
  ``KEY_NAME_CHARS``, at most ``KEY_MOST_TAGS`` tags of at most ``KEY_TAG_CHARS`` each, the description at most the
  route's 2,000 characters, and each step's prompt at most ``KEY_PROMPT_CHARS`` (``prompt_limit``), or nothing is
  saved.
- **The Playbook is the key's** (W1): its ``created_by`` is the key's ``sdk:<key id>`` and no person is recorded
  (``maker``), as ``playbook_key_writes`` records ``platform_create_playbook``.
- Its run settings are the service's fixed ones, never the caller's: the action takes none.

Every other turn: the Playbook is recorded as made for the person the call is made for (``_driving_user_id``,
which the executor injects), and no bound but the route's applies.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Optional

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

NEEDS_MISSIONS_READ = ("A key saves a Mission as a Playbook only when it also holds missions:read: the Playbook's "
                       "steps are the Mission's own words. Nothing was saved.")
DESCRIPTION_CHARS = 2_000  # the route's own limit (api/missions.py SaveAsRoutineRequest)
MADE_BY_THE_PLATFORM = "platform"  # who platform_create_playbook records as a Playbook's maker off a key's turn
DRIVING_USER = "_driving_user_id"


def the_keys_mark() -> Optional[str]:
    """The key a server key's turn is made by (``sdk:<key id>``); None on every other turn."""
    from core.security.surface import server_key_principal, server_key_turn

    return server_key_principal() if server_key_turn() else None


def maker(params: Dict[str, Any]) -> Dict[str, Any]:
    """Who the new Playbook records as its maker: the key and no person on a key's turn; otherwise the platform
    and the person the call is made for."""
    key = the_keys_mark()
    if key is not None:
        return {"created_by": key, "created_by_user_id": None}
    person = params.get(DRIVING_USER)
    is_person = isinstance(person, int) and not isinstance(person, bool)
    return {"created_by": MADE_BY_THE_PLATFORM, "created_by_user_id": person if is_person else None}


def prompt_limit() -> Optional[int]:
    """The longest step prompt a key's Playbook may hold; None on every other turn."""
    from modules.tools.discovery.playbook_key_fields import KEY_PROMPT_CHARS

    return KEY_PROMPT_CHARS if the_keys_mark() is not None else None


def refusal(params: Dict[str, Any]) -> Optional[str]:
    """Why a key's call is refused before anything is read (see the module); None when it may go on."""
    from core.auth.scopes import MISSIONS_READ
    from core.security.surface import key_reads
    from modules.tools.discovery.playbook_key_fields import TOO_LONG, bounds_problem

    if not key_reads(MISSIONS_READ):
        return NEEDS_MISSIONS_READ
    description = params.get("description")
    if isinstance(description, str) and len(description) > DESCRIPTION_CHARS:
        return TOO_LONG.format(field="description", limit=DESCRIPTION_CHARS)
    return bounds_problem({field: params.get(field) for field in ("name", "tags")})


def a_keys_save(handler: Handler) -> Handler:
    """Wrap the handler: on a server key's turn ``refusal`` first; every other turn is the handler's."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        given = dict(params or {})
        if the_keys_mark() is not None:
            said = refusal(given)
            if said:
                return {"success": False, "error": said}
        return await handler(db, workspace_id, given)
    return wrapped


__all__ = ["DESCRIPTION_CHARS", "NEEDS_MISSIONS_READ", "a_keys_save", "maker", "prompt_limit", "refusal",
           "the_keys_mark"]
