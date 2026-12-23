"""PRD-299 Wave 4 (playbooks): what a server key holding ``marketplace:write`` installs from the Marketplace and
submits to it, as Playbooks, and what the person asked about it is shown.

- ``platform_install_marketplace_playbook`` waits for a person, as every Marketplace install of a key's does
  (D21): it adds a Playbook whose steps and settings come from elsewhere, and the Marketplace agents its steps
  name. Its rule for a key (``key_rule``): ``playbook_id`` is a whole number naming an approved Marketplace
  Playbook, else ``LISTING_NOT_FOUND`` and nobody is asked; an Automatos Cloud listing is refused with
  ``FROM_THE_CLOUD`` (a person installs it in Studio, where its disclosure card shows). The card names the
  listing by its stored name and id, gives its step count, says the agents its steps name are installed with
  it, and says whether it has a timer or a trigger, which the install never copies.
- ``platform_submit_marketplace_playbook`` asks for confirmation on every turn (the registry's): once approved,
  every workspace can install the Playbook's steps and prompts. Its rule for a key: the key also holds
  ``playbooks:read`` (it submits only a Playbook it reads); ``icon`` is refused by name (an address every
  browsing workspace would load: the listing keeps the Playbook's own); ``category`` is at most 100
  characters; ``playbook_id`` names one of the workspace's own Playbooks that is not a system one, else
  'Playbook not found'; a name the Marketplace already holds is refused in the route's words. The card names
  the Playbook, its step count, and that once approved any workspace can install its steps and prompts.

The rule runs before anybody is asked (``modules.tools.execution.key_pre_ask``, through ``RULE_HOMES``), again
on the granted run, and once more in the handler's wrapper (``a_keys_call``). Every other turn runs each handler
as before.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.marketplace_key_writes import COULD_NOT_CHECK, FROM_THE_CLOUD, as_sent

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Targets = Tuple[List[Any], List[Any]]

INSTALL_PLAYBOOK = "platform_install_marketplace_playbook"
SUBMIT_PLAYBOOK = "platform_submit_marketplace_playbook"
PLAYBOOK_ID, ICON, CATEGORY = "playbook_id", "icon", "category"
PLAYBOOKS_READ = "playbooks:read"
CATEGORY_CHARS = 100
SHOWN = 80  # characters of a name on the card (subject_targets.NAME_CHARS)

LISTING_NOT_FOUND = ("No approved Marketplace Playbook has that playbook_id. "
                     "platform_browse_marketplace_playbooks lists the Playbooks a key may install.")
PLAYBOOK_NOT_FOUND = "Playbook not found"
READS_IT_TOO = ("A key submits only a Playbook it can read, so it needs playbooks:read as well as "
                "marketplace:write. Nothing was asked or sent.")
NO_ICON = ("A key does not set a Marketplace listing's icon: every workspace that browses the Marketplace would "
           "load it. Leave icon out; the listing keeps the Playbook's own.")
CATEGORY_TOO_LONG = "category is a text of at most 100 characters."
LISTING, PLAYBOOK = "Marketplace Playbook", "Playbook"
STEPS = "{count} steps"
AGENTS_COME_WITH_IT = "the Marketplace agents its steps name are installed with it"
HAS_A_TRIGGER = "its timer or trigger is not copied: the installed Playbook starts with none"
NO_TRIGGER = "it has no timer or trigger"
SHARED = "once approved, any workspace can install its steps and prompts"


def _refused(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence}


def listing_named(db: Any, said: Any) -> Optional[Any]:
    """The approved Marketplace Playbook ``said`` names by its whole-number id, or None."""
    from modules.tools.discovery.playbook_run_key_rules import playbook_number
    from services.playbook_marketplace import approved_listing

    number = playbook_number(said)
    return approved_listing(db, number) if number is not None else None


def own_playbook(db: Any, workspace_id: Any, said: Any) -> Optional[Any]:
    """The workspace's own Playbook ``said`` names, when it is not a system one; else None."""
    from modules.tools.discovery.playbook_run_key_rules import the_playbook

    playbook = the_playbook(db, workspace_id, said)
    return playbook if playbook is not None and not playbook.is_system else None


def from_the_cloud(db: Any, params: Mapping[str, Any]) -> bool:
    """Whether the listing the call names is an Automatos Cloud item."""
    from services.marketplace_bundles.chat_disclosure import cloud_target

    return cloud_target(db, INSTALL_PLAYBOOK, params) is not None


def _install_refusal(db: Any, sent: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if listing_named(db, sent.get(PLAYBOOK_ID)) is None:
        return _refused(LISTING_NOT_FOUND)
    return _refused(FROM_THE_CLOUD) if from_the_cloud(db, sent) else None


def category_problem(category: Any) -> Optional[str]:
    """Why ``category`` is refused (not a text of at most 100 characters), or None (also for none given)."""
    if category is None:
        return None
    return None if isinstance(category, str) and len(category) <= CATEGORY_CHARS else CATEGORY_TOO_LONG


def _submit_refusal(db: Any, workspace_id: Any, sent: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    from core.security.surface import key_reads
    from services.playbook_marketplace import NAME_TAKEN, name_taken

    if not key_reads(PLAYBOOKS_READ):
        return _refused(READS_IT_TOO)
    if ICON in sent:
        return {**_refused(NO_ICON), "refused_field": ICON}
    problem = category_problem(sent.get(CATEGORY))
    if problem:
        return _refused(problem)
    playbook = own_playbook(db, workspace_id, sent.get(PLAYBOOK_ID))
    if playbook is None:
        return _refused(PLAYBOOK_NOT_FOUND)
    return _refused(NAME_TAKEN.format(name=playbook.name)) if name_taken(db, playbook.name) else None


def rule(db: Any, workspace_id: Any, action: str, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a key's call does not run (see the module); None when it may. Any other action is refused."""
    sent = as_sent(params)
    if action == INSTALL_PLAYBOOK:
        return _install_refusal(db, sent)
    if action == SUBMIT_PLAYBOOK:
        return _submit_refusal(db, workspace_id, sent)
    return _refused(COULD_NOT_CHECK)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``rule`` before anybody is asked. Fails closed: an error is logged and refuses."""
    try:
        return await run_in_threadpool(rule, db, workspace_id, action, params)
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[playbook-marketplace] could not check a server key's %s; refused", action)
        return _refused(COULD_NOT_CHECK)


def a_keys_call(action: str) -> Callable[[Handler], Handler]:
    """Wrap ``action``'s handler: on a server key's turn ``rule`` runs once more first; any other turn as before."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            from core.security.surface import server_key_turn

            if not server_key_turn():
                return await handler(db, workspace_id, params)
            refusal = await key_rule(db, workspace_id, action, params or {})
            if refusal is not None:
                logger.info("[playbook-marketplace] a server key's %s refused: %s", action, refusal["error"])
                return refusal
            return await handler(db, workspace_id, as_sent(params or {}))
        return wrapped
    return wrap


# --------------------------------------------------------------------------- the card a key's call raises


def _target(param: str, ident: Any, noun: str, name: Optional[str] = None, label: Optional[str] = None,
            why: Optional[str] = None) -> Any:
    from modules.tools.execution.subject_targets import Target

    return Target(param, ident, noun, str(name)[:SHOWN] if name is not None else None, label, why)


def _step_count(playbook: Any) -> int:
    return len(playbook.steps) if isinstance(playbook.steps, list) else 0


def install_card(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                 missing: List[Any]) -> Targets:
    """The listing in place of the workspace Playbook its ``playbook_id`` would otherwise be looked up as."""
    found = [target for target in found if target.param != PLAYBOOK_ID]
    missing = [target for target in missing if target.param != PLAYBOOK_ID]
    said = params.get(PLAYBOOK_ID)
    listing = listing_named(db, said)
    if listing is None:
        return found, [*missing, _target(PLAYBOOK_ID, said, LISTING, why=LISTING_NOT_FOUND)]
    count = _step_count(listing)
    trigger = HAS_A_TRIGGER if listing.schedule_config else NO_TRIGGER
    return [*found, _target(PLAYBOOK_ID, listing.id, LISTING, listing.name),
            _target("steps", count, "steps", label=STEPS.format(count=count)),
            _target("agents", None, "agents", label=AGENTS_COME_WITH_IT),
            _target("trigger", None, "trigger", label=trigger)], missing


def submit_card(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                missing: List[Any]) -> Targets:
    """The Playbook by its stored name and id, its step count, and that once approved anyone can install it."""
    found = [target for target in found if target.param != PLAYBOOK_ID]
    missing = [target for target in missing if target.param != PLAYBOOK_ID]
    said = params.get(PLAYBOOK_ID)
    playbook = own_playbook(db, workspace_id, said)
    if playbook is None:
        return found, [*missing, _target(PLAYBOOK_ID, said, PLAYBOOK, why=PLAYBOOK_NOT_FOUND)]
    count = _step_count(playbook)
    return [*found, _target(PLAYBOOK_ID, playbook.id, PLAYBOOK, playbook.name),
            _target("steps", count, "steps", label=STEPS.format(count=count)),
            _target("shared", None, "shared", label=SHARED)], missing


__all__ = ["CATEGORY_TOO_LONG", "INSTALL_PLAYBOOK", "LISTING_NOT_FOUND", "NO_ICON", "PLAYBOOK_NOT_FOUND",
           "READS_IT_TOO", "SUBMIT_PLAYBOOK", "a_keys_call", "category_problem", "from_the_cloud", "install_card",
           "key_rule", "listing_named", "own_playbook", "rule", "submit_card"]
