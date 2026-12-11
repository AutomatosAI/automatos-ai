"""PRD-299 wave 3 (governance): a server key's blueprint writes (scope ``governance:write``).

A blueprint is the workspace's own standard for its agents (``core/models/blueprints.py``), checked by
``services/blueprint_validator.py``. ``platform_create_blueprint`` and ``platform_update_blueprint`` are on
``WAITS_FOR_A_PERSON``: on a key's turn neither runs on the key's call. A person approves it in Studio, and the
call then runs once, on the key's turn again. Before anybody is asked, the call is put to ``key_rule``
(``modules/tools/execution/key_pre_ask.py``), and a call it refuses is answered with its sentence and asks
nobody. The handler keeps the same rule for the run after the yes (``a_keys_blueprint_write``).

What a key may ask for:

- **A blueprint's name, description and descriptive rules.** ``KEY_RULE_KEYS`` is the allowlist of rules a key
  may ask to set: ``required_tags``, which the validator reads as a recommendation (a warning, never a
  failure). Its value is a list of at most ``MAX_TAGS`` tags, each a string of at most ``MAX_TAG_CHARS``.
- **Never an owner's limit.** Every other rule the validator reads decides whether an agent may work, what it
  may use or what it may spend (``OWNERS_LIMITS``: ``enforce_mode``, ``allowed_models``,
  ``max_budget_per_run``, ``min_tools``, ``require_system_prompt``). Each is refused by name with its own
  sentence, and any other rules key with ``NOT_A_KEYS_RULE``: an unknown key is not stored to be read later.
- **Never the default.** ``is_default`` is refused by name: the default blueprint is the one the platform
  checks agents against when none is named. On an update, the workspace's default blueprint itself is the
  owner's to change, and is refused (``DEFAULT_HELD``).
- **Only its own workspace's.** An update names a blueprint of the key's workspace by its id; any other id
  answers as the handler's own "Blueprint not found".
- **The owner's limits stay.** The handler replaces a blueprint's rules whole. On a key's turn the rules the
  key sends are laid over the stored ones (``_as_the_key_sends_it``), so an update never drops a limit the
  owner set.

The card a person sees says what they approve (``blueprint_targets``, read by
``subject_targets.resolve_targets``, its own card subject as the catalogue's cards have): a new blueprint by the
name the call gives it and the tags it will require ("required tags: none" when it sets none); a change by the
stored blueprint its id names, the new name when the call renames it, and the tags it will require when the call
sets them. An id that names no blueprint of the workspace raises no card. On any other turn the card is as
before. A blueprint has no column for who made it, so the key is recorded by its call: the tool log names the
key, and the approval names the key that asked (``key_asks.asked_by``).

The rule reads only the key's workspace, and fails closed: an error inside it is logged and refuses with
``UNREAD``. Any other turn runs each handler as before.
"""
from __future__ import annotations

import functools
import logging
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Dict, FrozenSet, List, Mapping, Optional, Tuple
from uuid import UUID

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

CREATE = "platform_create_blueprint"
UPDATE = "platform_update_blueprint"
ID_FIELD, NAME_FIELD, DESCRIPTION_FIELD = "blueprint_id", "name", "description"
RULES_FIELD, DEFAULT_FIELD = "rules", "is_default"
TAGS_RULE = "required_tags"
# The rules keys a key may ask to set: the descriptive ones, which the validator reads as a recommendation.
KEY_RULE_KEYS: FrozenSet[str] = frozenset({TAGS_RULE})
MAX_TAGS = 20
MAX_TAG_CHARS = 64
NAME_CHARS = 255  # agent_blueprints.name
DESCRIPTION_CHARS = 2000
BLUEPRINT_NOUN = "blueprint"
# The card's words (``blueprint_targets``).
NEW_BLUEPRINT, NEW_NAME, TAGS_NOUN = "a new blueprint", "new name", "required tags"
RENAMED, TAGS_CALLED, NO_TAGS = "renamed to '{name}'", "required tags: {tags}", "none"
CARD_CHARS = 80  # characters of a name on the card (subject_targets.NAME_CHARS)

OWNERS_LIMITS: Mapping[str, str] = MappingProxyType({
    "enforce_mode": ("A key does not set whether a blueprint stops an agent's work (enforce_mode): that is the "
                     "owner's setting. Nothing was changed."),
    "allowed_models": ("A key does not set which models agents may use (allowed_models): that is the owner's "
                       "setting. Nothing was changed."),
    "max_budget_per_run": ("A key does not set what a run may spend (max_budget_per_run): that is the owner's "
                           "setting. Nothing was changed."),
    "min_tools": ("A key does not set how many tools an agent needs before it may work (min_tools): that is the "
                  "owner's setting. Nothing was changed."),
    "require_system_prompt": ("A key does not set whether an agent without a persona may work "
                              "(require_system_prompt): that is the owner's setting. Nothing was changed."),
})
NOT_A_KEYS_RULE = ("A key does not set the rule '{rule}' on a blueprint: a key sets only required_tags. Nothing "
                   "was changed.")
DEFAULT_REFUSED = ("A key does not make a blueprint the workspace's default (is_default): that is the owner's "
                   "choice. Nothing was changed.")
DEFAULT_HELD = "The workspace's default blueprint is the owner's to change. Nothing was changed."
RULES_NOT_AN_OBJECT = "A blueprint's rules are an object of rule names and values. Nothing was changed."
TAGS_SHAPE = (f"required_tags is a list of at most {MAX_TAGS} tags, each a word of at most {MAX_TAG_CHARS} "
              "characters. Nothing was changed.")
NAME_SHAPE = f"A blueprint's name is text of at most {NAME_CHARS} characters. Nothing was changed."
DESCRIPTION_SHAPE = f"A blueprint's description is text of at most {DESCRIPTION_CHARS} characters. Nothing was changed."
UNREAD = "This blueprint could not be checked just now, so nothing was changed. Try again later."
NOT_SAVED = "The blueprint was not saved. Nothing was changed."
# The handler's own sentences, which a key reads as they are.
NOT_FOUND = "Blueprint not found"
NAME_REQUIRED = "name is required"
ID_REQUIRED = "blueprint_id is required"
OWN_SENTENCES = frozenset({NOT_FOUND, NAME_REQUIRED, ID_REQUIRED})


def _refused(sentence: str, field: Optional[str] = None) -> Dict[str, Any]:
    refusal: Dict[str, Any] = {"success": False, "error": sentence}
    return {**refusal, "refused_field": field} if field else refusal


def as_sent(params: Mapping[str, Any]) -> Dict[str, Any]:
    """A key's call as its rule judges it and its handler is given it: a copy without any field sent as null."""
    return {field: value for field, value in params.items() if value is not None}


def _tags_refusal(tags: Any) -> Optional[Dict[str, Any]]:
    fits = isinstance(tags, list) and len(tags) <= MAX_TAGS and all(
        isinstance(tag, str) and tag.strip() and len(tag) <= MAX_TAG_CHARS for tag in tags)
    return None if fits else _refused(TAGS_SHAPE, TAGS_RULE)


def rules_refusal(rules: Any) -> Optional[Dict[str, Any]]:
    """The refusal of the first rule a key may not set (an owner's limit by its own sentence, any other key by
    ``NOT_A_KEYS_RULE``), or of a value out of its shape; None when every rule is the key's."""
    if not isinstance(rules, Mapping):
        return _refused(RULES_NOT_AN_OBJECT, RULES_FIELD)
    for rule in sorted(str(key) for key in rules):
        if rule in OWNERS_LIMITS:
            return _refused(OWNERS_LIMITS[rule], rule)
        if rule not in KEY_RULE_KEYS:
            return _refused(NOT_A_KEYS_RULE.format(rule=rule[:NAME_CHARS]), rule)
    return _tags_refusal(rules[TAGS_RULE]) if TAGS_RULE in rules else None


def _text_refusal(params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    name, description = params.get(NAME_FIELD), params.get(DESCRIPTION_FIELD)
    if name is not None and not (isinstance(name, str) and len(name) <= NAME_CHARS):
        return _refused(NAME_SHAPE, NAME_FIELD)
    if description is not None and not (isinstance(description, str) and len(description) <= DESCRIPTION_CHARS):
        return _refused(DESCRIPTION_SHAPE, DESCRIPTION_FIELD)
    return None


def field_refusal(params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal of a field a key's call may not set, read from the call alone; None when it may go on."""
    sent = as_sent(params)
    if DEFAULT_FIELD in sent:
        return _refused(DEFAULT_REFUSED, DEFAULT_FIELD)
    refusal = _text_refusal(sent)
    if refusal is None and RULES_FIELD in sent:
        refusal = rules_refusal(sent[RULES_FIELD])
    return refusal


def _blueprint_uuid(raw: Any) -> Optional[UUID]:
    try:
        return raw if isinstance(raw, UUID) else UUID(str(raw))
    except (TypeError, ValueError):
        return None


def the_blueprint(db: Any, workspace_id: Any, raw: Any) -> Any:
    """The workspace's blueprint ``raw`` names by its id, or None (also for an id that names none)."""
    from core.models.blueprints import AgentBlueprint

    blueprint_id = _blueprint_uuid(raw)
    if blueprint_id is None:
        return None
    return (db.query(AgentBlueprint)
            .filter(AgentBlueprint.id == blueprint_id, AgentBlueprint.workspace_id == workspace_id).first())


def _target_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """An update's blueprint: named, the workspace's own, and not its default."""
    raw = params.get(ID_FIELD)
    if not raw:
        return _refused(ID_REQUIRED, ID_FIELD)
    blueprint = the_blueprint(db, workspace_id, raw)
    if blueprint is None:
        return _refused(NOT_FOUND)
    return _refused(DEFAULT_HELD, ID_FIELD) if blueprint.is_default else None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's blueprint call meets before anybody is asked, and again on the run after the yes: None
    when it may go on, or the refusal that is its answer (see the module). Fails closed."""
    try:
        refusal = field_refusal(params)
        if refusal is None and action == CREATE and not as_sent(params).get(NAME_FIELD):
            refusal = _refused(NAME_REQUIRED, NAME_FIELD)
        if refusal is None and action == UPDATE:
            refusal = await run_in_threadpool(_target_refusal, db, workspace_id, params)
        return refusal
    except Exception:  # noqa: BLE001 — fail closed: the call is refused, and the failure is in the log
        logger.exception("[governance] the key's rule for %s could not be read", action)
        return _refused(UNREAD)


def _as_the_key_sends_it(db: Any, workspace_id: Any, action: str, sent: Dict[str, Any]) -> Dict[str, Any]:
    """The call the handler is given: an update's rules laid over the blueprint's stored ones, so the owner's
    limits stay (a new dict)."""
    if action != UPDATE or RULES_FIELD not in sent:
        return dict(sent)
    blueprint = the_blueprint(db, workspace_id, sent.get(ID_FIELD))
    stored = dict(blueprint.rules or {}) if blueprint is not None else {}
    return {**sent, RULES_FIELD: {**stored, **dict(sent[RULES_FIELD])}}


def _answered(result: Any) -> Any:
    """The handler's answer as a key reads it: a failure in the handler's own words, or ``NOT_SAVED``."""
    if isinstance(result, dict) and result.get("success") is False and result.get("error") not in OWN_SENTENCES:
        return _refused(NOT_SAVED)
    return result


async def _as_a_key(action: str, handler: Handler, db: Any, workspace_id: Any,
                    params: Dict[str, Any]) -> Dict[str, Any]:
    sent = as_sent(params)
    refusal = await key_rule(db, workspace_id, action, sent)
    if refusal is not None:
        logger.info("[governance] a server key's %s refused: %s", action, refusal["error"])
        return refusal
    given = await run_in_threadpool(_as_the_key_sends_it, db, workspace_id, action, sent)
    return _answered(await handler(db, workspace_id, given))


def a_keys_blueprint_write(action: str) -> Callable[[Handler], Handler]:
    """Wrap the handler of ``action``: on a server key's turn it runs by the key's rule (the module); on any
    other turn as before."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            from core.security.surface import server_key_turn

            if not server_key_turn():
                return await handler(db, workspace_id, params)
            return await _as_a_key(action, handler, db, workspace_id, params)
        return wrapped
    return wrap


def _tags_on_the_card(params: Mapping[str, Any], always: bool) -> List[Any]:
    """The tags the call makes the blueprint require; on a change, only when the call sets them."""
    from modules.tools.execution.subject_targets import Target

    rules = params.get(RULES_FIELD)
    tags = rules.get(TAGS_RULE) if isinstance(rules, Mapping) else None
    if not isinstance(tags, list) and not always:
        return []
    said = ", ".join(str(tag) for tag in tags or []) or NO_TAGS
    return [Target(TAGS_RULE, said, TAGS_NOUN, label=TAGS_CALLED.format(tags=said))]


def _new_on_the_card(params: Mapping[str, Any]) -> Tuple[List[Any], List[Any]]:
    from modules.tools.execution.subject_targets import Target

    name = params.get(NAME_FIELD)
    named = [Target(NAME_FIELD, name, BLUEPRINT_NOUN, name[:CARD_CHARS], NEW_BLUEPRINT)] if isinstance(
        name, str) and name else []
    return [*named, *_tags_on_the_card(params, True)], []


def _change_on_the_card(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Tuple[List[Any], List[Any]]:
    from modules.tools.execution.subject_targets import Target

    raw = params.get(ID_FIELD)
    if not raw:
        return [], []
    blueprint = the_blueprint(db, workspace_id, raw)
    if blueprint is None:
        return [], [Target(ID_FIELD, raw, BLUEPRINT_NOUN)]
    stored, new = str(blueprint.name or ""), params.get(NAME_FIELD)
    named = [Target(ID_FIELD, str(blueprint.id), BLUEPRINT_NOUN, stored[:CARD_CHARS] or None)]
    if isinstance(new, str) and new and new != stored:
        named.append(Target(NAME_FIELD, new, NEW_NAME, label=RENAMED.format(name=new[:CARD_CHARS])))
    return [*named, *_tags_on_the_card(params, False)], []


def blueprint_targets(db: Any, workspace_id: Any, params: Any, action: Optional[str]) -> Tuple[List[Any], List[Any]]:
    """``(found, missing)`` for a server key's blueprint card: what the person approves (see the module).
    Nothing on any other turn, for any other action, or for a call that names nothing. Fails closed: a lookup
    that fails raises no card."""
    from core.security.surface import server_key_turn
    from modules.tools.execution.subject_targets import Target

    if action not in (CREATE, UPDATE) or not server_key_turn() or not isinstance(params, Mapping):
        return [], []
    try:
        return _new_on_the_card(params) if action == CREATE else _change_on_the_card(db, workspace_id, params)
    except Exception:  # noqa: BLE001 — logged; a card that cannot say what it asks about is not raised
        logger.exception("[governance] could not name the blueprint a server key's %s acts on", action)
        return [], [Target(ID_FIELD, params.get(ID_FIELD), BLUEPRINT_NOUN, why=UNREAD)]


__all__ = [
    "CREATE", "DEFAULT_HELD", "DEFAULT_REFUSED", "KEY_RULE_KEYS", "MAX_TAGS", "NOT_A_KEYS_RULE", "NOT_FOUND",
    "NOT_SAVED", "OWNERS_LIMITS", "TAGS_SHAPE", "UNREAD", "UPDATE", "a_keys_blueprint_write", "as_sent",
    "blueprint_targets", "field_refusal", "key_rule", "rules_refusal", "the_blueprint",
]
