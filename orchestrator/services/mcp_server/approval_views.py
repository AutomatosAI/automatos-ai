"""PRD-299 US-202: one approval as a server key reads it (``approval_reads``), and its states.

The table keeps ``pending``, ``granted``, ``denied``, ``expired`` and ``revoked``. A key reads them as a
person reads the card:

- ``pending``: waiting for a person, and not past its expiry;
- ``approved``: a person said yes. A yes that allowed one run is retired by that run (``revoked`` by
  ``tool_grants.GRANT_CONSUMED_BY``) and still reads as approved;
- ``denied``: a person said no;
- ``expired``: nobody decided in time (closed, or pending past its expiry);
- ``revoked``: a yes a person took back.

A question the key itself asked a person is kept in the same table and reads with the same words: open is
``pending``, answered is ``approved``, dismissed is ``denied``. Its view says ``kind: question`` and gives
the choices it offered and, once answered, the answer's words and when; never who answered.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import logging
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

PENDING, APPROVED, DENIED, EXPIRED, REVOKED, ALL = "pending", "approved", "denied", "expired", "revoked", "all"
STATUSES = (PENDING, APPROVED, DENIED, EXPIRED, REVOKED, ALL)
KIND_API_KEY, KIND_AGENT, KIND_PERSON = "api_key", "agent", "person"
CHAT_LANE = "chat"
EXECUTED_RESULT = "executed_result"
PERSON_KEYS = ("driving_user_id", "user_id")
A_QUESTION = "question"  # the view's ``kind`` for a question the key asked; a card has no ``kind``
PERSON_NOT_NAMED = "A member of this workspace. This key holds no team:read, so the card's words are not given."
FACT_NOT_GIVEN = ("A fact kept about an end user. This key holds no memory:read, so the card's words are not "
                  "given.")
# Bound asked, outcome, and question payloads so get_approval and list_approvals always stay well below
# MAX_TOOL_RESULT_CHARS (40,000) even for 200,000-char write payloads or large answers (issue #1915).
MAX_SUBJECT_JSON_CHARS = 4_000
MAX_PARAM_STRING_JSON_CHARS = 1_000
MAX_PARAM_KEY_JSON_CHARS = 200
MAX_PARAM_ITEMS = 30
MAX_PARAM_DEPTH = 4
MAX_PARAM_NODES = 150
MAX_ASKED_PARAMS_JSON_CHARS = 4_000
MAX_OUTCOME_IDS_JSON_CHARS = 2_000
MAX_OUTCOME_MESSAGE_JSON_CHARS = 2_000
MAX_OPTIONS_JSON_CHARS = 2_000
MAX_ANSWER_JSON_CHARS = 16_000
MAX_LIST_JSON_CHARS = 36_000
LIST_COMPACT_TEXT_JSON_CHARS = 80
PARAMS_NESTING_INDENT = 6  # {"approval": {"asked": {"params": ...}}} -> 3 indent levels * 2 spaces
ELIDED_VALUE = "…(elided)"
ELIDED_NESTED = "…(nested value elided)"
ELIDED_KEY = "_elided"
LIST_ELIDED_HINT = "use get_approval"


@dataclass
class _WalkBudget:
    nodes_left: int = MAX_PARAM_NODES
    chars_left: int = MAX_ASKED_PARAMS_JSON_CHARS * 2
# A card's subject can name a person, or carry the words of a fact kept about one. The key that asked reads
# it back only with the scope that reads them: the action, that scope, and what the key reads without it.
SUBJECT_NAMES_A_PERSON = {
    "platform_remove_member": ("team:read", PERSON_NOT_NAMED),
    "platform_delete_end_user_memory": ("memory:read", FACT_NOT_GIVEN),
}


def _filters(now: datetime) -> Dict[str, Callable[[Any], Any]]:
    """Each status a key may ask for, as a filter on the approvals' query."""
    from sqlalchemy import and_, not_, or_

    from core.models.approval_grants import ApprovalGrant as G, GrantStatus
    from modules.tools.execution.tool_grants import GRANT_CONSUMED_BY

    live = or_(G.expires_at.is_(None), G.expires_at > now)
    consumed = and_(G.status == GrantStatus.REVOKED.value, G.revoked_by == GRANT_CONSUMED_BY)
    return {
        PENDING: lambda q: q.filter(G.status == GrantStatus.PENDING.value, live),
        APPROVED: lambda q: q.filter(or_(G.status == GrantStatus.GRANTED.value, consumed)),
        DENIED: lambda q: q.filter(G.status == GrantStatus.DENIED.value),
        EXPIRED: lambda q: q.filter(or_(G.status == GrantStatus.EXPIRED.value,
                                        and_(G.status == GrantStatus.PENDING.value, not_(live)))),
        REVOKED: lambda q: q.filter(G.status == GrantStatus.REVOKED.value,
                                    or_(G.revoked_by.is_(None), G.revoked_by != GRANT_CONSUMED_BY)),
    }


def with_status(query: Any, status: str, now: datetime) -> Any:
    """``query`` narrowed to the approvals a key reads as ``status`` at ``now``; ``all`` narrows nothing."""
    narrow = _filters(now).get(status)
    return query if narrow is None else narrow(query)


def key_status(grant: Any, now: datetime) -> str:
    """The state a key reads for ``grant`` at ``now``."""
    from core.models.approval_grants import GrantStatus
    from core.services.approval_grants import is_lapsed
    from modules.tools.execution.tool_grants import GRANT_CONSUMED_BY

    status = grant.status
    if status == GrantStatus.PENDING.value:
        return EXPIRED if is_lapsed(grant, now=now) else PENDING
    if status == GrantStatus.GRANTED.value:
        return APPROVED
    if status == GrantStatus.REVOKED.value:
        return APPROVED if grant.revoked_by == GRANT_CONSUMED_BY else REVOKED
    return {GrantStatus.DENIED.value: DENIED}.get(status, EXPIRED)


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if isinstance(value, datetime) else None


def _decided_at(grant: Any, status: str) -> Optional[str]:
    """When a person decided: a yes's time (an answered question records only when it was answered), else
    when the card was closed; None while it waits."""
    if status == PENDING:
        return None
    if status == APPROVED:
        return _iso(grant.granted_at or grant.answered_at)
    return _iso(grant.revoked_at)


def _level_of(action: Optional[str]) -> Optional[str]:
    from modules.tools.discovery.action_registry import get_action_registry

    definition = get_action_registry().get(action) if action else None
    return getattr(definition, "permission_level", None)


def _details(grant: Any) -> Dict[str, Any]:
    details = getattr(grant, "details", None)
    return details if isinstance(details, dict) else {}


def asker_kind(grant: Any) -> str:
    """Who asked for ``grant``, as a kind only: a server key, a person (a call made in a person's chat or
    for a person), or an agent."""
    from modules.tools.execution.key_asks import asking_key_of

    if asking_key_of(grant) is not None:
        return KIND_API_KEY
    details = _details(grant)
    context = details.get("caller_context") if isinstance(details.get("caller_context"), dict) else {}
    if details.get("lane") == CHAT_LANE or any(context.get(key) for key in PERSON_KEYS):
        return KIND_PERSON
    return KIND_AGENT


def _safe_str(value: Any) -> Tuple[str, bool]:
    """Stringify ``value`` safely without letting a broken ``__str__`` crash approval reads."""
    if isinstance(value, str):
        return value, False
    try:
        return str(value), False
    except Exception:  # noqa: BLE001 — broken __str__ on an in-memory value must not fail get_approval
        logger.warning("[approval-views] failed to stringify %s in approval payload", type(value).__name__)
        return ELIDED_VALUE, True


def _nested_json_len(value: Any, *, base_indent: int = PARAMS_NESTING_INDENT) -> int:
    """Serialized JSON length matching ``render_result`` (``indent=2``, ``ensure_ascii=True``) plus nesting indent."""
    encoded = json.dumps(value, indent=2, default=str)
    return len(encoded) + base_indent * encoded.count("\n")


def _bound_string(text: str, max_json_chars: int) -> Tuple[str, bool]:
    """Keep ``text`` within ``max_json_chars`` once JSON-encoded with ``ensure_ascii=True``."""
    if len(text) <= max_json_chars and len(json.dumps(text)) <= max_json_chars:
        return text, False
    suffix = f"…(elided; {len(text)} chars)"
    if len(json.dumps(suffix)) > max_json_chars:
        return ELIDED_VALUE, True
    lo, hi = 0, min(len(text), max_json_chars)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(json.dumps(text[:mid] + suffix)) <= max_json_chars:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + suffix, True


def _unique_key(out: Dict[str, Any], key: str, max_json_chars: int = MAX_PARAM_KEY_JSON_CHARS) -> str:
    n = 2
    while True:
        tag = f"#{n}"
        room = max_json_chars - len(tag)
        base = key if len(json.dumps(key)) <= room else _bound_string(key, room)[0]
        candidate = f"{base}{tag}"
        if candidate not in out:
            return candidate
        n += 1


def _bound_scalar(value: Any, budget: _WalkBudget) -> Tuple[Any, bool]:
    if value is None or isinstance(value, bool):
        budget.chars_left -= 6
        return value, False
    if isinstance(value, float):
        budget.chars_left -= 24
        return (value, False) if math.isfinite(value) else (str(value), True)
    if isinstance(value, int):
        if value.bit_length() <= 1024:
            budget.chars_left -= 24
            return value, False
        marker = f"…(elided; {value.bit_length()}-bit int)"
        budget.chars_left -= len(marker) + 8
        return marker, True
    if isinstance(value, (bytes, bytearray, memoryview)):
        marker = f"…(elided; {len(value)} bytes)"
        budget.chars_left -= len(marker) + 8
        return marker, True
    text, failed = _safe_str(value)
    bounded, cut = _bound_string(text, MAX_PARAM_STRING_JSON_CHARS)
    budget.chars_left -= len(json.dumps(bounded))
    return bounded, failed or cut


def _bound_mapping(
    mapping: Mapping[Any, Any], depth: int, budget: _WalkBudget, seen: Set[int], *, add_elided_note: bool = True
) -> Tuple[Dict[str, Any], bool]:
    out: Dict[str, Any] = {}
    truncated = len(mapping) > MAX_PARAM_ITEMS
    for idx, (raw_key, raw_val) in enumerate(mapping.items()):
        if idx >= MAX_PARAM_ITEMS or budget.nodes_left <= 0 or budget.chars_left <= 0:
            truncated = True
            break
        key_str, key_failed = _safe_str(raw_key)
        key, key_cut = _bound_string(key_str, MAX_PARAM_KEY_JSON_CHARS)
        budget.chars_left -= len(json.dumps(key)) + 4
        val, val_cut = _bound_value(raw_val, depth + 1, budget, seen)
        truncated = truncated or key_failed or key_cut or val_cut
        if key in out:
            key = _unique_key(out, key)
            truncated = True
        out[key] = val
    if add_elided_note and len(mapping) > len(out) and ELIDED_KEY not in out:
        out[ELIDED_KEY] = f"{len(mapping) - len(out)} more key(s) elided"
    return out, truncated


def _bound_sequence(
    seq: Sequence[Any], depth: int, budget: _WalkBudget, seen: Set[int]
) -> Tuple[List[Any], bool]:
    out: List[Any] = []
    truncated = len(seq) > MAX_PARAM_ITEMS
    for item in seq[:MAX_PARAM_ITEMS]:
        if budget.nodes_left <= 0 or budget.chars_left <= 0:
            truncated = True
            break
        val, cut = _bound_value(item, depth + 1, budget, seen)
        truncated = truncated or cut
        out.append(val)
    if len(seq) > len(out):
        out.append(f"…({len(seq) - len(out)} more item(s) elided)")
    return out, truncated


def _bound_value(value: Any, depth: int, budget: _WalkBudget, seen: Set[int]) -> Tuple[Any, bool]:
    if budget.nodes_left <= 0 or budget.chars_left <= 0:
        return ELIDED_VALUE, True
    budget.nodes_left -= 1
    if isinstance(value, (Mapping, list, tuple)):
        obj_id = id(value)
        if depth >= MAX_PARAM_DEPTH or obj_id in seen:
            return ELIDED_NESTED, True
        seen.add(obj_id)
        try:
            if isinstance(value, Mapping):
                return _bound_mapping(value, depth, budget, seen)
            return _bound_sequence(value, depth, budget, seen)
        finally:
            seen.discard(obj_id)
    return _bound_scalar(value, budget)


def _fit_params_budget(bounded: Dict[str, Any], original_count: int, max_chars: int) -> Tuple[Dict[str, Any], bool]:
    if original_count <= len(bounded) and _nested_json_len(bounded) <= max_chars:
        return bounded, False
    budget = max(120, max_chars - 120)
    fitted: Dict[str, Any] = {}
    for key, val in bounded.items():
        if _nested_json_len(val) <= budget and _nested_json_len({**fitted, key: val}) <= budget:
            fitted[key] = val
        elif _nested_json_len({**fitted, key: ELIDED_VALUE}) <= budget:
            fitted[key] = ELIDED_VALUE
        else:
            break
    omitted = max(0, original_count - len(fitted))
    if omitted and ELIDED_KEY not in fitted:
        fitted[ELIDED_KEY] = f"{omitted} more parameter(s) elided"
    if _nested_json_len(fitted) > max_chars:
        return {ELIDED_KEY: f"{original_count} parameter(s) elided"}, True
    return fitted, True


def _preview_mapping(params: Any, *, max_chars: int = MAX_ASKED_PARAMS_JSON_CHARS) -> Tuple[Dict[str, Any], bool]:
    if not isinstance(params, Mapping):
        return {}, False
    budget = _WalkBudget(nodes_left=MAX_PARAM_NODES, chars_left=max_chars * 2)
    seen: Set[int] = {id(params)}
    bounded, value_cut = _bound_mapping(params, 0, budget, seen, add_elided_note=False)
    fitted, budget_cut = _fit_params_budget(bounded, len(params), max_chars)
    return fitted, value_cut or budget_cut


def _bound_options(raw_options: Any) -> List[Any]:
    if not isinstance(raw_options, list):
        return []
    budget = _WalkBudget(nodes_left=MAX_PARAM_ITEMS + 5, chars_left=MAX_OPTIONS_JSON_CHARS)
    items, _ = _bound_sequence(raw_options, 1, budget, {id(raw_options)})
    if _nested_json_len(items, base_indent=4) <= MAX_OPTIONS_JSON_CHARS:
        return items
    kept: List[Any] = []
    cap = MAX_OPTIONS_JSON_CHARS - 80
    for item in items:
        if _nested_json_len([*kept, item], base_indent=4) > cap:
            break
        kept.append(item)
    omitted = max(0, len(raw_options) - len(kept))
    if omitted:
        kept.append(f"…({omitted} more option(s) elided)")
    return kept if _nested_json_len(kept, base_indent=4) <= MAX_OPTIONS_JSON_CHARS else [ELIDED_VALUE]


def _what_was_asked(grant: Any, caller: Any) -> Dict[str, Any]:
    """The card's subject line and bounded parameters, less the words that name the key that asked. A subject
    that names a person, or carries a fact kept about one, is given only to a key holding the scope that reads
    them (``SUBJECT_NAMES_A_PERSON``)."""
    from modules.tools.execution.key_asks import ASKED_BY

    details = _details(grant)
    asker = details.get(ASKED_BY) if isinstance(details.get(ASKED_BY), dict) else {}
    subject = str(grant.question_md or grant.reason or "")
    said = str(asker.get("said") or "")
    if said and subject.startswith(said):
        subject = subject[len(said):]
    needs, without_it = SUBJECT_NAMES_A_PERSON.get(grant.tool_name or "", (None, ""))
    if needs and needs not in tuple(getattr(caller, "scopes", ()) or ()):
        subject = without_it
    subject, _ = _bound_string(subject, MAX_SUBJECT_JSON_CHARS)
    preview, truncated = _preview_mapping(details.get("params"))
    asked: Dict[str, Any] = {"subject": subject, "params": preview}
    if truncated:
        asked["params_truncated"] = True
    return asked


def _outcome(grant: Any) -> Optional[Dict[str, Any]]:
    """What the approved call did, once it ran: whether it succeeded, the failure's plain words or what it
    made or changed; None before it ran."""
    from services.click_results import IDS
    from services.session_tools_rpc import _safe_error

    result = _details(grant).get(EXECUTED_RESULT)
    if not isinstance(result, dict) or "success" not in result:
        return None
    ok = bool(result.get("success"))
    raw_ran_at = result.get("executed_at")
    ran_at = _bound_string(_safe_str(raw_ran_at)[0], 128)[0] if raw_ran_at is not None else None
    outcome: Dict[str, Any] = {"success": ok, "ran_at": ran_at}
    if ok:
        ids_preview, _ = _preview_mapping(result.get(IDS), max_chars=MAX_OUTCOME_IDS_JSON_CHARS)
        return {**outcome, "result": ids_preview}
    message, _ = _bound_string(_safe_error(result.get("error")), MAX_OUTCOME_MESSAGE_JSON_CHARS)
    return {**outcome, "message": message}


def _its_question(grant: Any) -> Optional[Dict[str, Any]]:
    """What a question adds to its asker's view: the choices it gave and the person's answer, once given
    (its words and when, never who); None for a card that is not a question."""
    from core.models.approval_grants import KIND_QUESTION

    if getattr(grant, "kind", None) != KIND_QUESTION:
        return None
    answered = grant.answered_at is not None or bool(grant.answer_text)
    answer_text = None
    if answered and grant.answer_text is not None:
        answer_text, _ = _bound_string(_safe_str(grant.answer_text)[0], MAX_ANSWER_JSON_CHARS)
    answer = {"text": answer_text, "answered_at": _iso(grant.answered_at)} if answered else None
    return {"kind": A_QUESTION, "options": _bound_options(grant.options), "answer": answer}


def _list_envelope_len(views: List[Dict[str, Any]]) -> int:
    return len(json.dumps({"approvals": views, "count": len(views), "status": "approved"}, indent=2, default=str))


def _elide_view_params(view: Dict[str, Any]) -> Dict[str, Any]:
    asked = view.get("asked")
    if not isinstance(asked, dict) or not asked.get("params"):
        return view
    return {**view, "asked": {**asked, "params": {ELIDED_KEY: LIST_ELIDED_HINT}, "params_truncated": True}}


def _compact_view_for_list(view: Dict[str, Any]) -> Dict[str, Any]:
    out = _elide_view_params(view)
    asked = out.get("asked")
    if isinstance(asked, dict):
        subj, _ = _bound_string(str(asked.get("subject") or ""), LIST_COMPACT_TEXT_JSON_CHARS)
        out["asked"] = {**asked, "subject": subj}
    outcome = out.get("outcome")
    if isinstance(outcome, dict):
        if outcome.get("result"):
            out["outcome"] = {**outcome, "result": {ELIDED_KEY: LIST_ELIDED_HINT}}
        elif outcome.get("message"):
            msg, _ = _bound_string(str(outcome["message"]), LIST_COMPACT_TEXT_JSON_CHARS)
            out["outcome"] = {**outcome, "message": msg}
    if isinstance(out.get("options"), list) and out["options"]:
        out["options"] = [ELIDED_VALUE]
    answer = out.get("answer")
    if isinstance(answer, dict) and isinstance(answer.get("text"), str):
        ans, _ = _bound_string(answer["text"], LIST_COMPACT_TEXT_JSON_CHARS)
        out["answer"] = {**answer, "text": ans}
    return out


def _minimal_view_for_list(view: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(view)
    asked = out.get("asked")
    if isinstance(asked, dict):
        subj, _ = _bound_string(str(asked.get("subject") or ""), 40)
        out["asked"] = {"subject": subj, "params": {}, "params_truncated": True}
    outcome = out.get("outcome")
    if isinstance(outcome, dict):
        out["outcome"] = {"success": outcome.get("success")}
    if "options" in out:
        out["options"] = []
    answer = out.get("answer")
    if isinstance(answer, dict) and isinstance(answer.get("text"), str):
        ans, _ = _bound_string(answer["text"], 40)
        out["answer"] = {"text": ans}
    return out


def fit_list_budget(views: List[Dict[str, Any]], *, max_chars: int = MAX_LIST_JSON_CHARS) -> List[Dict[str, Any]]:
    """Ensure a ``list_approvals`` payload stays under ``MAX_RESULT_CHARS`` without altering small lists."""
    if not views or _list_envelope_len(views) <= max_chars:
        return views
    pass1 = [_elide_view_params(v) for v in views]
    if _list_envelope_len(pass1) <= max_chars:
        return pass1
    pass2 = [_compact_view_for_list(v) for v in pass1]
    if _list_envelope_len(pass2) <= max_chars:
        return pass2
    return [_minimal_view_for_list(v) for v in pass2]


def key_view(grant: Any, caller: Any, *, in_a_room: bool, now: datetime) -> Dict[str, Any]:
    """``grant`` as the key ``caller`` reads it (``approval_reads``' rules). A room's card shows what the room
    shows anyone but its asker, and no more."""
    from modules.tools.execution.key_asks import asking_key_of

    status = key_status(grant, now)
    view: Dict[str, Any] = {
        "id": grant.id, "action": grant.tool_name, "permission_level": _level_of(grant.tool_name),
        "status": status, "asked_at": _iso(grant.requested_at), "decided_at": _decided_at(grant, status),
        "expires_at": _iso(grant.expires_at),
    }
    if in_a_room:
        return view
    yours = asking_key_of(grant) == caller.principal
    view = {**view, "asked_by": asker_kind(grant), "yours": yours}
    if yours:  # another caller's card can name a record this key may not read, so its words stay unread
        view = {**view, "asked": _what_was_asked(grant, caller), "outcome": _outcome(grant), **(_its_question(grant) or {})}
    return view


__all__ = [
    "ALL", "APPROVED", "DENIED", "ELIDED_KEY", "ELIDED_NESTED", "ELIDED_VALUE", "EXPIRED", "MAX_ANSWER_JSON_CHARS",
    "MAX_ASKED_PARAMS_JSON_CHARS", "MAX_LIST_JSON_CHARS", "MAX_OPTIONS_JSON_CHARS", "MAX_PARAM_ITEMS",
    "MAX_PARAM_KEY_JSON_CHARS", "MAX_PARAM_STRING_JSON_CHARS", "MAX_SUBJECT_JSON_CHARS", "PENDING",
    "PERSON_NOT_NAMED", "REVOKED", "STATUSES", "asker_kind", "fit_list_budget", "key_status", "key_view",
    "with_status",
]
