"""PRD-221 S2 — structured page context: sanitize → preamble → inject.

The client may describe WHERE the user is (page key/route, tab, selected
entity, filters, visible ids) — never WHO they are: authz-looking fields are
not in the allow-list and are dropped unread; the server derives roles itself
(PRD-143 discipline). IDs are references Auto re-fetches through platform
tools — page payloads never ride the prompt (PRD-221 decision: references,
not payloads).

Generalises the storefront pattern (integrations/shopify/context_fields.py
allow-list + widget_proactive's system preamble) to platform pages, keyed by
the checked-in page manifest (core/page_manifest.py). One renderer serves both
the structured form and the legacy ``{"page": "<label>"}`` form (PRD-220), so
there is exactly one injection path.

Injection preserves the PRD-220 invariants: the preamble is added AFTER the
clean DB save (caller's responsibility — api/chat.py call placement) and the
history entries are REBUILT, never mutated — ``parts`` is the ORM row's JSONB
list and an in-place append could flush the hint into the ``messages`` table.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.page_manifest import PageEntry, get_page, resolve_route

# Reference-set caps: context carries pointers, never payloads.
_MAX_STR = 128
_MAX_VISIBLE_IDS = 16
_MAX_FILTERS = 8
# Legacy one-line form keeps the historic PRD-220 cap.
_LEGACY_LABEL_MAX_LEN = 80


def _clean_str(value: Any, cap: int = _MAX_STR) -> Optional[str]:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        value = str(value)
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned[:cap] if cleaned else None


def sanitize_page_context(raw: Any) -> Dict[str, Any]:
    """Reduce a client context dict to the allow-listed reference set.

    Unknown keys are dropped unread — authz-looking fields (userRole,
    is_admin, permissions, …) never survive because nothing reads them.
    Garbage input returns ``{}``.
    """
    if not isinstance(raw, dict):
        return {}

    out: Dict[str, Any] = {}

    page = _clean_str(raw.get("page"))
    if page:
        out["page"] = page

    route = _clean_str(raw.get("route"))
    if route and route.startswith("/"):
        out["route"] = route

    tab = _clean_str(raw.get("tab"))
    if tab:
        out["tab"] = tab

    selected = raw.get("selected")
    if isinstance(selected, dict):
        sel_type = _clean_str(selected.get("type"))
        sel_id = _clean_str(selected.get("id"))
        if sel_type and sel_id:
            out["selected"] = {"type": sel_type, "id": sel_id}

    filters = raw.get("filters")
    if isinstance(filters, dict):
        kept: Dict[str, str] = {}
        for key, value in filters.items():
            if len(kept) >= _MAX_FILTERS:
                break
            clean_key = _clean_str(key)
            clean_value = _clean_str(value)
            if clean_key and clean_value is not None:
                kept[clean_key] = clean_value
        if kept:
            out["filters"] = kept

    visible = raw.get("visible_ids")
    if isinstance(visible, (list, tuple)):
        ids = []
        for item in visible:
            if len(ids) >= _MAX_VISIBLE_IDS:
                break
            clean_id = _clean_str(item)
            if clean_id:
                ids.append(clean_id)
        if ids:
            out["visible_ids"] = ids

    # A context with no page and no route references nothing — treat as empty.
    if "page" not in out and "route" not in out:
        return {}
    return out


def _resolve_entry(sanitized: Dict[str, Any]) -> Optional[PageEntry]:
    entry = get_page(sanitized.get("page"))
    if entry is not None:
        return entry
    key = resolve_route(sanitized.get("route"))
    return get_page(key) if key else None


# PRD-252 R2 (Discuss, D4): a ticket or a mission opened this chat to be talked through.
_DISCUSS_LINES = {
    "board_task": (
        "The owner opened this chat from ticket {id} to talk it through. Read it first with "
        "platform_get_task (task_id {id}): its brief, its result and the notes it was sent back "
        "with. Work out with the owner what went wrong and agree the brief its agent should work "
        "from. When you agree, give the whole brief in one fenced block (```): the owner's "
        "'Update ticket and re-queue' takes it from there and sends it back to the agent."
    ),
    "mission": (
        "The owner opened this chat from mission {id} to talk it through. Read it first with "
        "platform_get_mission (mission_id {id}): its goal, its plan and where it stands. Help the "
        "owner decide on the plan; they approve, reject or change it on the mission's page."
    ),
}


def _selected_line(selected: Dict[str, str]) -> str:
    """What the preamble says about the page's selected entity."""
    if selected["type"] == "repo":
        # PRD-235 W2: the chat's Code mode is open on a folder of the workspace
        # (a session's directory or a repository under projects/). That folder
        # is the working scope for the workspace tools, not just a reference.
        return (
            f"Code mode is open on the folder `{selected['id']}`. Work there: read, grep, "
            "edit, run and use git through the workspace tools (workspace_list_dir, "
            "workspace_read_file, workspace_grep, workspace_write_file, workspace_exec, "
            "workspace_git) with paths under that folder, and ground answers about the "
            "code in those files."
        )
    discuss = _DISCUSS_LINES.get(selected["type"])
    return discuss.format(id=selected["id"]) if discuss else f"Selected {selected['type']}: {selected['id']}."


def render_page_preamble(sanitized: Dict[str, Any]) -> str:
    """One renderer for both forms: manifest-grounded block, or legacy line."""
    if not sanitized:
        return ""

    entry = _resolve_entry(sanitized)
    if entry is None:
        label = (sanitized.get("page") or "").strip()[:_LEGACY_LABEL_MAX_LEN]
        if not label:
            return ""
        return f"[Context: the user is currently on the {label} page]"

    bits: List[str] = [
        f'[Page context] The user is on "{entry.title}" ({entry.route}) — {entry.purpose}'
    ]
    tab = sanitized.get("tab")
    if tab:
        bits.append(f"Tab: {tab}.")
    selected = sanitized.get("selected")
    if selected:
        bits.append(_selected_line(selected))
    filters = sanitized.get("filters")
    if filters:
        rendered = "; ".join(f"{k}={v}" for k, v in filters.items())
        bits.append(f"Active filters: {rendered}.")
    visible = sanitized.get("visible_ids")
    if visible:
        bits.append(f"Visible item ids ({len(visible)}): {', '.join(visible)}.")
    bits.append(
        "Treat these as references — fetch fresh details with platform tools "
        "instead of assuming page contents."
    )
    return " ".join(bits)


def page_actions_from_context(sanitized: Optional[Dict[str, Any]]) -> List[str]:
    """Manifest action names for the page the sanitized context points at.

    Empty list when the context references no known page — the caller then
    gets pure semantic narrowing (unchanged behaviour). Never raises.
    """
    if not sanitized:
        return []
    entry = _resolve_entry(sanitized)
    return list(entry.actions) if entry else []


def page_key_of(sanitized: Optional[Dict[str, Any]]) -> Optional[str]:
    """The manifest key of the page a sanitized context points at (by its page key, else its
    route), or None when it points at no known page. Never raises."""
    if not sanitized:
        return None
    entry = _resolve_entry(sanitized)
    return entry.key if entry else None


def merge_into_trace(
    trace: Optional[Dict[str, Any]], sanitized: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Return a NEW trace dict carrying the sanitized page context (PRD-221 S3).

    Empty/absent context returns the trace untouched — identity, including
    ``None``. Never mutates the input trace (it may already be bound to an ORM
    row's JSONB), and only ever receives SANITIZED context — the raw client
    dict is never stored.
    """
    if not sanitized:
        return trace
    return {**(trace or {}), "page_context": sanitized}


# #1444: marks the preamble part, so the person's own words can be told from it. The model reads
# the part; memory, distillation and the turn's search queries take the person's text alone.
PAGE_CONTEXT_PART = "page_context"


def is_page_context_part(part: Any) -> bool:
    """True for the preamble part ``inject_page_preamble`` adds (#1444)."""
    return isinstance(part, dict) and bool(part.get(PAGE_CONTEXT_PART))


def inject_page_preamble(message_history: List[dict], sanitized: Dict[str, Any]) -> List[dict]:
    """Return history with an ephemeral preamble part on the last user message.

    Entries are rebuilt, never mutated (ORM-JSONB flush trap — PRD-220).
    Empty context returns the history unchanged. The part is marked
    (``PAGE_CONTEXT_PART``) so it is never remembered as the person's words (#1444).
    """
    text = render_page_preamble(sanitized)
    if not text:
        return message_history
    for i in range(len(message_history) - 1, -1, -1):
        entry = message_history[i]
        if entry.get("role") != "user":
            continue
        parts = entry.get("parts") if isinstance(entry.get("parts"), list) else []
        hint = {"type": "text", "text": text, PAGE_CONTEXT_PART: True}
        rebuilt = {**entry, "parts": [*parts, hint]}
        return [*message_history[:i], rebuilt, *message_history[i + 1:]]
    return message_history
