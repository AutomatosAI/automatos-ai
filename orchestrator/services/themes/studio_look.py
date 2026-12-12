"""PRD-301 US-105 (§4.3, §4.8) — Studio's own look: the two layers, the locks, and where each is kept.

* **The workspace look** (D12): ``theme_workspace_settings.studio_look``, a full look or NULL (plain Studio), and
  ``studio_look_locks`` (``{"colours", "fonts", "shape"}``, each a bool; NULL is no lock). Written by a manager
  (``workspace:manage``, no step-up: D16).
* **A person's look** (D13): their ``theme_looks`` row under the reserved theme id ``automatos/studio``:
  ``active`` holds their fields (only what they changed, D14) and ``looks`` their saved looks (full looks, at most
  ``MAX_SAVED_STUDIO_LOOKS``). ``/api/themes/looks/{themeId}`` answers 404 for that id, and no package may take it.

**Resolution** (§4.3), field by field: the *Studio* preset (colours null), then the workspace look when there is
one, then the person's fields. Colours are one group (all ten with their tokens); fonts and shape are field by
field. A locked group ignores the person's fields for it, which stay stored and come back when the lock lifts
(D15). Density and motion are always the person's (D8). ``sources`` says, per group, which layer it came from.

**Checks** (§4.5). A write is held to the format (``studio_look_check``) and then checked resolved: a person's
fields are checked layered on the current workspace look and locks, so a text colour that passes on their own
background but fails on the workspace's is refused. Fields a lock hides keep their own colour check. A failing
write is 422 ``{detail, errors}`` (``looks.LooksError``). A read is checked too: when a later workspace change
leaves the person's layer failing, the read paints the workspace look without it, and logs why; the server never
paints a look it didn't check.

Nothing here commits but the two writes. Synchronous: called from plain-``def`` routes only.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, NamedTuple, Optional
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.auth.workspace_permission import workspace_permission_granted
from core.models.themes import ThemeWorkspaceSettings
from services.themes.looks import LooksError, looks_row, write_looks_row
from services.themes.settings import settings_row, writable_settings_row
from services.themes.studio_look_check import GROUP_FIELDS, checked_look_errors, fields_errors, saved_errors
from services.themes.studio_look_data import (
    LOCKABLE_GROUPS, STUDIO_LOOK_SCHEMA, STUDIO_LOOK_THEME_ID, STUDIO_PRESET_ID, fonts_answer, presets_answer,
    studio_default_look,
)
from services.themes.studio_look_tokens import colour_check_errors, dedupe

logger = logging.getLogger(__name__)

MANAGE_PERMISSION = "workspace:manage"
UNPROCESSABLE = 422
SOURCE_STUDIO, SOURCE_WORKSPACE, SOURCE_MINE = "studio", "workspace", "mine"
COLOURS = "colours"
FIELD_BY_FIELD_GROUPS = ("fonts", "shape")
PERSONAL_GROUPS = ("density", "motion")
# What a write's log line compares: the look's header and its five groups (never their values).
COMPARED_FIELDS = ("preset",) + GROUP_FIELDS
REFUSED = "This look can't be saved: {message}"


class Resolution(NamedTuple):
    """A resolved look and, per group, the layer it came from."""

    look: Dict[str, Any]
    sources: Dict[str, str]


class StoredStudioLook(NamedTuple):
    """What is kept for one person in one workspace: the workspace look and locks, their fields and saved looks."""

    workspace_look: Optional[Dict[str, Any]]
    locks: Dict[str, bool]
    fields: Dict[str, Any]
    saved: List[Any]


def _object(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def locks_of(stored: Any) -> Dict[str, bool]:
    """The three locks; anything but a stored ``true`` is unlocked."""
    kept = _object(stored)
    return {group: kept.get(group) is True for group in LOCKABLE_GROUPS}


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def _colours_layer(base: Mapping[str, Any], base_source: str, mine: Mapping[str, Any], locks: Mapping[str, bool]):
    if COLOURS in mine and not locks[COLOURS]:
        return mine[COLOURS], SOURCE_MINE
    return base.get(COLOURS), base_source


def _field_layer(group: str, base: Mapping[str, Any], base_source: str, mine: Mapping[str, Any], locked: bool):
    changed = {} if locked else _object(mine.get(group))
    return {**_object(base.get(group)), **changed}, (SOURCE_MINE if changed else base_source)


def _personal_layer(group: str, base: Mapping[str, Any], base_source: str, mine: Mapping[str, Any]):
    return (mine[group], SOURCE_MINE) if group in mine else (base.get(group), base_source)


def resolve_layers(workspace_look: Optional[Mapping[str, Any]], locks: Mapping[str, bool], fields: Any) -> Resolution:
    """Studio's default, then the workspace look, then the person's fields, honouring the locks (§4.3)."""
    base = workspace_look if isinstance(workspace_look, dict) else studio_default_look()
    base_source = SOURCE_WORKSPACE if isinstance(workspace_look, dict) else SOURCE_STUDIO
    mine = _object(fields)
    layers = {COLOURS: _colours_layer(base, base_source, mine, locks)}
    layers.update({group: _field_layer(group, base, base_source, mine, locks[group]) for group in FIELD_BY_FIELD_GROUPS})
    layers.update({group: _personal_layer(group, base, base_source, mine) for group in PERSONAL_GROUPS})
    header = {"schema": STUDIO_LOOK_SCHEMA, "preset": base.get("preset", STUDIO_PRESET_ID)}
    look = {**header, **{group: value for group, (value, _source) in layers.items()}}
    return Resolution(look, {group: source for group, (_value, source) in layers.items()})


def resolved_answer(resolution: Optional[Resolution]) -> Dict[str, Any]:
    """``ResolvedStudioLook``: the look (null when every group is Studio's own), its sources and its tokens."""
    if resolution is None or all(source == SOURCE_STUDIO for source in resolution.sources.values()):
        return {
            "schema": STUDIO_LOOK_SCHEMA, "look": None,
            "sources": {group: SOURCE_STUDIO for group in GROUP_FIELDS}, "tokens": None,
        }
    colours = resolution.look[COLOURS]
    return {
        "schema": STUDIO_LOOK_SCHEMA, "look": resolution.look, "sources": dict(resolution.sources),
        "tokens": colours["tokens"] if isinstance(colours, dict) else None,
    }


def checked_resolution(stored: StoredStudioLook, workspace_id: UUID, user_id: int) -> Dict[str, Any]:
    """The look this person is painted with, checked: their layer is dropped when it no longer passes, then the
    workspace's, so a later change on one layer never paints an unchecked look."""
    for workspace_look, fields in ((stored.workspace_look, stored.fields), (stored.workspace_look, {})):
        resolution = resolve_layers(workspace_look, stored.locks, fields)
        errors = checked_look_errors(resolution.look)
        if not errors:
            return resolved_answer(resolution)
        logger.warning(
            "[StudioLook] workspace %s, user %s: a stored layer no longer passes (%s); painting without it",
            workspace_id, user_id, ", ".join(sorted({error["code"] for error in errors})),
        )
    return resolved_answer(None)


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def _workspace_look(row: Optional[ThemeWorkspaceSettings]) -> Optional[Dict[str, Any]]:
    look = None if row is None else row.studio_look
    return look if isinstance(look, dict) else None


def read_stored(db: Session, workspace_id: UUID, user_id: int) -> StoredStudioLook:
    """The workspace look and locks, and this person's fields and saved looks, in this workspace only."""
    row = settings_row(db, workspace_id)
    personal = looks_row(db, workspace_id, user_id, STUDIO_LOOK_THEME_ID)
    saved = None if personal is None else personal.looks
    return StoredStudioLook(
        workspace_look=_workspace_look(row),
        locks=locks_of(None if row is None else row.studio_look_locks),
        fields=_object(None if personal is None else personal.active),
        saved=saved if isinstance(saved, list) else [],
    )


def resolved_studio_look(db: Session, workspace_id: UUID, user_id: int) -> Dict[str, Any]:
    """``GET /api/themes/studio-look/resolved``: the look this person sees, for the first paint and the phone."""
    return checked_resolution(read_stored(db, workspace_id, user_id), workspace_id, user_id)


def studio_look_state(db: Session, ctx: Any, workspace_id: UUID, user_id: int) -> Dict[str, Any]:
    """``StudioLookState``: both layers, the presets, the fonts, the resolved look and whether the caller manages."""
    stored = read_stored(db, workspace_id, user_id)
    return {
        "workspace": {"look": stored.workspace_look, "locks": stored.locks},
        "mine": {"fields": stored.fields, "saved": stored.saved},
        "presets": presets_answer(),
        "fonts": fonts_answer(),
        "resolved": checked_resolution(stored, workspace_id, user_id),
        "mayManage": workspace_permission_granted(db, ctx, MANAGE_PERMISSION),
    }


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def _refusal(errors: List[Dict[str, Any]]) -> LooksError:
    return LooksError(UNPROCESSABLE, REFUSED.format(message=errors[0]["message"]), errors)


def changed_fields(before: Any, after: Any) -> List[str]:
    """The header field and groups that differ between two looks or two sets of fields (for the log, no values)."""
    old, new = _object(before), _object(after)
    return [field for field in COMPARED_FIELDS if (field in old, old.get(field)) != (field in new, new.get(field))]


def mine_errors(
    fields: Any, saved: Any, workspace_look: Optional[Mapping[str, Any]], locks: Mapping[str, bool],
    stored: Optional[StoredStudioLook] = None,
) -> List[Dict[str, Any]]:
    """Every refusal of a person's write: the format, then the look they would see, then colours a lock hides.

    With ``stored``, what the server already keeps is not checked again: fields sent back unchanged (a rename,
    a delete or a Save as) and saved looks kept as they were. A stored layer that no longer fits, after the
    workspace look or its locks changed, is dropped on every read, so it must never block those writes.
    """
    errors = fields_errors(fields) + saved_errors(saved, stored=stored.saved if stored is not None else ())
    if errors or (stored is not None and fields == stored.fields):
        return errors
    errors = checked_look_errors(resolve_layers(workspace_look, locks, fields).look)
    if locks[COLOURS] and fields.get(COLOURS) is not None:
        errors += colour_check_errors(fields[COLOURS], COLOURS)
    return dedupe(errors)


def save_my_studio_look(db: Session, workspace_id: UUID, user_id: int, fields: Any, saved: Any) -> List[str]:
    """Replace this person's fields and saved looks (both, every time); 422 ``LooksError`` for a failing look.

    Answers what changed, for the route's log line.
    """
    stored = read_stored(db, workspace_id, user_id)
    errors = mine_errors(fields, saved, stored.workspace_look, stored.locks, stored)
    if errors:
        raise _refusal(errors)
    values = {"looks": saved, "active": fields}
    try:
        write_looks_row(db, workspace_id, user_id, STUDIO_LOOK_THEME_ID, values)
    except IntegrityError:
        # Two saves raced to create the row: the other one won, so update it.
        db.rollback()
        write_looks_row(db, workspace_id, user_id, STUDIO_LOOK_THEME_ID, values)
    changed = changed_fields(stored.fields, fields)
    return changed + (["saved"] if stored.saved != saved else [])


def save_workspace_studio_look(
    db: Session, workspace_id: UUID, user_id: Optional[int], look: Optional[Dict[str, Any]], locks: Mapping[str, bool],
) -> List[str]:
    """Replace the workspace look (null: plain Studio) and its locks; 422 ``LooksError`` for a failing look.

    ``ThemeInstallError`` 409 when the settings row changed under the write. Answers what changed, for the log.
    """
    errors = [] if look is None else checked_look_errors(look)
    if errors:
        raise _refusal(errors)
    row = writable_settings_row(db, workspace_id, user_id)
    before_look, before_locks = _workspace_look(row), locks_of(row.studio_look_locks)
    wanted_locks = {group: bool(locks[group]) for group in LOCKABLE_GROUPS}
    row.studio_look, row.studio_look_locks, row.updated_by = look, wanted_locks, user_id
    db.commit()
    return changed_fields(before_look, look) + (["locks"] if before_locks != wanted_locks else [])


__all__ = [
    "MANAGE_PERMISSION", "Resolution", "StoredStudioLook", "changed_fields", "checked_resolution", "locks_of",
    "mine_errors", "read_stored", "resolve_layers", "resolved_answer", "resolved_studio_look",
    "save_my_studio_look", "save_workspace_studio_look", "studio_look_state",
]
