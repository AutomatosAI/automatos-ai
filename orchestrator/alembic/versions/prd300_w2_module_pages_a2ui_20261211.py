"""A module's stored page versions become A2UI 1.0 messages (11 Dec 2026). THIS CHANGES EXISTING DATA.

PRD-300, dashboards, Wave 2 (§5.12, US-220): a module's page is stored and served as one A2UI 1.0 ``createSurface``
message on core's catalogue. The versions workspaces saved before this release are rows of ``page_documents`` in the
old format, ``automatos-page/v1``. This revision rewrites ``page_documents.document`` of those rows, and nothing else:

* only a row of a module's page (``owner_kind`` ``module``): a dashboard's rows are never read or written;
* only a row whose document is in the old format: it says ``"format": "automatos-page/v1"`` and holds no key but
  ``format``, ``components`` and ``locked`` (the old format's own check took no other, so a key beyond them is a row
  someone wrote by hand, and rewriting it would lose that key). A document that has ``createSurface`` is already
  A2UI and is skipped, so a second run changes nothing. Any other document is left exactly as it is and counted in
  the log line: the page's read converts or refuses it as the application does;
* only the ``document`` column: ``default_digest``, the status and every other column keep their values, so a
  version is not called out of date because of this move.

A row is converted as the application converts it (``services.a2ui_pages.convert.from_page_v1``), with the page's
surface id (``services.module_host.page_format.module_surface_id``). Migrations here import no application code (the
neighbouring data migrations read and write with their own SQL and constants), so this file carries its own copy of
both; ``tests/test_prd300_w2_module_pages_migration.py`` holds each copy equal to the application's. The copy never
fails on what it reads: a value off v1's form is carried as it is.

Rows are read in batches of ``BATCH_SIZE`` by id, and each converted row is written by its id; every statement
uses bound parameters. A database without the table (one ``create_all`` never built) is left as it is. No DDL.

The downgrade does nothing: the application of this release reads both forms, and the release before it reads only
the old one, so a downgrade of the code needs a backup of the rows taken before this ran. Rows saved after it are
A2UI and have no old form to go back to.

Revision ID: prd300_w2_module_pages_a2ui_20261211
Revises: prd300_w2_feed_tried_at_20261211
Create Date: 2026-12-11
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Mapping, Tuple

import sqlalchemy as sa
from alembic import op

revision = "prd300_w2_module_pages_a2ui_20261211"
down_revision = "prd300_w2_feed_tried_at_20261211"
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

TAG = "[prd300_w2_module_pages_a2ui]"
TABLE = "page_documents"
MODULE_OWNER = "module"
BATCH_SIZE = 200
FIRST_ID = "00000000-0000-0000-0000-000000000000"

SELECT_BATCH = sa.text(
    "SELECT id, owner_id, page_id, document FROM page_documents "
    "WHERE owner_kind = :owner_kind AND id > CAST(:after AS uuid) ORDER BY id LIMIT :limit"
)
UPDATE_DOCUMENT = sa.text(
    "UPDATE page_documents SET document = CAST(:document AS jsonb) "
    "WHERE id = CAST(:id AS uuid) AND owner_kind = :owner_kind"
)

# --------------------------------------------------------------------------- the copy of the application's rules
# services.a2ui_pages: the message, the catalogue and the Button's events.
A2UI_VERSION = "1.0"
CATALOG_ID = "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json"
VERSION_KEY, CREATE_KEY = "version", "createSurface"
SURFACE_KEY, CATALOG_KEY, COMPONENTS_KEY = "surfaceId", "catalogId", "components"
PAGE_EXTENSION, LOCKED_KEY = "app_automatos_page", "locked"
ID_KEY, COMPONENT_KEY, CHILDREN_KEY = "id", "component", "children"
EVENT_KEY, NAME_KEY, CONTEXT_KEY = "event", "name", "context"
RECORD_ACTION, OPEN_PAGE, OPEN_ROOM, OPEN_TICKET = "record_action", "open_page", "open_room", "open_ticket"
ACTION_KEY, PAGE_KEY, FIELD_KEY = "action", "page", "field"
# automatos-page/v1.
V1_FORMAT_KEY, V1_FORMAT = "format", "automatos-page/v1"
V1_COMPONENTS_KEY, V1_LOCKED_KEY = "components", "locked"
V1_ACTION_KEY, V1_OPEN_KEY = "action", "open"
V1_KEYS = frozenset((V1_FORMAT_KEY, V1_COMPONENTS_KEY, V1_LOCKED_KEY))
OPEN_EVENTS = {"room": OPEN_ROOM, "ticket": OPEN_TICKET}
BUTTON = "Button"
HYPHEN, UNDERSCORE = "-", "_"
# services.module_host: a module id is <namespace>.<slug>; the page's surface id.
ID_SEPARATOR = "."
SURFACE_PREFIX, PAGE_SEPARATOR = "module_", "__"

CONVERTED, ALREADY, LEFT = "converted", "already", "left"


def module_surface_id(module_id: str, page_id: str) -> str:
    """The copy of ``page_format.module_surface_id``: ``module_<namespace>_<slug>__<page id>``, hyphens as
    underscores."""
    namespace, _, slug = module_id.partition(ID_SEPARATOR)
    return (SURFACE_PREFIX + namespace + UNDERSCORE + slug.replace(HYPHEN, UNDERSCORE) + PAGE_SEPARATOR
            + page_id.replace(HYPHEN, UNDERSCORE))


def from_page_v1(document: Mapping[str, Any], *, surface_id: str) -> Dict[str, Any]:
    """The copy of ``a2ui_pages.convert.from_page_v1``: the v1 page as one A2UI 1.0 ``createSurface`` message."""
    components = document.get(V1_COMPONENTS_KEY) or []
    create: Dict[str, Any] = {
        SURFACE_KEY: surface_id,
        CATALOG_KEY: CATALOG_ID,
        COMPONENTS_KEY: [_component(item) for item in components] if isinstance(components, list)
        else _copied(components),
    }
    if V1_LOCKED_KEY in document:
        create["metadata"] = {"extensions": {PAGE_EXTENSION: {LOCKED_KEY: _copied(document[V1_LOCKED_KEY])}}}
    return {VERSION_KEY: A2UI_VERSION, CREATE_KEY: create}


def _id(value: Any) -> Any:
    return value.replace(HYPHEN, UNDERSCORE) if isinstance(value, str) else value


def _component(item: Any) -> Any:
    if not isinstance(item, Mapping):
        return _copied(item)
    converted: Dict[str, Any] = {}
    for key, value in item.items():
        if key == ID_KEY:
            converted[key] = _id(value)
        elif key == CHILDREN_KEY and isinstance(value, list):
            converted[key] = [_id(child) for child in value]
        elif item.get(COMPONENT_KEY) == BUTTON and key in (V1_ACTION_KEY, V1_OPEN_KEY):
            converted[ACTION_KEY] = _button_action(key, value)
        else:
            converted[key] = _copied(value)
    return converted


def _event(name: str, context: Mapping[str, Any]) -> Dict[str, Any]:
    return {EVENT_KEY: {NAME_KEY: name, CONTEXT_KEY: dict(context)}}


def _button_action(key: str, value: Any) -> Dict[str, Any]:
    if key == V1_ACTION_KEY:
        return _event(RECORD_ACTION, {ACTION_KEY: _copied(value)})
    if isinstance(value, Mapping) and len(value) == 1:
        (target, named), = value.items()
        if target in OPEN_EVENTS and isinstance(named, Mapping):
            return _event(OPEN_EVENTS[target], {FIELD_KEY: named.get(FIELD_KEY)})
    return _event(OPEN_PAGE, {PAGE_KEY: _copied(value)})


def _copied(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copied(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copied(item) for item in value]
    return value


# --------------------------------------------------------------------------- the rows


def form_of(document: Any) -> str:
    """``CONVERTED`` for a document in the old format with only its keys (it will be), ``ALREADY`` for one that has
    ``createSurface``, ``LEFT`` for anything else, an old-format document with a key beyond ``V1_KEYS`` too."""
    if isinstance(document, Mapping) and document.get(V1_FORMAT_KEY) == V1_FORMAT:
        return CONVERTED if set(document) <= V1_KEYS else LEFT
    if isinstance(document, Mapping) and CREATE_KEY in document:
        return ALREADY
    return LEFT


def _convert_batch(bind, rows) -> Dict[str, int]:
    """Each row of one batch converted (and written by its id) or counted as already A2UI or left."""
    counts = {CONVERTED: 0, ALREADY: 0, LEFT: 0}
    for row_id, owner_id, page_id, document in rows:
        form = form_of(document)
        counts[form] += 1
        if form != CONVERTED:
            continue
        converted = from_page_v1(document, surface_id=module_surface_id(owner_id, page_id))
        bind.execute(UPDATE_DOCUMENT, {"document": json.dumps(converted), "id": str(row_id),
                                       "owner_kind": MODULE_OWNER})
    return counts


def convert_rows(bind) -> Tuple[int, int, int]:
    """Every row of a module's page, read in batches by id: ``(converted, already A2UI, left as they were)``."""
    totals = {CONVERTED: 0, ALREADY: 0, LEFT: 0}
    after = FIRST_ID
    while True:
        rows = bind.execute(SELECT_BATCH, {"owner_kind": MODULE_OWNER, "after": after, "limit": BATCH_SIZE}).all()
        if not rows:
            break
        for form, count in _convert_batch(bind, rows).items():
            totals[form] += count
        after = str(rows[-1][0])
    return totals[CONVERTED], totals[ALREADY], totals[LEFT]


def upgrade() -> None:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table(TABLE):
        logger.info("%s no %s table: nothing to convert", TAG, TABLE)
        return
    converted, already, left = convert_rows(bind)
    logger.info("%s %d module page version(s) converted to A2UI, %d already A2UI, %d left as they were (neither "
                "form)", TAG, converted, already, left)


def downgrade() -> None:
    """No-op: the rows stay A2UI (see the module docstring)."""
