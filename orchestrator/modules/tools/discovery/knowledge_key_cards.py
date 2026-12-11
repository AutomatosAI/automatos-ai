"""PRD-299 wave 4: what the approval card of a knowledge write names, for every caller.

The knowledge writes name what they act on by ids the card cannot read for itself (a Deliverable's UUID, a
template's UUID) or by nothing at all (reprocess every document). ``subject_targets.resolve_targets`` asks this
module for their ``(found, missing)``, so a card names the thing by its name and says what will happen, and a call
about something that is not there is refused in the handler's own sentence before anybody is asked (F091):

- ``platform_delete_deliverable``: the Deliverable by its title and kind (any kind: a key's own limit on kinds is
  ``deliverable_key_writes.key_rule``'s);
- ``platform_add_deliverable_to_knowledge``: the Deliverable by its title and file kind; a file the knowledge base
  does not read is refused in ``owner_knowledge``'s sentence;
- ``platform_remove_deliverable_from_knowledge``: each knowledge document that will go, by its file name; none is
  refused as not in the knowledge base, and on a turn that reads only the shared a copy outside it answers the
  Deliverable as not found;
- ``platform_delete_template``: the template by its name and format;
- ``platform_reprocess_all_documents``: how many documents will be rebuilt from their sources;
- ``platform_generate_document`` (asks on a key's turn for a social image or video): the document's title, its
  format and its template.

A lookup that fails names nothing and is refused (``COULD_NOT_NAME``): nobody is asked about what could not be read.
Every other action passes through as it came.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

Targets = Tuple[List[Any], List[Any]]

SHOWN = 80  # characters of a name on the card (subject_targets.NAME_CHARS)
COULD_NOT_NAME = "What this call acts on could not be read, so nothing was asked or done. Try again."
DELIVERABLE = "Deliverable"
KNOWLEDGE_DOCUMENT = "knowledge document"
REBUILT = "{count} documents rebuilt from their sources"


def _target(param: str, ident: Any, noun: str, name: Optional[str] = None, label: Optional[str] = None,
            why: Optional[str] = None) -> Any:
    from modules.tools.execution.subject_targets import Target

    return Target(param, ident, noun, str(name)[:SHOWN] if name not in (None, "") else None, label, why)


def _one(target: Any) -> Targets:
    return [target], []


def _gone(param: str, ident: Any, noun: str, why: str) -> Targets:
    return [], [_target(param, ident, noun, why=why)]


def _deliverable_id(params: Mapping[str, Any]) -> Optional[str]:
    from modules.tools.discovery.deliverable_key_writes import DELIVERABLE_ID, deliverable_uuid

    return deliverable_uuid(params.get(DELIVERABLE_ID))


def _deleted_deliverable(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Targets:
    from modules.tools.discovery.deliverable_key_writes import DELIVERABLE_ID, NOT_FOUND, output_row

    ident = _deliverable_id(params)
    row = output_row(db, workspace_id, ident) if ident else None
    if row is None:
        return _gone(DELIVERABLE_ID, params.get(DELIVERABLE_ID), DELIVERABLE, NOT_FOUND)
    return _one(_target(DELIVERABLE_ID, ident, DELIVERABLE, row.title, f"{DELIVERABLE}, {row.artifact_type}"))


def _added_deliverable(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Targets:
    from modules.tools.discovery.deliverable_key_writes import DELIVERABLE_ID, NOT_FOUND, deliverable_row, extension_of
    from services.owner_knowledge import KNOWLEDGE_EXTENSIONS, NOT_A_DOCUMENT

    ident = _deliverable_id(params)
    row = deliverable_row(db, workspace_id, ident) if ident else None
    if row is None:
        return _gone(DELIVERABLE_ID, params.get(DELIVERABLE_ID), DELIVERABLE, NOT_FOUND)
    extension = extension_of(row)
    if extension not in KNOWLEDGE_EXTENSIONS:
        return _gone(DELIVERABLE_ID, ident, DELIVERABLE, NOT_A_DOCUMENT)
    return _one(_target(DELIVERABLE_ID, ident, DELIVERABLE, row.title,
                        f"{DELIVERABLE}, {extension.lstrip('.')} file, added to knowledge"))


def _removed_copies(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Targets:
    from modules.tools.discovery.deliverable_key_writes import (DELIVERABLE_ID, NOT_FOUND, NOT_IN_KNOWLEDGE,
                                                                copies_out_of_reach, deliverable_row,
                                                                knowledge_copies)

    ident = _deliverable_id(params)
    if not ident or deliverable_row(db, workspace_id, ident) is None:
        return _gone(DELIVERABLE_ID, params.get(DELIVERABLE_ID), DELIVERABLE, NOT_FOUND)
    copies = knowledge_copies(db, workspace_id, ident)
    if copies_out_of_reach(db, workspace_id, copies):
        return _gone(DELIVERABLE_ID, ident, DELIVERABLE, NOT_FOUND)
    if not copies:
        return _gone(DELIVERABLE_ID, ident, DELIVERABLE, NOT_IN_KNOWLEDGE)
    return [_target(DELIVERABLE_ID, copy.id, KNOWLEDGE_DOCUMENT, copy.filename) for copy in copies], []


def _deleted_template(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Targets:
    from modules.tools.discovery.template_key_deletes import TEMPLATE_ID, live_template, template_refusal

    refused = template_refusal(db, workspace_id, dict(params))
    template = None if refused else live_template(db, workspace_id, params.get(TEMPLATE_ID))
    if template is None:
        return _gone(TEMPLATE_ID, params.get(TEMPLATE_ID), "template", refused or COULD_NOT_NAME)
    return _one(_target(TEMPLATE_ID, str(template.id), "template", template.name, f"template, {template.format}"))


def _rebuilt_documents(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Targets:
    from modules.tools.discovery.document_reprocess_all_writes import NONE_TO_REPROCESS, documents_to_rebuild

    count = len(documents_to_rebuild(db, workspace_id, dict(params)))
    if not count:
        return _gone("", None, "documents", NONE_TO_REPROCESS)
    return _one(_target("", None, "documents", label=REBUILT.format(count=count)))


def _generated_document(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Targets:
    from modules.tools.discovery.template_key_deletes import live_template

    template = live_template(db, workspace_id, params.get("template_id")) if params.get("template_id") else None
    template_name = template.name if template is not None else params.get("template_name")
    made_from = f", from the template '{str(template_name)[:SHOWN]}'" if template_name else ""
    return _one(_target("title", None, "document", params.get("title"),
                        f"a {params.get('format')} document{made_from}"))


NAMERS: Dict[str, Callable[[Any, Any, Mapping[str, Any]], Targets]] = {
    "platform_delete_deliverable": _deleted_deliverable,
    "platform_add_deliverable_to_knowledge": _added_deliverable,
    "platform_remove_deliverable_from_knowledge": _removed_copies,
    "platform_delete_template": _deleted_template,
    "platform_reprocess_all_documents": _rebuilt_documents,
    "platform_generate_document": _generated_document,
}


def named_on_the_card(db: Any, workspace_id: Any, params: Any, action: Optional[str], found: List[Any],
                      missing: List[Any]) -> Targets:
    """``(found, missing)`` for the card of ``action``'s call, with what a knowledge write acts on named (see the
    module); any other action's as they came. New lists."""
    namer = NAMERS.get(action or "")
    if namer is None or not isinstance(params, Mapping):
        return list(found), list(missing)
    try:
        named, gone = namer(db, workspace_id, params)
    except Exception:  # noqa: BLE001 — logged; a card that cannot name what it asks about is not raised
        logger.exception("[knowledge-cards] could not name what %s acts on; nothing asked", action)
        return list(found), [*missing, _target("", None, "item", why=COULD_NOT_NAME)]
    return [*found, *named], [*missing, *gone]


__all__ = ["COULD_NOT_NAME", "NAMERS", "named_on_the_card"]
