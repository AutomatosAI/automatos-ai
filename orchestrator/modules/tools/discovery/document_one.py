"""``platform_list_documents`` with ``document_id``: one document, and what deleting it would remove (PRD-299 W4).

The answer ``GET /api/documents/{id}/delete-impact`` gives, through one function
(``services.document_delete_impact.delete_impact``). The id is applied after the caller's reach
(``handlers_documents._listed_query``): a document a team limits or a person keeps answers a server key, and a
room's turn, as none, and another workspace's document answers everyone as none. Listed, the answer gains
``delete_impact``: ``vector_chunks``, ``embeddings``, ``references`` (a count of the times it was used, never who
used it) and ``storage_freed_mb``; not listed, ``delete_impact`` is None. The route's ``workflows_affected`` and
``dependencies`` are always empty, so they are not copied.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

DELETE_IMPACT = "delete_impact"
MB_PLACES = 2
NOT_A_NUMBER = False


def document_number(said: Any) -> Union[int, None, bool]:
    """The document id the call names: an int (never a bool) or a text of digits; None when it names none;
    ``NOT_A_NUMBER`` (False) for anything else."""
    if said is None or said == "":
        return None
    if isinstance(said, bool):
        return NOT_A_NUMBER
    if isinstance(said, int):
        return said
    if isinstance(said, str) and said.strip().isascii() and said.strip().isdigit():
        return int(said.strip())
    return NOT_A_NUMBER


def impact_of(db: Any, document: Any) -> Dict[str, Any]:
    """What deleting ``document`` would remove, as the action answers it."""
    from services.document_delete_impact import delete_impact

    impact = delete_impact(db, document)
    return {**impact, "storage_freed_mb": round(impact["storage_freed_mb"], MB_PLACES)}


def with_delete_impact(db: Any, docs: List[Any], one: Optional[int], listed: Dict[str, Any]) -> Dict[str, Any]:
    """``listed`` with ``delete_impact`` when the call named one document (see the module); as it is otherwise."""
    if one is None:
        return listed
    return {**listed, DELETE_IMPACT: impact_of(db, docs[0]) if docs else None}


__all__ = ["DELETE_IMPACT", "NOT_A_NUMBER", "document_number", "impact_of", "with_delete_impact"]
