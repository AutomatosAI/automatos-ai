"""One extracted knowledge item, a formula, a table or an image: its details, and its removal.

Each kind has a table of its own with ids of its own, so an item is named by its kind and its id.
"""
from __future__ import annotations

from typing import Any

from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

_REMOVE = {
    "formula": text("""
        DELETE FROM kb_formulas WHERE id = :item_id AND workspace_id = :workspace_id RETURNING knowledge_item_id
    """),
    "table": text("""
        DELETE FROM kb_tables WHERE id = :item_id AND workspace_id = :workspace_id RETURNING knowledge_item_id
    """),
    "image": text("""
        DELETE FROM kb_images WHERE id = :item_id AND workspace_id = :workspace_id RETURNING knowledge_item_id
    """),
}
ITEM_KINDS = frozenset(_REMOVE)

# An item from an upload to this API has a catalog entry of its own (source_type 'extraction'), a copy of
# its text that agents search. An item from the document library hangs on the document's entry, which stays.
# So does an entry that something else still hangs on: deleting it would take that along.
_REMOVE_OWN_ENTRY = text("""
    DELETE FROM knowledge_items entry
    WHERE entry.id = :entry_id AND entry.workspace_id = :workspace_id AND entry.source_type = 'extraction'
      AND NOT EXISTS (SELECT 1 FROM kb_formulas f WHERE f.knowledge_item_id = entry.id)
      AND NOT EXISTS (SELECT 1 FROM kb_tables t WHERE t.knowledge_item_id = entry.id)
      AND NOT EXISTS (SELECT 1 FROM kb_images i WHERE i.knowledge_item_id = entry.id)
""")


def remove_item(db: Session, workspace_id: Any, kind: str, item_id: int) -> bool:
    """Delete the workspace's item, and the catalog entry only it had. False when the workspace has no such
    item. ``kind`` is one of ``ITEM_KINDS``. The caller commits."""
    removed = db.execute(_REMOVE[kind], {"item_id": item_id, "workspace_id": workspace_id}).fetchone()
    if removed is None:
        return False
    db.execute(_REMOVE_OWN_ENTRY, {"entry_id": removed.knowledge_item_id, "workspace_id": workspace_id})
    return True


def formula_details(db: Session, workspace_id: Any, item_id: int) -> dict:
    """Fetch one formula row as the response dict (404 if missing)."""
    query = text("""
        SELECT
            id,
            knowledge_item_id,
            latex,
            mathml,
            ascii_math,
            variables,
            operators,
            complexity_level,
            formula_type,
            domain,
            created_at
        FROM kb_formulas
        WHERE id = :item_id AND workspace_id = :workspace_id
    """)
    result = db.execute(query, {"item_id": item_id, "workspace_id": workspace_id}).fetchone()
    if not result:
        raise HTTPException(status_code=404, detail="Formula not found")

    return {
        "id": result.id,
        "kb_type": "formula",
        "latex": result.latex,
        "mathml": result.mathml,
        "ascii_math": result.ascii_math,
        "variables": result.variables,
        "operators": result.operators,
        "complexity_level": result.complexity_level,
        "formula_type": result.formula_type,
        "domain": result.domain,
        "created_at": result.created_at
    }


def table_details(db: Session, workspace_id: Any, item_id: int) -> dict:
    """Fetch one table row as the response dict (404 if missing)."""
    query = text("""
        SELECT
            id,
            knowledge_item_id,
            headers,
            row_count,
            column_count,
            markdown_representation,
            csv_data,
            json_data,
            created_at
        FROM kb_tables
        WHERE id = :item_id AND workspace_id = :workspace_id
    """)
    result = db.execute(query, {"item_id": item_id, "workspace_id": workspace_id}).fetchone()
    if not result:
        raise HTTPException(status_code=404, detail="Table not found")

    return {
        "id": result.id,
        "kb_type": "table",
        "headers": result.headers,
        "row_count": result.row_count,
        "column_count": result.column_count,
        "markdown": result.markdown_representation,
        "csv": result.csv_data,
        "json_data": result.json_data,
        "created_at": result.created_at
    }


def image_details(db: Session, workspace_id: Any, item_id: int) -> dict:
    """Fetch one image row as the response dict (404 if missing)."""
    query = text("""
        SELECT
            id,
            knowledge_item_id,
            width,
            height,
            format,
            description,
            caption,
            alt_text,
            detected_objects,
            detected_text,
            storage_path,
            created_at
        FROM kb_images
        WHERE id = :item_id AND workspace_id = :workspace_id
    """)
    result = db.execute(query, {"item_id": item_id, "workspace_id": workspace_id}).fetchone()
    if not result:
        raise HTTPException(status_code=404, detail="Image not found")

    return {
        "id": result.id,
        "kb_type": "image",
        "width": result.width,
        "height": result.height,
        "format": result.format,
        "description": result.description,
        "caption": result.caption,
        "alt_text": result.alt_text,
        "detected_objects": result.detected_objects,
        "detected_text": result.detected_text,
        "storage_path": result.storage_path,
        "created_at": result.created_at
    }


__all__ = ["ITEM_KINDS", "formula_details", "image_details", "remove_item", "table_details"]
