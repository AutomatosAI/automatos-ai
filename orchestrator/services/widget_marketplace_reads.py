"""The widget Marketplace's categories, read for ``GET /api/widget-marketplace/categories``
(``api/widget_marketplace.py``) and for ``platform_list_marketplace_categories``
(``modules/tools/discovery/handlers_marketplace_catalogue.py``): one query for both.

A category is a name in a published widget's ``categories``; draft and suspended widgets are not counted.
"""
from __future__ import annotations

from typing import Any, Dict, List

from sqlalchemy import text

PUBLISHED = "published"

_CATEGORIES = text("""
    SELECT cat, COUNT(*) AS cnt
    FROM marketplace_widgets, unnest(categories) AS cat
    WHERE status = :published
    GROUP BY cat
    ORDER BY cnt DESC, cat
""")


def widget_categories(db: Any) -> List[Dict[str, Any]]:
    """Each category of the published widgets with how many hold it, the most held first, then by name."""
    rows = db.execute(_CATEGORIES, {"published": PUBLISHED}).fetchall()
    return [{"name": row[0], "count": row[1]} for row in rows]


__all__ = ["PUBLISHED", "widget_categories"]
