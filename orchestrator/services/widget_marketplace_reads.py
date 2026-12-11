"""The widget Marketplace's reads, shared by its REST routes and the platform actions (PRD-299 wave 4).

``api/widget_marketplace.py`` serves each of these on its own route and the platform actions
(``modules/tools/discovery/handlers_widget_marketplace.py``) call the same functions, so a widget, a review and an
installation read the same way whoever asks:

- ``browse_widgets``: the published widgets, searched over name, display name and description, filtered by a
  category and pricing, sorted by popularity (install count), newest or rating, one page with the total. The
  featured widgets are its first page of ``popular`` with ``FEATURED_COUNT`` rows;
- ``visible_widget``: one widget by its id, published, or unpublished for whom ``may_see_unpublished`` allows;
- ``list_reviews``: one page of a widget's published reviews, newest first, with the total;
- ``installed_widgets``: the workspace's live installations, newest first, each with its widget's summary.
- ``widget_categories``: each category of the published widgets with how many hold it (draft and suspended widgets
  are not counted), read for ``GET /api/widget-marketplace/categories`` and ``platform_list_marketplace_categories``.

Rows are plain dicts with the fields the routes' response models name (dates as ``datetime``). Every read here only
reads.

The catalogue and its reviews are read by every workspace, so each row is built for one viewer (``viewer_id``, the
reader's ``users.id``; None for a call made for no known person): a widget's developer is named by display name only,
never by an email address (``api.marketplace_listing_fields.shown_name``), and a widget's ``developer_id`` and a
review's ``user_id`` are given only to that person (``api.widget_marketplace_people.person_id_for``), None to anyone
else.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy import desc, or_, text
from sqlalchemy.orm import Session

from api.marketplace_listing_fields import shown_name
from api.widget_marketplace_people import person_id_for
from core.models.marketplace_widget import MarketplaceWidget
from core.models.widget_installation import WidgetInstallation
from core.models.widget_review import WidgetReview

PUBLISHED = "published"
FEATURED_COUNT = 8
SORTS = ("popular", "newest", "rating")
PRICING_TYPES = ("free", "one_time", "subscription")
_ORDER = {"newest": MarketplaceWidget.published_at, "rating": MarketplaceWidget.rating_average}
_CATEGORIES = text("""
    SELECT cat, COUNT(*) AS cnt
    FROM marketplace_widgets, unnest(categories) AS cat
    WHERE status = :published
    GROUP BY cat
    ORDER BY cnt DESC, cat
""")

Row = Dict[str, Any]


def widget_summary(widget: MarketplaceWidget, viewer_id: Any = None) -> Row:
    """A widget's summary for ``viewer_id``, the fields of the routes' ``WidgetSummaryOut``."""
    return {
        "id": str(widget.id), "name": widget.name, "display_name": widget.display_name,
        "description": widget.description,
        "developer_id": person_id_for(widget.developer_id, viewer_id),
        "developer_name": shown_name(widget.developer_name), "version": widget.version,
        "pricing_type": widget.pricing_type,
        "price_cents": widget.price_cents, "currency": widget.currency, "icon_url": widget.icon_url,
        "categories": widget.categories, "keywords": widget.keywords, "install_count": widget.install_count or 0,
        "rating_average": float(widget.rating_average or 0), "rating_count": widget.rating_count or 0,
        "status": widget.status, "published_at": widget.published_at, "created_at": widget.created_at,
        "updated_at": widget.updated_at,
    }


def widget_detail(widget: MarketplaceWidget, viewer_id: Any = None) -> Row:
    """A widget whole for ``viewer_id``, the fields of the routes' ``WidgetDetailOut``."""
    return {
        **widget_summary(widget, viewer_id),
        "long_description": widget.long_description, "readme": widget.readme, "changelog": widget.changelog,
        "screenshots": widget.screenshots, "bundle_url": widget.bundle_url, "bundle_size": widget.bundle_size,
        "permissions": widget.permissions, "min_plan": widget.min_plan,
    }


def review_row(review: WidgetReview, viewer_id: Any = None) -> Row:
    """A review for ``viewer_id``, the fields of the routes' ``ReviewOut``: its writer's id to the writer only."""
    return {
        "id": str(review.id), "widget_id": str(review.widget_id), "user_id": person_id_for(review.user_id, viewer_id),
        "rating": review.rating, "title": review.title, "body": review.body,
        "is_verified_purchase": review.is_verified_purchase or False, "status": review.status,
        "created_at": review.created_at, "updated_at": review.updated_at,
    }


def browse_widgets(db: Session, *, search: Optional[str] = None, category: Optional[str] = None,
                   pricing: Optional[str] = None, sort: str = "popular", page: int = 1,
                   page_size: int = 20, viewer_id: Any = None) -> Tuple[List[Row], int]:
    """One page of the published widgets, as summaries for ``viewer_id``, and how many match in all."""
    query = db.query(MarketplaceWidget).filter(MarketplaceWidget.status == PUBLISHED)
    if search:
        like = f"%{search}%"
        query = query.filter(or_(MarketplaceWidget.name.ilike(like), MarketplaceWidget.display_name.ilike(like),
                                 MarketplaceWidget.description.ilike(like)))
    if category:
        query = query.filter(MarketplaceWidget.categories.any(category))
    if pricing:
        query = query.filter(MarketplaceWidget.pricing_type == pricing)
    query = query.order_by(desc(_ORDER.get(sort, MarketplaceWidget.install_count)))
    total = query.count()
    widgets = query.offset((page - 1) * page_size).limit(page_size).all()
    return [widget_summary(widget, viewer_id) for widget in widgets], total


def featured_widgets(db: Session, viewer_id: Any = None) -> List[Row]:
    """The featured widgets for ``viewer_id``: the first ``FEATURED_COUNT`` published widgets by install count."""
    rows, _total = browse_widgets(db, sort="popular", page=1, page_size=FEATURED_COUNT, viewer_id=viewer_id)
    return rows


def visible_widget(db: Session, widget_id: Any,
                   may_see_unpublished: Callable[[MarketplaceWidget], bool]) -> Optional[MarketplaceWidget]:
    """The widget with ``widget_id`` when it is published, or when ``may_see_unpublished`` allows it; else None."""
    widget = db.query(MarketplaceWidget).filter(MarketplaceWidget.id == widget_id).first()
    if widget is None:
        return None
    if widget.status != PUBLISHED and not may_see_unpublished(widget):
        return None
    return widget


def list_reviews(db: Session, widget_id: Any, *, page: int = 1, page_size: int = 20,
                 viewer_id: Any = None) -> Tuple[List[Row], int]:
    """One page of the widget's published reviews for ``viewer_id``, newest first, and how many it has in all."""
    query = db.query(WidgetReview).filter(WidgetReview.widget_id == widget_id, WidgetReview.status == PUBLISHED)
    total = query.count()
    reviews = (query.order_by(desc(WidgetReview.created_at))
               .offset((page - 1) * page_size).limit(page_size).all())
    return [review_row(review, viewer_id) for review in reviews], total


def installed_widgets(db: Session, workspace_id: Any, limit: Optional[int] = None,
                      viewer_id: Any = None) -> List[Row]:
    """The workspace's live installations, newest first (at most ``limit``; all when None), each with its widget's
    summary for ``viewer_id`` (None when the widget is gone)."""
    query = (db.query(WidgetInstallation)
             .filter(WidgetInstallation.workspace_id == workspace_id, WidgetInstallation.uninstalled_at.is_(None))
             .order_by(desc(WidgetInstallation.installed_at)))
    installations = query.limit(limit).all() if limit is not None else query.all()
    ids = {installation.widget_id for installation in installations}
    widgets = ({widget.id: widget for widget in db.query(MarketplaceWidget).filter(MarketplaceWidget.id.in_(ids))}
               if ids else {})
    return [_installation_row(installation, widgets.get(installation.widget_id), viewer_id)
            for installation in installations]


def _installation_row(installation: WidgetInstallation, widget: Optional[MarketplaceWidget], viewer_id: Any) -> Row:
    return {
        "id": str(installation.id), "widget_id": str(installation.widget_id),
        "workspace_id": str(installation.workspace_id),
        "user_id": str(installation.user_id) if installation.user_id else None,
        "installed_at": installation.installed_at, "last_used_at": installation.last_used_at,
        "use_count": installation.use_count or 0,
        "widget": widget_summary(widget, viewer_id) if widget is not None else None,
    }


def widget_categories(db: Any) -> List[Row]:
    """Each category of the published widgets with how many hold it, the most held first, then by name."""
    rows = db.execute(_CATEGORIES, {"published": PUBLISHED}).fetchall()
    return [{"name": row[0], "count": row[1]} for row in rows]


__all__ = ["FEATURED_COUNT", "PRICING_TYPES", "PUBLISHED", "SORTS", "browse_widgets", "featured_widgets",
           "installed_widgets", "list_reviews", "review_row", "visible_widget", "widget_categories", "widget_detail",
           "widget_summary"]
