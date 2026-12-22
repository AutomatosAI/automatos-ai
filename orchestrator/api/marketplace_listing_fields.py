"""What a Marketplace listing shows about who made an item and how it starts.

Marketplace listings (``GET /api/marketplace/items``, ``/featured`` and
``/items/{item_id}``) and the widget catalogue (``api/widget_marketplace.py``)
are read by members of every workspace, so:

- the creator, or a widget's developer, is named by display name only, never
  by an email address;
- a Playbook card's ``schedule_config`` carries no trigger address or signing
  secret, so nobody can start the submitter's own Playbook from a listing.
"""
import re
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from core.models.core import User as UserModel

# An email address inside a name: an "@" with text on both sides and no space beside it, alone or within
# brackets ("Ana <ana@example.com>"). A display name such as "Ana @ Studio" holds none, and is shown.
EMAIL_ADDRESS = re.compile(r"[^@\s<>]+@[^@\s<>]+")
# The keys of ``schedule_config`` that start a Playbook from outside: its
# trigger address and the secret that signs a call to it.
TRIGGER_ADDRESS_KEYS = ("webhook_id", "webhook_secret")


def shown_name(name: Optional[str]) -> Optional[str]:
    """*name* if it reads as a display name; None when empty or when it holds an email address."""
    text = (name or "").strip()
    if not text or EMAIL_ADDRESS.search(text):
        return None
    return text


def creator_display_name(db: Session, creator_id: Optional[int], fallback: Optional[str] = None) -> Optional[str]:
    """The display name a listing shows for its creator, or None.

    With a creator row, its ``name``; with no creator id or no such row,
    *fallback* (an agent's ``created_by``). An email address is never shown.
    """
    if creator_id:
        creator = db.query(UserModel).filter(UserModel.id == creator_id).first()
        if creator:
            return shown_name(creator.name)
    return shown_name(fallback)


def card_schedule_config(schedule_config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A copy of a Playbook's ``schedule_config`` without its trigger address and secret."""
    if not isinstance(schedule_config, dict):
        return schedule_config
    return {key: value for key, value in schedule_config.items() if key not in TRIGGER_ADDRESS_KEYS}
