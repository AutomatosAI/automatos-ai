"""When a workspace's secret was set, and by whom (PRD-293 US-210, §4.7).

A workspace's model key (``user_api_keys``) and a channel's credentials (``channel_connections``) record when
a person last set them and who, as an install-wide setting does (``system_settings.set_at``, ``set_by``,
US-109): two nullable columns, ``set_at`` and ``set_by`` (the person's ``users.id``, no foreign key). A read
returns ``set_at`` and the person's name, never the secret.

A write with no person behind it (the install's API key, Auto acting on its own) records neither: both are
left empty, so no earlier person is named for a secret they did not set.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import Column, DateTime, Integer


class SecretSetColumns:
    """Declarative mixin: when a person last set the row's secret (``set_at``) and who (``set_by``)."""

    set_at = Column(DateTime(timezone=True), nullable=True)
    set_by = Column(Integer, nullable=True)


def secret_set_values(user_pk: Optional[int]) -> Dict[str, Any]:
    """The ``set_at`` and ``set_by`` a write of a secret stores: now and ``user_pk`` when a person wrote it,
    else neither (both None)."""
    if user_pk is None:
        return {"set_at": None, "set_by": None}
    return {"set_at": datetime.now(timezone.utc), "set_by": user_pk}


__all__ = ["SecretSetColumns", "secret_set_values"]
