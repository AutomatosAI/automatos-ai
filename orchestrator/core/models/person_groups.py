"""PRD-320 US-301: the groups an organisation's own identity provider says a person is in, as their last sign-in had them.

One row for each person and provider. A sign-in writes the whole of it again, so a group that was taken away is gone with it.
``sent`` is false when that sign-in said nothing about groups: a provider may leave them out when there are many. Then the person
is in none, and an admin sees why. The Alembic revision ``prd320_w3_approvals_20261225`` declares the same names."""
from __future__ import annotations

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import JSONB

from core.database.base import Base
from core.models.user_identities import ISSUER_MAX


class PersonGroups(Base):
    __tablename__ = "person_groups"

    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    issuer = Column(String(ISSUER_MAX), primary_key=True)
    names = Column(JSONB, nullable=False)
    sent = Column(Boolean, nullable=False)
    read_at = Column(DateTime(timezone=True), nullable=False)


__all__ = ["PersonGroups"]
