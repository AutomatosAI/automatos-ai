"""The module host's stored side (PRD-288 Wave 1, §9.2).

* ``ModulePackage``: one row for each module the install knows, keyed by the module's id
  (``<namespace>.<slug>``): its version, its manifest as it was checked, the text of each file it
  lists (path to text; none until the operator adds them), whether every file the manifest lists is
  stored (``all_files_stored``, set when the package is stored, after each file given was checked
  against its sha256), the signing key that verified it, and whether the operator has confirmed its
  services run. Install-wide: it has no workspace. ``files`` is deferred: the menu, the module list
  and the key's gate read a package on every request and never need the texts (up to
  ``MODULE_PACKAGE_MAX_BYTES`` each), so a read loads them only when it touches ``files``.
* ``WorkspaceModule``: one row for a workspace and a module: switched on or off, who switched it
  and when, and the board ticket of an open install request. It has no foreign key to
  ``module_packages``: a workspace's row outlives a removed package, switched off (removing a package
  ends the module in every workspace), so adding the package again finds it off with no key.

``sdk_api_keys.module_id`` (``core/models/sdk_api_keys.py``) marks a module's key.
``alembic/versions/prd288_w1_module_host_20261202.py`` creates all three;
``tests/test_prd288_w1_migration.py`` holds the model and the migration together.

Wave 3 (§11.2, §11.6) adds:

* ``ModuleRecord``: one row for each record a module keeps in a workspace, for every module: its type's name
  and its data (JSON, checked against the type when written, ``services/module_host/records``), when it was
  made and changed, and by whom: a person (``created_by``, ``updated_by``) or the module by its key
  (``created_by_key``, ``updated_by_key``: the key's id). ON DELETE CASCADE with the workspace.
* ``PageDocument``: one row for each version a workspace saves of a module's described page: the whole
  document, the digest of the default it was made from, its status and who decided it. Every save is a new row.
* ``WorkspaceModule.records_exported_at``: when the last export of the module's records here finished
  (D39: deleting a module's data needs one later than the newest change).
* ``WorkspaceModule.records_export_started_at``: when the export under way started. The server keeps it, and
  the last page of that export stamps ``records_exported_at`` from it, never from the client's cursor.

``alembic/versions/prd288_w3_records_and_pages_20261203.py`` makes them all;
``tests/test_prd288_w3_migration.py`` holds them together.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Index, Integer, String, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import deferred
from sqlalchemy.sql import func

from core.database.base import Base

MODULE_ID_MAX = 64
MODULE_VERSION_MAX = 32
SIGNING_KEY_ID_MAX = 64
RECORD_TYPE_MAX = 32
RECORD_KEY_ID_MAX = 64
PAGE_OWNER_KIND_MAX = 16
PAGE_ID_MAX = 32
PAGE_DIGEST_LENGTH = 64
PAGE_STATUS_MAX = 16
PAGE_NOTE_MAX = 500

# Who owns a page version: a module (by its id), or a workspace's dashboard (by its id, PRD-300 §5.4).
PAGE_OWNER_MODULE = "module"
PAGE_OWNER_DASHBOARD = "dashboard"
# A page version's status: the one shown, the one that waits for approval (D42), one a newer version replaced,
# one refused, one withdrawn (back to the default).
PAGE_SHOWN, PAGE_WAITING, PAGE_REPLACED, PAGE_REFUSED, PAGE_WITHDRAWN = "shown", "waiting", "replaced", "refused", "withdrawn"


class ModulePackage(Base):
    """A module the install knows: its manifest, its files and what the operator confirmed."""

    __tablename__ = "module_packages"

    module_id = Column(String(MODULE_ID_MAX), primary_key=True)
    version = Column(String(MODULE_VERSION_MAX), nullable=False)
    manifest = Column(JSONB, nullable=False)
    files = deferred(Column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")))
    all_files_stored = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    signed_key_id = Column(String(SIGNING_KEY_ID_MAX), nullable=True)
    services_confirmed = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    added_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class WorkspaceModule(Base):
    """A workspace's choice for one module: on or off, and its open install request."""

    __tablename__ = "workspace_modules"

    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True)
    module_id = Column(String(MODULE_ID_MAX), primary_key=True)
    is_on = Column(Boolean, nullable=False, default=False, server_default=text("false"))
    switched_on_at = Column(DateTime(timezone=True), nullable=True)
    switched_on_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    switched_off_at = Column(DateTime(timezone=True), nullable=True)
    install_request_task_id = Column(Integer, ForeignKey("board_tasks.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())
    records_exported_at = Column(DateTime(timezone=True), nullable=True)
    records_export_started_at = Column(DateTime(timezone=True), nullable=True)


class ModuleRecord(Base):
    """One record a module keeps in a workspace: its type and its data, checked against the type when written."""

    __tablename__ = "module_records"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    module_id = Column(String(MODULE_ID_MAX), nullable=False)
    type = Column(String(RECORD_TYPE_MAX), nullable=False)
    data = Column(JSONB, nullable=False)
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_by_key = Column(String(RECORD_KEY_ID_MAX), nullable=True)
    updated_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    updated_by_key = Column(String(RECORD_KEY_ID_MAX), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("ix_module_records_workspace_module_type_created", "workspace_id", "module_id", "type", "created_at"),
    )


def _one_page_row_with(status: str) -> Index:
    """A unique index so that a page has at most one row with ``status`` in a workspace."""
    return Index(f"uq_page_documents_one_{status}", "workspace_id", "owner_kind", "owner_id", "page_id",
                 unique=True, postgresql_where=text(f"status = '{status}'"))


class PageDocument(Base):
    """One version a workspace saved of a page, a module's described page or a dashboard: the whole document (one
    A2UI 1.0 createSurface message since PRD-300 Wave 2; ``prd300_w2_module_pages_a2ui_20261211`` converted the
    module pages' older rows), kept with its history (``services.page_documents.store``)."""

    __tablename__ = "page_documents"

    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    workspace_id = Column(PGUUID(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    owner_kind = Column(String(PAGE_OWNER_KIND_MAX), nullable=False)
    owner_id = Column(String(MODULE_ID_MAX), nullable=False)
    page_id = Column(String(PAGE_ID_MAX), nullable=False)
    document = Column(JSONB, nullable=False)
    default_digest = Column(String(PAGE_DIGEST_LENGTH), nullable=False)
    status = Column(String(PAGE_STATUS_MAX), nullable=False)
    note = Column(String(PAGE_NOTE_MAX), nullable=True)
    created_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    decided_by = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    decided_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_page_documents_owner_page_created", "workspace_id", "owner_kind", "owner_id", "page_id", "created_at"),
        _one_page_row_with(PAGE_SHOWN),
        _one_page_row_with(PAGE_WAITING),
    )


__all__ = [
    "MODULE_ID_MAX", "MODULE_VERSION_MAX", "PAGE_OWNER_DASHBOARD", "PAGE_OWNER_MODULE", "PAGE_REFUSED",
    "PAGE_REPLACED", "PAGE_SHOWN", "PAGE_WAITING", "PAGE_WITHDRAWN", "RECORD_TYPE_MAX", "SIGNING_KEY_ID_MAX",
    "ModuleRecord", "ModulePackage", "PageDocument", "WorkspaceModule",
]
