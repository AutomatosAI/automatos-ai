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
"""
from __future__ import annotations

from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import deferred
from sqlalchemy.sql import func

from core.database.base import Base

MODULE_ID_MAX = 64
MODULE_VERSION_MAX = 32
SIGNING_KEY_ID_MAX = 64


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


__all__ = ["MODULE_ID_MAX", "MODULE_VERSION_MAX", "SIGNING_KEY_ID_MAX", "ModulePackage", "WorkspaceModule"]
