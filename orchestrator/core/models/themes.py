"""PRD-261: installable themes — every table Phase A and the minimal Marketplace (C) need.

* ``theme_packages``: one row per theme version. A workspace's private upload
  (``owner_type`` 'workspace', ``workspace_id`` set) or a Marketplace submission
  (``owner_type`` 'marketplace', no workspace). ``digest`` is the sha256 of the
  package's file list; it has a plain index, never a global unique, because two
  workspaces may upload the same bytes and a private package may later be
  submitted to the Marketplace. The partial unique indexes keep a version and a
  digest unique within one workspace, and within the Marketplace. ``source`` is NULL
  for a row this install made and ``'cloud'`` for a Marketplace row a Sync with
  Automatos Cloud wrote (PRD-270; a CHECK allows nothing else).
* ``theme_publishers``: who owns a publisher name (``automatos`` is reserved).
* ``theme_installations``: a workspace's installs, by reference to a package.
  ``previous_package_id`` is where a rollback goes, ``pending_package_id`` an
  update that is waiting, ``pinned_version`` a version the workspace holds. At most
  one active row (``uninstalled_at`` IS NULL) per workspace and theme, and at most
  one active default per workspace.
* ``theme_choices``: a member's theme choice in one workspace.
* ``theme_looks``: a member's saved looks for one theme in one workspace.
* ``theme_opt_ins``: a member's opt-in to run one private package version.
* ``theme_workspace_settings``: one row per workspace (the PRD §5 admin controls).
  ``private_uploads`` NULL means the edition default. ``studio_look`` and ``studio_look_locks``
  (PRD-301) hold the workspace's Studio look and its locks, NULL for plain Studio and no lock.
* ``theme_revocations``: a digest, or a theme id with an optional version range,
  marked ``warn`` or ``disable``. ``origin`` is ``local`` (written here) or ``feed``
  (pulled from the hosted revocation feed under the hosted row's id). At most one live
  ``local`` row per target and level: a partial unique index over the target with each
  NULL read as '' (a unique index counts NULLs as distinct, so the bare columns would
  never collide). A ``feed`` row, or a lifted one, may repeat a live ``local`` row.
* ``theme_revocation_sync``: the one row (``id`` 1) the local edition's feed pull writes.
* ``theme_review_events``: the review history of one package.

JSON columns are ``JSON().with_variant(JSONB(), "postgresql")`` and id columns the
portable ``Uuid``, so the tables also build under SQLite in the unit tests. The
``prd261_themes`` migration creates the first nine, ``prd261_revocation_feed`` adds
``theme_revocations.origin``, its live-local unique index and ``theme_revocation_sync``,
``prd270_w1_cloud_sync`` adds ``theme_packages.source`` and its CHECK,
``prd301_studio_look_20261212`` adds ``theme_workspace_settings.studio_look`` and ``studio_look_locks``, and
``tests/test_prd261_theme_models.py`` holds the migrations and the models together.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    false,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func

from core.database.base import Base

__all__ = [
    "ThemePackage",
    "ThemePublisher",
    "ThemeInstallation",
    "ThemeChoice",
    "ThemeLook",
    "ThemeOptIn",
    "ThemeWorkspaceSettings",
    "ThemeRevocation",
    "ThemeRevocationSync",
    "ThemeReviewEvent",
    "THEME_OWNER_TYPES",
    "THEME_PACKAGE_STATUSES",
    "THEME_PACKAGE_STATUS_DEFAULT",
    "THEME_SCAN_VERDICTS",
    "THEME_SCAN_VERDICT_DEFAULT",
    "THEME_PRIVATE_UPLOAD_VALUES",
    "THEME_INSTALL_ROLE_DEFAULT",
    "THEME_REVOCATION_LEVELS",
    "THEME_REVOCATION_ORIGIN_FEED",
    "THEME_REVOCATION_ORIGIN_LOCAL",
    "THEME_REVOCATION_ORIGINS",
    "THEME_REVOCATION_SYNC_ROW_ID",
    "THEME_REVIEW_EVENTS",
    "THEME_SOURCE_CLOUD",
]

THEME_OWNER_TYPES = ("marketplace", "workspace")
THEME_PACKAGE_STATUSES = ("pending", "approved", "rejected", "deactivated")
THEME_PACKAGE_STATUS_DEFAULT = "pending"
THEME_SCAN_VERDICTS = ("pass", "review_required", "blocked", "not_run")
THEME_SCAN_VERDICT_DEFAULT = "not_run"
# NULL in the column means "the edition default" (THEMES_PRIVATE_UPLOAD, A-07e).
THEME_PRIVATE_UPLOAD_VALUES = ("on", "off")
THEME_INSTALL_ROLE_DEFAULT = "workspace:manage"
THEME_REVOCATION_LEVELS = ("warn", "disable")
# Where a revocation row came from: written in this install, or pulled from the hosted feed.
THEME_REVOCATION_ORIGIN_LOCAL = "local"
THEME_REVOCATION_ORIGIN_FEED = "feed"
THEME_REVOCATION_ORIGINS = (THEME_REVOCATION_ORIGIN_LOCAL, THEME_REVOCATION_ORIGIN_FEED)
# theme_revocation_sync holds exactly one row, this id.
THEME_REVOCATION_SYNC_ROW_ID = 1
# The events C-01..C-03 write. Not a CHECK: a later review stage adds one without a migration.
THEME_REVIEW_EVENTS = ("submitted", "scanned", "approved", "rejected", "deactivated")
# theme_packages.source of a Marketplace row a Sync with Automatos Cloud wrote (PRD-270);
# NULL is this install's own row.
THEME_SOURCE_CLOUD = "cloud"

THEME_ID_LENGTH = 128  # "publisher/slug"
THEME_VERSION_LENGTH = 64
THEME_DIGEST_LENGTH = 64  # sha256, lowercase hex
THEME_PUBLISHER_LENGTH = 64
THEME_CHOICE_LENGTH = 64  # 'classic' | 'studio' | 'builtin:<id>' | an install id
THEME_STATUS_LENGTH = 16
THEME_ROLE_LENGTH = 64
THEME_VERSION_RANGE_LENGTH = 128
THEME_EVENT_LENGTH = 32

# The partial indexes' predicates, the same on Postgres and SQLite.
WORKSPACE_OWNED = "owner_type = 'workspace'"
MARKETPLACE_OWNED = "owner_type = 'marketplace'"
ACTIVE_INSTALLATION = "uninstalled_at IS NULL"
ACTIVE_DEFAULT = "is_default AND uninstalled_at IS NULL"
LIVE_LOCAL_REVOCATION = f"lifted_at IS NULL AND origin = '{THEME_REVOCATION_ORIGIN_LOCAL}'"
# A revocation's target with each NULL read as '': NULLs are distinct in a unique index.
REVOCATION_TARGET_TERMS = ("COALESCE(digest, '')", "COALESCE(theme_id, '')", "COALESCE(version_range, '')")

OWNER_MATCHES_WORKSPACE = (
    "(owner_type = 'workspace' AND workspace_id IS NOT NULL) "
    "OR (owner_type = 'marketplace' AND workspace_id IS NULL)"
)
PRIVATE_UPLOADS_CHECK = "private_uploads IS NULL OR private_uploads IN ('on', 'off')"
REVOCATION_TARGET = (
    "(digest IS NOT NULL AND theme_id IS NULL AND version_range IS NULL) "
    "OR (digest IS NULL AND theme_id IS NOT NULL)"
)
SYNC_SINGLE_ROW = f"id = {THEME_REVOCATION_SYNC_ROW_ID}"
SOURCE_IS_CLOUD_MARKETPLACE = f"source IS NULL OR (source = '{THEME_SOURCE_CLOUD}' AND {MARKETPLACE_OWNED})"


def _in_list(column: str, values: tuple) -> str:
    quoted = ", ".join(f"'{v}'" for v in values)
    return f"{column} IN ({quoted})"


def _json_type():
    return JSON().with_variant(JSONB(), "postgresql")


def _partial_unique(name: str, predicate: str, *columns: Any) -> Index:
    """A unique index over ``columns`` (column names, or ``text()`` expressions) where ``predicate`` holds."""
    where = text(predicate)
    return Index(name, *columns, unique=True, postgresql_where=where, sqlite_where=where)


def _id_column() -> Column:
    return Column(Uuid(as_uuid=True), primary_key=True, default=uuid4)


def _workspace_column(nullable: bool = False) -> Column:
    return Column(Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=nullable)


def _user_column(ondelete: str, nullable: bool = True) -> Column:
    # Integer, matching users.id; resolve it with core.auth.principal.resolve_user_pk.
    return Column(Integer, ForeignKey("users.id", ondelete=ondelete), nullable=nullable)


def _package_column(ondelete: str, nullable: bool) -> Column:
    return Column(Uuid(as_uuid=True), ForeignKey("theme_packages.id", ondelete=ondelete), nullable=nullable)


def _created_at() -> Column:
    return Column(DateTime(timezone=True), nullable=False, server_default=func.now())


def _updated_at() -> Column:
    return Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())


class ThemePackage(Base):
    """One version of a theme: a workspace's private upload or a Marketplace submission."""

    __tablename__ = "theme_packages"
    __table_args__ = (
        CheckConstraint(_in_list("owner_type", THEME_OWNER_TYPES), name="ck_theme_packages_owner_type"),
        CheckConstraint(OWNER_MATCHES_WORKSPACE, name="ck_theme_packages_owner_workspace"),
        CheckConstraint(_in_list("status", THEME_PACKAGE_STATUSES), name="ck_theme_packages_status"),
        CheckConstraint(_in_list("scan_verdict", THEME_SCAN_VERDICTS), name="ck_theme_packages_scan_verdict"),
        CheckConstraint(SOURCE_IS_CLOUD_MARKETPLACE, name="ck_theme_packages_source"),
        Index("ix_theme_packages_workspace_id", "workspace_id"),
        Index("ix_theme_packages_theme_id", "theme_id"),
        Index("ix_theme_packages_digest", "digest"),
        Index("ix_theme_packages_status", "status"),
        Index("ix_theme_packages_submitted_by", "submitted_by"),
        _partial_unique(
            "uq_theme_packages_workspace_version", WORKSPACE_OWNED, "workspace_id", "theme_id", "version",
        ),
        _partial_unique("uq_theme_packages_workspace_digest", WORKSPACE_OWNED, "workspace_id", "digest"),
        _partial_unique("uq_theme_packages_marketplace_version", MARKETPLACE_OWNED, "theme_id", "version"),
        _partial_unique("uq_theme_packages_marketplace_digest", MARKETPLACE_OWNED, "digest"),
        {"extend_existing": True},
    )

    id = _id_column()
    theme_id = Column(String(THEME_ID_LENGTH), nullable=False)
    version = Column(String(THEME_VERSION_LENGTH), nullable=False)
    owner_type = Column(String(THEME_STATUS_LENGTH), nullable=False)
    workspace_id = _workspace_column(nullable=True)
    digest = Column(String(THEME_DIGEST_LENGTH), nullable=False)
    manifest = Column(_json_type(), nullable=False)
    file_manifest = Column(_json_type(), nullable=False)
    storage_prefix = Column(String, nullable=False)
    status = Column(
        String(THEME_STATUS_LENGTH), nullable=False,
        default=THEME_PACKAGE_STATUS_DEFAULT, server_default=THEME_PACKAGE_STATUS_DEFAULT,
    )
    reviewed = Column(Boolean, nullable=False, default=False, server_default=false())
    scan_report = Column(_json_type())
    scan_verdict = Column(
        String(THEME_STATUS_LENGTH), nullable=False,
        default=THEME_SCAN_VERDICT_DEFAULT, server_default=THEME_SCAN_VERDICT_DEFAULT,
    )
    signature = Column(Text)
    submitted_by = _user_column("SET NULL")
    created_at = _created_at()
    updated_at = _updated_at()
    # NULL: this install's own row; THEME_SOURCE_CLOUD: a Marketplace row a Sync wrote.
    source = Column(String(THEME_STATUS_LENGTH))

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<ThemePackage {self.theme_id}@{self.version} owner={self.owner_type!r}>"


class ThemePublisher(Base):
    """A publisher name and the user who owns it."""

    __tablename__ = "theme_publishers"
    __table_args__ = (
        Index("uq_theme_publishers_publisher", "publisher", unique=True),
        Index("ix_theme_publishers_owner_user_id", "owner_user_id"),
        {"extend_existing": True},
    )

    id = _id_column()
    publisher = Column(String(THEME_PUBLISHER_LENGTH), nullable=False)
    owner_user_id = _user_column("SET NULL")
    reserved = Column(Boolean, nullable=False, default=False, server_default=false())
    created_at = _created_at()
    updated_at = _updated_at()


class ThemeInstallation(Base):
    """A theme installed in a workspace; at most one active row per theme and one active default."""

    __tablename__ = "theme_installations"
    __table_args__ = (
        Index("ix_theme_installations_workspace_id", "workspace_id"),
        Index("ix_theme_installations_package_id", "package_id"),
        Index("ix_theme_installations_previous_package_id", "previous_package_id"),
        Index("ix_theme_installations_pending_package_id", "pending_package_id"),
        Index("ix_theme_installations_installed_by", "installed_by"),
        _partial_unique("uq_theme_installations_active", ACTIVE_INSTALLATION, "workspace_id", "theme_id"),
        _partial_unique("uq_theme_installations_default", ACTIVE_DEFAULT, "workspace_id"),
        {"extend_existing": True},
    )

    id = _id_column()
    workspace_id = _workspace_column()
    theme_id = Column(String(THEME_ID_LENGTH), nullable=False)
    package_id = _package_column("CASCADE", nullable=False)
    previous_package_id = _package_column("SET NULL", nullable=True)
    pending_package_id = _package_column("SET NULL", nullable=True)
    pinned_version = Column(String(THEME_VERSION_LENGTH))
    installed_by = _user_column("SET NULL")
    is_default = Column(Boolean, nullable=False, default=False, server_default=false())
    installed_at = _created_at()
    updated_at = _updated_at()
    uninstalled_at = Column(DateTime(timezone=True))

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<ThemeInstallation {self.theme_id} workspace_id={self.workspace_id}>"


class ThemeChoice(Base):
    """A member's theme choice in one workspace."""

    __tablename__ = "theme_choices"
    __table_args__ = (
        Index("uq_theme_choices_workspace_user", "workspace_id", "user_id", unique=True),
        Index("ix_theme_choices_user_id", "user_id"),
        {"extend_existing": True},
    )

    id = _id_column()
    workspace_id = _workspace_column()
    user_id = _user_column("CASCADE", nullable=False)
    choice = Column(String(THEME_CHOICE_LENGTH), nullable=False)
    created_at = _created_at()
    updated_at = _updated_at()


class ThemeLook(Base):
    """A member's saved looks for one theme in one workspace."""

    __tablename__ = "theme_looks"
    __table_args__ = (
        Index("uq_theme_looks_workspace_user_theme", "workspace_id", "user_id", "theme_id", unique=True),
        Index("ix_theme_looks_user_id", "user_id"),
        {"extend_existing": True},
    )

    id = _id_column()
    workspace_id = _workspace_column()
    user_id = _user_column("CASCADE", nullable=False)
    theme_id = Column(String(THEME_ID_LENGTH), nullable=False)
    looks = Column(_json_type(), nullable=False)
    active = Column(_json_type())
    created_at = _created_at()
    updated_at = _updated_at()


class ThemeOptIn(Base):
    """A member's opt-in to run one private package version in one workspace."""

    __tablename__ = "theme_opt_ins"
    __table_args__ = (
        Index(
            "uq_theme_opt_ins_workspace_user_package", "workspace_id", "user_id", "package_id", unique=True,
        ),
        Index("ix_theme_opt_ins_package_id", "package_id"),
        Index("ix_theme_opt_ins_user_id", "user_id"),
        {"extend_existing": True},
    )

    id = _id_column()
    workspace_id = _workspace_column()
    user_id = _user_column("CASCADE", nullable=False)
    package_id = _package_column("CASCADE", nullable=False)
    created_at = _created_at()


class ThemeWorkspaceSettings(Base):
    """One workspace's theme settings: private uploads, member choice, who may install, its Studio look."""

    __tablename__ = "theme_workspace_settings"
    __table_args__ = (
        CheckConstraint(PRIVATE_UPLOADS_CHECK, name="ck_theme_workspace_settings_private_uploads"),
        Index("ix_theme_workspace_settings_updated_by", "updated_by"),
        {"extend_existing": True},
    )

    workspace_id = Column(
        Uuid(as_uuid=True), ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True,
    )
    private_uploads = Column(String(THEME_STATUS_LENGTH))
    members_may_choose = Column(Boolean, nullable=False, default=True, server_default=true())
    install_role = Column(
        String(THEME_ROLE_LENGTH), nullable=False,
        default=THEME_INSTALL_ROLE_DEFAULT, server_default=THEME_INSTALL_ROLE_DEFAULT,
    )
    # PRD-301 (prd301_studio_look): the workspace's Studio look (NULL: plain Studio) and the groups it locks.
    studio_look = Column(_json_type())
    studio_look_locks = Column(_json_type())
    updated_by = _user_column("SET NULL")
    created_at = _created_at()
    updated_at = _updated_at()


class ThemeRevocation(Base):
    """A revoked digest, or a revoked theme id (optionally a version range of it)."""

    __tablename__ = "theme_revocations"
    __table_args__ = (
        CheckConstraint(_in_list("level", THEME_REVOCATION_LEVELS), name="ck_theme_revocations_level"),
        CheckConstraint(REVOCATION_TARGET, name="ck_theme_revocations_target"),
        CheckConstraint(_in_list("origin", THEME_REVOCATION_ORIGINS), name="ck_theme_revocations_origin"),
        Index("ix_theme_revocations_digest", "digest"),
        Index("ix_theme_revocations_theme_id", "theme_id"),
        Index("ix_theme_revocations_created_by", "created_by"),
        _partial_unique(
            "uq_theme_revocations_live_local", LIVE_LOCAL_REVOCATION,
            *(text(term) for term in REVOCATION_TARGET_TERMS), "level",
        ),
        {"extend_existing": True},
    )

    id = _id_column()
    digest = Column(String(THEME_DIGEST_LENGTH))
    theme_id = Column(String(THEME_ID_LENGTH))
    version_range = Column(String(THEME_VERSION_RANGE_LENGTH))
    level = Column(String(THEME_STATUS_LENGTH), nullable=False)
    reason = Column(Text, nullable=False)
    created_by = _user_column("SET NULL")
    created_at = _created_at()
    lifted_at = Column(DateTime(timezone=True))
    origin = Column(
        String(THEME_STATUS_LENGTH), nullable=False,
        default=THEME_REVOCATION_ORIGIN_LOCAL, server_default=THEME_REVOCATION_ORIGIN_LOCAL,
    )


class ThemeRevocationSync(Base):
    """The local edition's feed pull: its last attempt and success, the feed's time and revoked keys."""

    __tablename__ = "theme_revocation_sync"
    __table_args__ = (
        CheckConstraint(SYNC_SINGLE_ROW, name="ck_theme_revocation_sync_single_row"),
        {"extend_existing": True},
    )

    id = Column(Integer, primary_key=True, autoincrement=False, default=THEME_REVOCATION_SYNC_ROW_ID)
    last_attempt_at = Column(DateTime(timezone=True))
    last_success_at = Column(DateTime(timezone=True))
    feed_generated_at = Column(DateTime(timezone=True))  # the feed's generatedAt
    last_error = Column(Text)
    revoked_key_ids = Column(_json_type(), nullable=False, default=list, server_default="[]")
    updated_at = _updated_at()


class ThemeReviewEvent(Base):
    """One step in a package's review: submitted, scanned, approved, rejected, deactivated."""

    __tablename__ = "theme_review_events"
    __table_args__ = (
        Index("ix_theme_review_events_package_id", "package_id"),
        Index("ix_theme_review_events_actor_user_id", "actor_user_id"),
        {"extend_existing": True},
    )

    id = _id_column()
    package_id = _package_column("CASCADE", nullable=False)
    event = Column(String(THEME_EVENT_LENGTH), nullable=False)
    from_status = Column(String(THEME_STATUS_LENGTH))
    to_status = Column(String(THEME_STATUS_LENGTH))
    actor_user_id = _user_column("SET NULL")
    reason = Column(Text)
    detail = Column(_json_type())
    created_at = _created_at()
