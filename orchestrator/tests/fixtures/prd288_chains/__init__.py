"""PRD-288 §10.5 — throwaway built-in modules' tables and migration chains, for tests/test_prd288_w2_tables*.py.

* ``alpha``: two revisions. ``alpha_0001`` makes its items table (with a ``workspace_id`` column, so erasing a
  workspace finds it); ``alpha_0002`` adds the ``note`` column. ``ALPHA_METADATA`` is the shape at its head.
* ``beta``: one revision, its notes table, with no ``workspace_id`` column.
* ``stray``: one revision that makes a table off its module's prefix, which the chain environment refuses.

Nothing here ships in an image (``tests/`` is in ``.dockerignore``), and none of it is under ``alembic/versions``.
"""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import Column, Integer, MetaData, String, Table, Text, Uuid

HERE = Path(__file__).resolve().parent

ALPHA_ID = "prd288.tables-alpha"
ALPHA_MIGRATIONS = HERE / "alpha"
ALPHA_ITEMS = "m_prd288__tables_alpha__items"
ALPHA_VERSION = "m_prd288__tables_alpha__version"
ALPHA_FIRST, ALPHA_SECOND = "alpha_0001", "alpha_0002"

BETA_ID = "prd288.tables-beta"
BETA_MIGRATIONS = HERE / "beta"
BETA_NOTES = "m_prd288__tables_beta__notes"
BETA_VERSION = "m_prd288__tables_beta__version"
BETA_FIRST = "beta_0001"

STRAY_ID = "prd288.tables-stray"
STRAY_MIGRATIONS = HERE / "stray"
STRAY_TABLE = "prd288_stray_not_prefixed"
STRAY_VERSION = "m_prd288__tables_stray__version"


def alpha_metadata() -> MetaData:
    """Alpha's tables at its head (``alpha_0002``), on a MetaData of its own."""
    metadata = MetaData()
    Table(
        ALPHA_ITEMS, metadata,
        Column("id", Integer, primary_key=True),
        Column("workspace_id", Uuid, nullable=False),
        Column("name", String(100), nullable=False),
        Column("note", Text, nullable=True),
    )
    return metadata


def beta_metadata() -> MetaData:
    """Beta's one table, on a MetaData of its own."""
    metadata = MetaData()
    Table(BETA_NOTES, metadata, Column("id", Integer, primary_key=True), Column("body", Text, nullable=False))
    return metadata


def stray_metadata() -> MetaData:
    """Stray declares no table: its migration makes one off its prefix all the same."""
    return MetaData()
