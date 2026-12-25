"""How a table of a connected source is written in SQL.

A Postgres source lists the tables of every schema its role can see. A table outside
``public`` is found only when its schema is written with it (``sales.orders``), and two
schemas may each hold a table of the same name. A MySQL source lists the one database it
connects to, so its tables are always found by name alone.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable, Dict, Iterable, Optional, Set

_FOUND_BY_NAME_ALONE = frozenset({"", "public"})
_NEEDS_NO_QUOTES = re.compile(r"[a-z_][a-z0-9_]*")


def _schema_to_write(table: Dict[str, Any], dialect: Optional[str]) -> str:
    """The schema a statement must write before ``table``'s name, or "" when it needs none."""
    schema = str(table.get("schema") or "")
    if (dialect or "").lower().startswith("mysql") or schema in _FOUND_BY_NAME_ALONE:
        return ""
    return schema


def _identifier(name: str) -> str:
    """``name`` as Postgres reads it back unchanged: quoted when it has to be."""
    return name if _NEEDS_NO_QUOTES.fullmatch(name) else '"' + name.replace('"', '""') + '"'


def sql_name(table: Dict[str, Any], dialect: Optional[str]) -> str:
    """The name the SQL writer is shown: ``orders``, or ``sales.orders`` outside ``public``."""
    name = str(table.get("name") or "")
    schema = _schema_to_write(table, dialect)
    return f"{_identifier(schema)}.{_identifier(name)}" if schema else name


def quoted_name(table: Dict[str, Any], dialect: str, quote: Callable[[str, str], str]) -> str:
    """``table`` for a statement the platform writes itself, every part quoted by ``quote``."""
    parts = (_schema_to_write(table, dialect), str(table["name"]))
    return ".".join(quote(dialect, part) for part in parts if part)


def is_named_in(sql: str, table: Dict[str, Any], shared: Set[str]) -> bool:
    """Whether ``sql`` names ``table``. When other tables of the source have the same name
    (``shared``), it is the one whose schema is written, or, written alone, the one that needs none."""
    name = re.escape(str(table["name"]))
    if table["name"] not in shared:
        return re.search(rf"\b{name}\b", sql, re.IGNORECASE) is not None
    schema = re.escape(str(table.get("schema") or "public"))
    if re.search(rf'\b{schema}"?\."?{name}\b', sql, re.IGNORECASE):
        return True
    # On its own: not after a schema (archive.orders), nor before a column (orders.id).
    alone = re.search(rf'(?<![\w.])(?<!\.")"?{name}\b(?!"?\s*\.)', sql, re.IGNORECASE)
    return alone is not None and not _schema_to_write(table, None)


def shared_names(tables: Iterable[Dict[str, Any]]) -> Set[str]:
    """The names more than one of ``tables`` has, each in a schema of its own."""
    return {name for name, count in Counter(t.get("name") for t in tables).items() if name and count > 1}
