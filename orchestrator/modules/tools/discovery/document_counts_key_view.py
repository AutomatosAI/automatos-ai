"""PRD-299 wave 3: the workspace's documents and data sources as a server key reads them outside documents:read.

A key reads only the documents no team limits and no person keeps (``services/document_key_access.py``, the
rule ``GET /api/documents`` holds a key to, PRD-274). Two reads of other categories count the workspace's
documents:

- ``platform_get_workspace_info`` (workspace:read) gives ``document_count``;
- ``platform_list_datasources`` (discovery:read) gives the file count, the bytes and the chunk total of the
  workspace's processed documents, by file type.

On a server key's turn both count only the documents a key can read, so a count never tells a key of a
document it could not list.

``platform_list_datasources`` also names the workspace's connected databases (their name, dialect,
description, tables indexed and when they were last read). Those are the database category's, which no key
holds yet: on a server key's turn the answer names none, and the databases are not read at all.

Any other turn counts and lists exactly as before.
"""
from __future__ import annotations

from typing import Any


def counted_for_the_turn(query: Any) -> Any:
    """``query`` over the ``documents`` table, narrowed on a server key's turn to the documents a key can read
    (no team limits them and no person keeps them); any other turn's query as it is."""
    from core.security.surface import server_key_turn
    from services.document_key_access import reachable_clause

    if not server_key_turn():
        return query
    return query.filter(reachable_clause())


def names_databases() -> bool:
    """Whether this turn's answer names the workspace's connected databases: never on a server key's turn
    (they are the database category's), always on any other."""
    from core.security.surface import server_key_turn

    return not server_key_turn()


__all__ = ["counted_for_the_turn", "names_databases"]
