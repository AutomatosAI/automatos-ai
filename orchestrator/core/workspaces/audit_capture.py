"""PRD-313 §4.1: a change to a watched table writes its audit row in the same transaction.

One place covers a route, an agent's tool and a background job alike, so a change cannot be saved
without its row (D2) and nobody has to remember to write one. Three ways of writing reach the tables:

* objects saved by a session, seen as the session flushes (:func:`_note_flushed`);
* an ORM ``update()`` or ``delete()`` of many rows (:func:`_bulk`), compared before and after;
* SQL written as text, which no event can read. Its caller wraps it in :func:`changes_to`, which compares
  the rows the same way. ``tests/test_prd313_w1_capture_guard.py`` fails when one is not wrapped.

``audit_watched`` says what a row may hold. The log is PostgreSQL's, so a session on another database
(some tests) records nothing.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from sqlalchemy import Table, and_, event, inspect, select
from sqlalchemy.orm import ORMExecuteState, Session

from core.database.base import Base
from core.workspaces.audit import AuditLog, AuditService, write_with_cursor
from core.workspaces.audit_actor import Actor, acting, request_workspace
from core.workspaces.audit_watched import STAMPS, WATCHED, Watched

CREATED, UPDATED, DELETED = "created", "updated", "deleted"
CHANGED, BEFORE, AFTER, ADDED, REMOVED = "changed", "before", "after", "added", "removed"
WORKSPACE = "workspace_id"
MAX_NAMES, MAX_KEY = 50, 60
_NOTED = "prd313_noted_changes"
_UNREAD = "prd313_unread_values"
_MISSING = object()

Values = Mapping[str, Any]
Note = Dict[str, Any]


def _part(values: Values, path: str) -> Any:
    """``column`` or ``column.key`` out of a row, or ``_MISSING``."""
    column, _, key = path.partition(".")
    value = values.get(column, _MISSING)
    if not key or value is _MISSING:
        return value
    return value.get(key, _MISSING) if isinstance(value, Mapping) else _MISSING


def _shown(watched: Watched, columns: List[str], values: Values) -> Dict[str, Any]:
    """What a row may say about ``columns``: listed values, and the length of listed text."""
    shown = {path: _part(values, path) for path in sorted(watched.values) if path.partition(".")[0] in columns}
    for column in sorted(watched.sizes.intersection(columns)):
        value = values.get(column, _MISSING)
        shown[f"{column}.length"] = len(value) if hasattr(value, "__len__") else _MISSING
    return {path: value for path, value in shown.items() if value is not _MISSING and value is not None}


def _named(watched: Watched, columns: List[str], before: Values, after: Values) -> List[str]:
    """The changed columns, a keyed JSON one as the keys that changed in it."""
    names: List[str] = []
    for column in columns:
        old, new = before.get(column), after.get(column)
        if column in watched.keyed and isinstance(old, Mapping) and isinstance(new, Mapping):
            changed = sorted(str(key)[:MAX_KEY] for key in {*old, *new} if old.get(key) != new.get(key))
            names += [f"{column}.{key}" for key in changed]
        else:
            names.append(column)
    return names[:MAX_NAMES]


def _changed_columns(watched: Watched, before: Values, after: Values) -> List[str]:
    skipped = STAMPS | watched.quiet
    moved = [WORKSPACE] if _moved(before, after) else []
    return moved + sorted(c for c in after if c not in skipped and before.get(c, _MISSING) != after[c])


def _moved(before: Values, after: Values) -> bool:
    """Whether the row went from one workspace to another."""
    old, new = before.get(WORKSPACE), after.get(WORKSPACE)
    return old is not None and new is not None and str(old) != str(new)


def _update_details(watched: Watched, before: Values, after: Values) -> Optional[Dict[str, Any]]:
    """What changed, or None when only the system's own columns did."""
    columns = _changed_columns(watched, before, after)
    if not columns:
        return None
    old, new = _shown(watched, columns, before), _shown(watched, columns, after)
    same = {path for path in old if path in new and old[path] == new[path]}
    return {CHANGED: _named(watched, columns, before, after),
            BEFORE: {p: v for p, v in old.items() if p not in same},
            AFTER: {p: v for p, v in new.items() if p not in same}}


def _note(watched: Watched, before: Optional[Values], after: Optional[Values]) -> Optional[Note]:
    """One change of one row, as its audit row will say it. None when there is nothing to say."""
    here = after if after is not None else before or {}
    if before is None:
        verb, details = CREATED, {AFTER: _shown(watched, list(here), here)}
    elif after is None:
        verb, details = DELETED, {BEFORE: _shown(watched, list(here), here)}
    else:
        verb, details = UPDATED, _update_details(watched, before, after)
    if details is None:
        return None
    return {"action": f"{watched.kind}:{verb}", "resource_type": watched.kind, "resource_id": here.get("id"),
            "resource_name": here.get(watched.name or ""), "workspace_id": here.get(WORKSPACE), "details": details,
            "left": before[WORKSPACE] if before and after and _moved(before, after) else None}


def _entries(db: Session, notes: List[Note]) -> Iterator[Dict[str, Any]]:
    """The notes as the writer's arguments, with who made the change. A shared item with no workspace is
    recorded in the workspace the request is for. With neither there is no log to put it in: that is the
    install changing its own catalogue. One that moved is in the log it left and the log it joined."""
    who: Actor = acting(db)
    for note in notes:
        left = note.pop("left")
        logs = [note["workspace_id"] or request_workspace(), left]
        for workspace_id in (log for log in logs if log is not None):
            yield {**note, "workspace_id": workspace_id, "details": {**who.details, **note["details"]},
                   "user_id": who.user_id, "actor_type": who.actor_type, "ip_address": who.ip_address,
                   "user_agent": who.user_agent}


def _write(db: Session, notes: List[Note]) -> None:
    """Add the rows to ``db``'s transaction."""
    for entry in _entries(db, notes):
        AuditService(db).add(**entry)


def record_with_cursor(cursor: Any, table_name: str, before: Optional[Values], after: Optional[Values]) -> None:
    """One change made through a psycopg2 cursor, recorded in its transaction. ``before`` is None for a new
    row and ``after`` for a deleted one."""
    from core.database.database import SessionLocal

    note = _note(WATCHED[table_name], before, after)
    if note is None:
        return
    with SessionLocal() as db:  # only to look the caller up
        for entry in _entries(db, [note]):
            write_with_cursor(cursor, AuditLog(**{**entry, "resource_id": str(entry["resource_id"])}))


# --- objects saved by a session -------------------------------------------------------------------


def _on_postgres(db: Session) -> bool:
    bind = getattr(db, "get_bind", None)  # some callers are handed something that only runs SQL
    return bind is not None and bind().dialect.name == "postgresql"


def _watched_of(obj: Any) -> Optional[Watched]:
    return WATCHED.get(getattr(type(obj), "__tablename__", ""))


def _column_values(obj: Any) -> Dict[str, Any]:
    """The columns ``obj`` has in memory. Nothing is read from the database."""
    state = inspect(obj)
    return {attr.columns[0].name: state.dict[attr.key] for attr in state.mapper.column_attrs if attr.key in state.dict}


def _set_unread(obj: Any) -> List[Any]:
    """The columns set, or marked changed in place, without the session holding their old value."""
    state = inspect(obj)
    return [attr.columns[0] for attr in state.mapper.column_attrs
            if (history := state.attrs[attr.key].history).added and not history.deleted]


@event.listens_for(Session, "before_flush")
def _read_unread(db: Session, _context: Any, _instances: Any) -> None:
    """Such a column's old value is read now, while the database still has it."""
    if not _on_postgres(db):
        return
    for obj in db.dirty:
        columns = _set_unread(obj) if _watched_of(obj) is not None else []
        if columns:
            table = inspect(obj).mapper.local_table
            row = db.connection().execute(select(*columns).where(table.c.id == inspect(obj).identity[0])).mappings().first()
            db.info.setdefault(_UNREAD, {})[id(obj)] = {column.name: row[column] for column in columns} if row else {}


def _before_values(obj: Any, after: Values, unread: Values) -> Dict[str, Any]:
    """``after`` with each changed column as it was."""
    state, before = inspect(obj), {**after, **unread}
    for attr in state.mapper.column_attrs:
        history = state.attrs[attr.key].history
        if history.deleted:
            before[attr.columns[0].name] = history.deleted[0]
    return before


def _linked(obj: Any, watched: Watched) -> Dict[str, Dict[str, List[str]]]:
    """Members added to and removed from the watched relationships, by name."""
    found = {}
    for name in sorted(watched.links):
        history = inspect(obj).attrs[name].history
        moved = {ADDED: [str(m.name) for m in history.added or ()][:MAX_NAMES],
                 REMOVED: [str(m.name) for m in history.deleted or ()][:MAX_NAMES]}
        if any(moved.values()):
            found[name] = {verb: names for verb, names in moved.items() if names}
    return found


def _object_note(obj: Any, watched: Watched, *, created: bool, deleted: bool, unread: Values) -> Optional[Note]:
    after = _column_values(obj)
    if created or deleted:
        note = _note(watched, None if created else after, None if deleted else after)
    else:
        note = _note(watched, _before_values(obj, after, unread), after)
    links = {} if deleted else _linked(obj, watched)
    if not links:
        return note
    if note is None:
        note = {**(_note(watched, None, after) or {}), "action": f"{watched.kind}:{UPDATED}", "details": {CHANGED: []}}
    if not created:
        note["details"][CHANGED] = [*note["details"][CHANGED], *links]
    note["details"].update(links)
    return note


@event.listens_for(Session, "after_flush")
def _note_flushed(db: Session, _context: Any) -> None:
    """While the session still knows what changed; ``after_flush_postexec`` then writes the rows, which go
    out with the next flush of the same transaction."""
    unread = db.info.pop(_UNREAD, {})
    groups: Tuple[Tuple[Any, bool, bool], ...] = (
        (db.new, True, False), (db.dirty, False, False), (db.deleted, False, True))
    notes = [
        _object_note(obj, watched, created=created, deleted=deleted, unread=unread.get(id(obj), {}))
        for objects, created, deleted in groups
        for obj in objects
        if (watched := _watched_of(obj)) is not None
    ]
    kept = [note for note in notes if note is not None]
    if kept and _on_postgres(db):
        db.info.setdefault(_NOTED, []).extend(kept)


@event.listens_for(Session, "after_flush_postexec")
def _write_noted(db: Session, _context: Any) -> None:
    notes = db.info.pop(_NOTED, None)
    if notes:
        _write(db, notes)


# --- many rows at once, and SQL written as text ------------------------------------------------------


def _rows(db: Session, table: Table, where: Any, *, lock: bool = False) -> Dict[Any, Dict[str, Any]]:
    """The matching rows by id, read from the database as they stand in this transaction."""
    query = select(table).where(where).order_by(table.c.id)  # two writers lock in one order
    connection = db.connection()
    return {row["id"]: dict(row) for row in connection.execute(query.with_for_update(of=table) if lock else query).mappings()}


def _compare(db: Session, watched: Watched, before: Mapping[Any, Values], after: Mapping[Any, Values]) -> None:
    ids = [*before, *(key for key in after if key not in before)]
    notes = [_note(watched, before.get(key), after.get(key)) for key in ids]
    _write(db, [note for note in notes if note is not None])


@contextmanager
def changes_to(db: Session, table_name: str, **match: Any) -> Iterator[None]:
    """Around SQL written as text: the rows of ``table_name`` that ``match`` picks (a column's value, or a
    list of them) are compared before and after, and each change is recorded in the same transaction."""
    table = Base.metadata.tables[table_name]
    if not _on_postgres(db):
        yield
        return
    parts = [table.c[column].in_(value) if isinstance(value, (list, tuple, set)) else table.c[column] == value
             for column, value in match.items()]
    where = and_(*parts)
    if not parts:
        raise ValueError(f"changes_to({table_name}) must say which rows")
    before = _rows(db, table, where, lock=True)
    yield
    _compare(db, WATCHED[table_name], before, _rows(db, table, where))


def _touched(state: ORMExecuteState, table: Table) -> Any:
    """Which rows the statement is about to touch. An update given a list of rows names each by its id."""
    where = state.statement.whereclause
    if where is None and isinstance(state.parameters, list):
        return table.c.id.in_([row.get("id") for row in state.parameters])
    return where if where is not None else table.c.id.isnot(None)


@event.listens_for(Session, "do_orm_execute")
def _bulk(state: ORMExecuteState) -> Any:
    """An ``update()`` or ``delete()`` of a watched table: the rows it is about to touch are read and locked,
    and read again by id afterwards."""
    if not (state.is_update or state.is_delete):
        return None
    table = getattr(state.statement, "table", None)
    watched = WATCHED.get(getattr(table, "name", ""))
    if watched is None or not _on_postgres(state.session):
        return None
    before = _rows(state.session, table, _touched(state, table), lock=True)
    result = state.invoke_statement()
    after = _rows(state.session, table, table.c.id.in_(list(before))) if before and state.is_update else {}
    _compare(state.session, watched, before, after)
    return result


__all__ = ["changes_to", "record_with_cursor"]
