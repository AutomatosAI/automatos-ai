"""PRD-313 §4.1: a change to a watched table writes its audit row in the same transaction.

One place covers a route, an agent's tool and a background job alike, so a change cannot be saved
without its row (D2) and nobody has to remember to write one. Three ways of writing reach the tables:

* objects saved by a session, seen as the session flushes (:func:`_note_flushed`);
* an ORM ``update()`` or ``delete()`` of many rows (:func:`_bulk`), compared before and after, unless it
  sets only columns no row speaks of;
* SQL written as text, which no event can read. Its caller wraps it in :func:`changes_to`, which compares
  the rows the same way, or names the row it just inserted (:func:`record_new`).
  ``tests/test_prd313_w1_capture_guard.py`` fails when one does neither.

``audit_watched`` says what a row may hold. The log is PostgreSQL's, so a session on another database
(some tests) records nothing.

The same place sees the words of an agent's persona and of a Playbook's step change, and hands each change to
``services.workspace_prompts.capture`` (PRD-307 §4.3), which keeps their versions.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple
from weakref import WeakKeyDictionary

from sqlalchemy import MetaData, Table, and_, event, func, inspect, or_, select, true, tuple_
from sqlalchemy.dialects.postgresql import OID
from sqlalchemy.orm import ORMExecuteState, Session

from core.database.base import Base
from core.workspaces.audit import AuditLog, AuditService, write_with_cursor
from core.workspaces.audit_actor import ACTOR_SYSTEM, Actor, acting, request_workspace
from core.workspaces.audit_watched import STAMPS, WATCHED, WORDS, Ref, Watched

CREATED, UPDATED, DELETED = "created", "updated", "deleted"
CHANGED, BEFORE, AFTER = "changed", "before", "after"
PART_VERBS = {CREATED: "added", UPDATED: "changed", DELETED: "removed"}
WORKSPACE = "workspace_id"
MAX_NAMES, MAX_KEY = 50, 60
_NOTED = "prd313_noted_changes"
_UNREAD = "prd313_unread_values"
_COMPARING = "prd313_tables_being_compared"
_WORDS_NOTED = "prd307_noted_words"
_MISSING = object()
# The tables that no model describes, as each database has them.
_READ_TABLES: "WeakKeyDictionary[Any, Dict[Any, Table]]" = WeakKeyDictionary()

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
    if details is None or (verb == DELETED and watched.workspace == "id"):  # a deleted workspace has no log
        return None
    steps = verb == UPDATED and watched.progress.issuperset(_changed_columns(watched, before, after))
    return {"watched": watched, "verb": verb, "row": here, "details": {k: v for k, v in details.items() if v},
            "steps": steps,
            "left": before[WORKSPACE] if before and after and _moved(before, after) else None}


def _referred(db: Session, ref: Optional[Ref], row: Values, seen: Dict[Any, Values]) -> Values:
    """The name of the row ``ref`` points at, and its workspace, found through its own owner if need be.
    ``seen`` holds the answers of one flush: many skills are given to one agent."""
    if ref is None or row.get(ref.column) is None:
        return {}
    asked = (ref, row[ref.column])
    if asked not in seen:
        seen[asked] = _look_up(db, ref, row, seen)
    return seen[asked]


def _look_up(db: Session, ref: Ref, row: Values, seen: Dict[Any, Values]) -> Values:
    table = Base.metadata.tables[ref.table]
    found = db.connection().execute(select(table).where(table.c.id == row[ref.column])).mappings().first()
    if found is None:
        return {}
    workspace_id = found.get("workspace_id")
    if workspace_id is None and ref.table in WATCHED:
        workspace_id = _referred(db, WATCHED[ref.table].owner, found, seen).get("workspace_id")
    return {"name": found.get(ref.name), "workspace_id": workspace_id}


def _entry(db: Session, note: Note, seen: Dict[Any, Values]) -> Dict[str, Any]:
    """The note as an audit row says it: which thing, in which workspace. A part is its owner's row."""
    watched, row, verb = note["watched"], note["row"], note["verb"]
    owner, item = _referred(db, watched.owner, row, seen), _referred(db, watched.item, row, seen)
    name = item.get("name") or row.get(watched.name or "") or (owner.get("name") if watched.part is None else None)
    item_id = row.get(watched.item.column) if watched.item else row.get(watched.key[0])
    entry = {"workspace_id": row.get(watched.workspace) or owner.get("workspace_id"), "resource_type": watched.kind}
    if watched.part is None:
        return {**entry, "action": f"{watched.kind}:{verb}", "resource_id": item_id, "resource_name": name,
                "details": note["details"]}
    return {**entry, "action": f"{watched.kind}:{watched.part}_{PART_VERBS[verb]}",
            "resource_id": row[watched.owner.column], "resource_name": owner.get("name"),
            "details": {watched.part: name, **note["details"]}}


def _entries(db: Session, notes: List[Note]) -> Iterator[Dict[str, Any]]:
    """The notes as the writer's arguments, with who made the change. A shared item with no workspace is
    recorded in the workspace the request is for. With neither there is no log to put it in: that is the
    install changing its own catalogue. One that moved is in the log it left and the log it joined. A part
    whose owner went with it is in the owner's row."""
    who: Actor = acting(db)
    seen: Dict[Any, Values] = {}
    for note in notes:
        if note["steps"] and who.actor_type == ACTOR_SYSTEM:
            continue
        entry = _entry(db, note, seen)
        if note["watched"].part and entry["resource_name"] is None:
            continue
        logs = [entry["workspace_id"] or request_workspace(), note["left"]]
        for workspace_id in (log for log in logs if log is not None):
            yield {**entry, "workspace_id": workspace_id, "details": {**who.details, **entry["details"]},
                   "user_id": who.user_id, "actor_type": who.actor_type, "ip_address": who.ip_address,
                   "user_agent": who.user_agent}


def _write(db: Session, notes: List[Note]) -> None:
    """Add the rows to ``db``'s transaction."""
    for entry in _entries(db, notes):
        AuditService(db).add(**entry)


def _may_change_words(name: str, before: Optional[Values], after: Optional[Values]) -> bool:
    """Whether a row kept its place and one of the columns that hold its words (``WORDS``) is different."""
    if before is None or after is None:
        return False
    return any(column in after and before.get(column) != after[column] for column in WORDS.get(name, ()))


def _record_words(db: Session, changed: List[Tuple[str, Values, Values]]) -> None:
    """Keep the versions of the words that changed. A change that must be tested first is refused: this raises."""
    if changed:
        from services.workspace_prompts.capture import words_changed

        words_changed(db, changed)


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


def log_is_here(db: Session) -> bool:
    """Whether ``db`` is on PostgreSQL, where the log is. Some tests run on another database, which has none."""
    bind = getattr(db, "get_bind", None)  # some callers are handed something that only runs SQL
    return bind is not None and bind().dialect.name == "postgresql"


def _watched_of(db: Session, obj: Any) -> Optional[Watched]:
    """What to record about ``obj``; nothing while ``changes_to`` is comparing its table."""
    name = getattr(type(obj), "__tablename__", "")
    return None if name in db.info.get(_COMPARING, ()) else WATCHED.get(name)


def _column_values(obj: Any) -> Dict[str, Any]:
    """The columns ``obj`` has in memory. Nothing is read from the database."""
    state = inspect(obj)
    return {attr.columns[0].name: state.dict[attr.key] for attr in state.mapper.column_attrs if attr.key in state.dict}


def _set_unread(obj: Any, watched: Watched) -> List[Any]:
    """The columns set, or marked changed in place, without the session holding their old value. Never a
    quiet one: a key's ``last_used_at`` is set on every request it makes."""
    state = inspect(obj)
    return [attr.columns[0] for attr in state.mapper.column_attrs
            if attr.columns[0].name not in (STAMPS | watched.quiet) - {WORKSPACE}
            and (history := state.attrs[attr.key].history).added and not history.deleted]


@event.listens_for(Session, "before_flush")
def _read_unread(db: Session, _context: Any, _instances: Any) -> None:
    """Such a column's old value is read now, while the database still has it."""
    if not log_is_here(db):
        return
    for obj in db.dirty:
        watched = _watched_of(db, obj)
        columns = _set_unread(obj, watched) if watched is not None else []
        if columns:
            state = inspect(obj)
            same = and_(*(column == value for column, value in zip(state.mapper.primary_key, state.identity)))
            row = db.connection().execute(select(*columns).where(same)).mappings().first()
            db.info.setdefault(_UNREAD, {})[id(obj)] = {column.name: row[column] for column in columns} if row else {}


def _before_values(obj: Any, after: Values, unread: Values) -> Dict[str, Any]:
    """``after`` with each changed column as it was."""
    state, before = inspect(obj), {**after, **unread}
    for attr in state.mapper.column_attrs:
        history = state.attrs[attr.key].history
        if history.deleted:
            before[attr.columns[0].name] = history.deleted[0]
    return before


def _link_notes(db: Session, obj: Any, watched: Watched) -> Iterator[Optional[Note]]:
    """The rows a flush adds to and removes from the tables that join ``obj`` to others."""
    for name, table in watched.links.items():
        if table in db.info.get(_COMPARING, ()):
            continue
        joined, history = WATCHED[table], inspect(obj).attrs[name].history
        for member in history.added or ():
            yield _note(joined, None, dict(zip(joined.key, (obj.id, member.id))))
        for member in history.deleted or ():
            yield _note(joined, dict(zip(joined.key, (obj.id, member.id))), None)


def _object_note(obj: Any, watched: Watched, *, created: bool, deleted: bool, unread: Values) -> Optional[Note]:
    after = _column_values(obj)
    if created or deleted:
        return _note(watched, None if created else after, None if deleted else after)
    return _note(watched, _before_values(obj, after, unread), after)


@event.listens_for(Session, "after_flush")
def _note_flushed(db: Session, _context: Any) -> None:
    """While the session still knows what changed; ``after_flush_postexec`` then writes the rows, which go
    out with the next flush of the same transaction."""
    unread = db.info.pop(_UNREAD, {})
    groups: Tuple[Tuple[Any, bool, bool], ...] = (
        (db.new, True, False), (db.dirty, False, False), (db.deleted, False, True))
    notes: List[Optional[Note]] = []
    for objects, created, deleted in groups:
        for obj in objects:
            if (watched := _watched_of(db, obj)) is None:
                continue
            notes.append(_object_note(obj, watched, created=created, deleted=deleted, unread=unread.get(id(obj), {})))
            if not deleted:
                notes.extend(_link_notes(db, obj, watched))
    kept = [note for note in notes if note is not None]
    if kept and log_is_here(db):
        db.info.setdefault(_NOTED, []).extend(kept)
        db.info.setdefault(_WORDS_NOTED, []).extend(_changed_words(db, unread))


def _changed_words(db: Session, unread: Mapping[int, Values]) -> Iterator[Tuple[str, Values, Values]]:
    """The objects this flush saved whose words may have changed, before and after."""
    for obj in db.dirty:
        name = getattr(type(obj), "__tablename__", "")
        if name in WORDS and _watched_of(db, obj) is not None:
            after = {**_column_values(obj), "id": inspect(obj).identity[0]}  # an expired object has no id in memory
            before = _before_values(obj, after, unread.get(id(obj), {}))
            if _may_change_words(name, before, after):
                yield name, before, after


@event.listens_for(Session, "after_flush_postexec")
def _write_noted(db: Session, _context: Any) -> None:
    notes, words = db.info.pop(_NOTED, None), db.info.pop(_WORDS_NOTED, [])
    _record_words(db, words)
    if notes:
        _write(db, notes)


# --- many rows at once, and SQL written as text ------------------------------------------------------


def _table(db: Session, name: str) -> Table:
    """``name`` as its model describes it, or as the database does when it has none."""
    known = Base.metadata.tables.get(name)
    if known is not None:
        return known
    connection = db.connection()
    read = _READ_TABLES.setdefault(connection.engine, {})
    itself = connection.execute(select(func.to_regclass(name).cast(OID))).scalar()  # another one once it is remade
    if itself not in read:
        read[itself] = Table(name, MetaData(), autoload_with=connection, resolve_fks=False)
    return read[itself]


def _matching(table: Table, match: Mapping[str, Any]) -> Any:
    if not match:
        raise ValueError(f"say which rows of {table.name}")
    return and_(*(table.c[column].in_(value) if isinstance(value, (list, tuple, set)) else table.c[column] == value
                  for column, value in match.items()))


def _rows(db: Session, table: Table, where: Any, *, lock: bool = False) -> Dict[Any, Dict[str, Any]]:
    """The matching rows by key, read from the database as they stand in this transaction."""
    key = WATCHED[table.name].key
    query = select(table).where(where).order_by(*(table.c[column] for column in key))  # two writers lock in one order
    found = db.connection().execute(query.with_for_update(of=table) if lock else query).mappings()
    return {tuple(row[column] for column in key): dict(row) for row in found}


def _with_keys(table: Table, keys: Iterable[Any]) -> Any:
    return tuple_(*(table.c[column] for column in WATCHED[table.name].key)).in_(list(keys))


def _compare(db: Session, table: str, before: Mapping[Any, Values], after: Mapping[Any, Values]) -> None:
    watched = WATCHED[table]
    ids = [*before, *(key for key in after if key not in before)]
    notes = [_note(watched, before.get(key), after.get(key)) for key in ids]
    if table in WORDS:
        _record_words(db, [(table, before[key], after[key]) for key in ids
                           if _may_change_words(table, before.get(key), after.get(key))])
    _write(db, [note for note in notes if note is not None])


@contextmanager
def unrecorded(db: Session, table_name: str) -> Iterator[None]:
    """Around a change the system makes to ``table_name`` over and over, that another log already holds: a
    token refreshed every hour. Never around what a person or an agent asked for."""
    if not log_is_here(db):
        yield
        return
    db.flush()
    comparing = db.info.setdefault(_COMPARING, [])
    comparing.append(table_name)
    try:
        yield
        db.flush()
    finally:
        comparing.remove(table_name)


@contextmanager
def changes_to(db: Session, table_name: str, **match: Any) -> Iterator[None]:
    """Around SQL written as text: the rows of ``table_name`` that ``match`` picks (a column's value, or a
    list of them) are compared before and after, and each change is recorded in the same transaction. Only
    what is different at the end counts, so a list cleared and written again says what came and went.
    Commit after it, never inside it."""
    if not log_is_here(db):
        yield
        return
    comparing = db.info.setdefault(_COMPARING, [])
    if table_name in comparing:  # the caller is comparing it already
        yield
        return
    table = _table(db, table_name)
    where = _matching(table, match)
    db.flush()
    before = _rows(db, table, where, lock=True)
    comparing.append(table_name)
    try:
        yield
        db.flush()
    finally:
        comparing.remove(table_name)
    # A row that no longer matches has changed, not gone.
    _compare(db, table_name, before, _rows(db, table, or_(where, _with_keys(table, before))))


def record_new(db: Session, table_name: str, **match: Any) -> None:
    """The rows that SQL written as text just inserted, named by ``match`` (the ids it returned), recorded in
    the same transaction. Call it before the commit."""
    if not log_is_here(db) or table_name in db.info.get(_COMPARING, ()):
        return
    table = _table(db, table_name)
    _compare(db, table_name, {}, _rows(db, table, _matching(table, match)))


def _touched(state: ORMExecuteState, table: Table) -> Any:
    """Which rows the statement is about to touch. An update given a list of rows names each by its id."""
    where = state.statement.whereclause
    if where is None and isinstance(state.parameters, list):
        return _with_keys(table, [tuple(row.get(column) for column in WATCHED[table.name].key) for row in state.parameters])
    return where if where is not None else true()


def _column_name(table: Table, key: Any) -> Optional[str]:
    """The database's name of the column an update sets, or None when ``key`` names none of ``table``'s."""
    column = table.c.get(key) if isinstance(key, str) else key
    return getattr(column, "name", None)


def _sets_only_quiet(state: ORMExecuteState, table: Table, watched: Watched) -> bool:
    """Whether an update sets nothing the log records, such as a counter: its rows need no reading. False
    when a column it names cannot be told, or is the row's key or its workspace."""
    if not state.is_update:
        return False
    statement, given = state.statement, state.parameters or {}
    keys = [*(statement._values or ()), *(key for key, _ in statement._ordered_values or ())]
    for values in given if isinstance(given, (list, tuple)) else [given]:
        keys.extend(values)
    unrecorded_columns = (watched.quiet | STAMPS) - {WORKSPACE, *watched.key}
    return bool(keys) and all(_column_name(table, key) in unrecorded_columns for key in keys)


@event.listens_for(Session, "do_orm_execute")
def _bulk(state: ORMExecuteState) -> Any:
    """An ``update()`` or ``delete()`` of a watched table: the rows it is about to touch are read and locked,
    and read again by id afterwards."""
    if not (state.is_update or state.is_delete):
        return None
    table = getattr(state.statement, "table", None)
    watched = WATCHED.get(getattr(table, "name", ""))
    if watched is None or table.name in state.session.info.get(_COMPARING, ()) or not log_is_here(state.session):
        return None
    if _sets_only_quiet(state, table, watched):
        return None
    before = _rows(state.session, table, _touched(state, table), lock=True)
    result = state.invoke_statement()
    after = _rows(state.session, table, _with_keys(table, before)) if before and state.is_update else {}
    _compare(state.session, table.name, before, after)
    return result


__all__ = ["changes_to", "log_is_here", "record_new", "record_with_cursor", "unrecorded"]
