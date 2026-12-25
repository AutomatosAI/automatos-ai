"""What a database tool hands back to the agent that asked (F299/F300/F301, night 9).

* F299 — the board agents' answer is ``json.dumps(raw)`` (agent_factory's tool
  callback), which raises on the ``Decimal`` and ``date`` values a shop's money, kilos
  and dates come back as: "Object of type Decimal is not JSON serializable" on #1858
  (twice), #1856, #1869, #1879, #1880, #1881 — 72 Decimal and 18 date failures in the
  backend log on 4 Oct. Auto's chat read the same rows because its formatter writes them
  with ``json.dumps(..., default=str)`` (``ToolResultFormatter.format_for_llm``). The
  answer now goes out in that same form, so every lane gets plain JSON.
* F300 — every answer lists the database's tables, columns, types, small value sets and
  date ranges, so the agent never has to ask the owner for a table or column name; a
  failed query's error names the real columns of the tables it used.
* F301 — a query that asks about a date after a column's last recorded value says so:
  for a day still to come, or a period not over yet, 0 means "not recorded yet", not
  "none"; for one that has come, 0 is the answer, given with the last date the column
  holds. A grouped query cut to its top few groups says its counts are those groups', not
  the total (B4: "how many cancelled, and the most common reason?" came back as one row,
  "too much coffee: 4", and 4 was given as the total; 11 cancelled).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from zoneinfo import ZoneInfo

from .asked_dates import dates_asked, last_day_of
from .schema.live_rows import agent_line, ended_rows_notes
from .schema.grounding import (
    Facts,
    cached_facts,
    column_kind,
    fact_key,
    read_facts,
    remember_facts,
)
from .table_names import is_named_in, shared_names

logger = logging.getLogger(__name__)

SCHEMA_DIGEST_MAX_CHARS = 6000
ZONE = "zone"                 # in the grounded schema: the zone the workspace's days are counted in
UTC = "UTC"
NAMES_ARE_HERE = "Use these names and ask again; the owner does not know the database's names."
FUTURE_DATE_NOTE = (
    "{table}.{column} has nothing recorded after {last}, and this query asks about {asked}. "
    "Rows for that date do not exist yet, so 0 or no rows here means 'not recorded yet', not 'none'. "
    "Answer from what is recorded now (for example, who is active) and say that is what you did."
)
NOTHING_SINCE_NOTE = (
    "{table}.{column} has nothing recorded after {last}, and this query asks about {asked}, which has "
    "already come. 0 or no rows is what the database holds for it: give that answer, and say the last "
    "date recorded is {last}. If the question is about something still to happen, answer from what is "
    "recorded now instead (for example, who is active)."
)

# ``… GROUP BY cancel_reason ORDER BY n DESC LIMIT 1``: the query's last clause is a small LIMIT.
GROUPED_TOP = re.compile(r"\bGROUP\s+BY\b.*\bLIMIT\s+(\d+)\s*$", re.IGNORECASE | re.DOTALL)
TOP_GROUPS_MAX = 10           # a LIMIT this small on grouped rows keeps only the top groups
TOP_GROUPS_NOTE = (
    "This query keeps only the top {limit} group(s) (LIMIT {limit}), so each count here is that "
    "group's own, not the total across all groups. Ask again for the total if the question needs one."
)


def json_safe(value: Any) -> Any:
    """``value`` as plain JSON: Decimal, date, datetime and UUID become text, written
    exactly as Auto's chat writes them (``json.dumps(..., default=str)``)."""
    return json.loads(json.dumps(value, default=str))


def _column_text(table: Dict[str, Any], column: Dict[str, Any], facts: Facts) -> str:
    """``plan_code text (one of CLUB | REGULAR | TASTER)`` for one column."""
    fact = facts.get(fact_key(table, column["name"])) or {}
    text = f"{column['name']} {column.get('type') or ''}".strip()
    if fact.get("values"):
        return f"{text} (one of {' | '.join(fact['values'])})"
    if fact.get("range"):
        return f"{text} ({fact['range'][0]} to {fact['range'][1]})"
    return text


def _tables(schema_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The schema's tables that have a name."""
    return [t for t in schema_metadata.get("tables") or [] if t.get("name")]


def table_line(table: Dict[str, Any], facts: Facts) -> str:
    """One table and its columns on one line, then which of its rows are live (F323)."""
    columns = [c for c in table.get("columns") or [] if c.get("name")]
    line = f"{table['name']}: " + ", ".join(_column_text(table, c, facts) for c in columns)
    live = agent_line(table, facts)
    return f"{line} — {live}" if live else line


def schema_digest(schema_metadata: Dict[str, Any], facts: Facts) -> List[str]:
    """The database as the agent needs it: a line per table, then how tables join.
    Bounded by ``SCHEMA_DIGEST_MAX_CHARS``; tables past the bound are named only."""
    lines: List[str] = []
    used = 0
    for table in _tables(schema_metadata):
        line = table_line(table, facts)
        if used + len(line) > SCHEMA_DIGEST_MAX_CHARS:
            line = f"{table['name']}: (columns not listed here; query it by name)"
        lines.append(line)
        used += len(line)
    joins = [
        f"{r['from_table']}.{r['from_column']} -> {r['to_table']}.{r['to_column']}"
        for r in schema_metadata.get("relationships") or []
        if all(r.get(k) for k in ("from_table", "from_column", "to_table", "to_column"))
    ]
    if joins:
        lines.append("joins: " + ", ".join(joins))
    return lines


def tables_in_sql(sql: str, schema_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The schema's tables a statement names, as whole words."""
    tables = _tables(schema_metadata)
    shared = shared_names(tables)
    return [t for t in tables if is_named_in(sql or "", t, shared)]


def real_columns_note(sql: str, schema_metadata: Dict[str, Any]) -> str:
    """What a failed query should have used: the real columns of the tables it named,
    or every table's name when it named none of them."""
    named = tables_in_sql(sql, schema_metadata)
    if named:
        listed = "; ".join(
            f"{t['name']} has " + ", ".join(str(c.get("name")) for c in t.get("columns") or [])
            for t in named
        )
        return f"The columns that exist: {listed}. {NAMES_ARE_HERE}"
    names = ", ".join(str(t["name"]) for t in _tables(schema_metadata))
    return f"The tables that exist: {names}. {NAMES_ARE_HERE}"


def _date_ranges(tables: List[Dict[str, Any]], facts: Facts) -> Dict[str, List[Tuple[str, str, str]]]:
    """Column name → [(table, first and last recorded value)] for the date columns of ``tables``."""
    ranges: Dict[str, List[Tuple[str, str, str]]] = {}
    for table in tables:
        for column in table.get("columns") or []:
            fact = facts.get(fact_key(table, str(column.get("name")))) or {}
            if column_kind(column.get("type")) == "date" and fact.get("range"):
                ranges.setdefault(str(column["name"]).lower(), []).append((table["name"], *fact["range"]))
    return ranges


class PastDate(NamedTuple):
    """A day or period a query asks a column about, after the last value that column holds."""

    table: str
    column: str
    last: str
    asked: str  # as the notes say it: "2026-10-05", or "2026-10-01 to 2026-10-31"
    until: str  # the last day of it


def today(zone: Optional[str]) -> str:
    """Today's date in ``zone`` (UTC when there is none), as a query writes a date."""
    return datetime.now(ZoneInfo(zone or UTC)).date().isoformat()


def _dates_after_the_last(sql: str, schema_metadata: Dict[str, Any], facts: Facts) -> List[PastDate]:
    """Each day or period the query asks a column about that starts after the last value
    that column has recorded (F301 B1: ``shipped_on = '2026-10-05'`` where shipped_on ends at
    2026-09-11). Any table, any date column: the ranges come from the source's facts."""
    ranges = _date_ranges(tables_in_sql(sql, schema_metadata), facts)
    found: List[PastDate] = []
    for column, first_asked, last_asked in dates_asked(sql or ""):
        for table, first, last in ranges.get(column.lower(), []):
            until = max(last_asked, last_day_of(column, first, last, first_asked))
            asked = str(first_asked) if until == first_asked else f"{first_asked} to {until}"
            past = PastDate(table, column, last[:10], asked, str(until))
            if str(first_asked) > past.last and past not in found:
                found.append(past)
    return found


def dates_past_the_data(sql: str, schema_metadata: Dict[str, Any], facts: Facts) -> List[PastDate]:
    """The dates after the data (:func:`_dates_after_the_last`) that are still to come, or
    periods not over yet: rows for them may still be recorded. A day that has come is left
    out: no rows then means none."""
    now = today(schema_metadata.get(ZONE))
    return [p for p in _dates_after_the_last(sql, schema_metadata, facts) if p.until > now]


def nothing_since_notes(sql: str, schema_metadata: Dict[str, Any], facts: Facts) -> List[str]:
    """A note for each date after the data that has already come: the 0 stands, and the
    reader learns how far the data goes, in case the source has stopped being updated. None
    when the query also asks about a date still to come: that one decides the 0."""
    if dates_past_the_data(sql, schema_metadata, facts):
        return []
    return [NOTHING_SINCE_NOTE.format(**p._asdict()) for p in _dates_after_the_last(sql, schema_metadata, facts)]


def future_date_notes(sql: str, schema_metadata: Dict[str, Any], facts: Facts) -> List[str]:
    """A note for each date in the query past the data (see :func:`dates_past_the_data`)."""
    return [
        FUTURE_DATE_NOTE.format(table=p.table, column=p.column, last=p.last, asked=p.asked)
        for p in dates_past_the_data(sql, schema_metadata, facts)
    ]


def top_groups_notes(sql: str, row_count: Any) -> List[str]:
    """The note for a grouped query cut to its top few groups that came back full
    (F301 B4, audit rows 279 and 336: ``GROUP BY s.cancel_reason … LIMIT 1``)."""
    match = GROUPED_TOP.search(sql or "")
    if not match:
        return []
    limit = int(match.group(1))
    full = isinstance(row_count, int) and row_count >= limit
    return [TOP_GROUPS_NOTE.format(limit=limit)] if limit <= TOP_GROUPS_MAX and full else []


def _is_zero(value: Any) -> bool:
    """None, or a number that is 0 (a COUNT or SUM over no rows)."""
    if value is None:
        return True
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool) and value == 0


def is_empty_answer(result: Dict[str, Any]) -> bool:
    """No rows, or rows whose every value is 0 or empty. An answer that carries no
    ``data`` at all is not one."""
    if "data" not in result:
        return False
    rows = result.get("data") or []
    return all(_is_zero(v) for row in rows if isinstance(row, dict) for v in row.values())


def load_source(source_id: Any, workspace_id: str) -> Any:
    """The source row, only when it belongs to ``workspace_id`` (tenant isolation, as
    ``DatabaseKnowledgeService._get_source`` does), or None. Blocking: run it on a thread."""
    from core.database.database import SessionLocal
    from core.models.database_knowledge import DatabaseKnowledgeSource

    session = SessionLocal()
    try:
        return (
            session.query(DatabaseKnowledgeSource)
            .filter(
                DatabaseKnowledgeSource.id == int(source_id),
                DatabaseKnowledgeSource.workspace_id == str(workspace_id),
            )
            .first()
        )
    finally:
        session.close()


def load_zone(workspace_id: str) -> str:
    """The zone the workspace's days are counted in: the one its agents are told today's date
    in, so "tomorrow" means the same day here. Blocking: run it on a thread."""
    from core.database.database import SessionLocal
    from services.todays_date import workspace_zone

    session = SessionLocal()
    try:
        return workspace_zone(session, workspace_id)
    finally:
        session.close()


def _ground(service: Any, source_id: Any, workspace_id: str) -> Dict[str, Any]:
    """The source's schema and the workspace's zone; the source's facts read first when none
    are cached. Blocking."""
    source = load_source(source_id, workspace_id)
    if source is None:
        logger.warning("F300: source %s is not in workspace %s; no schema for the agent", source_id, workspace_id)
        return {}
    schema = {**(source.schema_metadata or {}), ZONE: load_zone(workspace_id)}
    if schema.get("tables") and not cached_facts(source_id):
        _read_and_remember(service, source, source_id)
    return schema


def _read_and_remember(service: Any, source: Any, source_id: Any) -> None:
    """Read the source's facts from the owner's database and cache them. A failure is
    logged and the schema goes out without them. Blocking."""
    try:
        credentials = service._decrypt_source_credentials(source)
        remember_facts(source_id, read_facts(service, source, credentials))
    except Exception:  # noqa: BLE001 — logged; names and types still reach the agent
        logger.exception("F300: facts of source %s not read; the schema goes without them", source_id)


async def ground_source(service: Any, source_id: Any, workspace_id: str) -> Dict[str, Any]:
    """The source's schema, with its facts read (or taken from the cache) before the
    query runs, so the SQL writer sees them too (``grounding.grounded``). On a thread:
    it reads the platform database and the owner's (F105). An empty dict when either
    cannot be read: the query still runs, without the extra context, and the failure
    is logged."""
    try:
        return await asyncio.to_thread(_ground, service, source_id, workspace_id)
    except Exception:  # noqa: BLE001 — logged; the query itself does not depend on it
        logger.exception("F300: source %s schema not read for the agent", source_id)
        return {}


def shape_answer(result: Any, schema_metadata: Dict[str, Any], source_id: Any) -> Any:
    """The tool's answer for the agent: the schema beside it, the real columns in a
    failure, notes on dates past the data, on top-N counts and on ended rows a query let
    in (F323), all as plain JSON (F299)."""
    if not isinstance(result, dict):
        return json_safe(result)
    shaped = dict(result)
    sql = str(result.get("sql") or "")
    notes = top_groups_notes(sql, result.get("row_count")) if result.get("success") else []
    if schema_metadata.get("tables"):
        facts = cached_facts(source_id)
        shaped["schema"] = schema_digest(schema_metadata, facts)
        if not result.get("success") and result.get("error"):
            shaped["error"] = f"{result['error']} {real_columns_note(sql, schema_metadata)}"
        notes = future_date_notes(sql, schema_metadata, facts) + notes
        if result.get("success"):
            if is_empty_answer(result):
                notes = nothing_since_notes(sql, schema_metadata, facts) + notes
            notes += ended_rows_notes(sql, tables_in_sql(sql, schema_metadata), facts)
    if notes:
        shaped["notes"] = notes
    return json_safe(shaped)
