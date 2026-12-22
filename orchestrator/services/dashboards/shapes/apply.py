"""PRD-300 §5.6: applying a shape to an answer, to give the small data a tile binds to.

``apply_shape`` checks the shape again (so it holds for any caller), finds the rows (``rows_of``), keeps those that
pass ``where`` (``filters.py``), leaves out those dated after ``now`` where the shape buckets by time
(``future.py``) and gives the kind's data:

==================================  ======================================================================
kind                                shaped data
==================================  ======================================================================
value                               ``{"value"}``: the value at ``field`` (text, a number, a boolean or nothing)
count, sum, avg, min, max           ``{"value"}`` (``aggregate.py``), or with ``compare``
                                    ``{"value", "previous", "change"}``; with ``trend`` also ``"trend"``
                                    (``trend.py``)
series                              ``{"points": [{"x", "y"}]}`` (``groups.py``)
top                                 ``{"rows": [{"key", "value"}]}`` (``groups.py``)
table                               ``{"rows": [...], "total"}`` (``table.py``)
pairs                               ``{"points": [{"x", "y", "label"?}], "total"}`` (``pairs.py``)
grid                                ``{"points": [{"x", "group", "y"}], "total"}`` (``grid.py``)
==================================  ======================================================================

The shaped data, as canonical JSON (sorted keys, no spaces, UTF-8), is at most ``SHAPED_MAX_BYTES``. Nothing here
raises anything but ``ShapeRefused``, and nothing it is given is changed. ``now`` is the caller's: nothing here
reads a clock. A value's text loses its NUL characters, as a key and a cell do (Postgres JSONB cannot store one).

``shaped_answer`` gives the same data with what the data leaves out (``Shaped``): how many rows were not counted
because the field an aggregate reads is there but is not a number (``aggregate.uncounted``), and how many rows were
left out because they are dated after ``now``. A feed run says both on its tile (``partial_said``).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional

from services.a2ui_pages.chart_kinds import POINT_GROUP, POINT_LABEL
from services.dashboards.shapes import aggregate as aggregate_keys
from services.dashboards.shapes import groups as group_keys
from services.dashboards.shapes import table as table_keys
from services.dashboards.shapes.aggregate import aggregate, compared, uncounted
from services.dashboards.shapes.check import (
    BY, COLUMNS, COMPARE, FIELD, GRID, GROUP, KIND, LABEL, LIMIT, NUMBER_KINDS, PAIRS, ROWS, SERIES, SORT, TABLE,
    TOP, TREND, VALUE, WHERE, X, Y, checked_shape,
)
from services.dashboards.shapes.errors import ShapeRefused, shown
from services.dashboards.shapes.filters import passing_rows
from services.dashboards.shapes.future import present_rows
from services.dashboards.shapes.grid import grid_points
from services.dashboards.shapes.groups import series_points, top_rows
from services.dashboards.shapes.pairs import pairs_points
from services.dashboards.shapes.pointers import MISSING, read_pointer
from services.dashboards.shapes.size import SHAPED_MAX_BYTES, shaped_size
from services.dashboards.shapes.table import table_data
from services.dashboards.shapes.trend import trend_points
from services.dashboards.shapes.values import NUL, NOTHING, OBJECT, OTHER, TEXT, as_utc, cell_of, type_name

SHAPE_WHERE = "the shape"
COUNT = "count"
AGG = "agg"
# The kinds whose ``y`` is an aggregate of the rows, read at ``y.field``.
Y_AGGREGATE_KINDS = (SERIES, TOP, GRID)


@dataclass(frozen=True)
class Shaped:
    """A shape applied to an answer: the shaped data, how many rows an aggregate did not count because their field
    is there but is not a number, and how many rows were left out because they are dated after ``now``."""

    data: Dict[str, Any]
    not_counted: int = 0
    future: int = 0

NO_LIST = ("The answer has {found} at {pointer}, where the shape's \"rows\" looks for the list of rows: point "
           "\"rows\" at a list in the answer.")
VALUE_NOT_ONE = ("The answer has {found} at {pointer}: a value shape shows one text, number, true or false, so "
                 "point its \"field\" at one.")
TOO_LARGE = (f"The shaped data is over {SHAPED_MAX_BYTES // 1024} KiB: lower the shape's \"limit\" or narrow the "
             "feed with \"where\" or the action's own parameters.")
NOTHING_THERE = "nothing"
TYPE_WORDS = {OBJECT: "an object", TEXT: "text", NOTHING: "nothing (null)", OTHER: "a value of another kind"}


def rows_of(shape: Mapping[str, Any], answer: Any) -> Optional[List[Any]]:
    """The list the shape reads from the answer (its ``rows`` pointer), as a new list of the same rows, or None for
    the "value" shape. ``ShapeRefused`` naming the pointer when it finds no list."""
    if shape[KIND] == VALUE:
        return None
    found = read_pointer(answer, shape[ROWS])
    if not isinstance(found, list):
        described = NOTHING_THERE if found is MISSING else _a(type_name(found))
        raise ShapeRefused(NO_LIST.format(found=described, pointer=_pointer_named(shape[ROWS])))
    return list(found)


def apply_shape(shape: Mapping[str, Any], answer: Any, *, now: datetime) -> Dict[str, Any]:
    """The shaped data of PRD §5.6 for a checked shape: {"value"}, {"value", "previous", "change"}, {"points"},
    {"rows"} or {"rows", "total"}. ``ShapeRefused`` when the answer does not fit, or the data is over
    ``SHAPED_MAX_BYTES``."""
    return shaped_answer(shape, answer, now=now).data


def shaped_answer(shape: Mapping[str, Any], answer: Any, *, now: datetime) -> Shaped:
    """``apply_shape``'s data with what it leaves out (``Shaped``). ``ShapeRefused`` as ``apply_shape``."""
    checked = checked_shape(shape, where=SHAPE_WHERE)
    shaped = _shaped(checked, answer, as_utc(now))
    _check_size(shaped.data)
    return shaped


def counted_field(shape: Mapping[str, Any]) -> Optional[str]:
    """The field a checked shape's aggregate reads numbers at, or None when it reads none (a count, a table)."""
    kind = shape[KIND]
    if kind in NUMBER_KINDS:
        return None if kind == COUNT else shape[FIELD]
    if kind in Y_AGGREGATE_KINDS and shape[Y][AGG] != COUNT:
        return shape[Y][FIELD]
    return None


def _number_data(shape: Mapping[str, Any], rows: List[Any], now: datetime) -> Dict[str, Any]:
    """A count, sum, avg, min or max: the figure, compared when it has ``compare``, with its course when it has
    ``trend``."""
    kind = shape[KIND]
    field = None if kind == COUNT else shape[FIELD]
    if COMPARE in shape:
        data = dict(compared(rows, kind, field, shape[COMPARE], now))
    else:
        data = {VALUE: aggregate(rows, kind, field)}
    if TREND in shape:
        return {**data, TREND: trend_points(rows, kind, field, shape[TREND], now)}
    return data


RowsData = Callable[[Mapping[str, Any], List[Any], datetime], Dict[str, Any]]
# The data of each kind that reads rows, from the rows that passed ``where``.
_FROM_ROWS: Mapping[str, RowsData] = {
    **{kind: _number_data for kind in NUMBER_KINDS},
    SERIES: lambda shape, rows, now: series_points(rows, shape[X], shape[Y], now),
    TOP: lambda shape, rows, now: top_rows(rows, shape[BY], shape[Y], shape[LIMIT]),
    TABLE: lambda shape, rows, now: table_data(rows, shape[COLUMNS], shape.get(SORT), shape[LIMIT]),
    PAIRS: lambda shape, rows, now: pairs_points(rows, shape[X], shape[Y], shape.get(LABEL)),
    GRID: lambda shape, rows, now: grid_points(rows, shape[X], shape[GROUP], shape[Y]),
}


def _shaped(shape: Mapping[str, Any], answer: Any, now: datetime) -> Shaped:
    """The kind's data, before the size check, with what it leaves out."""
    if shape[KIND] == VALUE:
        return Shaped(_value_data(answer, shape[FIELD]))
    passing = passing_rows(rows_of(shape, answer) or [], shape.get(WHERE, ()), now)
    rows = present_rows(passing, shape, now)
    return Shaped(_FROM_ROWS[shape[KIND]](shape, rows, now), not_counted=uncounted(rows, counted_field(shape)),
                  future=len(passing) - len(rows))


def _value_data(answer: Any, field: str) -> Dict[str, Any]:
    """``{"value": ...}``: the value at ``field``; nothing when there is none; refused for an object or a list."""
    found = read_pointer(answer, field)
    if isinstance(found, (dict, list)):
        raise ShapeRefused(VALUE_NOT_ONE.format(found=_a(type_name(found)), pointer=_pointer_named(field)))
    if found is MISSING:
        return {VALUE: None}
    if isinstance(found, str):
        return {VALUE: found.replace(NUL, "")}
    return {VALUE: cell_of(found)}


def _check_size(data: Mapping[str, Any]) -> None:
    """The shaped data, as canonical JSON, is at most ``SHAPED_MAX_BYTES``."""
    if shaped_size(data) > SHAPED_MAX_BYTES:
        raise ShapeRefused(TOO_LARGE)


def _a(name: str) -> str:
    """A type's name as a sentence says it: "an object", "a list", "a number", "nothing" (never the value)."""
    return TYPE_WORDS.get(name, f"a {name}")


def _pointer_named(pointer: str) -> str:
    """How a sentence names a pointer: the empty one is the whole answer."""
    return shown(pointer) if pointer else "the top of the answer (the empty pointer)"


# Every key the shapes write into shaped data themselves (the table above); a table's column keys come from its shape.
SHAPED_DATA_KEYS = frozenset({
    aggregate_keys.VALUE, aggregate_keys.PREVIOUS, aggregate_keys.CHANGE, group_keys.POINTS, group_keys.X,
    group_keys.Y, group_keys.ROWS, group_keys.KEY, group_keys.VALUE, table_keys.ROWS, table_keys.TOTAL,
    TREND, POINT_GROUP, POINT_LABEL,
})


def _column_keys(shape: Any) -> FrozenSet[str]:
    """A table's column keys, which its definition gives; none for anything else."""
    columns = shape.get(COLUMNS) if isinstance(shape, Mapping) else None
    named = [column.get(table_keys.KEY) for column in columns if isinstance(column, Mapping)] if isinstance(
        columns, list) else []
    return frozenset(key for key in named if isinstance(key, str))


# The keys each kind writes besides those its own parts add (``_added_keys``).
_KIND_KEYS: Mapping[str, FrozenSet[str]] = {
    **{kind: frozenset({VALUE}) for kind in (VALUE, *NUMBER_KINDS)},
    SERIES: frozenset({group_keys.POINTS, X, Y}),
    TOP: frozenset({group_keys.ROWS, group_keys.KEY, group_keys.VALUE}),
    TABLE: frozenset({table_keys.ROWS, table_keys.TOTAL}),
    PAIRS: frozenset({group_keys.POINTS, X, Y, table_keys.TOTAL}),
    GRID: frozenset({group_keys.POINTS, X, POINT_GROUP, Y, table_keys.TOTAL}),
}


def _added_keys(shape: Mapping[str, Any]) -> FrozenSet[str]:
    """The keys a shape's own parts add: a comparison's, a trend's, a point's label and a table's columns."""
    return frozenset({
        *((aggregate_keys.PREVIOUS, aggregate_keys.CHANGE) if COMPARE in shape else ()),
        *((TREND, X, Y) if TREND in shape else ()), *((POINT_LABEL,) if LABEL in shape else ()),
        *_column_keys(shape),
    })


def shaped_keys(shape: Any) -> FrozenSet[str]:
    """Every key an outline of shaped data may show: the keys the shapes write (``SHAPED_DATA_KEYS``) and a table's
    column keys. Core knows them from the shape, never from the answer (``outline.outline_of``)."""
    return SHAPED_DATA_KEYS | _column_keys(shape)


def written_keys(shape: Any) -> FrozenSet[str]:
    """The keys this one ``shape`` writes, its kind's and its own parts', for a caller who is told the keys in place
    of the data. Anything that is not a shape gives every key the shapes write (``SHAPED_DATA_KEYS``)."""
    kind = shape.get(KIND) if isinstance(shape, Mapping) else None
    if not isinstance(kind, str) or kind not in _KIND_KEYS:
        return SHAPED_DATA_KEYS
    return _KIND_KEYS[kind] | _added_keys(shape)


__all__ = [
    "SHAPED_DATA_KEYS", "SHAPED_MAX_BYTES", "Shaped", "apply_shape", "counted_field", "rows_of", "shaped_answer",
    "shaped_keys", "written_keys",
]
