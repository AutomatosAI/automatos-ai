"""PRD-300 §5.6: the ``table`` shape, ``{"rows": [{<column key>: <cell>}], "total": n}``.

Each row becomes one object with a cell for each column (``values.cell_of``: text cut at 500 characters, a number,
a boolean, or nothing for an object, a list or a field that is not there). ``total`` is how many rows there are
after ``where`` and before ``limit``. ``sort`` orders by one column: numbers (and text that holds one) as numbers
first, then other text and booleans by their text, with nothing last whatever the order; rows that tie keep their
order. Then ``limit`` cuts.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from services.dashboards.shapes.check_parts import ORDERS
from services.dashboards.shapes.pointers import read_pointer
from services.dashboards.shapes.values import cell_of, key_text, number_of

ASC, DESC = ORDERS
KEY, FIELD, BY, ORDER = "key", "field", "by", "order"
ROWS, TOTAL = "rows", "total"

CellOrder = Tuple[int, Any, str]


def table_data(rows: Sequence[Any], columns: Sequence[Mapping[str, Any]], sort: Optional[Mapping[str, Any]],
               limit: int) -> Dict[str, Any]:
    """A ``table``'s shaped data (module docstring)."""
    shaped = [{column[KEY]: cell_of(read_pointer(row, column[FIELD])) for column in columns} for row in rows]
    if sort is not None:
        shaped = sorted_rows(shaped, sort[BY], sort[ORDER])
    return {ROWS: shaped[:limit], TOTAL: len(shaped)}


def sorted_rows(rows: List[Dict[str, Any]], by: str, order: str) -> List[Dict[str, Any]]:
    """``rows`` in ``order`` of their cell ``by``; rows whose cell is nothing last. A new list."""
    present = [row for row in rows if row[by] is not None]
    empty = [row for row in rows if row[by] is None]
    return sorted(present, key=lambda row: _cell_order(row[by]), reverse=order == DESC) + empty


def _cell_order(cell: Any) -> CellOrder:
    """How a cell sorts: a number by its value, before anything else by its text."""
    number = number_of(cell)
    if number is not None:
        return (0, number, "")
    return (1, 0, key_text(cell) or "")


__all__ = ["sorted_rows", "table_data"]
