"""PRD-300 §5.6: the ``table`` shape, ``{"rows": [{<column key>: <cell>}], "total": n}``.

Each row becomes one object with a cell for each column (``values.cell_of``: text cut at 500 characters, a number,
a boolean, or nothing for an object, a list or a field that is not there). ``total`` is how many rows there are
after ``where`` and before ``limit``. ``sort`` orders by one column: the cells that are numbers (or text that holds
one) by their number first, then the other text and booleans by their text, each in the order asked, and the rows
whose cell is nothing last whatever the order; rows that tie keep their order. Then ``limit`` cuts.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from services.dashboards.shapes.check_parts import ORDERS
from services.dashboards.shapes.pointers import read_pointer
from services.dashboards.shapes.values import cell_of, key_text, number_of

ASC, DESC = ORDERS
KEY, FIELD, BY, ORDER = "key", "field", "by", "order"
ROWS, TOTAL = "rows", "total"


def table_data(rows: Sequence[Any], columns: Sequence[Mapping[str, Any]], sort: Optional[Mapping[str, Any]],
               limit: int) -> Dict[str, Any]:
    """A ``table``'s shaped data (module docstring)."""
    shaped = [{column[KEY]: cell_of(read_pointer(row, column[FIELD])) for column in columns} for row in rows]
    if sort is not None:
        shaped = sorted_rows(shaped, sort[BY], sort[ORDER])
    return {ROWS: shaped[:limit], TOTAL: len(shaped)}


def sorted_rows(rows: List[Dict[str, Any]], by: str, order: str) -> List[Dict[str, Any]]:
    """``rows`` by their cell ``by``: the cells that are numbers first, then the other text, each in ``order``,
    then the rows whose cell is nothing. A new list; rows that tie keep their order."""
    reverse = order == DESC
    numbers = [row for row in rows if number_of(row[by]) is not None]
    others = [row for row in rows if row[by] is not None and number_of(row[by]) is None]
    empty = [row for row in rows if row[by] is None]
    return (sorted(numbers, key=lambda row: number_of(row[by]), reverse=reverse)
            + sorted(others, key=lambda row: key_text(row[by]) or "", reverse=reverse)
            + empty)


__all__ = ["sorted_rows", "table_data"]
