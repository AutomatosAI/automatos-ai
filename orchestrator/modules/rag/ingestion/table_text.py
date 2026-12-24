"""A table's rows as the Markdown ingestion stores, and a Word file's text with its tables (#2120)."""
from __future__ import annotations

from typing import Any, Iterable, List, Sequence


def cell_text(value: Any) -> str:
    """One cell as text on one line. Only an empty cell (None) is blank: 0 and False are values."""
    return "" if value is None else " ".join(str(value).split())


def markdown_table(rows: Sequence[Iterable[Any]]) -> str:
    """``rows`` as a Markdown table, the first row its header; "" for no rows."""
    if not rows:
        return ""
    header, *body = [[cell_text(cell) for cell in row] for row in rows]
    lines = [header, ["---"] * len(header), *body]
    return "".join("| " + " | ".join(line) + " |\n" for line in lines)


def _word_cell_text(cell: Any) -> str:
    """A Word cell's paragraphs, and any table inside it as "a, b; c, d"."""
    parts = []
    for block in cell.iter_inner_content():
        if hasattr(block, "rows"):
            parts.append("; ".join(", ".join(filter(None, map(cell_text, row))) for row in _table_rows(block)))
        else:
            parts.append(block.text)
    return "\n".join(parts)


def _table_rows(table: Any) -> List[List[str]]:
    """A Word table's rows as text; a cell merged across columns or rows is given once, blank after.

    Read from the table's own cells: ``row.cells`` builds the whole table's grid again for each row."""
    # Loaded with the first Word file, not when the app starts
    from docx.oxml.simpletypes import ST_Merge
    from docx.table import _Cell

    rows: List[List[str]] = []
    for row in table._tbl.tr_lst:
        texts: List[str] = []
        for cell in row.tc_lst:
            texts.append("" if cell.vMerge == ST_Merge.CONTINUE else _word_cell_text(_Cell(cell, table)))
            texts += [""] * (cell.grid_span - 1)
        rows.append(texts)
    return rows


def docx_text(document: Any) -> str:
    """A python-docx document's paragraphs and tables, in the order they are written."""
    parts = []
    for block in document.iter_inner_content():
        parts.append(f"\n{markdown_table(_table_rows(block))}" if hasattr(block, "rows") else block.text)
    return "\n".join(parts).strip()


__all__ = ["cell_text", "docx_text", "markdown_table"]
