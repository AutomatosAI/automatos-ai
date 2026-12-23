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


def _table_rows(table: Any) -> List[List[str]]:
    """A Word table's rows as text; a cell merged across columns or rows is given once, blank after."""
    seen: set = set()
    rows: List[List[str]] = []
    for row in table.rows:
        texts = []
        for cell in row.cells:
            texts.append("" if cell._tc in seen else cell.text)
            seen.add(cell._tc)
        rows.append(texts)
    return rows


def docx_text(document: Any) -> str:
    """A python-docx document's paragraphs and tables, in the order they are written."""
    parts = []
    for block in document.iter_inner_content():
        parts.append(f"\n{markdown_table(_table_rows(block))}" if hasattr(block, "rows") else block.text)
    return "\n".join(parts).strip()


__all__ = ["cell_text", "docx_text", "markdown_table"]
