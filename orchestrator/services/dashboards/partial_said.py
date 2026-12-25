"""PRD-300 §5.6 and §5.8: why a feed's outcome is ``partial``, in sentences its tile shows.

A run is ``partial`` when its figures are there but may not be the whole. The tile already says so in its state's
line: the outcome's ``error`` when it has one, else the page's own line for an answer that looks cut off ("This may
not be everything: <app> returned the first part only"). So an answer that only looks cut off carries no sentence,
as before, and every other reason carries its own:

* ``FIRST_PAGE``: a figure over exactly a common page size of rows, with no limit asked for
  (``cutoff.looks_first_page``); not said when the answer already looks cut off;
* ``NOT_COUNTED``: rows an aggregate did not count because their field is there but is not a number
  (``Shaped.not_counted``);
* ``FUTURE``: rows dated after the run's moment, left out of a shape that buckets by time (``Shaped.future``);
* ``CAPPED``: a log query's count that stops at its limit (``telemetry.runner``);
* ``CAPPED_LINES``: a log query's table that stops at its limit (``telemetry.runner``).

With any of them, a cut-off answer's line comes first (``CUT_OFF``), so nothing is lost. The sentences are a
person's: they name no feed, shape or field. Pure.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple

from services.dashboards.shapes.apply import Shaped
from services.dashboards.shapes.check import KIND
from services.dashboards.shapes.cutoff import looks_cut_off, looks_first_page

CUT_OFF = "This may not be everything: the source returned the first part only."
FIRST_PAGE = ("This figure may cover only the first page: the source answered exactly {rows} rows, a usual page "
              "size, and no limit was asked for.")
NOT_COUNTED = ("{count} rows not counted: their figure is not a number.", "1 row not counted: its figure is not a "
               "number.")
FUTURE = ("{count} rows dated in the future left out.", "1 row dated in the future left out.")
CAPPED = "At least {limit}: the count stops at {limit}."
CAPPED_LINES = ("Only the newest {count} lines were read: there may be more.", "Only the newest line was read: there "
                "may be more.")
SENTENCE_GAP = " "


def counted(said: Tuple[str, str], count: int) -> str:
    """The sentence of ``said`` (its many form, then its one form) for ``count`` rows."""
    many, one = said
    return one if count == 1 else many.format(count=count)


def shaped_reasons(shaped: Shaped) -> Tuple[str, ...]:
    """The sentences for what a shape left out: rows not counted, rows dated in the future."""
    return tuple(
        counted(said, count) for said, count in ((NOT_COUNTED, shaped.not_counted), (FUTURE, shaped.future))
        if count > 0)


def partial_sentence(cut_off: bool, reasons: Sequence[str]) -> Optional[str]:
    """The outcome's sentence: None when there is no reason but a cut-off answer (the tile's own line says it),
    else every reason, the cut-off line first when the answer looks cut off too."""
    if not reasons:
        return None
    return SENTENCE_GAP.join(((CUT_OFF,) if cut_off else ()) + tuple(reasons))


def run_partial(shape: Mapping[str, Any], answer: Any, rows: Optional[Sequence[Any]], params: Mapping[str, Any],
                shaped: Shaped) -> Tuple[bool, Optional[str]]:
    """Whether a tool feed's run is ``partial``, and its sentence (module docstring)."""
    cut_off = looks_cut_off(answer, rows, params)
    first_page = not cut_off and looks_first_page(shape[KIND], rows, params)
    reasons = ((FIRST_PAGE.format(rows=len(rows or ())),) if first_page else ()) + shaped_reasons(shaped)
    return cut_off or bool(reasons), partial_sentence(cut_off, reasons)


__all__ = [
    "CAPPED", "CAPPED_LINES", "CUT_OFF", "FIRST_PAGE", "FUTURE", "NOT_COUNTED", "counted", "partial_sentence",
    "run_partial", "shaped_reasons",
]
