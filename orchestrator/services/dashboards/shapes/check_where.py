"""PRD-300 §5.6: a shape's ``where``, at most ``WHERE_MAX`` tests that must all hold for a row to count.

A test is ``{field, is: <text, number or boolean>}``, ``{field, after: <time word>}`` or ``{field, before: <time
word>}``: a pointer into one row and exactly one of the three. Text in ``is`` is at most ``IS_TEXT_MAX_CHARS``
characters.
"""
from __future__ import annotations

from typing import Any, Dict, List

from services.dashboards.shapes.check_common import checked_object, checked_pointer, listed
from services.dashboards.shapes.errors import ShapeRefused, shown
from services.dashboards.shapes.times import checked_time_word
from services.dashboards.shapes.values import number_of

WHERE_MAX = 5
IS_TEXT_MAX_CHARS = 500
FIELD, IS, AFTER, BEFORE = "field", "is", "after", "before"
TESTS = (IS, AFTER, BEFORE)
TEST_KEYS = ((FIELD,), TESTS)

WHERE_NOT_A_LIST = (f"{{where}}: the shape's \"where\" is {{value}}: it is a list of at most {WHERE_MAX} tests, "
                    "each {{\"field\", \"is\" or \"after\" or \"before\"}}.")
WHERE_TOO_MANY = f"{{where}}: the shape's \"where\" holds {{count}} tests: a shape takes at most {WHERE_MAX}."
NOT_ONE_TEST = "{where}: where test {place} gives {given}: a test gives exactly one of {tests}."
IS_VALUE = ("{where}: the \"is\" of where test {place} is {value}: it is text (at most "
            f"{IS_TEXT_MAX_CHARS} characters), a number, true or false.")


def checked_where(value: Any, where: str) -> List[Dict[str, Any]]:
    """A shape's ``where``: a list of at most ``WHERE_MAX`` tests, each a new dict."""
    if not isinstance(value, list):
        raise ShapeRefused(WHERE_NOT_A_LIST.format(where=where, value=shown(value)))
    if len(value) > WHERE_MAX:
        raise ShapeRefused(WHERE_TOO_MANY.format(where=where, count=len(value)))
    return [_checked_test(item, place, where) for place, item in enumerate(value, start=1)]


def _checked_test(value: Any, place: int, where: str) -> Dict[str, Any]:
    """One test: a field and exactly one of is, after and before, each of its kind."""
    test = checked_object(value, TEST_KEYS, where, f"where test {place}")
    given = [name for name in TESTS if name in test]
    if len(given) != 1:
        named = listed([f"\"{name}\"" for name in given]) if given else "none of them"
        raise ShapeRefused(NOT_ONE_TEST.format(where=where, place=place, given=named,
                                               tests=listed([f"\"{name}\"" for name in TESTS])))
    test[FIELD] = checked_pointer(test[FIELD], where, f"the field of where test {place}")
    (name,) = given
    if name == IS:
        test[IS] = _checked_is(test[IS], place, where)
    else:
        test[name] = checked_time_word(test[name], where=f"{where}, the \"{name}\" of where test {place}")
    return test


def _checked_is(value: Any, place: int, where: str) -> Any:
    """The value an ``is`` test compares with: text, a number (not NaN or infinity) or a boolean."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and len(value) <= IS_TEXT_MAX_CHARS:
        return value
    if not isinstance(value, str) and number_of(value) is not None:
        return value
    raise ShapeRefused(IS_VALUE.format(where=where, place=place, value=shown(value)))


__all__ = ["WHERE_MAX", "checked_where"]
