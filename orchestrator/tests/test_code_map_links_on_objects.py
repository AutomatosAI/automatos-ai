"""Which calls on an object the code map links to the project's one symbol of that name.

Every project has its own ``get`` or ``log``, so ``rows.get()`` and ``console.log()`` are not calls of them. A
call is linked when the object is the caller's own, has the name of the symbol's class, file or folder, or when
the symbol is in the file of the call. Else it stays an external reference, which a later run matches again.

Pure: the links are matched in memory.
"""
from __future__ import annotations

import pytest

import tests.conftest as _conftest

_conftest._restore_real_app_modules()

from modules.codegraph import map_store  # noqa: E402

CALLER = 1
CACHE_GET = map_store._Target(id=2, file_path="store/memory.py", class_name="ItemCache")


def _linked(receiver, *, file="app.py", from_id=CALLER, target=CACHE_GET):
    """The stored row of a call of ``get`` on ``receiver``, or of a plain ``get()`` when that is None."""
    metadata = {"line": 3, "file": file, **({} if receiver is None else {"receiver": receiver})}
    found = {"project_id": 7, "from_symbol": f"{file}::run", "to_symbol": "get", "relationship_type": "calls",
             "metadata": metadata}
    return map_store._link(found, {f"{file}::run": from_id}, {"get": [target]})


@pytest.mark.parametrize("receiver", [
    None, "self", "this", "cls", "super", "ItemCache", "itemCache", "item_cache", "memory", "store"])
def test_a_call_that_fits_the_symbol_is_a_link(receiver):
    row = _linked(receiver)
    assert (row["relationship_type"], row["to_symbol_id"]) == ("calls", CACHE_GET.id)


@pytest.mark.parametrize("receiver", ["rows", "requests", "console", "cache", "", "_"])
def test_a_call_on_another_object_is_an_external_reference(receiver):
    row = _linked(receiver)
    assert (row["relationship_type"], row["to_symbol_id"]) == ("external_reference", None)
    assert '"target_name": "get"' in row["metadata"]


def test_an_object_with_no_name_does_not_fit_a_symbol_of_the_top_folder():
    top = map_store._Target(id=2, file_path="main.py", class_name=None)
    assert _linked("", target=top)["to_symbol_id"] is None


def test_an_object_in_the_symbols_own_file_fits_but_a_symbol_does_not_call_itself_through_one():
    assert _linked("rows", file=CACHE_GET.file_path)["to_symbol_id"] == CACHE_GET.id
    assert _linked("rows", file=CACHE_GET.file_path, from_id=CACHE_GET.id)["to_symbol_id"] is None
    assert _linked("self", file=CACHE_GET.file_path, from_id=CACHE_GET.id)["to_symbol_id"] == CACHE_GET.id
