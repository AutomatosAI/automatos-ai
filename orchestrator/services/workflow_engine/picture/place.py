"""Where each card goes: a row below all that it waits for, and a column that keeps the arrows from crossing."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

Place = Dict[str, int]
Rows = List[List[str]]
Links = List[Tuple[str, str]]
SWEEPS = 12


def place(after: Mapping[str, Sequence[str]]) -> Tuple[Dict[str, Place], List[Dict[str, Any]]]:
    """``after`` has the steps in order. Returns each one's place, and the arrows with the places they pass."""
    depth: Dict[str, int] = {}
    for one, before in after.items():
        depth[one] = 1 + max((depth[other] for other in before), default=-1)
    rows: Rows = [[] for _ in range(max(depth.values()) + 1)]
    for one in after:
        rows[depth[one]].append(one)
    paths = [_path(other, one, depth, rows) for one, before in after.items() for other in dict.fromkeys(before)]
    _untangle(rows, [link for path in paths for link in zip(path, path[1:])])
    at = {one: {"row": number, "column": column} for number, row in enumerate(rows) for column, one in enumerate(row)}
    return ({one: at[one] for one in after},
            [{"from": path[0], "to": path[-1], "through": [at[one] for one in path[1:-1]]} for path in paths])


def _path(start: str, end: str, depth: Mapping[str, int], rows: Rows) -> List[str]:
    """The arrow, with a stand-in in each row it passes. A step's id has no space, so no stand-in is taken for one."""
    between = [f"{start} {end} {row}" for row in range(depth[start] + 1, depth[end])]
    for row, one in enumerate(between, depth[start] + 1):
        rows[row].append(one)
    return [start, *between, end]


def _untangle(rows: Rows, links: Links) -> None:
    """Sort each row by where its neighbours are, down and up a few times."""
    near: Dict[str, List[str]] = {}
    for one, other in links:
        near.setdefault(one, []).append(other)
        near.setdefault(other, []).append(one)
    for sweep in range(SWEEPS):
        down = sweep % 2 == 0
        for number in range(1, len(rows)) if down else range(len(rows) - 2, -1, -1):
            _sort(rows[number], rows[number - 1 if down else number + 1], near)


def _sort(row: List[str], other: List[str], near: Mapping[str, List[str]]) -> None:
    spot = {one: (number + 0.5) / len(other) for number, one in enumerate(other)}

    def pull(one: str) -> float:
        found = [spot[neighbour] for neighbour in near.get(one, []) if neighbour in spot]
        return sum(found) / len(found) if found else 0.5
    row.sort(key=pull)
