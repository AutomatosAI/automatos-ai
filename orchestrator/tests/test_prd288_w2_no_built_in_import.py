"""PRD-288 Wave 2 (§10.6 guard one, backend half; D31): no file of core imports built-in code.

Built-in code lives in ``orchestrator/ee`` (D25) and is reached only through ``load_built_in_modules``, which
imports the packages ``BUILT_IN_MODULES`` names. So no Python file of core (everything under ``orchestrator/``
except ``tests/`` and ``ee/`` itself) may import the package ``ee`` or anything under it: not with ``import``,
not with ``from ... import``, and not by naming it to ``importlib.import_module`` or ``__import__``. Each file is
read with ``ast``; the scan must read a sensible number of files, so it can never pass on nothing.
"""
from __future__ import annotations

import ast
import warnings
from pathlib import Path
from typing import Iterator, List, Optional

ORCH = Path(__file__).resolve().parents[1]
BUILT_IN_PACKAGE = "ee"
SKIPPED_TOP_LEVEL = {"tests", BUILT_IN_PACKAGE}
SKIPPED_ANYWHERE = {"__pycache__", "node_modules", ".venv"}
DYNAMIC_IMPORTERS = {"import_module", "__import__"}
FEWEST_FILES = 1500  # core has about 2,500 Python files outside tests/


def _core_files() -> Iterator[Path]:
    for path in sorted(ORCH.rglob("*.py")):
        parts = path.relative_to(ORCH).parts
        if parts[0] in SKIPPED_TOP_LEVEL or SKIPPED_ANYWHERE.intersection(parts):
            continue
        yield path


def _is_built_in(name: Optional[str]) -> bool:
    return bool(name) and (name == BUILT_IN_PACKAGE or name.startswith(f"{BUILT_IN_PACKAGE}."))


def _dynamic_target(node: ast.Call) -> Optional[str]:
    func = node.func
    called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    if called not in DYNAMIC_IMPORTERS or not node.args:
        return None
    first = node.args[0]
    return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None


def _built_in_imports(tree: ast.AST) -> List[str]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names if _is_built_in(alias.name)]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and _is_built_in(node.module):
            found.append(node.module)
        elif isinstance(node, ast.Call) and _is_built_in(_dynamic_target(node)):
            found.append(_dynamic_target(node))
    return found


def _parsed(path: Path) -> ast.AST:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # an old string escape is not this guard's concern
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_no_file_of_core_imports_built_in_code():
    files = list(_core_files())
    assert len(files) >= FEWEST_FILES, f"the scan read {len(files)} files: it is not looking at core"

    offenders = [f"{path.relative_to(ORCH)}: {name}" for path in files for name in _built_in_imports(_parsed(path))]

    assert not offenders, "core imports built-in code; reach it only through load_built_in_modules:\n  " + \
        "\n  ".join(offenders)


def test_the_guard_finds_each_way_of_importing_it():
    source = "\n".join([
        "import ee",
        "import ee.cluster_war_room as war_room",
        "from ee.cluster_war_room import register",
        "importlib.import_module('ee.cluster_war_room')",
        "__import__('ee')",
        "import eel",
        "from .ee import nothing",
        "from services.ee import nothing_either",
    ])
    assert sorted(_built_in_imports(ast.parse(source))) == [
        "ee", "ee", "ee.cluster_war_room", "ee.cluster_war_room", "ee.cluster_war_room",
    ]


def test_the_loader_names_no_built_in_package_itself():
    loader = ORCH / "services" / "module_host" / "built_in" / "loader.py"
    assert loader in set(_core_files())
    assert _built_in_imports(_parsed(loader)) == []
