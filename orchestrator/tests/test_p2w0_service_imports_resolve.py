"""PRD-185 S5: guard against silently-severed ``core.services`` imports.

A 2026-03 rename (``recipe_*`` -> ``playbook_*``) left three
``from core.services.recipe_*`` imports pointing at deleted modules; the
``ImportError`` was swallowed, so the playbook learning loop wrote memories it
never read for 3.5 months. This test statically resolves every
``from core.services.<mod> import <Name>`` in the orchestrator against the target
module's AST — no runtime import, no heavy deps — so the next rename fails CI
instead of a swallowed log line.
"""
from __future__ import annotations

import ast
import os
import re
from functools import lru_cache
from pathlib import Path

_ORCH = Path(__file__).resolve().parent.parent
_SERVICES = _ORCH / "core" / "services"
_SKIP_DIRS = frozenset({"venv", ".venv", "node_modules", "__pycache__", "model_cache", ".git"})
_PREFIX = "core.services."
# Matches any syntactically valid `from [. ...] core . services .` (including spaces or
# backslash line continuations) so the byte pre-filter never skips a real import.
_FROM_CORE_SERVICES_RE = re.compile(
    rb"\bfrom(?:[ \t\f\v]|\\\r?\n|\.)+core(?:[ \t\f\v]|\\\r?\n)*\."
    rb"(?:[ \t\f\v]|\\\r?\n)*services(?:[ \t\f\v]|\\\r?\n)*\."
)
_COMPOUND_STMTS = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.If,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.Match,
) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())


def _may_have_service_import(raw: bytes) -> bool:
    if b"from core.services." in raw:
        return True
    if b"services" not in raw or b"from" not in raw:
        return False
    return _FROM_CORE_SERVICES_RE.search(raw) is not None


def _child_statement_blocks(stmt: ast.stmt):
    body = getattr(stmt, "body", None)
    if body:
        yield body
    orelse = getattr(stmt, "orelse", None)
    if orelse:
        yield orelse
    finalbody = getattr(stmt, "finalbody", None)
    if finalbody:
        yield finalbody
    for handler in getattr(stmt, "handlers", ()) or ():
        yield handler.body
    for case in getattr(stmt, "cases", ()) or ():
        yield case.body


def _iter_import_froms(tree: ast.Module):
    """Yield every ``ast.ImportFrom`` in ``tree`` without walking expression nodes."""
    blocks = [tree.body]
    while blocks:
        for stmt in blocks.pop():
            if isinstance(stmt, ast.ImportFrom):
                yield stmt
            elif isinstance(stmt, _COMPOUND_STMTS):
                blocks.extend(_child_statement_blocks(stmt))


def _file_service_imports(py: Path):
    """Yield (source_file, module, name, lineno) for matching imports in one file."""
    raw = py.read_bytes()
    if not _may_have_service_import(raw):
        return
    try:
        tree = ast.parse(raw.decode("utf-8"), filename=str(py))
    except (SyntaxError, UnicodeDecodeError):
        return
    for node in _iter_import_froms(tree):
        if not node.module or not node.module.startswith(_PREFIX):
            continue
        mod = node.module[len(_PREFIX):]
        if "." in mod:  # only single-segment service modules
            continue
        for alias in node.names:
            if alias.name != "*":
                yield py, mod, alias.name, node.lineno


def _iter_service_imports(root: Path = _ORCH):
    """Yield (source_file, module, name, lineno) for every
    ``from core.services.<module> import <Name>`` in ``root``."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            if fname.endswith(".py"):
                yield from _file_service_imports(Path(dirpath) / fname)


@lru_cache(maxsize=None)
def _cached_orch_service_imports():
    return tuple(_iter_service_imports(_ORCH))


def _defined_names(node: ast.stmt):
    """Yield top-level symbol names bound or re-exported by a single module statement."""
    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        yield node.name
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                yield target.id
            elif isinstance(target, (ast.Tuple, ast.List)):
                yield from (elt.id for elt in target.elts if isinstance(elt, ast.Name))
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        # annotated module constants, e.g. `VALID_EVENT_TYPES: frozenset = ...`
        yield node.target.id
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        # a module re-exports the names it imports
        for alias in node.names:
            if alias.name != "*":
                yield alias.asname or alias.name.split(".")[0]


def _module_defines(mod_path: Path):
    """Top-level class/def/assignment names a module defines (AST only)."""
    try:
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    except (SyntaxError, UnicodeDecodeError):
        return set()
    return {name for node in tree.body for name in _defined_names(node)}


def _resolve_service_module(mod: str, services_dir: Path) -> Path | None:
    mod_path = services_dir / f"{mod}.py"
    if mod_path.exists():
        return mod_path
    pkg_init = services_dir / mod / "__init__.py"
    if pkg_init.exists():
        return pkg_init
    return None


def _find_unresolved_imports(imports, root: Path = _ORCH, services_dir: Path = _SERVICES) -> list[str]:
    unresolved = []
    module_cache: dict[str, set[str] | None] = {}
    for src, mod, name, lineno in imports:
        if mod not in module_cache:
            mod_path = _resolve_service_module(mod, services_dir)
            module_cache[mod] = _module_defines(mod_path) if mod_path is not None else None
        defines = module_cache[mod]
        if defines is None:
            unresolved.append(
                f"{src.relative_to(root)}:{lineno} -> missing module core.services.{mod}"
            )
        elif name not in defines:
            unresolved.append(
                f"{src.relative_to(root)}:{lineno} -> core.services.{mod} has no '{name}'"
            )
    return unresolved


def test_core_services_imports_resolve():
    """Every ``from core.services.X import Y`` must resolve to a real module + symbol."""
    unresolved = _find_unresolved_imports(_cached_orch_service_imports())
    assert not unresolved, "Severed core.services imports:\n" + "\n".join(unresolved)


def test_no_legacy_recipe_service_imports():
    """The specific 2026-03 regression: no import of the deleted recipe_* services."""
    offenders = [
        f"{src.relative_to(_ORCH)}:{lineno} -> core.services.{mod}"
        for src, mod, name, lineno in _cached_orch_service_imports()
        if mod in {"recipe_memory_service", "recipe_learning_service", "recipe_quality_service"}
    ]
    assert not offenders, "Legacy recipe_* service imports still present:\n" + "\n".join(offenders)


def test_service_import_checker_catches_broken_and_nested_imports(tmp_path):
    """Pre-filter and statement walker catch missing modules/symbols at any nesting depth."""
    services = tmp_path / "core" / "services"
    services.mkdir(parents=True)
    (services / "real_svc.py").write_text("class Good: pass\nANSWER: int = 42\n", encoding="utf-8")
    (services / "pkg_svc").mkdir()
    (services / "pkg_svc" / "__init__.py").write_text("def exported(): pass\n", encoding="utf-8")

    caller = tmp_path / "caller.py"
    caller.write_text(
        "from core.services.real_svc import Good, ANSWER\n"
        "from core.services.pkg_svc import exported\n"
        "def run(x):\n"
        "    try:\n"
        "        from core.services.deleted_svc import Ghost\n"
        "    except ImportError:\n"
        "        from core . \\\n"
        "            services . real_svc import MissingSym\n"
        "    match x:\n"
        "        case 1:\n"
        "            from core.services.real_svc import MissingInMatch\n",
        encoding="utf-8",
    )

    imports = list(_iter_service_imports(tmp_path))
    unresolved = _find_unresolved_imports(imports, root=tmp_path, services_dir=services)
    assert sorted(unresolved) == [
        "caller.py:11 -> core.services.real_svc has no 'MissingInMatch'",
        "caller.py:5 -> missing module core.services.deleted_svc",
        "caller.py:7 -> core.services.real_svc has no 'MissingSym'",
    ]
