"""PRD-285 US-202 (§5.11): no caller outside ``core/llm/`` names a provider in code.

A model call that chooses its provider by its own settings can be pointed at your own model server
(or anywhere else) by a person; one that names its provider in code cannot, and stays out of
"where model calls go". PRD-284's ``test_prd284_no_direct_llm_sdks.py`` stops a new direct SDK
client; this guard stops the next step up: a provider written into a call to the LLM manager.

It fails on a string literal passed as the provider to ``create_llm_manager(`` or ``LLMManager(``
(by keyword, or in the provider's position), or a module-level name bound to one, in any file
outside ``core/llm/`` and the tests. The places that are legitimately fixed today are allowlisted
by exact ``(relative_path, enclosing_function)`` count, each with its reason, as PRD-284's guard
does.

Every existing call site was read when this was written (PRD-285 Wave 2): the blog cover image
named ``openrouter`` and moved to ``BLOG_COVER_PROVIDER``; the OpenRouter web search backend is the
one call that stays.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

ORCH = Path(__file__).resolve().parents[1]
# The manager's constructors, and where each takes ``provider`` positionally.
PROVIDER_POSITIONS: Dict[str, int] = {"create_llm_manager": 1, "LLMManager": 2}
EXEMPT_PREFIXES = ("core/llm/", "tests/", "alembic/versions/", "evals/", "scripts/eval/")
SKIPPED_DIRS = frozenset({"__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"})
MIN_SCANNED_FILES = 500

# Exact existing call sites that name a provider: (relative_path, enclosing_function) -> (count, reason).
ALLOWLIST: Dict[Tuple[str, str], Tuple[int, str]] = {
    ("services/web_search.py", "_search_openrouter"): (
        1,
        "The OpenRouter web search backend runs OpenRouter's own server tool (openrouter:web_search), "
        "which no other provider answers. Which backend runs is chosen by its settings (OpenRouter, "
        "Composio Search, SearXNG), and PRD-284's check_install_provider refuses it under a lock.",
    ),
}


def _module_strings(tree: ast.AST) -> Dict[str, str]:
    """Module-level names bound once to a string literal (``BACKEND_OPENROUTER = "openrouter"``)."""
    bound: Dict[str, str] = {}
    for node in getattr(tree, "body", []):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    bound[target.id] = node.value.value
        elif (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
              and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            bound[node.target.id] = node.value.value
    return bound


def _called_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _provider_argument(node: ast.Call, position: int) -> Optional[ast.AST]:
    for keyword in node.keywords:
        if keyword.arg == "provider":
            return keyword.value
    return node.args[position] if len(node.args) > position else None


def _named_provider(value: Optional[ast.AST], strings: Dict[str, str]) -> str:
    """The provider ``value`` names in code, or ``""`` when it is read at run time."""
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        return value.value
    if isinstance(value, ast.Name):
        return strings.get(value.id, "")
    return ""


def providers_named_in_code(source: str) -> List[Tuple[int, str, str]]:
    """Sorted ``(line, enclosing_function, provider)`` for each manager call naming its provider in code."""
    tree = ast.parse(source)
    strings = _module_strings(tree)
    hits: List[Tuple[int, str, str]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.scope: List[str] = ["<module>"]

        def _visit_func(self, node: ast.AST) -> None:
            self.scope.append(getattr(node, "name", "<lambda>"))
            self.generic_visit(node)
            self.scope.pop()

        visit_FunctionDef = _visit_func
        visit_AsyncFunctionDef = _visit_func

        def visit_Call(self, node: ast.Call) -> None:
            position = PROVIDER_POSITIONS.get(_called_name(node))
            if position is not None:
                named = _named_provider(_provider_argument(node, position), strings)
                if named:
                    hits.append((getattr(node, "lineno", 0), self.scope[-1], named))
            self.generic_visit(node)

    _Visitor().visit(tree)
    return sorted(hits)


def scanned_files() -> List[str]:
    paths = (
        path
        for path in ORCH.rglob("*.py")
        if not SKIPPED_DIRS & set(path.relative_to(ORCH).parts)
    )
    return sorted(
        rel
        for rel in (path.relative_to(ORCH).as_posix() for path in paths)
        if not rel.startswith(EXEMPT_PREFIXES)
    )


def _hits_in(relative: str, root: Path = ORCH) -> List[Tuple[int, str, str]]:
    """The hits in ``relative``; a file that does not parse fails the scan with its name."""
    try:
        return providers_named_in_code((root / relative).read_text(encoding="utf-8"))
    except SyntaxError as exc:
        pytest.fail(f"orchestrator/{relative} does not parse, so it cannot be scanned: {exc.msg} (line {exc.lineno})")


def test_no_caller_outside_core_llm_names_a_provider_in_code():
    offenders: List[str] = []
    for rel in scanned_files():
        counts = Counter((rel, fn) for _line, fn, _provider in _hits_in(rel))
        for (path, fn), actual in sorted(counts.items()):
            allowed = ALLOWLIST.get((path, fn), (0, ""))[0]
            if actual > allowed:
                offenders.append(f"orchestrator/{path}::{fn}: {actual} provider(s) named in code (allowed {allowed})")
    assert not offenders, (
        "Read the provider from a setting (config.py) beside the model setting, so a person can point the "
        "call elsewhere and 'where model calls go' shows it:\n" + "\n".join(offenders)
    )


def test_every_allowlist_entry_matches_exact_count():
    for (relative, fn), (expected, reason) in ALLOWLIST.items():
        actual = sum(1 for _line, hit_fn, _provider in _hits_in(relative) if hit_fn == fn)
        assert reason and actual == expected, f"ALLOWLIST[{relative}::{fn}] expected {expected}, found {actual}"


def test_the_blog_cover_image_no_longer_names_openrouter():
    assert _hits_in("modules/tools/discovery/handlers_blog.py") == []


def test_scan_covers_backend():
    files = scanned_files()
    assert len(files) >= MIN_SCANNED_FILES
    assert not [rel for rel in files if rel.startswith(EXEMPT_PREFIXES)]
    assert "modules/tools/discovery/handlers_blog.py" in files and "services/web_search.py" in files


@pytest.mark.parametrize("source", [
    "from core.llm import create_llm_manager\nm = create_llm_manager(service_name='x', provider='openrouter')\n",
    "from core.llm import create_llm_manager\nm = create_llm_manager('x', 'anthropic', 'claude-haiku-5-5')\n",
    "from core.llm.manager import LLMManager\nm = LLMManager(provider='own_server', model='m')\n",
    "from core.llm.manager import LLMManager\nm = LLMManager(None, 'svc', 'openai')\n",
    "import core.llm as cl\ndef f():\n    return cl.create_llm_manager(provider='nvidia')\n",
    "BACKEND = 'openrouter'\ndef f():\n    return create_llm_manager(provider=BACKEND, model='m')\n",
    "BACKEND: str = 'openrouter'\ndef f():\n    return create_llm_manager(provider=BACKEND)\n",
])
def test_detector_catches_a_provider_named_in_code(source):
    assert providers_named_in_code(source)


@pytest.mark.parametrize("source", [
    "from core.llm import create_llm_manager\nm = create_llm_manager(service_name='x')\n",
    "from config import config\nm = create_llm_manager(service_name='x', provider=config.BLOG_COVER_PROVIDER)\n",
    "def f(provider):\n    return create_llm_manager(service_name='x', provider=provider, model='m')\n",
    "m = create_llm_manager('svc')\n",
    "m = LLMManager(config=cfg, workspace_id='w')\n",
    "def f():\n    '''Mentions create_llm_manager(provider=\"openrouter\") only in a docstring.'''\n    return 1\n",
    "m = record(provider='openrouter')\n",
])
def test_detector_ignores_a_provider_read_at_run_time(source):
    assert providers_named_in_code(source) == []


def test_a_file_that_does_not_parse_fails_with_its_name(tmp_path):
    (tmp_path / "broken_caller.py").write_text("def f(:\n    return create_llm_manager(provider='x')\n")
    with pytest.raises(pytest.fail.Exception, match="orchestrator/broken_caller.py does not parse"):
        _hits_in("broken_caller.py", root=tmp_path)


def test_detector_names_the_enclosing_function():
    source = "async def _cover():\n    return create_llm_manager(provider='openrouter', model='m')\n"
    assert providers_named_in_code(source) == [(2, "_cover", "openrouter")]
