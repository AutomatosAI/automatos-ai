"""PRD-284 US-103: AST regression test forbidding new direct third-party LLM SDK clients
outside ``orchestrator/core/llm/clients/``.

Modeled on ``test_prd277_no_raw_edition_checks.py``. Any new model call must go
through ``LLMManager`` or ``EmbeddingManager`` so the enterprise install-wide
model lock enforces fail-closed automatically.

Resolves ``import ... as alias`` and ``from ... import X as alias`` bindings so
aliased SDK constructors cannot slip past, and scopes the allowlist to exact
``(relative_path, function_name)`` call-site counts rather than whole-file
exemptions.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pytest

ORCH = Path(__file__).resolve().parents[1]
DIRECT_SDK_CONSTRUCTORS = frozenset({
    "Anthropic",
    "AsyncAnthropic",
    "OpenAI",
    "AsyncOpenAI",
    "AzureOpenAI",
    "AsyncAzureOpenAI",
    "Cohere",
})
SDK_MODULES = frozenset({"openai", "anthropic", "cohere"})
EXEMPT_PREFIXES = ("core/llm/clients/", "tests/", "alembic/versions/", "evals/", "scripts/eval/")
SKIPPED_DIRS = frozenset({"__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"})

# Exact existing guarded call sites: (relative_path, enclosing_function) -> (count, reason).
ALLOWLIST: Dict[Tuple[str, str], Tuple[int, str]] = {
    ("api/memory_stats.py", "_consolidated_content"): (1, "Guarded by enforce_install_chat_model('openrouter', config.LLM_MODEL)."),
    ("core/llm/key_check.py", "_check_openai"): (1, "BYOK live-check; its callers hold the install lock (_enforce_install_provider)."),
    ("core/llm/key_check.py", "_check_anthropic"): (1, "BYOK live-check; its callers hold the install lock (_enforce_install_provider)."),
    ("core/llm/key_check.py", "_check_openai_compatible"): (1, "BYOK live-check; its callers hold the install lock (_enforce_install_provider)."),
    ("core/llm/key_check.py", "_check_azure"): (1, "BYOK live-check; its callers hold the install lock (_enforce_install_provider)."),
    ("core/services/plugin_security_scanner.py", "llm_security_scan"): (1, "Guarded by check_install_chat_model('anthropic', model)."),
    ("modules/rag/ingestion/multimodal/processors.py", "create_multimodal_processor"): (1, "Guarded by check_install_provider('openai')."),
    ("services/themes/llm_stage.py", "_client_call"): (1, "Guarded by check_install_chat_model('anthropic', ...)."),
}
MIN_SCANNED_FILES = 500


def _collect_bindings(tree: ast.AST) -> Tuple[Dict[str, str], Set[str]]:
    """Collect aliased constructor names (``from openai import OpenAI as O``) and
    aliased SDK module names (``import openai as oa``)."""
    ctor_aliases: Dict[str, str] = {}
    mod_aliases: Set[str] = set(SDK_MODULES)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in SDK_MODULES:
                    mod_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in SDK_MODULES:
                for alias in node.names:
                    if alias.name in DIRECT_SDK_CONSTRUCTORS:
                        ctor_aliases[alias.asname or alias.name] = alias.name
    return ctor_aliases, mod_aliases


def _resolved_constructor(node: ast.Call, ctor_aliases: Dict[str, str], mod_aliases: Set[str]) -> str:
    if isinstance(node.func, ast.Name):
        if node.func.id in DIRECT_SDK_CONSTRUCTORS:
            return node.func.id
        return ctor_aliases.get(node.func.id, "")
    if isinstance(node.func, ast.Attribute):
        if node.func.attr in DIRECT_SDK_CONSTRUCTORS:
            return node.func.attr
        if isinstance(node.func.value, ast.Name) and node.func.value.id in mod_aliases:
            return ctor_aliases.get(node.func.attr, "")
    return ""


def direct_sdk_instantiations(source: str) -> List[Tuple[int, str, str]]:
    """Return sorted ``(line, enclosing_function, constructor_name)`` tuples."""
    tree = ast.parse(source)
    ctor_aliases, mod_aliases = _collect_bindings(tree)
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
            ctor = _resolved_constructor(node, ctor_aliases, mod_aliases)
            if ctor:
                hits.append((getattr(node, "lineno", 0), self.scope[-1], ctor))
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


def _hits_in(relative: str) -> List[Tuple[int, str, str]]:
    return direct_sdk_instantiations((ORCH / relative).read_text(encoding="utf-8"))


def test_no_new_direct_third_party_llm_sdk_instantiations():
    offenders: List[str] = []
    for rel in scanned_files():
        counts = Counter((rel, fn) for _line, fn, _ctor in _hits_in(rel))
        for (path, fn), actual in sorted(counts.items()):
            allowed_count = ALLOWLIST.get((path, fn), (0, ""))[0]
            if actual > allowed_count:
                offenders.append(
                    f"orchestrator/{path}::{fn}: {actual} direct SDK call(s) (allowed {allowed_count})"
                )
    assert not offenders, (
        "Route LLM calls through LLMManager / EmbeddingManager instead of instantiating "
        "third-party SDK clients directly:\n" + "\n".join(offenders)
    )


def test_every_allowlist_entry_matches_exact_count():
    for (relative, fn), (expected_count, reason) in ALLOWLIST.items():
        actual = sum(1 for _line, hit_fn, _ctor in _hits_in(relative) if hit_fn == fn)
        assert reason and actual == expected_count, (
            f"ALLOWLIST[{relative}::{fn}] expected {expected_count} call(s), found {actual}"
        )


def test_scan_covers_backend():
    files = scanned_files()
    assert len(files) >= MIN_SCANNED_FILES
    assert not [rel for rel in files if rel.startswith(EXEMPT_PREFIXES)]


@pytest.mark.parametrize("source", [
    "import openai\nc = openai.OpenAI(api_key='k')\n",
    "import openai as oa\nc = oa.OpenAI(api_key='k')\n",
    "from openai import OpenAI as Client\nc = Client(api_key='k')\n",
    "from openai import AsyncOpenAI as AClient\nc = AClient(api_key='k')\n",
    "import anthropic as ant\nc = ant.Anthropic(api_key='k')\n",
    "from anthropic import AsyncAnthropic as AA\nc = AA()\n",
    "from openai import AzureOpenAI\nc = AzureOpenAI()\n",
])
def test_detector_catches_direct_and_aliased_sdks(source):
    assert direct_sdk_instantiations(source)


@pytest.mark.parametrize("source", [
    "from core.llm.manager import create_llm_manager\nm = create_llm_manager()\n",
    "def helper():\n    '''Mentions OpenAI() only in a docstring.'''\n    return 1\n",
])
def test_detector_ignores_clean_code(source):
    assert direct_sdk_instantiations(source) == []
