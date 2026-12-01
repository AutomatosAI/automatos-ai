"""PRD-284 US-103: AST regression test forbidding new direct third-party LLM SDK clients
outside ``orchestrator/core/llm/clients/``.

Modeled on ``test_prd277_no_raw_edition_checks.py``. Any new model call must go
through ``LLMManager`` or ``EmbeddingManager`` so the enterprise install-wide
model lock enforces fail-closed automatically. The small allowlist below pins
existing call sites that have explicit PRD-284 policy guards.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import List, Tuple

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
EXEMPT_PREFIXES = ("core/llm/clients/", "tests/", "alembic/versions/", "evals/", "scripts/eval/")
SKIPPED_DIRS = frozenset({"__pycache__", ".venv", "venv", "node_modules", ".pytest_cache"})

# Existing guarded call sites (every one enforces core.llm.model_policy_install).
ALLOWLIST = {
    "api/memory_stats.py": "Guarded by enforce_install_chat_model('openrouter', config.LLM_MODEL).",
    "api/user_api_keys.py": "BYOK live-validation helpers; every route enforces _enforce_install_provider.",
    "core/services/plugin_security_scanner.py": "Guarded by enforce_install_chat_model('anthropic', model).",
    "modules/rag/ingestion/multimodal/processors.py": "Guarded by check_install_provider('openai').",
    "services/themes/llm_stage.py": "Guarded by check_install_provider('anthropic').",
}
MIN_SCANNED_FILES = 500


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def direct_sdk_instantiations(source: str) -> List[Tuple[int, str]]:
    """Return sorted ``(line, constructor_name)`` pairs for direct third-party LLM SDK calls."""
    tree = ast.parse(source)
    hits: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in DIRECT_SDK_CONSTRUCTORS:
                hits.append((getattr(node, "lineno", 0), name))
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


def _hits_in(relative: str) -> List[Tuple[int, str]]:
    return direct_sdk_instantiations((ORCH / relative).read_text(encoding="utf-8"))


def test_no_new_direct_third_party_llm_sdk_instantiations():
    offenders = [
        f"orchestrator/{rel}:{line}: direct {name}(...) outside core/llm/clients/"
        for rel in scanned_files()
        if rel not in ALLOWLIST
        for line, name in _hits_in(rel)
    ]
    assert not offenders, (
        "Route LLM calls through LLMManager / EmbeddingManager instead of instantiating "
        "third-party SDK clients directly:\n" + "\n".join(offenders)
    )


def test_every_allowlist_entry_is_still_needed():
    for relative, reason in ALLOWLIST.items():
        assert reason and _hits_in(relative), (
            f"{relative} no longer instantiates a direct LLM SDK client — remove it from ALLOWLIST"
        )


def test_scan_covers_backend():
    files = scanned_files()
    assert len(files) >= MIN_SCANNED_FILES
    assert not [rel for rel in files if rel.startswith(EXEMPT_PREFIXES)]


@pytest.mark.parametrize("source", [
    "import openai\nc = openai.OpenAI(api_key='k')\n",
    "from openai import AsyncOpenAI\nc = AsyncOpenAI(api_key='k')\n",
    "import anthropic\nc = anthropic.Anthropic(api_key='k')\n",
    "from anthropic import AsyncAnthropic\nc = AsyncAnthropic()\n",
    "from openai import AzureOpenAI\nc = AzureOpenAI()\n",
])
def test_detector_catches_direct_sdks(source):
    assert direct_sdk_instantiations(source)


@pytest.mark.parametrize("source", [
    "from core.llm.manager import create_llm_manager\nm = create_llm_manager()\n",
    "def helper():\n    '''Mentions OpenAI() only in a docstring.'''\n    return 1\n",
])
def test_detector_ignores_clean_code(source):
    assert direct_sdk_instantiations(source) == []
