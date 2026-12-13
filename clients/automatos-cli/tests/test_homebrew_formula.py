"""Unit tests for the EXP-021 Homebrew formula renderer."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_homebrew_formula.py"
_SPEC = importlib.util.spec_from_file_location("render_homebrew_formula", _SCRIPT)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["render_homebrew_formula"] = _MOD
_SPEC.loader.exec_module(_MOD)


def test_render_formula_sorts_resources_and_passes_shape() -> None:
    sha_a = "a" * 64
    sha_b = "b" * 64
    sha_pkg = "c" * 64
    rendered = _MOD.render_formula(
        version="0.1.0",
        url="https://files.pythonhosted.org/packages/automatos_cli-0.1.0.tar.gz",
        sha256=sha_pkg,
        resources=[
            _MOD.ResourceSpec("httpx", "https://files.pythonhosted.org/packages/httpx-0.29.0.tar.gz", sha_b),
            _MOD.ResourceSpec("click", "https://files.pythonhosted.org/packages/click-8.5.1.tar.gz", sha_a),
        ],
    )
    assert "class Automatos < Formula" in rendered
    assert "include Language::Python::Virtualenv" in rendered
    assert 'license "Apache-2.0"' in rendered
    assert 'depends_on "python@3.15"' in rendered
    assert rendered.index('resource "click"') < rendered.index('resource "httpx"')
    assert 'assert_match "0.1.0", shell_output("#{bin}/automatos --version")' in rendered
    assert 'shell_output("#{bin}/automatos agent-guide")' in rendered


def test_render_formula_rejects_bad_sha_and_file_url_by_default() -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        _MOD.render_formula(
            version="0.1.0",
            url="https://files.pythonhosted.org/packages/automatos_cli-0.1.0.tar.gz",
            sha256="not-a-sha",
            resources=[],
        )

    with pytest.raises(ValueError, match="https://"):
        _MOD.render_formula(
            version="0.1.0",
            url="file:///tmp/automatos_cli-0.1.0.tar.gz",
            sha256="a" * 64,
            resources=[],
        )


def test_parse_compiled_pins_handles_comments_and_markers() -> None:
    sample = """
    # comment
    anyio==4.16.0
        # via httpx
    click==8.5.1 ; python_version >= "3.10"
    """
    assert _MOD.parse_compiled_pins(sample) == [("anyio", "4.16.0"), ("click", "8.5.1")]
