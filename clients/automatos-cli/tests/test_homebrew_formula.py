"""Unit tests for the PRD-302 Homebrew formula renderer (`scripts/render_homebrew_formula.py`)."""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import urllib.error
from pathlib import Path
from unittest import mock

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_homebrew_formula.py"
_SPEC = importlib.util.spec_from_file_location("render_homebrew_formula", _SCRIPT)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["render_homebrew_formula"] = _MOD
_SPEC.loader.exec_module(_MOD)


def test_render_formula_sorts_resources_and_normalizes_whitespace() -> None:
    """Formula renderer sorts resources alphabetically and trims padded resource values."""
    sha_a = "a" * 64
    sha_b = "b" * 64
    sha_pkg = "c" * 64
    rendered = _MOD.render_formula(
        version="0.1.0",
        url="https://files.pythonhosted.org/packages/automatos_cli-0.1.0.tar.gz",
        sha256=sha_pkg,
        resources=[
            _MOD.ResourceSpec("httpx", " https://files.pythonhosted.org/packages/httpx-0.29.0.tar.gz ", f" {sha_b.upper()} "),
            _MOD.ResourceSpec("click", "https://files.pythonhosted.org/packages/click-8.5.1.tar.gz", sha_a),
        ],
    )
    assert "class Automatos < Formula" in rendered
    assert "include Language::Python::Virtualenv" in rendered
    assert 'license "Apache-2.0"' in rendered
    assert 'depends_on "python@3.15"' in rendered
    assert f'sha256 "{sha_b}"' in rendered
    assert 'url "https://files.pythonhosted.org/packages/httpx-0.29.0.tar.gz"' in rendered
    assert rendered.index('resource "click"') < rendered.index('resource "httpx"')
    assert 'assert_match "0.1.0", shell_output("#{bin}/automatos --version")' in rendered
    assert 'shell_output("#{bin}/automatos agent-guide")' in rendered


def test_render_formula_rejects_bad_sha_and_file_url_by_default() -> None:
    """Formula renderer rejects invalid SHA-256 digests and disallows file:// URLs by default."""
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
    """Pin parser extracts package versions while ignoring comments and environment markers."""
    sample = """
    # comment
    anyio==4.16.0
        # via httpx
    click==8.5.1 ; python_version >= "3.10"
    """
    assert _MOD.parse_compiled_pins(sample) == [("anyio", "4.16.0"), ("click", "8.5.1")]


def test_inspect_venv_pins_handles_tomli_by_target_python() -> None:
    """Venv inspection excludes packaging tools and keeps tomli only for Python < 3.11."""
    fake_out = json.dumps([
        ["automatos-cli", "0.1.0"],
        ["pip", "25.0"],
        ["setuptools", "80.0"],
        ["tomli", "2.2.1"],
        ["httpx", "0.29.0"],
        ["Click", "8.5.1"],
    ])
    with mock.patch.object(_MOD.subprocess, "check_output", return_value=fake_out):
        pins_315 = _MOD.inspect_venv_pins(Path("/tmp/fake/bin/python"), python_formula="python@3.15")
        pins_310 = _MOD.inspect_venv_pins(Path("/tmp/fake/bin/python"), python_formula="python@3.10")
    assert pins_315 == [("Click", "8.5.1"), ("httpx", "0.29.0")]
    assert pins_310 == [("Click", "8.5.1"), ("httpx", "0.29.0"), ("tomli", "2.2.1")]


def test_fetch_pypi_sdist_retries_until_cdn_publishes() -> None:
    """PyPI sdist fetcher retries transient 404s until CDN propagation finishes."""
    sha = "d" * 64
    payload = json.dumps({
        "urls": [
            {"packagetype": "bdist_wheel", "url": "https://files.pythonhosted.org/a.whl", "digests": {"sha256": sha}},
            {"packagetype": "sdist", "url": "https://files.pythonhosted.org/a.tar.gz", "digests": {"sha256": sha}},
        ]
    }).encode("utf-8")

    class _Resp(io.BytesIO):
        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    calls = {"n": 0}

    def _fake_urlopen(req: object, timeout: int = 20) -> _Resp:
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError("https://pypi.org", 404, "Not Found", {}, None)
        return _Resp(payload)

    with mock.patch.object(_MOD.urllib.request, "urlopen", side_effect=_fake_urlopen), mock.patch.object(_MOD.time, "sleep"):
        spec = _MOD.fetch_pypi_sdist("automatos-cli", "0.1.0", wait_seconds=10, retry_interval=0.01)

    assert calls["n"] == 2
    assert spec == _MOD.ResourceSpec("automatos-cli", "https://files.pythonhosted.org/a.tar.gz", sha)


@pytest.mark.parametrize(
    ("requested", "info_name", "expected"),
    [
        ("typing_extensions", "typing_extensions", "typing-extensions"),
        ("typing_extensions", "typing-extensions", "typing-extensions"),
        ("backports.tarfile", "backports.tarfile", "backports-tarfile"),
        ("PyYAML", "PyYAML", "pyyaml"),
        ("typing_extensions", None, "typing-extensions"),
        ("backports.tarfile", "   ", "backports-tarfile"),
    ],
)
def test_fetch_pypi_sdist_normalizes_to_canonical_pep503_name(
    requested: str,
    info_name: str | None,
    expected: str,
) -> None:
    """Resource names normalize PyPI `info.name` (and fallback) per PEP 503 for `brew audit --strict`."""
    sha = "e" * 64
    info = {"name": info_name} if info_name is not None else {}
    payload = json.dumps({
        "info": info,
        "urls": [
            {"packagetype": "sdist", "url": f"https://files.pythonhosted.org/{requested}-1.0.0.tar.gz", "digests": {"sha256": sha}},
        ],
    }).encode("utf-8")

    class _Resp(io.BytesIO):
        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    with mock.patch.object(_MOD.urllib.request, "urlopen", return_value=_Resp(payload)):
        spec = _MOD.fetch_pypi_sdist(requested, "1.0.0")

    assert spec == _MOD.ResourceSpec(expected, f"https://files.pythonhosted.org/{requested}-1.0.0.tar.gz", sha)


def test_render_formula_normalizes_validates_and_rejects_duplicate_resources() -> None:
    """`render_formula` normalizes resource names, rejects unsafe characters, and rejects duplicates."""
    sha = "a" * 64
    rendered = _MOD.render_formula(
        version="0.1.0",
        url="https://files.pythonhosted.org/packages/automatos_cli-0.1.0.tar.gz",
        sha256=sha,
        resources=[
            _MOD.ResourceSpec("typing_extensions", "https://files.pythonhosted.org/packages/typing_extensions-4.16.0.tar.gz", sha),
            _MOD.ResourceSpec("backports.tarfile", "https://files.pythonhosted.org/packages/backports_tarfile-1.2.0.tar.gz", sha),
        ],
    )
    assert 'resource "backports-tarfile" do' in rendered
    assert 'resource "typing-extensions" do' in rendered
    assert rendered.index('resource "backports-tarfile"') < rendered.index('resource "typing-extensions"')

    with pytest.raises(ValueError, match="PEP 503"):
        _MOD.render_formula(
            version="0.1.0",
            url="https://files.pythonhosted.org/packages/automatos_cli-0.1.0.tar.gz",
            sha256=sha,
            resources=[_MOD.ResourceSpec('bad"name', "https://files.pythonhosted.org/packages/bad-1.0.0.tar.gz", sha)],
        )

    with pytest.raises(ValueError, match="Duplicate"):
        _MOD.render_formula(
            version="0.1.0",
            url="https://files.pythonhosted.org/packages/automatos_cli-0.1.0.tar.gz",
            sha256=sha,
            resources=[
                _MOD.ResourceSpec("typing_extensions", "https://files.pythonhosted.org/packages/typing_extensions-4.16.0.tar.gz", sha),
                _MOD.ResourceSpec("typing-extensions", "https://files.pythonhosted.org/packages/typing_extensions-4.16.0.tar.gz", sha),
            ],
        )
