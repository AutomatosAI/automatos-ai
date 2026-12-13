"""Render a Homebrew Formula (`Formula/automatos.rb`) for `automatos-cli`.

Stdlib-only script intended to run inside `.github/workflows/release-cli.yml`
after building and publishing `automatos-cli` on a `cli-v*` tag, or locally
during tap verification (`EXP-021`).

Examples:
    # Resolve transitive runtime sdist URLs + sha256 from PyPI (for CI/tap):
    python3 clients/automatos-cli/scripts/render_homebrew_formula.py \\
      --version 0.1.0 \\
      --url https://files.pythonhosted.org/packages/.../automatos_cli-0.1.0.tar.gz \\
      --sha256 <64-hex-sha256> \\
      --pyproject clients/automatos-cli/pyproject.toml \\
      --output Formula/automatos.rb

    # Offline / deterministic rendering from a pre-resolved resources JSON file:
    python3 clients/automatos-cli/scripts/render_homebrew_formula.py \\
      --version 0.1.0 \\
      --url file:///tmp/automatos_cli-0.1.0.tar.gz \\
      --sha256 <64-hex-sha256> \\
      --resources-json resources.json \\
      --output Formula/automatos.rb
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)")
DEFAULT_PYTHON_FORMULA = "python@3.15"
DEFAULT_DESC = "Command-line client for driving an Automatos workspace alongside MCP"
DEFAULT_HOMEPAGE = "https://github.com/AutomatosAI/automatos-ai"
DEFAULT_LICENSE = "Apache-2.0"


@dataclass(frozen=True)
class ResourceSpec:
    """One Homebrew Python `resource` block (sdist tarball URL + SHA-256)."""

    name: str
    url: str
    sha256: str


def validate_sha256(value: str, label: str) -> str:
    cleaned = value.strip().lower()
    if not SHA256_RE.match(cleaned):
        raise ValueError(f"{label} must be a 64-character lowercase hex SHA-256, got {value!r}")
    return cleaned


def validate_url(value: str, label: str, *, allow_file: bool = False) -> str:
    cleaned = value.strip()
    allowed = ("https://", "file://") if allow_file else ("https://",)
    if not cleaned.startswith(allowed):
        raise ValueError(f"{label} must start with {' or '.join(allowed)}, got {value!r}")
    return cleaned


def parse_compiled_pins(compiled_text: str) -> List[tuple[str, str]]:
    """Extract `(package_name, version)` pins from `uv pip compile` output."""
    pins: List[tuple[str, str]] = []
    for raw_line in compiled_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = PIN_RE.match(line)
        if match:
            pins.append((match.group(1), match.group(2)))
    return pins


def fetch_pypi_sdist(package: str, version: str, *, timeout: int = 20) -> ResourceSpec:
    """Fetch the exact PyPI sdist URL and SHA-256 digest for `package==version`."""
    api_url = f"https://pypi.org/pypi/{package}/{version}/json"
    req = urllib.request.Request(api_url, headers={"Accept": "application/json", "User-Agent": "automatos-cli-brew/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    for entry in payload.get("urls", []):
        if entry.get("packagetype") == "sdist":
            sha256 = validate_sha256(entry["digests"]["sha256"], f"{package}=={version}")
            url = validate_url(entry["url"], f"{package}=={version}")
            return ResourceSpec(name=package, url=url, sha256=sha256)
    raise RuntimeError(f"PyPI has no sdist for {package}=={version}")


def resolve_resources_from_pyproject(
    pyproject: Path,
    *,
    python_version: str,
    exclude: Iterable[str] = (),
) -> List[ResourceSpec]:
    """Resolve runtime dependencies with `uv pip compile` and query PyPI for sdist digests."""
    excluded = {name.lower().replace("_", "-") for name in exclude}
    compiled = subprocess.check_output(
        [
            "uv",
            "pip",
            "compile",
            str(pyproject),
            "--python-version",
            python_version,
            "--quiet",
        ],
        text=True,
    )
    specs: List[ResourceSpec] = []
    for pkg, ver in parse_compiled_pins(compiled):
        if pkg.lower().replace("_", "-") in excluded:
            continue
        specs.append(fetch_pypi_sdist(pkg, ver))
    return sorted(specs, key=lambda r: r.name.lower())


def render_formula(
    *,
    version: str,
    url: str,
    sha256: str,
    resources: Sequence[ResourceSpec],
    python_formula: str = DEFAULT_PYTHON_FORMULA,
    desc: str = DEFAULT_DESC,
    homepage: str = DEFAULT_HOMEPAGE,
    license_id: str = DEFAULT_LICENSE,
    allow_file_url: bool = False,
) -> str:
    """Render a `brew audit --strict`-clean Ruby formula for `automatos`."""
    clean_url = validate_url(url, "formula url", allow_file=allow_file_url)
    clean_sha = validate_sha256(sha256, "formula sha256")
    ordered_resources = sorted(resources, key=lambda r: r.name.lower())
    for res in ordered_resources:
        validate_url(res.url, f"resource {res.name} url")
        validate_sha256(res.sha256, f"resource {res.name} sha256")

    lines: List[str] = [
        "class Automatos < Formula",
        "  include Language::Python::Virtualenv",
        "",
        f'  desc "{desc}"',
        f'  homepage "{homepage}"',
        f'  url "{clean_url}"',
        f'  sha256 "{clean_sha}"',
        f'  license "{license_id}"',
        "",
        f'  depends_on "{python_formula}"',
        "",
    ]

    for res in ordered_resources:
        lines.extend(
            [
                f'  resource "{res.name}" do',
                f'    url "{res.url}"',
                f'    sha256 "{res.sha256}"',
                "  end",
                "",
            ]
        )

    lines.extend(
        [
            "  def install",
            "    virtualenv_install_with_resources",
            "  end",
            "",
            "  test do",
            f'    assert_match "{version}", shell_output("#{{bin}}/automatos --version")',
            '    assert_match "Usage:", shell_output("#{bin}/automatos --help")',
            '    assert_match "automatos", shell_output("#{bin}/automatos agent-guide")',
            "  end",
            "end",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Formula/automatos.rb for Homebrew")
    parser.add_argument("--version", required=True, help="Package version (e.g. 0.1.0)")
    parser.add_argument("--url", required=True, help="sdist tarball URL")
    parser.add_argument("--sha256", required=True, help="sdist tarball SHA-256")
    parser.add_argument("--python-formula", default=DEFAULT_PYTHON_FORMULA)
    parser.add_argument("--pyproject", type=Path, help="Resolve runtime deps via uv + PyPI")
    parser.add_argument("--resources-json", type=Path, help="Pre-resolved JSON array of {name,url,sha256}")
    parser.add_argument("--allow-file-url", action="store_true", help="Allow file:// formula URL for local tests")
    parser.add_argument("--output", type=Path, help="Write formula to path (default: stdout)")
    args = parser.parse_args(argv)

    if bool(args.pyproject) == bool(args.resources_json):
        parser.error("Provide exactly one of --pyproject or --resources-json")

    if args.resources_json:
        raw = json.loads(args.resources_json.read_text(encoding="utf-8"))
        resources = [ResourceSpec(name=r["name"], url=r["url"], sha256=r["sha256"]) for r in raw]
    else:
        py_ver = args.python_formula.split("@", 1)[1] if "@" in args.python_formula else "3.15"
        resources = resolve_resources_from_pyproject(args.pyproject, python_version=py_ver)

    rendered = render_formula(
        version=args.version,
        url=args.url,
        sha256=args.sha256,
        resources=resources,
        python_formula=args.python_formula,
        allow_file_url=args.allow_file_url,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
