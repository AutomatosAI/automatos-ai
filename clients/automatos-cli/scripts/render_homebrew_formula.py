"""Render a Homebrew Formula (`Formula/automatos.rb`) for `automatos-cli`.

Stdlib-only script invoked by `.github/workflows/release-cli.yml` after
`publish-pypi` on a `cli-v*` tag, or locally during tap verification.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
PACKAGE_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)")
DEFAULT_PYTHON_FORMULA = "python@3.15"
DEFAULT_DESC = "Command-line client for driving an Automatos workspace alongside MCP"
DEFAULT_HOMEPAGE = "https://github.com/AutomatosAI/automatos-ai"
DEFAULT_LICENSE = "Apache-2.0"
VENV_SKIP_BASE = frozenset({"automatos-cli", "pip", "setuptools", "wheel"})


@dataclass(frozen=True)
class ResourceSpec:
    """One Homebrew Python `resource` block (sdist tarball URL + SHA-256)."""

    name: str
    url: str
    sha256: str


def canonical_name(name: str) -> str:
    """Normalize a Python package name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def validate_package_name(value: str, label: str = "package name") -> str:
    """Return a PEP 503 normalized package name validated for safe Ruby interpolation."""
    normalized = canonical_name(value.strip())
    if not PACKAGE_NAME_RE.match(normalized):
        raise ValueError(f"{label} must be a valid PEP 503 package name, got {value!r}")
    return normalized


def _pypi_resource_name(payload: object, fallback_package: str) -> str:
    """Extract and validate a Homebrew-compatible PEP 503 resource name from PyPI JSON."""
    info = payload.get("info") if isinstance(payload, dict) else None
    raw_name = str(info.get("name") or "").strip() if isinstance(info, dict) else ""
    return validate_package_name(raw_name or fallback_package, label=f"PyPI package name for {fallback_package!r}")


def parse_python_minor(python_formula: str) -> Tuple[int, int]:
    """Parse `(major, minor)` from a Homebrew formula name like `python@3.15`."""
    raw = python_formula.split("@", 1)[1] if "@" in python_formula else "3.15"
    parts = raw.split(".")
    return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0


def validate_sha256(value: str, label: str) -> str:
    """Return a validated, trimmed lowercase 64-character hex SHA-256 string."""
    cleaned = value.strip().lower()
    if not SHA256_RE.match(cleaned):
        raise ValueError(f"{label} must be a 64-character lowercase hex SHA-256, got {value!r}")
    return cleaned


def validate_url(value: str, label: str, *, allow_file: bool = False) -> str:
    """Return a validated, trimmed HTTPS URL (or `file://` when `allow_file=True`)."""
    cleaned = value.strip()
    allowed = ("https://", "file://") if allow_file else ("https://",)
    if not cleaned.startswith(allowed):
        raise ValueError(f"{label} must start with {' or '.join(allowed)}, got {value!r}")
    return cleaned


def parse_compiled_pins(compiled_text: str) -> List[Tuple[str, str]]:
    """Extract `(package_name, version)` pins from `uv pip compile` output."""
    pins: List[Tuple[str, str]] = []
    for raw_line in compiled_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = PIN_RE.match(line)
        if match:
            pins.append((match.group(1), match.group(2)))
    return pins


def fetch_pypi_sdist(
    package: str,
    version: str,
    *,
    timeout: int = 20,
    wait_seconds: int = 0,
    retry_interval: float = 5.0,
) -> ResourceSpec:
    """Fetch exact PyPI sdist URL and SHA-256 digest for `package==version`."""
    api_url = f"https://pypi.org/pypi/{package}/{version}/json"
    deadline = time.monotonic() + max(0, wait_seconds)
    last_error: Exception | None = None
    while True:
        try:
            req = urllib.request.Request(
                api_url,
                headers={"Accept": "application/json", "User-Agent": "automatos-cli-brew/0.1"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            pypi_name = _pypi_resource_name(payload, package)
            for entry in payload.get("urls", []):
                if entry.get("packagetype") == "sdist":
                    sha256 = validate_sha256(entry["digests"]["sha256"], f"{package}=={version}")
                    url = validate_url(entry["url"], f"{package}=={version}")
                    return ResourceSpec(name=pypi_name, url=url, sha256=sha256)
            last_error = RuntimeError(f"PyPI has no sdist for {package}=={version}")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Could not fetch PyPI sdist for {package}=={version}: {last_error}") from last_error
        time.sleep(retry_interval)


def inspect_venv_pins(
    venv_python: Path,
    *,
    python_formula: str = DEFAULT_PYTHON_FORMULA,
    exclude: Iterable[str] | None = None,
) -> List[Tuple[str, str]]:
    """Return sorted `(name, version)` pairs for runtime distributions installed in `venv_python`."""
    base_skip = set(VENV_SKIP_BASE) if exclude is None else {canonical_name(n) for n in exclude}
    if exclude is None and parse_python_minor(python_formula) >= (3, 11):
        base_skip.add("tomli")
    code = (
        "import importlib.metadata as m, json; "
        "print(json.dumps([(d.metadata['Name'], d.version) for d in m.distributions() if d.metadata.get('Name')]))"
    )
    raw = subprocess.check_output([str(venv_python), "-c", code], text=True)
    seen: dict[str, Tuple[str, str]] = {}
    for name, ver in json.loads(raw):
        key = canonical_name(name)
        if key in base_skip or key in seen:
            continue
        seen[key] = (name, ver)
    return [seen[k] for k in sorted(seen)]


def resolve_resources_from_pins(pins: Sequence[Tuple[str, str]]) -> List[ResourceSpec]:
    """Query PyPI for sdist specs for each `(package, version)` pair."""
    return sorted((fetch_pypi_sdist(pkg, ver) for pkg, ver in pins), key=lambda r: r.name.lower())


def resolve_resources_from_pyproject(
    pyproject: Path,
    *,
    python_version: str,
    exclude: Iterable[str] = (),
) -> List[ResourceSpec]:
    """Resolve runtime dependencies with `uv pip compile` and query PyPI for sdist digests."""
    excluded = {canonical_name(name) for name in exclude}
    compiled = subprocess.check_output(
        ["uv", "pip", "compile", str(pyproject), "--python-version", python_version, "--quiet"],
        text=True,
    )
    pins = [(pkg, ver) for pkg, ver in parse_compiled_pins(compiled) if canonical_name(pkg) not in excluded]
    return resolve_resources_from_pins(pins)


def _normalize_resources(resources: Sequence[ResourceSpec]) -> List[ResourceSpec]:
    """Validate, canonicalize, deduplicate-check, and alphabetically sort Homebrew resource specs."""
    normalized: List[ResourceSpec] = []
    seen: set[str] = set()
    for res in resources:
        name = validate_package_name(res.name, label="resource name")
        if name in seen:
            raise ValueError(f"Duplicate Homebrew resource after PEP 503 normalization: {name!r}")
        seen.add(name)
        normalized.append(
            ResourceSpec(
                name=name,
                url=validate_url(res.url, f"resource {name} url"),
                sha256=validate_sha256(res.sha256, f"resource {name} sha256"),
            )
        )
    return sorted(normalized, key=lambda r: r.name)


def _render_resource_blocks(resources: Sequence[ResourceSpec]) -> List[str]:
    """Render Ruby `resource` blocks for normalized dependency specs."""
    lines: List[str] = []
    for res in resources:
        lines.extend([f'  resource "{res.name}" do', f'    url "{res.url}"', f'    sha256 "{res.sha256}"', "  end", ""])
    return lines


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
    """Render a `brew style` + `brew audit --strict`-clean Ruby formula for `automatos`."""
    clean_url = validate_url(url, "formula url", allow_file=allow_file_url)
    clean_sha = validate_sha256(sha256, "formula sha256")
    ordered_resources = _normalize_resources(resources)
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
        *_render_resource_blocks(ordered_resources),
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
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render Formula/automatos.rb for Homebrew")
    parser.add_argument("--version", required=True, help="Package version (e.g. 0.1.0)")
    parser.add_argument("--from-pypi", action="store_true", help="Fetch automatos-cli sdist URL + SHA-256 from PyPI")
    parser.add_argument("--pypi-wait-seconds", type=int, default=90, help="Seconds to poll PyPI with --from-pypi")
    parser.add_argument("--url", help="Explicit sdist tarball URL")
    parser.add_argument("--sha256", help="Explicit sdist tarball SHA-256")
    parser.add_argument("--python-formula", default=DEFAULT_PYTHON_FORMULA)
    parser.add_argument("--from-venv", type=Path, help="Inspect installed deps from a clean venv python binary")
    parser.add_argument("--pyproject", type=Path, help="Resolve runtime deps via uv + PyPI")
    parser.add_argument("--resources-json", type=Path, help="Pre-resolved JSON array of {name,url,sha256}")
    parser.add_argument("--allow-file-url", action="store_true", help="Allow file:// formula URL for local tests")
    parser.add_argument("--output", type=Path, help="Write formula to path (default: stdout)")
    return parser


def _resolve_package_tarball(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Tuple[str, str]:
    if args.from_pypi:
        if args.url or args.sha256:
            parser.error("--from-pypi cannot be combined with --url or --sha256")
        spec = fetch_pypi_sdist("automatos-cli", args.version, wait_seconds=args.pypi_wait_seconds)
        return spec.url, spec.sha256
    if not (args.url and args.sha256):
        parser.error("Provide --from-pypi or both --url and --sha256")
    return args.url, args.sha256


def _resolve_dependencies(args: argparse.Namespace, parser: argparse.ArgumentParser) -> List[ResourceSpec]:
    modes = sum(bool(x) for x in (args.from_venv, args.pyproject, args.resources_json))
    if modes != 1:
        parser.error("Provide exactly one of --from-venv, --pyproject, or --resources-json")
    if args.resources_json:
        raw = json.loads(args.resources_json.read_text(encoding="utf-8"))
        return [ResourceSpec(name=r["name"], url=r["url"], sha256=r["sha256"]) for r in raw]
    if args.from_venv:
        return resolve_resources_from_pins(inspect_venv_pins(args.from_venv, python_formula=args.python_formula))
    py_ver = args.python_formula.split("@", 1)[1] if "@" in args.python_formula else "3.15"
    return resolve_resources_from_pyproject(args.pyproject, python_version=py_ver)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint that resolves package metadata and writes `Formula/automatos.rb`."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    url, sha256 = _resolve_package_tarball(args, parser)
    resources = _resolve_dependencies(args, parser)
    rendered = render_formula(
        version=args.version,
        url=url,
        sha256=sha256,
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
