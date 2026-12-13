"""Split requirements.lock for the EXP-019 :lite API image (IDEA-024).

Reuses orchestrator/scripts/split_lock.py's exact hash-verified block parser
and additionally omits non-boot optional packages (OCR, PDF/WeasyPrint docgen,
tree-sitter CodeGraph grammars, scipy, Composio, Telegram, OTel exporters) so
a Personal :lite container stays lean without touching requirements.lock.

Usage:
    python split_lock_lite.py LOCK STABLE_OUT REST_OUT
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

from split_lock import DEVELOPMENT_ONLY, LEFT_OUT, STABLE, Block, _checked

# Optional packages proven not to be imported at API boot (EXP-019):
#   - Document/PDF/OCR rendering: weasyprint, fonttools, pyphen, pydyf,
#     tinycss2, tinyhtml5, cssselect2, zopfli, brotli, pypdfium2, pytesseract,
#     pillow, docxtpl, xlsxwriter, openpyxl
#   - Heavy numeric / CodeGraph / Leiden extras: scipy, graspologic-native,
#     tree-sitter + 13 language grammars
#   - Optional SaaS / channel / telemetry exporters: composio, composio-openai,
#     pysher, python-telegram-bot, paramiko, opentelemetry exporters/instrumentors
LITE_EXCLUDED = frozenset({
    "scipy",
    "weasyprint",
    "fonttools",
    "pyphen",
    "pydyf",
    "tinycss2",
    "tinyhtml5",
    "cssselect2",
    "zopfli",
    "brotli",
    "pypdfium2",
    "pytesseract",
    "pillow",
    "docxtpl",
    "xlsxwriter",
    "openpyxl",
    "tree-sitter",
    "tree-sitter-c",
    "tree-sitter-c-sharp",
    "tree-sitter-cpp",
    "tree-sitter-go",
    "tree-sitter-java",
    "tree-sitter-javascript",
    "tree-sitter-kotlin",
    "tree-sitter-php",
    "tree-sitter-python",
    "tree-sitter-ruby",
    "tree-sitter-rust",
    "tree-sitter-swift",
    "tree-sitter-typescript",
    "graspologic-native",
    "composio",
    "composio-openai",
    "pysher",
    "python-telegram-bot",
    "opentelemetry-exporter-otlp-proto-common",
    "opentelemetry-exporter-otlp-proto-http",
    "opentelemetry-instrumentation-botocore",
    "opentelemetry-instrumentation-fastapi",
    "opentelemetry-instrumentation-httpx",
    "opentelemetry-instrumentation-redis",
    "opentelemetry-instrumentation-sqlalchemy",
    "opentelemetry-propagator-aws-xray",
})


def split_lite(text: str) -> Tuple[str, str, int]:
    """Return (stable_text, rest_text, omitted_count) for the :lite image."""
    pins: List[Block] = _checked(text)
    pinned = {b.name for b in pins}
    missing = sorted(LITE_EXCLUDED - pinned)
    if missing:
        raise ValueError(f"LITE_EXCLUDED names packages not in lock: {', '.join(missing)}")
    excluded = LEFT_OUT | DEVELOPMENT_ONLY | LITE_EXCLUDED
    kept = [b for b in pins if b.name not in excluded]
    stable = [b.text for b in kept if b.name in STABLE]
    rest = [b.text for b in kept if b.name not in STABLE]
    if not rest:
        raise ValueError("rest layer would be empty")
    return "".join(stable), "".join(rest), len(pins) - len(kept)


def main(argv: List[str]) -> int:
    if len(argv) != 3:
        print("usage: split_lock_lite.py LOCK STABLE_OUT REST_OUT", file=sys.stderr)
        return 2
    lock, stable_out, rest_out = (Path(arg) for arg in argv)
    try:
        stable, rest, omitted = split_lite(lock.read_text(encoding="utf-8"))
    except ValueError as exc:
        print(f"split_lock_lite.py: {lock}: {exc}", file=sys.stderr)
        return 1
    stable_out.write_text(stable, encoding="utf-8")
    rest_out.write_text(rest, encoding="utf-8")
    print(f"{lock}: lite split complete ({omitted} pins omitted)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
