"""Import selected OpenAPI 3.x endpoints into a validated ``automatos-partner-pack/v2`` JSON pack.

Usage:
    python3 -m scripts.import_openapi_pack \\
        --spec path/to/openapi.json \\
        --name myapi \\
        --title "My API" \\
        --out myapi_v2.json \\
        [--auth-driver generic_api] \\
        [--paths /v1/items,/v1/items/{id}]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from modules.tools.partner.openapi_import import (
    MAX_OPERATIONS_PER_PACK,
    SUPPORTED_AUTH_DRIVERS,
    SUPPORTED_HTTP_METHODS,
    convert_openapi_to_pack,
    list_openapi_operations,
    parse_openapi_document,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Convert OpenAPI 3.x JSON or YAML to automatos-partner-pack/v2")
    parser.add_argument("--spec", required=True, help="Path to OpenAPI 3.x JSON or YAML file")
    parser.add_argument("--name", required=True, help="Pack name (lowercase alphanumeric, 2-20 chars)")
    parser.add_argument("--title", required=True, help="Human-readable pack title")
    parser.add_argument("--version", default="1.0.0", help="Semver version (default 1.0.0)")
    parser.add_argument("--auth-driver", default="generic_api", choices=SUPPORTED_AUTH_DRIVERS)
    parser.add_argument("--paths", default="", help="Optional comma-separated path filter")
    parser.add_argument("--methods", default="", help="Optional comma-separated HTTP method filter (get,post,put,patch,delete)")
    parser.add_argument("--out", default="-", help="Output path (or '-' for stdout)")
    args = parser.parse_args(argv)

    spec = parse_openapi_document(Path(args.spec).read_text(encoding="utf-8"))
    include_paths = [p.strip() for p in args.paths.split(",") if p.strip()] or None
    include_methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()] or None
    total_ops = len(list_openapi_operations(spec))
    if not include_paths and total_ops > MAX_OPERATIONS_PER_PACK:
        sys.stderr.write(
            f"warning: spec has {total_ops} operations; including the first {MAX_OPERATIONS_PER_PACK} "
            f"(use --paths to select specific endpoints).\n"
        )
    pack = convert_openapi_to_pack(
        spec,
        pack_name=args.name,
        title=args.title,
        version=args.version,
        auth_driver=args.auth_driver,
        include_paths=include_paths,
        include_methods=include_methods,
    )
    rendered = json.dumps(pack.as_stored(), indent=2) + "\n"
    if args.out == "-":
        sys.stdout.write(rendered)
    else:
        Path(args.out).write_text(rendered, encoding="utf-8")
    return 0


__all__ = [
    "SUPPORTED_HTTP_METHODS",
    "convert_openapi_to_pack",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
