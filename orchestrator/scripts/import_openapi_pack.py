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
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from modules.tools.partner.pack import (
    MAX_BODY_DEPTH,
    SCHEMA_ID_V2,
    PartnerPack,
    parse_pack,
)

SUPPORTED_HTTP_METHODS = ("get", "post", "put", "patch", "delete")
_SLUG_RE = re.compile(r"[^a-z0-9_]+")
_PARAM_TYPES = {"string", "integer", "number", "boolean"}
_PARAM_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")


def _slug(raw: str, max_len: int = 30) -> str:
    cleaned = _SLUG_RE.sub("_", (raw or "").strip().lower()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"op_{cleaned}" if cleaned else "op"
    return cleaned[:max_len].rstrip("_") or "op"


def _resolve_ref(spec: Mapping[str, Any], node: Any, seen: Optional[set[str]] = None) -> Dict[str, Any]:
    if not isinstance(node, Mapping):
        return {}
    ref = node.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/"):
        return dict(node)
    visited = set(seen or ())
    if ref in visited:
        return {"type": "string"}
    visited.add(ref)
    target: Any = spec
    for part in ref[2:].split("/"):
        target = target.get(part) if isinstance(target, Mapping) else None
    return _resolve_ref(spec, target, visited) if isinstance(target, Mapping) else {"type": "string"}


def _bound_body_schema(spec: Mapping[str, Any], schema: Any, depth: int = 1) -> Optional[Dict[str, Any]]:
    resolved = _resolve_ref(spec, schema)
    node_type = resolved.get("type")
    if node_type == "object":
        if depth >= MAX_BODY_DEPTH:
            return None
        props_out: Dict[str, Any] = {}
        raw_props = resolved.get("properties") if isinstance(resolved.get("properties"), Mapping) else {}
        for key, sub in list(raw_props.items())[:40]:
            bounded = _bound_body_schema(spec, sub, depth + 1)
            if bounded is not None:
                props_out[str(key)] = bounded
        req = [str(r) for r in (resolved.get("required") or ()) if str(r) in props_out]
        out: Dict[str, Any] = {"type": "object", "additionalProperties": False, "properties": props_out}
        if req:
            out["required"] = req
        return out
    if node_type == "array":
        if depth >= MAX_BODY_DEPTH:
            return None
        item_schema = _bound_body_schema(spec, resolved.get("items") or {"type": "string"}, depth + 1)
        return {"type": "array", "items": item_schema or {"type": "string"}}
    if node_type in _PARAM_TYPES:
        out = {"type": node_type}
        if isinstance(resolved.get("enum"), list) and resolved["enum"]:
            out["enum"] = resolved["enum"][:50]
        return out
    return {"type": "string"}


def _extract_parameters(spec: Mapping[str, Any], path_item: Mapping[str, Any], op: Mapping[str, Any]) -> Dict[str, Any]:
    combined = [*(path_item.get("parameters") or ()), *(op.get("parameters") or ())]
    props: Dict[str, Dict[str, Any]] = {}
    required: List[str] = []
    for raw in combined:
        param = _resolve_ref(spec, raw)
        location = param.get("in")
        name = str(param.get("name") or "").strip()
        if location not in ("path", "query") or not name or name in ("operation", "body"):
            continue
        if not _PARAM_NAME_RE.fullmatch(name):
            sys.stderr.write(f"warning: skipping invalid parameter name {name!r}\n")
            continue
        p_schema = _resolve_ref(spec, param.get("schema") or {"type": "string"})
        p_type = p_schema.get("type") if p_schema.get("type") in _PARAM_TYPES else "string"
        if location == "path" and p_type not in ("string", "integer"):
            p_type = "string"
        entry: Dict[str, Any] = {"type": p_type}
        desc = str(param.get("description") or "").strip()[:500]
        if desc:
            entry["description"] = desc
        props[name] = entry
        if location == "path" or param.get("required") is True:
            if name not in required:
                required.append(name)
    return {"type": "object", "properties": props, "required": required}


def _extract_response_keep(spec: Mapping[str, Any], op: Mapping[str, Any]) -> List[str]:
    responses = op.get("responses") if isinstance(op.get("responses"), Mapping) else {}
    for code in ("200", "201", "202", "default"):
        resp = _resolve_ref(spec, responses.get(code))
        content = resp.get("content") if isinstance(resp.get("content"), Mapping) else {}
        json_ct = content.get("application/json") if isinstance(content.get("application/json"), Mapping) else {}
        schema = _resolve_ref(spec, json_ct.get("schema"))
        if schema.get("type") == "array":
            schema = _resolve_ref(spec, schema.get("items"))
        props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        valid = [str(k) for k in props.keys() if re.fullmatch(r"[A-Za-z0-9_-]+", str(k))]
        if valid:
            return valid[:20]
    return ["id"]


def _risk_for_method(method: str) -> str:
    upper = method.upper()
    if upper == "GET":
        return "read"
    if upper == "DELETE":
        return "destructive"
    return "external_write"


def _build_operation(
    spec: Mapping[str, Any],
    path: str,
    method: str,
    path_item: Mapping[str, Any],
    op: Mapping[str, Any],
    used_names: set[str],
) -> Dict[str, Any]:
    raw_name = op.get("operationId") or f"{method}_{path.strip('/').replace('/', '_')}"
    name = _slug(str(raw_name))
    base_name = name
    idx = 2
    while name in used_names:
        name = f"{base_name[:26]}_{idx}"
        idx += 1
    used_names.add(name)

    desc = str(op.get("summary") or op.get("description") or f"{method.upper()} {path}").strip()[:600]
    upper_method = method.upper()
    risk = _risk_for_method(upper_method)
    entry: Dict[str, Any] = {
        "name": name,
        "description": desc,
        "method": upper_method,
        "path": path,
        "risk": risk,
        "parameters": _extract_parameters(spec, path_item, op),
        "response": {"keep": _extract_response_keep(spec, op)},
    }
    if upper_method != "GET":
        entry["requires_confirmation"] = True
        req_body = _resolve_ref(spec, op.get("requestBody"))
        content = req_body.get("content") if isinstance(req_body.get("content"), Mapping) else {}
        json_body = content.get("application/json") if isinstance(content.get("application/json"), Mapping) else {}
        if json_body.get("schema"):
            bounded = _bound_body_schema(spec, json_body["schema"], depth=1)
            if bounded and bounded.get("type") == "object":
                entry["body"] = bounded
            elif req_body.get("required") is True:
                sys.stderr.write(f"warning: dropping {upper_method} {path} whose required requestBody exceeds depth cap\n")
                return {}
    return entry


def _collect_tools(
    spec: Mapping[str, Any],
    paths: Mapping[str, Any],
    path_filter: Optional[set[str]],
    method_filter: set[str],
) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    used_tool_names: set[str] = set()
    for path, path_item in paths.items():
        if (path_filter is not None and path not in path_filter) or not isinstance(path_item, Mapping):
            continue
        for method in SUPPORTED_HTTP_METHODS:
            if method not in method_filter or not isinstance(path_item.get(method), Mapping):
                continue
            built_op = _build_operation(spec, str(path), method, path_item, path_item[method], used_tool_names)
            if not built_op:
                continue
            tools.append({"name": built_op["name"], "description": built_op["description"], "operations": [built_op]})
            if len(tools) >= 20:
                return tools
    return tools


def convert_openapi_to_pack(
    spec: Mapping[str, Any],
    *,
    pack_name: str,
    title: str,
    version: str = "1.0.0",
    auth_driver: str = "generic_api",
    include_paths: Optional[Iterable[str]] = None,
    include_methods: Optional[Iterable[str]] = None,
) -> PartnerPack:
    """Convert selected OpenAPI 3.x endpoints into a validated ``PartnerPack`` (v2)."""
    openapi_ver = str(spec.get("openapi") or "").strip()
    if not openapi_ver.startswith("3."):
        raise ValueError(f"Expected OpenAPI 3.x spec (got openapi={openapi_ver!r}).")
    paths = spec.get("paths")
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("OpenAPI spec has no 'paths' entries.")
    path_filter = {p.strip() for p in include_paths if p.strip()} if include_paths else None
    method_filter = {m.strip().lower() for m in include_methods if m.strip()} if include_methods else set(SUPPORTED_HTTP_METHODS)
    tools = _collect_tools(spec, paths, path_filter, method_filter)
    if not tools:
        raise ValueError("No matching OpenAPI operations found to convert.")

    raw_pack = {
        "schema": SCHEMA_ID_V2,
        "name": pack_name,
        "title": title,
        "version": version,
        "description": str((spec.get("info") or {}).get("description") or f"Imported from OpenAPI for {title}")[:500],
        "auth_driver": auth_driver,
        "tools": tools,
    }
    return parse_pack(raw_pack)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Convert OpenAPI 3.x JSON to automatos-partner-pack/v2")
    parser.add_argument("--spec", required=True, help="Path to OpenAPI 3.x JSON file")
    parser.add_argument("--name", required=True, help="Pack name (lowercase alphanumeric, 2-20 chars)")
    parser.add_argument("--title", required=True, help="Human-readable pack title")
    parser.add_argument("--version", default="1.0.0", help="Semver version (default 1.0.0)")
    parser.add_argument("--auth-driver", default="generic_api", choices=("generic_api", "http_basic_auth", "github_app", "oauth2_app_connection"))
    parser.add_argument("--paths", default="", help="Optional comma-separated path filter")
    parser.add_argument("--methods", default="", help="Optional comma-separated HTTP method filter (get,post,put,patch,delete)")
    parser.add_argument("--out", default="-", help="Output path (or '-' for stdout)")
    args = parser.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    include_paths = [p.strip() for p in args.paths.split(",") if p.strip()] or None
    include_methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()] or None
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


if __name__ == "__main__":
    raise SystemExit(main())
