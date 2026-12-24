"""Shared OpenAPI 3.x importer for custom connectors (PRD-318 US-304, D13).

Shared by the CLI script (``scripts/import_openapi_pack.py``) and the API route
(``POST /api/partner-packs/import-openapi``).

Security invariants:
- Strict maximum document size (``MAX_OPENAPI_BYTES`` = 2 MiB) enforced before parsing.
- YAML parsed strictly via a hardened ``yaml.SafeLoader`` subclass that rejects YAML aliases
  (preventing billion-laughs expansion DoS) and caps total constructed nodes.
- NEVER fetches any external URL or remote ``$ref`` found in the uploaded document; only local
  JSON-Pointer references (``#/...``) within the same document are resolved, with a strict depth cap.
"""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import yaml

from modules.tools.partner.pack import (
    MAX_BODY_DEPTH,
    PATH as PACK_PATH_RE,
    RESERVED_PACK_NAMES,
    SCHEMA_ID_V2,
    PartnerPack,
    parse_pack,
    placeholders,
)

MAX_OPENAPI_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_YAML_NODES = 50_000
MAX_REF_DEPTH = 32
MAX_OPERATIONS_PER_PACK = 20
MAX_PARAMETERS_PER_OP = 30
MAX_TITLE_LENGTH = 80
SUPPORTED_HTTP_METHODS = ("get", "post", "put", "patch", "delete")
SUPPORTED_AUTH_DRIVERS = ("generic_api", "http_basic_auth", "github_app", "oauth2_app_connection")
_SLUG_RE = re.compile(r"[^a-z0-9_]+")
_PACK_SLUG_RE = re.compile(r"[^a-z0-9]+")
_PARAM_TYPES = {"string", "integer", "number", "boolean"}
_PARAM_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,40}$")


class _BoundedSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects YAML aliases (billion-laughs DoS) and bounds node count."""

    def __init__(self, stream: Any) -> None:
        super().__init__(stream)
        self._node_count = 0

    def compose_node(self, parent: Any, index: Any) -> Any:
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError("YAML aliases/anchors are not allowed in OpenAPI uploads; use JSON Pointer $ref.")
        self._node_count += 1
        if self._node_count > MAX_YAML_NODES:
            raise yaml.YAMLError(f"YAML document exceeds the maximum node count ({MAX_YAML_NODES:,}).")
        return super().compose_node(parent, index)


def _safe_load_yaml(text: str) -> Any:
    loader = _BoundedSafeLoader(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def _slug(raw: str, max_len: int = 30) -> str:
    cleaned = _SLUG_RE.sub("_", (raw or "").strip().lower()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"op_{cleaned}" if cleaned else "op"
    out = cleaned[:max_len].rstrip("_") or "op"
    if len(out) < 2:
        out = f"op_{out}"
    return out


def derive_pack_name(raw_title: str) -> str:
    """Turn an OpenAPI title into a valid non-reserved v2 pack name (2–20 lowercase alnum chars)."""
    cleaned = _PACK_SLUG_RE.sub("", (raw_title or "").strip().lower())
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"api{cleaned}"
    if len(cleaned) < 2:
        cleaned = f"{cleaned}api"
    cleaned = cleaned[:20]
    if cleaned in RESERVED_PACK_NAMES:
        cleaned = f"{cleaned[:17]}api"
    return cleaned


def parse_openapi_document(raw_text: str) -> Dict[str, Any]:
    """Parse JSON or YAML OpenAPI 3.x text safely without fetching external URLs or refs."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("OpenAPI document is empty.")
    encoded_size = len(raw_text.encode("utf-8"))
    if encoded_size > MAX_OPENAPI_BYTES:
        raise ValueError(
            f"OpenAPI file is too large ({encoded_size:,} bytes; maximum is {MAX_OPENAPI_BYTES:,} bytes)."
        )
    text = raw_text.strip()
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON OpenAPI document: {exc.msg}") from None
    else:
        try:
            parsed = _safe_load_yaml(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML OpenAPI document: {exc}") from None

    if not isinstance(parsed, Mapping):
        raise ValueError("OpenAPI document must be a JSON or YAML object.")
    openapi_ver = str(parsed.get("openapi") or "").strip()
    if not openapi_ver.startswith("3."):
        raise ValueError(f"Expected an OpenAPI 3.x document (got openapi={openapi_ver!r}).")
    paths = parsed.get("paths")
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("OpenAPI document has no 'paths' entries.")
    return dict(parsed)


def _resolve_ref(spec: Mapping[str, Any], node: Any, seen: Optional[set[str]] = None) -> Dict[str, Any]:
    """Resolve ONLY local ``#/...`` references inside ``spec`` with strict cycle & depth caps."""
    if not isinstance(node, Mapping):
        return {}
    ref = node.get("$ref")
    if not isinstance(ref, str):
        return dict(node)
    if not ref.startswith("#/"):
        return {"type": "string"}
    visited = set(seen or ())
    if ref in visited or len(visited) >= MAX_REF_DEPTH:
        return {"type": "string"}
    visited.add(ref)
    target: Any = spec
    for part in ref[2:].split("/"):
        unescaped = part.replace("~1", "/").replace("~0", "~")
        target = target.get(unescaped) if isinstance(target, Mapping) else None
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
        req_raw = resolved.get("required")
        req_seq = req_raw if isinstance(req_raw, Sequence) and not isinstance(req_raw, (str, bytes)) else ()
        req = [str(r) for r in req_seq if str(r) in props_out]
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


def _param_list(value: Any) -> List[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value)
    return []


def _seed_path_placeholders(path: str) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Pre-seed every valid ``{placeholder}`` so path params never get dropped by the 30-param cap."""
    props: Dict[str, Dict[str, Any]] = {}
    required: List[str] = []
    for ph in placeholders(path):
        if _PARAM_NAME_RE.fullmatch(ph) and ph not in ("operation", "body") and ph not in props:
            props[ph] = {"type": "string"}
            required.append(ph)
    return props, required


def _build_param_entry(
    spec: Mapping[str, Any], raw: Any
) -> Optional[Tuple[str, Dict[str, Any], bool]]:
    param = _resolve_ref(spec, raw)
    location = param.get("in")
    name = str(param.get("name") or "").strip()
    if location not in ("path", "query") or name in ("", "operation", "body") or not _PARAM_NAME_RE.fullmatch(name):
        return None
    p_schema = _resolve_ref(spec, param.get("schema") or {"type": "string"})
    p_type = p_schema.get("type") if p_schema.get("type") in _PARAM_TYPES else "string"
    if location == "path" and p_type not in ("string", "integer"):
        p_type = "string"
    entry: Dict[str, Any] = {"type": p_type}
    desc = str(param.get("description") or "").strip()[:500]
    if desc:
        entry["description"] = desc
    is_required = location == "path" or param.get("required") is True
    return name, entry, is_required


def _extract_parameters(
    spec: Mapping[str, Any],
    path: str,
    path_item: Mapping[str, Any],
    op: Mapping[str, Any],
) -> Dict[str, Any]:
    props, required = _seed_path_placeholders(path)
    combined = [*_param_list(path_item.get("parameters")), *_param_list(op.get("parameters"))]
    for raw in combined:
        built = _build_param_entry(spec, raw)
        if built is None:
            continue
        name, entry, is_required = built
        if name not in props and len(props) >= MAX_PARAMETERS_PER_OP:
            continue
        props[name] = entry
        if is_required and name not in required:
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


def _normalize_pack_path(raw_path: str) -> Optional[str]:
    cleaned = (raw_path or "").strip()
    if len(cleaned) > 1 and cleaned.endswith("/"):
        cleaned = cleaned.rstrip("/")
    if not PACK_PATH_RE.fullmatch(cleaned):
        return None
    for ph in placeholders(cleaned):
        if not _PARAM_NAME_RE.fullmatch(ph) or ph in ("operation", "body"):
            return None
    return cleaned


def _operation_description(op: Mapping[str, Any], method: str, path: str) -> str:
    for key in ("summary", "description"):
        val = str(op.get(key) or "").strip()
        if val:
            return val[:600]
    return f"{method.upper()} {path}"[:600]


def _build_operation(
    spec: Mapping[str, Any],
    raw_path: str,
    method: str,
    path_item: Mapping[str, Any],
    op: Mapping[str, Any],
    used_names: set[str],
) -> Dict[str, Any]:
    path = _normalize_pack_path(raw_path)
    if path is None:
        return {}

    raw_name = op.get("operationId") or f"{method}_{path.strip('/').replace('/', '_')}"
    name = _slug(str(raw_name))
    base_name = name
    idx = 2
    while name in used_names:
        name = f"{base_name[:26]}_{idx}"
        idx += 1
    used_names.add(name)

    upper_method = method.upper()
    entry: Dict[str, Any] = {
        "name": name,
        "description": _operation_description(op, upper_method, path),
        "method": upper_method,
        "path": path,
        "risk": _risk_for_method(upper_method),
        "parameters": _extract_parameters(spec, path, path_item, op),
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
                return {}
    return entry


def _extract_all_operations(
    spec: Mapping[str, Any],
    *,
    path_filter: Optional[set[str]] = None,
    method_filter: Optional[set[str]] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Return every convertible ``(operation_key, built_op)`` across ``spec['paths']`` without truncating."""
    paths = spec.get("paths")
    if not isinstance(paths, Mapping):
        return []
    allowed_methods = method_filter if method_filter is not None else set(SUPPORTED_HTTP_METHODS)
    entries: List[Tuple[str, Dict[str, Any]]] = []
    used_names: set[str] = set()
    for path, path_item in paths.items():
        if (path_filter is not None and path not in path_filter) or not isinstance(path_item, Mapping):
            continue
        for method in SUPPORTED_HTTP_METHODS:
            if method not in allowed_methods or not isinstance(path_item.get(method), Mapping):
                continue
            built = _build_operation(spec, str(path), method, path_item, path_item[method], used_names)
            if built:
                entries.append((f"{built['method']} {built['path']}", built))
    return entries


def list_openapi_operations(spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Summarize EVERY convertible operation in ``spec`` so the UI can surface totals past the 20-op cap."""
    out: List[Dict[str, Any]] = []
    for op_key, built in _extract_all_operations(spec):
        out.append({
            "id": op_key,
            "name": built["name"],
            "method": built["method"],
            "path": built["path"],
            "description": built["description"],
            "risk": built["risk"],
            "read_only": built["method"] == "GET",
            "requires_confirmation": bool(built.get("requires_confirmation", False)),
        })
    return out


def convert_openapi_to_pack(
    spec: Mapping[str, Any],
    *,
    pack_name: str,
    title: str,
    version: str = "1.0.0",
    auth_driver: str = "generic_api",
    include_paths: Optional[Iterable[str]] = None,
    include_methods: Optional[Iterable[str]] = None,
    include_operations: Optional[Iterable[str]] = None,
) -> PartnerPack:
    """Convert selected OpenAPI 3.x endpoints into a validated ``PartnerPack`` (v2)."""
    openapi_ver = str(spec.get("openapi") or "").strip()
    if not openapi_ver.startswith("3."):
        raise ValueError(f"Expected OpenAPI 3.x spec (got openapi={openapi_ver!r}).")
    paths = spec.get("paths")
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("OpenAPI spec has no 'paths' entries.")
    if auth_driver not in SUPPORTED_AUTH_DRIVERS:
        raise ValueError(f"Unsupported auth_driver {auth_driver!r}.")

    path_filter = {p.strip() for p in include_paths if p.strip()} if include_paths else None
    method_filter = {m.strip().lower() for m in include_methods if m.strip()} if include_methods else None
    all_ops = _extract_all_operations(spec, path_filter=path_filter, method_filter=method_filter)

    if include_operations is not None:
        wanted = {op.strip() for op in include_operations if op.strip()}
        if len(wanted) > MAX_OPERATIONS_PER_PACK:
            raise ValueError(
                f"Selected {len(wanted)} operations, but a connector pack supports at most {MAX_OPERATIONS_PER_PACK}."
            )
        chosen = [built for op_key, built in all_ops if op_key in wanted or built["name"] in wanted]
    else:
        chosen = [built for _, built in all_ops[:MAX_OPERATIONS_PER_PACK]]

    if not chosen:
        raise ValueError("No matching OpenAPI operations found to convert.")

    info = spec.get("info") if isinstance(spec.get("info"), Mapping) else {}
    safe_title = (title or "Custom API").strip()[:MAX_TITLE_LENGTH] or "Custom API"
    raw_desc = str(info.get("description") or "").strip() or f"Imported from OpenAPI for {safe_title}"
    tools = [{"name": op["name"], "description": op["description"], "operations": [op]} for op in chosen[:MAX_OPERATIONS_PER_PACK]]
    raw_pack = {
        "schema": SCHEMA_ID_V2,
        "name": pack_name,
        "title": safe_title,
        "version": version,
        "description": raw_desc[:500],
        "auth_driver": auth_driver,
        "tools": tools,
    }
    return parse_pack(raw_pack)


def import_openapi_preview(
    raw_text: str,
    *,
    pack_name: Optional[str] = None,
    title: Optional[str] = None,
    version: str = "1.0.0",
    auth_driver: str = "generic_api",
    selected_operations: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Parse an uploaded OpenAPI file, list ALL operations (surfacing >20 totals), and build the selected v2 pack."""
    spec = parse_openapi_document(raw_text)
    info = spec.get("info") if isinstance(spec.get("info"), Mapping) else {}
    raw_title = (title or str(info.get("title") or "") or "Custom API").strip()
    resolved_title = (raw_title[:MAX_TITLE_LENGTH] or "Custom API")
    resolved_name = (pack_name.strip().lower() if pack_name and pack_name.strip() else derive_pack_name(resolved_title))
    all_ops = list_openapi_operations(spec)
    if not all_ops:
        raise ValueError("No supported HTTP operations (GET, POST, PUT, PATCH, DELETE) found in this OpenAPI file.")

    selected_list = list(selected_operations) if selected_operations is not None else None
    pack = convert_openapi_to_pack(
        spec,
        pack_name=resolved_name,
        title=resolved_title,
        version=version,
        auth_driver=auth_driver,
        include_operations=selected_list,
    )
    included_ids = {f"{op.method} {op.path}" for t in pack.tools for op in t.operations}
    return {
        "pack_name": pack.name,
        "title": pack.title,
        "version": pack.version,
        "auth_driver": pack.auth_driver or auth_driver,
        "total_operations": len(all_ops),
        "limit": MAX_OPERATIONS_PER_PACK,
        "exceeds_limit": len(all_ops) > MAX_OPERATIONS_PER_PACK,
        "operations": [{**op, "selected": op["id"] in included_ids} for op in all_ops],
        "pack": pack.as_stored(),
    }


__all__ = [
    "MAX_OPENAPI_BYTES",
    "MAX_OPERATIONS_PER_PACK",
    "SUPPORTED_AUTH_DRIVERS",
    "SUPPORTED_HTTP_METHODS",
    "convert_openapi_to_pack",
    "derive_pack_name",
    "import_openapi_preview",
    "list_openapi_operations",
    "parse_openapi_document",
]
