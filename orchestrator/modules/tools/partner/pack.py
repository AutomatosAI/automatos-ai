"""Partner tool packs: v1 (read-only) and v2 (opt-in writes + auth drivers) format (PRD-275 & PRD-295 S1.2).

``automatos-partner-pack/v1`` remains strictly read-only (GET only, no body, no risk field,
no auth_driver) so existing v1 packs stay untouched and immutable.

``automatos-partner-pack/v2`` adds opt-in HTTP methods (GET/POST/PUT/PATCH/DELETE), mandatory
explicit risk metadata on non-GET ops (``external_write`` | ``destructive``), bounded JSON Schema
``body`` (max nesting depth 4, max serialized body 32 KB, ``additionalProperties: false``),
auth drivers (``generic_api``, ``http_basic_auth``, ``github_app``, ``oauth2_app_connection``),
and per-pack rate/concurrency caps. An operation of v2 may also be offered to workflows (``check``: ``pack_check``).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import Field, ValidationError, model_validator

from modules.tools.partner.pack_check import FIELD_PATH, PackCheck, Scalar, Strict as _Strict, why_not

SCHEMA_ID = "automatos-partner-pack/v1"
SCHEMA_ID_V2 = "automatos-partner-pack/v2"
SUPPORTED_SCHEMAS = (SCHEMA_ID, SCHEMA_ID_V2)

OPERATION_KEY = "operation"
BODY_KEY = "body"
PACK_NAME = r"^[a-z][a-z0-9]{1,19}$"
TOOL_NAME = r"^[a-z][a-z0-9_]{1,40}$"
OPERATION_NAME = r"^[a-z][a-z0-9_]{0,30}$"
VERSION = r"^\d+\.\d+\.\d+$"
FULL_TOOL_NAME = re.compile(r"([a-z][a-z0-9]{1,19})_([a-z][a-z0-9_]{1,40})")
PARAMETER_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,40}")
PATH = re.compile(r"(/([A-Za-z0-9_~-][A-Za-z0-9._~-]*|\{[A-Za-z][A-Za-z0-9_]{0,40}\}))+")
PLACEHOLDER = re.compile(r"\{([A-Za-z][A-Za-z0-9_]{0,40})\}")
RESERVED_PACK_NAMES = frozenset({"platform", "workspace", "composio", "widget", "telemetry"})

HTTPMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]
OperationRisk = Literal["read", "external_write", "destructive"]
AuthDriverName = Literal["generic_api", "http_basic_auth", "github_app", "oauth2_app_connection"]

DEFAULT_MAX_ITEMS = 25
MAX_ITEMS_CEILING = 200
DEFAULT_MAX_CHARS = 4_000
MAX_CHARS_CEILING = 6_000
MAX_PACK_CHARS = 200_000
MAX_BODY_DEPTH = 4
MAX_BODY_BYTES = 32_768
ERRORS_SHOWN = 8
FORBIDDEN_GITHUB_PERMS = frozenset({"workflows"})
FORBIDDEN_STATIC_HEADERS = frozenset({"authorization", "host", "cookie", "proxy-authorization", "content-length"})
UNSAFE_STATIC_HEADER_PREFIXES = ("x-forwarded-", "x-http-method", "x-method", "proxy-", "sec-")


class PackError(ValueError):
    """A pack that cannot be installed; the message says what to change."""


def _check_body_object(node: Dict[str, Any], depth: int) -> None:
    if node.get("additionalProperties") is not False:
        raise ValueError("every object in a body schema must set additionalProperties: false")
    props = node.get("properties")
    if props is None:
        return
    if not isinstance(props, dict) or len(props) > 40:
        raise ValueError("body object properties must be a mapping with at most 40 keys")
    for sub in props.values():
        _check_body_schema_node(sub, depth + 1)


def _check_body_schema_node(node: Any, depth: int) -> None:
    if depth > MAX_BODY_DEPTH:
        raise ValueError(f"body schema exceeds maximum nesting depth of {MAX_BODY_DEPTH}")
    if not isinstance(node, dict):
        raise ValueError("body schema nodes must be JSON objects")
    if any(k in node for k in ("$ref", "$defs", "definitions", "oneOf", "anyOf", "allOf", "not")):
        raise ValueError("body schema may not use $ref, definitions, or combinators")
    node_type = node.get("type")
    if node_type == "object":
        _check_body_object(node, depth)
    elif node_type == "array":
        items = node.get("items")
        if not isinstance(items, dict):
            raise ValueError("array nodes in body schema must declare an 'items' schema")
        _check_body_schema_node(items, depth + 1)
    elif node_type not in ("string", "integer", "number", "boolean"):
        raise ValueError(f"unsupported body schema type: {node_type!r}")


def _validate_body_schema(body: Dict[str, Any]) -> None:
    if not isinstance(body, dict) or body.get("type") != "object":
        raise ValueError("body schema must be a JSON Schema object (type: 'object')")
    _check_body_schema_node(body, 1)


class Parameter(_Strict):
    """One scalar value the model may send in path or query."""

    type: Literal["string", "integer", "number", "boolean"]
    description: str = Field(default="", max_length=500)
    enum: Optional[Tuple[Scalar, ...]] = Field(default=None, min_length=1, max_length=50)
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    minLength: Optional[int] = Field(default=None, ge=0, le=1000)
    maxLength: Optional[int] = Field(default=None, ge=1, le=1000)

    def as_json_schema(self) -> Dict[str, Any]:
        return {key: (list(value) if isinstance(value, tuple) else value)
                for key, value in self.model_dump().items() if value is not None and value != ""}


class Parameters(_Strict):
    """An operation's scalar path/query parameters."""

    type: Literal["object"] = "object"
    properties: Dict[str, Parameter] = Field(default_factory=dict, max_length=30)
    required: Tuple[str, ...] = ()

    @model_validator(mode="after")
    def _names_are_declared(self) -> "Parameters":
        reserved = {OPERATION_KEY, BODY_KEY}
        bad = [name for name in self.properties if not PARAMETER_NAME.fullmatch(name) or name in reserved]
        if bad:
            raise ValueError(f"parameter names {bad} are not allowed: use letters, digits and '_'; "
                             f"'{OPERATION_KEY}' and '{BODY_KEY}' are reserved")
        missing = [name for name in self.required if name not in self.properties]
        if missing:
            raise ValueError(f"required names {missing} are not in properties")
        return self

    def as_json_schema(self) -> Dict[str, Any]:
        return {"type": "object",
                "properties": {name: spec.as_json_schema() for name, spec in self.properties.items()},
                "required": list(self.required)}


class ResponseShape(_Strict):
    """What of the partner's answer the model is given: where to look, the fields kept, the caps."""

    root: str = Field(default="", max_length=200)
    keep: Tuple[str, ...] = Field(min_length=1, max_length=60)
    max_items: int = Field(default=DEFAULT_MAX_ITEMS, ge=1, le=MAX_ITEMS_CEILING)
    max_chars: int = Field(default=DEFAULT_MAX_CHARS, ge=200, le=MAX_CHARS_CEILING)

    @model_validator(mode="after")
    def _paths_are_plain(self) -> "ResponseShape":
        paths = [*self.keep, *([self.root] if self.root else [])]
        bad = [path for path in paths if not FIELD_PATH.fullmatch(path)]
        if bad:
            raise ValueError(f"field paths {bad} must be field names joined by dots")
        return self


class Operation(_Strict):
    """One HTTP operation on a partner's API (GET in v1; GET/POST/PUT/PATCH/DELETE in v2)."""

    name: str = Field(pattern=OPERATION_NAME)
    description: str = Field(min_length=1, max_length=600)
    method: HTTPMethod = "GET"
    path: str = Field(max_length=300)
    parameters: Parameters = Field(default_factory=Parameters)
    query: Dict[str, Scalar] = Field(default_factory=dict, max_length=20)
    body: Optional[Dict[str, Any]] = None
    risk: Optional[OperationRisk] = None
    requires_confirmation: Optional[bool] = None
    github_permissions: Dict[str, Literal["read", "write"]] = Field(default_factory=dict, max_length=10)
    repository_template: Optional[str] = Field(default=None, max_length=200)
    headers: Dict[str, str] = Field(default_factory=dict, max_length=10)
    response: ResponseShape
    check: Optional[PackCheck] = None

    @property
    def effective_risk(self) -> OperationRisk:
        if self.risk is not None:
            return self.risk
        return "read" if self.method == "GET" else "external_write"

    @property
    def effective_requires_confirmation(self) -> bool:
        if self.requires_confirmation is not None:
            return self.requires_confirmation
        return self.effective_risk in ("external_write", "destructive")

    @model_validator(mode="after")
    def _path_and_parameters_agree(self) -> "Operation":
        if not PATH.fullmatch(self.path):
            raise ValueError("path must start with '/' and be literal segments and {parameter} "
                             "placeholders: no host, no query and no dot segments")
        for name in placeholders(self.path):
            spec = self.parameters.properties.get(name)
            if spec is None or name not in self.parameters.required or spec.type not in ("string", "integer"):
                raise ValueError(f"path parameter '{name}' must be a required string or integer parameter")
        clash = [key for key in self.query if key in self.parameters.properties or not PARAMETER_NAME.fullmatch(key)]
        if clash:
            raise ValueError(f"fixed query names {clash} must be plain names that are not also parameters")
        self._validate_v2_fields()
        return self

    def _validate_v2_fields(self) -> None:
        if self.method == "GET" and self.body is not None:
            raise ValueError("GET operations may not declare a request body")
        if self.body is not None:
            _validate_body_schema(self.body)
        if any(k.strip().lower() in FORBIDDEN_GITHUB_PERMS for k in self.github_permissions):
            raise ValueError("github_permissions may never request 'workflows'")
        for h_name in self.headers:
            low = h_name.strip().lower()
            if low in FORBIDDEN_STATIC_HEADERS or low.startswith(UNSAFE_STATIC_HEADER_PREFIXES):
                raise ValueError(f"static header '{h_name}' is not allowed")


class Tool(_Strict):
    """One tool the model is offered: a few operations on one kind of record."""

    name: str = Field(pattern=TOOL_NAME)
    description: str = Field(min_length=1, max_length=1000)
    scope: str = Field(default="", max_length=100)
    operations: Tuple[Operation, ...] = Field(min_length=1, max_length=12)

    @model_validator(mode="after")
    def _operations_agree(self) -> "Tool":
        names = [operation.name for operation in self.operations]
        if len(set(names)) != len(names):
            raise ValueError(f"operation names must be unique, got {names}")
        seen: Dict[str, Parameter] = {}
        for operation in self.operations:
            for name, spec in operation.parameters.properties.items():
                if seen.setdefault(name, spec) != spec:
                    raise ValueError(f"parameter '{name}' is declared differently in two operations of '{self.name}'")
        by_name = {operation.name: operation for operation in self.operations}
        for operation in self.operations:
            if operation.check is not None and (why := why_not(operation, by_name)):
                raise ValueError(f"the check of operation '{operation.name}': {why}")
        return self


class PartnerPack(_Strict):
    """A partner's declarative HTTP tools, as an operator installs them (v1 or v2)."""

    schema_id: Literal["automatos-partner-pack/v1", "automatos-partner-pack/v2"] = Field(alias="schema")
    name: str = Field(pattern=PACK_NAME)
    title: str = Field(min_length=1, max_length=80)
    version: str = Field(pattern=VERSION)
    description: str = Field(default="", max_length=500)
    auth_driver: Optional[AuthDriverName] = None
    max_concurrency: int = Field(default=4, ge=1, le=20)
    max_calls_per_minute: int = Field(default=60, ge=1, le=600)
    tools: Tuple[Tool, ...] = Field(min_length=1, max_length=20)

    @property
    def is_v2(self) -> bool:
        return self.schema_id == SCHEMA_ID_V2

    @model_validator(mode="after")
    def _names_and_version_rules(self) -> "PartnerPack":
        if self.name in RESERVED_PACK_NAMES:
            raise ValueError(f"'{self.name}' is a name the platform's own tools use; choose another")
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError(f"tool names must be unique, got {names}")
        checks = [op.name for tool in self.tools for op in tool.operations if op.check is not None]
        if len(set(checks)) != len(checks):
            raise ValueError(f"the operations that are checks must have different names, got {checks}")
        for tool in self.tools:
            for op in tool.operations:
                self._check_op_version_rules(op)
        return self

    def _check_op_version_rules(self, op: Operation) -> None:
        if not self.is_v2:
            if self.auth_driver is not None:
                raise ValueError("auth_driver requires schema 'automatos-partner-pack/v2'")
            if op.method != "GET" or op.body is not None or op.risk is not None or op.github_permissions:
                raise ValueError("v1 packs are strictly read-only GET; use schema 'automatos-partner-pack/v2' for writes/risk/body")
            return
        if op.method != "GET" and op.risk not in ("external_write", "destructive"):
            raise ValueError(
                f"v2 non-GET operation '{op.name}' ({op.method}) must explicitly declare "
                "risk: 'external_write' or 'destructive'"
            )

    def as_stored(self) -> Dict[str, Any]:
        dumped = self.model_dump(mode="json", by_alias=True, exclude_none=True)
        if not self.is_v2:
            for key in ("auth_driver", "max_concurrency", "max_calls_per_minute"):
                dumped.pop(key, None)
            for tool in dumped.get("tools", ()):
                for op in tool.get("operations", ()):
                    for key in ("method", "body", "risk", "requires_confirmation",
                                "github_permissions", "repository_template", "headers", "check"):
                        op.pop(key, None)
        return dumped


def placeholders(path: str) -> List[str]:
    return PLACEHOLDER.findall(path)


def is_read_only_tool(tool: Tool) -> bool:
    """True iff every operation in ``tool`` is GET with ``effective_risk == 'read'``."""
    return all(op.method == "GET" and op.effective_risk == "read" for op in tool.operations)


def _reject_v1_v2_only_keys(data: Dict[str, Any]) -> None:
    if data.get("schema") != SCHEMA_ID:
        return
    v2_pack_keys = {"auth_driver", "max_concurrency", "max_calls_per_minute"}
    v2_op_keys = {"method", "body", "risk", "requires_confirmation", "github_permissions", "repository_template", "headers", "check"}
    bad_pack = sorted(v2_pack_keys & set(data.keys()))
    if bad_pack:
        raise PackError(f"v1 packs do not accept {bad_pack}; use schema '{SCHEMA_ID_V2}'")
    for tool in data.get("tools") or ():
        if not isinstance(tool, dict):
            continue
        for op in tool.get("operations") or ():
            if not isinstance(op, dict):
                continue
            bad_op = sorted(v2_op_keys & set(op.keys()))
            if bad_op:
                raise PackError(f"v1 operation '{op.get('name', '?')}' does not accept {bad_op}; use '{SCHEMA_ID_V2}'")


def parse_pack(data: Any) -> PartnerPack:
    """Validate and parse a v1 or v2 pack dict. Raises :class:`PackError` naming each fault."""
    if not isinstance(data, dict):
        raise PackError("A pack is a JSON object.")
    if len(json.dumps(data, default=str)) > MAX_PACK_CHARS:
        raise PackError(f"A pack is at most {MAX_PACK_CHARS} characters of JSON.")
    _reject_v1_v2_only_keys(data)
    try:
        return PartnerPack.model_validate(data)
    except ValidationError as invalid:
        faults = [f"{'.'.join(str(part) for part in error['loc']) or 'pack'}: {error['msg']}"
                  for error in invalid.errors()[:ERRORS_SHOWN]]
        raise PackError("; ".join(faults)) from None


def full_tool_name(pack_name: str, tool: Tool) -> str:
    return f"{pack_name}_{tool.name}"


def split_tool_name(name: Any) -> Optional[Tuple[str, str]]:
    match = FULL_TOOL_NAME.fullmatch(name) if isinstance(name, str) else None
    return (match.group(1), match.group(2)) if match else None


def _takes(operation: Operation) -> str:
    required = set(operation.parameters.required)
    needs = [name for name in operation.parameters.properties if name in required]
    may = [name for name in operation.parameters.properties if name not in required]
    if operation.body is not None:
        needs.append(BODY_KEY)
    parts = [f"needs {', '.join(needs)}" if needs else "", f"may take {', '.join(may)}" if may else ""]
    said = "; ".join(part for part in parts if part)
    return f"{operation.name}: {operation.description}" + (f" ({said})" if said else "")


def _single_operation_schema(operation: Operation) -> Dict[str, Any]:
    schema = operation.parameters.as_json_schema()
    if operation.body is not None:
        schema["properties"][BODY_KEY] = operation.body
        if BODY_KEY not in schema["required"]:
            schema["required"].append(BODY_KEY)
    return schema


def _parameters_schema(tool: Tool) -> Dict[str, Any]:
    if len(tool.operations) == 1:
        return _single_operation_schema(tool.operations[0])
    properties: Dict[str, Any] = {OPERATION_KEY: {
        "type": "string",
        "enum": [operation.name for operation in tool.operations],
        "description": " | ".join(_takes(operation) for operation in tool.operations),
    }}
    for operation in tool.operations:
        for name, spec in operation.parameters.properties.items():
            properties.setdefault(name, spec.as_json_schema())
        if operation.body is not None and BODY_KEY not in properties:
            properties[BODY_KEY] = {"type": "object", "description": "JSON request body for write operations."}
    return {"type": "object", "properties": properties, "required": [OPERATION_KEY]}


def tool_schema(pack: PartnerPack, tool: Tool) -> Dict[str, Any]:
    """The tool in the OpenAI function schema format offered to the model."""
    suffix = f"Read-only: answers from {pack.title}." if is_read_only_tool(tool) else f"Connector tool for {pack.title}."
    return {"type": "function", "function": {
        "name": full_tool_name(pack.name, tool),
        "description": f"{tool.description} {suffix}",
        "parameters": _parameters_schema(tool),
    }}


def pack_schemas(pack: PartnerPack) -> List[Dict[str, Any]]:
    return [tool_schema(pack, tool) for tool in pack.tools]
