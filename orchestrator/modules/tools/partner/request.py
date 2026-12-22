"""Partner tools: from a model's call to the validated HTTP request (PRD-275 & PRD-295 S1.2).

Pure: no I/O. Validates scalar path/query parameters AND bounded v2 JSON request bodies
(depth <= 4, serialized <= 32 KB, additionalProperties: false), enforces same-origin URL
construction, and builds auth headers for generic_api and http_basic_auth credentials.
"""
from __future__ import annotations

import base64
import json
import re
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import quote, urlencode, urlsplit

from jsonschema import Draft202012Validator

from modules.tools.partner.pack import (
    BODY_KEY,
    MAX_BODY_BYTES,
    MAX_BODY_DEPTH,
    OPERATION_KEY,
    Operation,
    Tool,
    placeholders,
)

REQUIRED_SCHEME = "https"
HTTPS_PORT = 443
PATH_VALUE = re.compile(r"[A-Za-z0-9._~:@-]{1,200}")
KEY_HEADER = re.compile(r"[A-Za-z0-9-]{0,58}(key|token)", re.IGNORECASE)
UNSAFE_HEADER_PREFIXES = ("x-forwarded-", "x-http-method", "x-method", "proxy-", "sec-")
KEY_TEXT = re.compile(r"[\x21-\x7e]{1,4096}")
MAX_ARGUMENT_CHARS = 1_000
DEFAULT_KEY_HEADER = "X-API-Key"
AUTH_BEARER = "bearer"
AUTH_HEADER = "header"
AUTH_BASIC = "basic"
FAULTS_SHOWN = 5

BAD_ARGUMENTS = "partner_bad_arguments"
BAD_BASE_URL = "partner_bad_base_url"
BAD_CREDENTIAL = "partner_bad_credential"
OTHER_HOST = "partner_other_host"


class PartnerRefusal(Exception):
    """A call the platform will not make, or an answer it will not pass on."""

    def __init__(self, code: str, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def chosen_operation(tool: Tool, arguments: Mapping[str, Any]) -> Tuple[Operation, Dict[str, Any]]:
    own = {key: value for key, value in arguments.items() if key != OPERATION_KEY}
    if len(tool.operations) == 1:
        return tool.operations[0], own
    asked = arguments.get(OPERATION_KEY)
    names = [operation.name for operation in tool.operations]
    for operation in tool.operations:
        if operation.name == asked:
            return operation, own
    raise PartnerRefusal(BAD_ARGUMENTS, f"'{OPERATION_KEY}' must be one of {names}.")


def _fault(error: Any) -> str:
    where = ".".join(str(part) for part in error.path)
    return f"{where}: {error.message}" if where else error.message


def _json_depth(value: Any, current: int = 0) -> int:
    if isinstance(value, dict):
        return max((_json_depth(v, current + 1) for v in value.values()), default=current + 1)
    if isinstance(value, list):
        return max((_json_depth(v, current + 1) for v in value), default=current + 1)
    return current


def _check_body_value(operation: Operation, body_val: Any) -> Dict[str, Any]:
    if not isinstance(body_val, dict):
        raise PartnerRefusal(BAD_ARGUMENTS, f"'{operation.name}' requires '{BODY_KEY}' to be a JSON object.")
    errors = sorted(
        Draft202012Validator(operation.body).iter_errors(body_val),
        key=lambda error: [str(part) for part in error.path],
    )
    if errors:
        faults = "; ".join(_fault(error) for error in errors[:FAULTS_SHOWN])
        raise PartnerRefusal(BAD_ARGUMENTS, f"'{operation.name}' body is invalid: {faults}")
    if _json_depth(body_val) > MAX_BODY_DEPTH:
        raise PartnerRefusal(BAD_ARGUMENTS, f"'{operation.name}' body exceeds max nesting depth of {MAX_BODY_DEPTH}.")
    raw_bytes = len(json.dumps(body_val, ensure_ascii=False).encode("utf-8"))
    if raw_bytes > MAX_BODY_BYTES:
        raise PartnerRefusal(BAD_ARGUMENTS, f"'{operation.name}' body exceeds {MAX_BODY_BYTES} bytes.")
    return dict(body_val)


def checked_arguments(operation: Operation, arguments: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate path/query arguments and optional v2 JSON body against ``operation``."""
    scalar_args = {k: v for k, v in arguments.items() if k != BODY_KEY}
    schema = {**operation.parameters.as_json_schema(), "additionalProperties": False}
    errors = sorted(
        Draft202012Validator(schema).iter_errors(scalar_args),
        key=lambda error: [str(part) for part in error.path],
    )
    if errors:
        faults = "; ".join(_fault(error) for error in errors[:FAULTS_SHOWN])
        raise PartnerRefusal(BAD_ARGUMENTS, f"'{operation.name}' cannot run with these arguments: {faults}")
    too_long = [name for name, value in scalar_args.items() if isinstance(value, str) and len(value) > MAX_ARGUMENT_CHARS]
    if too_long:
        raise PartnerRefusal(BAD_ARGUMENTS, f"{too_long} must be at most {MAX_ARGUMENT_CHARS} characters.")
    for name in placeholders(operation.path):
        text = _text(scalar_args[name])
        if name == "file_path":
            segments = text.strip("/").split("/") if text.strip("/") else []
            if not segments or any(not PATH_VALUE.fullmatch(seg) or set(seg) <= {"."} for seg in segments):
                raise PartnerRefusal(BAD_ARGUMENTS, f"'{name}' must be a valid relative path with safe segments.")
        elif not PATH_VALUE.fullmatch(text) or set(text) <= {"."}:
            raise PartnerRefusal(BAD_ARGUMENTS, f"'{name}' must be one plain id: letters, digits and . _ ~ : @ - only.")

    checked = dict(scalar_args)
    if operation.body is not None:
        if BODY_KEY not in arguments:
            raise PartnerRefusal(BAD_ARGUMENTS, f"'{operation.name}' requires a '{BODY_KEY}' object.")
        checked[BODY_KEY] = _check_body_value(operation, arguments[BODY_KEY])
    elif BODY_KEY in arguments:
        raise PartnerRefusal(BAD_ARGUMENTS, f"'{operation.name}' does not accept a request '{BODY_KEY}'.")
    return checked


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _origin(url: str) -> Tuple[str, str, int]:
    parts = urlsplit(url)
    return parts.scheme.lower(), (parts.hostname or "").lower(), parts.port or HTTPS_PORT


def same_origin(base_url: str, url: str) -> bool:
    try:
        return _origin(base_url) == _origin(url)
    except ValueError:
        return False


def checked_base_url(raw: Any) -> str:
    text = str(raw or "").strip()
    try:
        parts = urlsplit(text)
        port_ok = parts.port is None or 0 < parts.port < 65536
    except ValueError:
        parts, port_ok = None, False
    if parts is None or not port_ok or parts.scheme.lower() != REQUIRED_SCHEME or not parts.hostname:
        raise PartnerRefusal(BAD_BASE_URL, "The pack's credential needs an https base URL.")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise PartnerRefusal(BAD_BASE_URL, "The pack's credential's base URL must be an address only: "
                                           "no user, password, query or fragment.")
    return text.rstrip("/")


def request_url(base_url: str, operation: Operation, arguments: Mapping[str, Any]) -> str:
    """Build URL with encoded path params and scalar query params (excluding v2 ``body``)."""
    in_path = set(placeholders(operation.path))
    path = operation.path
    for name in in_path:
        raw_val = _text(arguments[name])
        if name == "file_path":
            encoded = "/".join(quote(seg, safe="") for seg in raw_val.strip("/").split("/"))
        else:
            encoded = quote(raw_val, safe="")
        path = path.replace("{" + name + "}", encoded)
    query = {
        **operation.query,
        **{key: value for key, value in arguments.items() if key not in in_path and key != BODY_KEY},
    }
    url = base_url.rstrip("/") + path
    if query:
        url = f"{url}?{urlencode({key: _text(value) for key, value in query.items()})}"
    if not same_origin(base_url, url):
        raise PartnerRefusal(OTHER_HOST, "The call would leave the partner's own host, so it was not sent.")
    return url


def render_repository_template(operation: Operation, arguments: Mapping[str, Any]) -> Optional[str]:
    """Resolve ``operation.repository_template`` (e.g. ``'{owner}/{repo}'``) from validated args."""
    tpl = operation.repository_template
    if not tpl:
        return None
    rendered = tpl
    for name in placeholders(tpl):
        if name not in arguments:
            raise PartnerRefusal(BAD_ARGUMENTS, f"Missing repository template argument '{name}'.")
        rendered = rendered.replace("{" + name + "}", _text(arguments[name]))
    return rendered


def auth_headers(credential: Mapping[str, Any]) -> Dict[str, str]:
    """Build auth header for ``generic_api`` (bearer/header) or ``http_basic_auth``."""
    if credential.get("username") is not None and credential.get("password") is not None and not credential.get("api_key"):
        user = str(credential.get("username") or "")
        pw = str(credential.get("password") or "")
        if not user or not KEY_TEXT.fullmatch(pw):
            raise PartnerRefusal(BAD_CREDENTIAL, "The pack's basic-auth credential is missing username or password.")
        encoded = base64.b64encode(f"{user}:{pw}".encode("utf-8")).decode("ascii")
        return {"Authorization": f"Basic {encoded}"}

    key = str(credential.get("api_key") or "").strip()
    if not KEY_TEXT.fullmatch(key):
        raise PartnerRefusal(BAD_CREDENTIAL, "The pack's credential has no usable API key.")
    method = str(credential.get("auth_method") or AUTH_HEADER).strip().lower()
    if method == AUTH_BEARER:
        return {"Authorization": f"Bearer {key}"}
    if method != AUTH_HEADER:
        raise PartnerRefusal(BAD_CREDENTIAL, "Partner tools send the key as a bearer token or in a header: "
                                             "set the credential's auth method to 'bearer' or 'header'.")
    name = str(credential.get("header_name") or DEFAULT_KEY_HEADER).strip()
    if not KEY_HEADER.fullmatch(name) or name.lower().startswith(UNSAFE_HEADER_PREFIXES):
        raise PartnerRefusal(BAD_CREDENTIAL, "The pack's credential names a header the key cannot go in: use a "
                                             "name that ends in Key or Token, such as X-API-Key.")
    return {name: key}


__all__ = [
    "BAD_ARGUMENTS",
    "BAD_BASE_URL",
    "BAD_CREDENTIAL",
    "OTHER_HOST",
    "PartnerRefusal",
    "auth_headers",
    "checked_arguments",
    "checked_base_url",
    "chosen_operation",
    "render_repository_template",
    "request_url",
    "same_origin",
]
