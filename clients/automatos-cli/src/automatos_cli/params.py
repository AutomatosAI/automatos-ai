"""Parameter parsing for ``automatos call`` (-p k=v, -p k:=<json>, --input @file|-)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, TextIO

from automatos_cli.errors import ConfigError


def load_json_object(input_spec: str, stdin: TextIO, option: str = "--input") -> Dict[str, Any]:
    """The JSON object an option names: inline JSON, ``@file`` or ``-`` for stdin. Errors name ``option``."""
    if input_spec == "-":
        raw = stdin.read()
    elif input_spec.startswith("@"):
        raw_path = input_spec[1:].strip()
        if not raw_path:
            raise ConfigError(f"{option} '@' requires a file path.")
        path = Path(raw_path)
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Could not read input file '{path}': {exc}") from exc
    else:
        raw = input_spec
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ConfigError(f"Invalid JSON for {option}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ConfigError(f"{option} must contain a JSON object.")
    return parsed


def _parse_one_pair(spec: str) -> tuple[str, Any]:
    json_idx = spec.find(":=")
    eq_idx = spec.find("=")
    use_json = json_idx != -1 and (eq_idx == -1 or json_idx < eq_idx)
    if use_json:
        key, raw_val = spec[:json_idx].strip(), spec[json_idx + 2:]
        if not key:
            raise ConfigError(f"Missing parameter name in '{spec}'.")
        try:
            return key, json.loads(raw_val)
        except ValueError as exc:
            raise ConfigError(f"Invalid JSON value for parameter '{key}': {exc}") from exc
    if eq_idx == -1:
        raise ConfigError(f"Parameter '{spec}' must use key=value or key:=<json>.")
    key, raw_val = spec[:eq_idx].strip(), spec[eq_idx + 1:]
    if not key:
        raise ConfigError(f"Missing parameter name in '{spec}'.")
    return key, raw_val


def parse_call_params(
    param_specs: Iterable[str],
    input_spec: Optional[str] = None,
    *,
    stdin: Optional[TextIO] = None,
) -> Dict[str, Any]:
    """Merge ``--input`` JSON object with ``-p`` key=value / key:=<json> overrides."""
    merged: Dict[str, Any] = {}
    if input_spec is not None:
        merged.update(load_json_object(input_spec, stdin or sys.stdin))
    for spec in param_specs:
        key, val = _parse_one_pair(spec)
        merged[key] = val
    return merged


__all__ = ["load_json_object", "parse_call_params"]
