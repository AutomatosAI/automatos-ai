"""Pure-stdlib deterministic ``transform`` bounded evaluator and public API.

Never uses ``eval``, ``exec``, ``compile``, or ``getattr``. Every path lookup checks
``Mapping`` keys only and rejects segments starting with ``_``. Hard DoS limits apply
at compile time and on every intermediate and final evaluator operation.
"""
from __future__ import annotations

import json
import math
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

from services.workflow_engine.format import kinds
from services.workflow_engine.format.transform_parser import (
    DYNAMIC,
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    MAX_EVAL_OPS,
    MAX_FORMAT_DECIMALS,
    MAX_JSON_DEPTH,
    MAX_LIST_ITEMS,
    MAX_OBJECT_KEYS,
    MAX_OUTPUT_BYTES,
    MAX_SOURCE_CHARS,
    MAX_STRING_BYTES,
    MIN_FORMAT_DECIMALS,
    TransformCompileError,
    TransformError,
    _Attr,
    _Bin,
    _Call,
    _Index,
    _Lambda,
    _List,
    _Lit,
    _Obj,
    _Unary,
    _Var,
    parse_expression,
    references,
)
from services.workflow_engine.format.transform_types import check_step

_ORDER_OPS: Dict[str, Callable[[Any, Any], bool]] = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}
_ARITH_OPS: Dict[str, Callable[[Any, Any], Any]] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "%": lambda a, b: a % b,
}

# --- Bounded Evaluator ---------------------------------------------------------------------------------------------------

def _check_str(val: str) -> str:
    if len(val.encode("utf-8")) > MAX_STRING_BYTES:
        raise TransformError(f"string exceeds {MAX_STRING_BYTES} bytes")
    return val


def _check_list(val: List[Any]) -> List[Any]:
    if len(val) > MAX_LIST_ITEMS:
        raise TransformError(f"list exceeds {MAX_LIST_ITEMS} items")
    return val


def _check_obj(val: Dict[str, Any]) -> Dict[str, Any]:
    if len(val) > MAX_OBJECT_KEYS:
        raise TransformError(f"object exceeds {MAX_OBJECT_KEYS} keys")
    return val


def _check_json_depth(val: Any, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise TransformError(f"input JSON exceeds nesting depth {MAX_JSON_DEPTH}")
    if isinstance(val, Mapping):
        for v in val.values():
            _check_json_depth(v, depth + 1)
    elif isinstance(val, list):
        for v in val:
            _check_json_depth(v, depth + 1)


def _is_num(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _validate_json_mapping(val: Mapping[Any, Any], depth: int, rem: List[int]) -> int:
    if len(val) > MAX_OBJECT_KEYS:
        raise TransformError(f"object exceeds {MAX_OBJECT_KEYS} keys")
    overhead = 2 + max(0, len(val) - 1)
    for k, v in val.items():
        if not isinstance(k, str):
            raise TransformError("object keys must be text")
        overhead += len(_check_str(k).encode("utf-8")) + 3
        _validate_json_value(v, depth + 1, rem)
    return overhead


def _json_node_cost(val: Any, depth: int, rem: List[int]) -> int:
    if val is None or isinstance(val, bool):
        return 5
    if isinstance(val, (int, float)):
        if not _is_num(val):
            raise TransformError("JSON contains non-finite number")
        return len(str(val))
    if isinstance(val, str):
        return len(_check_str(val).encode("utf-8")) + 2
    if isinstance(val, list):
        _check_list(val)
        for item in val:
            _validate_json_value(item, depth + 1, rem)
        return 2 + max(0, len(val) - 1)
    if isinstance(val, Mapping):
        return _validate_json_mapping(val, depth, rem)
    raise TransformError(f"unsupported JSON value type {type(val).__name__}")


def _validate_json_value(val: Any, depth: int = 0, budget: Optional[List[int]] = None) -> int:
    """Validate depth, container sizes, string bytes, finite numbers, and cumulative JSON byte budget."""
    if depth > MAX_JSON_DEPTH:
        raise TransformError(f"JSON exceeds nesting depth {MAX_JSON_DEPTH}")
    rem = budget if budget is not None else [MAX_OUTPUT_BYTES]
    cost = _json_node_cost(val, depth, rem)
    rem[0] -= cost
    if rem[0] < 0:
        raise TransformError(f"JSON payload exceeds {MAX_OUTPUT_BYTES} bytes")
    return cost


def _reject_nan(constant: str) -> Any:
    raise TransformError(f"non-finite JSON constant {constant!r}")


def _strict_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if _is_num(a) and _is_num(b):
        return a == b
    return type(a) is type(b) and a == b


def _type_name(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "yes/no"
    if _is_num(val):
        return "number"
    if isinstance(val, str):
        try:
            kinds.as_time(val)
            return "time"
        except ValueError:
            return "text"
    if isinstance(val, list):
        return "list"
    if isinstance(val, Mapping):
        return "object"
    return "unknown"


class _Eval:
    def __init__(self) -> None:
        self.ops = 0

    def tick(self) -> None:
        self.ops += 1
        if self.ops > MAX_EVAL_OPS:
            raise TransformError(f"transform exceeded {MAX_EVAL_OPS} evaluation steps")

    def _var(self, node: _Var, env: Mapping[str, Any]) -> Any:
        if node.name not in env:
            raise TransformError(f"missing value {node.name!r}")
        return env[node.name]

    def _attr(self, node: _Attr, env: Mapping[str, Any]) -> Any:
        base = self.run(node.base, env)
        return base[node.field] if isinstance(base, Mapping) and node.field in base else None

    def run(self, node: Any, env: Mapping[str, Any]) -> Any:
        self.tick()
        handlers: Dict[type, Callable[[Any], Any]] = {
            _Lit: lambda n: n.value,
            _Var: lambda n: self._var(n, env),
            _Attr: lambda n: self._attr(n, env),
            _Index: lambda n: self._index(n, env),
            _Unary: lambda n: self._unary(n, env),
            _Bin: lambda n: self._bin(n, env),
            _List: lambda n: _check_list([self.run(it, env) for it in n.items]),
            _Obj: lambda n: _check_obj({k: self.run(v, env) for k, v in n.pairs}),
            _Call: lambda n: self._call(n.name, n.args, env),
        }
        handler = handlers.get(type(node))
        if handler is None:
            raise TransformError("unexpected expression node")
        return handler(node)

    def _index(self, node: _Index, env: Mapping[str, Any]) -> Any:
        base = self.run(node.base, env)
        idx = self.run(node.idx, env)
        if not isinstance(base, list):
            raise TransformError("index target must be a list")
        if type(idx) is not int or idx < 0:
            raise TransformError("list index must be a non-negative integer")
        if idx >= len(base):
            raise TransformError(f"list index {idx} out of range")
        return base[idx]

    def _unary(self, node: _Unary, env: Mapping[str, Any]) -> Any:
        val = self.run(node.expr, env)
        if node.op == "not":
            if not isinstance(val, bool):
                raise TransformError("'not' requires yes/no")
            return not val
        if not _is_num(val):
            raise TransformError("unary '-' requires a number")
        return -val

    def _bin(self, node: _Bin, env: Mapping[str, Any]) -> Any:
        if node.op == "and":
            left = self.run(node.left, env)
            if not isinstance(left, bool):
                raise TransformError("'and' requires yes/no")
            if not left:
                return False
            right = self.run(node.right, env)
            if not isinstance(right, bool):
                raise TransformError("'and' requires yes/no")
            return right
        if node.op == "or":
            left = self.run(node.left, env)
            if not isinstance(left, bool):
                raise TransformError("'or' requires yes/no")
            if left:
                return True
            right = self.run(node.right, env)
            if not isinstance(right, bool):
                raise TransformError("'or' requires yes/no")
            return right
        return self._bin_strict(node.op, self.run(node.left, env), self.run(node.right, env))

    @staticmethod
    def _arith(op: str, left: Any, right: Any) -> Any:
        if not (_is_num(left) and _is_num(right)):
            raise TransformError(f"'{op}' requires numbers")
        if op in ("/", "%") and right == 0:
            raise TransformError("division by zero")
        if op == "*" and isinstance(left, int) and isinstance(right, int) and left.bit_length() + right.bit_length() > 1024:
            raise TransformError("numeric overflow")
        try:
            res = _ARITH_OPS[op](left, right)
            finite = math.isfinite(res)
        except (OverflowError, ZeroDivisionError, ValueError) as err:
            raise TransformError("numeric overflow") from err
        if not finite:
            raise TransformError("numeric overflow")
        return res

    @classmethod
    def _bin_strict(cls, op: str, left: Any, right: Any) -> Any:
        if op == "==":
            return _strict_eq(left, right)
        if op == "!=":
            return not _strict_eq(left, right)
        if op in _ORDER_OPS:
            if (_is_num(left) and _is_num(right)) or (isinstance(left, str) and isinstance(right, str)):
                return _ORDER_OPS[op](left, right)
            raise TransformError(f"cannot compare values with '{op}'")
        return cls._arith(op, left, right)

    def _call(self, name: str, args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        if name == "if":
            cond = self.run(args[0], env)
            if not isinstance(cond, bool):
                raise TransformError("if() condition must be yes/no")
            return self.run(args[1] if cond else args[2], env)
        if name == "coalesce" or name == "default":
            for arg in args:
                val = self.run(arg, env)
                if val is not None:
                    return val
            return None
        if name == "map":
            return self._map(args, env)
        if name == "filter":
            return self._filter(args, env)
        if name == "sort_by":
            return self._sort_by(args, env)
        vals = [self.run(a, env) for a in args]
        fn = _PURE_FNS.get(name)
        if fn is None:
            raise TransformError(f"unknown function {name!r}")
        return fn(vals)

    def _map(self, args: Sequence[Any], env: Mapping[str, Any]) -> List[Any]:
        xs = self.run(args[0], env)
        if not isinstance(xs, list):
            raise TransformError("map() expects a list")
        _check_list(xs)
        lam = args[1]
        return _check_list([self.run(lam.body, {**env, lam.param: item}) for item in xs])

    def _filter(self, args: Sequence[Any], env: Mapping[str, Any]) -> List[Any]:
        xs = self.run(args[0], env)
        if not isinstance(xs, list):
            raise TransformError("filter() expects a list")
        _check_list(xs)
        lam = args[1]
        out: List[Any] = []
        for item in xs:
            keep = self.run(lam.body, {**env, lam.param: item})
            if not isinstance(keep, bool):
                raise TransformError("filter() predicate must be yes/no")
            if keep:
                out.append(item)
        return _check_list(out)

    def _sort_by(self, args: Sequence[Any], env: Mapping[str, Any]) -> List[Any]:
        xs = self.run(args[0], env)
        if not isinstance(xs, list):
            raise TransformError("sort_by() expects a list")
        _check_list(xs)
        if isinstance(args[1], _Lambda):
            lam = args[1]
            keyed = [(self.run(lam.body, {**env, lam.param: item}), idx, item) for idx, item in enumerate(xs)]
        else:
            key = str(self.run(args[1], env))
            keyed = [(item.get(key) if isinstance(item, Mapping) else None, idx, item) for idx, item in enumerate(xs)]
        try:
            keyed.sort(key=lambda t: (t[0] is None, t[0], t[1]))
        except TypeError as err:
            raise TransformError("sort_by() keys are not mutually comparable") from err
        return _check_list([t[2] for t in keyed])


def _fn_concat(vals: List[Any]) -> str:
    out: List[str] = []
    size = 0
    for v in vals:
        if not isinstance(v, str):
            raise TransformError("concat() requires text arguments")
        size += len(v.encode("utf-8"))
        if size > MAX_STRING_BYTES:
            raise TransformError(f"string exceeds {MAX_STRING_BYTES} bytes")
        out.append(v)
    return "".join(out)


def _fn_format_number(vals: List[Any]) -> str:
    num, dec = vals[0], vals[1]
    if not _is_num(num) or type(dec) is not int:
        raise TransformError("format_number() requires (number, integer)")
    if not MIN_FORMAT_DECIMALS <= dec <= MAX_FORMAT_DECIMALS:
        raise TransformError(f"format_number() decimals must be in {MIN_FORMAT_DECIMALS}..{MAX_FORMAT_DECIMALS}")
    return _check_str(f"{num:.{dec}f}")


def _fn_parse_number(vals: List[Any]) -> float | int:
    raw = vals[0]
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise TransformError("parse_number() requires text")
    try:
        dec = Decimal(raw.strip())
    except InvalidOperation as err:
        raise TransformError(f"cannot parse {raw!r} as number") from err
    if not dec.is_finite():
        raise TransformError(f"non-finite number {raw!r}")
    num = float(dec)
    if not math.isfinite(num):
        raise TransformError(f"numeric overflow parsing {raw!r}")
    return int(num) if dec == dec.to_integral_value() and "." not in raw and "e" not in raw.lower() else num


def _fn_to_bool(vals: List[Any]) -> bool:
    v = vals[0]
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0", ""):
            return False
    if _is_num(v):
        return v != 0
    return v is not None


def _fn_split(vals: List[Any]) -> List[str]:
    s, sep = vals[0], vals[1]
    if not isinstance(s, str) or not isinstance(sep, str) or not sep:
        raise TransformError("split() requires (text, non-empty separator)")
    return _check_list([_check_str(p) for p in s.split(sep)])


def _fn_join(vals: List[Any]) -> str:
    xs, sep = vals[0], vals[1]
    if not isinstance(xs, list) or not isinstance(sep, str):
        raise TransformError("join() requires (list, text)")
    _check_list(xs)
    sep_bytes = len(sep.encode("utf-8"))
    parts: List[str] = []
    total = 0
    for idx, x in enumerate(xs):
        text = "true" if x is True else "false" if x is False else str(x)
        total += len(text.encode("utf-8")) + (sep_bytes if idx > 0 else 0)
        if total > MAX_STRING_BYTES:
            raise TransformError(f"string exceeds {MAX_STRING_BYTES} bytes")
        parts.append(text)
    return sep.join(parts)


def _fn_replace(vals: List[Any]) -> str:
    s, old, new = vals[0], vals[1], vals[2]
    if not all(isinstance(x, str) for x in (s, old, new)):
        raise TransformError("replace() requires text arguments")
    if old == "":
        raise TransformError("replace() search text must not be empty")
    s_bytes = len(s.encode("utf-8"))
    old_bytes = len(old.encode("utf-8"))
    new_bytes = len(new.encode("utf-8"))
    hits = s.count(old)
    projected = s_bytes + hits * (new_bytes - old_bytes)
    if projected > MAX_STRING_BYTES:
        raise TransformError(f"string exceeds {MAX_STRING_BYTES} bytes")
    return _check_str(s.replace(old, new))


def _fn_sum(vals: List[Any]) -> int | float:
    xs = vals[0]
    if not isinstance(xs, list):
        raise TransformError("sum() requires a list")
    _check_list(xs)
    total: float = 0
    for x in xs:
        if not _is_num(x):
            raise TransformError("sum() elements must be numbers")
        total += x
    if not math.isfinite(total):
        raise TransformError("numeric overflow in sum()")
    return int(total) if all(isinstance(x, int) for x in xs) else total


def _fn_minmax(vals: List[Any], *, pick_max: bool) -> int | float:
    items = vals[0] if len(vals) == 1 else vals
    if not isinstance(items, list) or not items:
        raise TransformError("min/max() requires a non-empty list or numbers")
    _check_list(items)
    if not all(_is_num(x) for x in items):
        raise TransformError("min/max() elements must be numbers")
    return max(items) if pick_max else min(items)


def _fn_unique(vals: List[Any]) -> List[Any]:
    xs = vals[0]
    if not isinstance(xs, list):
        raise TransformError("unique() requires a list")
    _check_list(xs)
    out: List[Any] = []
    seen: Set[str] = set()
    budget = [MAX_OUTPUT_BYTES]
    for item in xs:
        _validate_json_value(item, 0, budget)
        sig = json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if sig not in seen:
            seen.add(sig)
            out.append(item)
    return _check_list(out)


def _fn_pluck(vals: List[Any]) -> List[Any]:
    xs, key = vals[0], vals[1]
    if not isinstance(xs, list) or not isinstance(key, str):
        raise TransformError("pluck() requires (list, text key)")
    _check_list(xs)
    return _check_list([item[key] for item in xs if isinstance(item, Mapping) and key in item])


def _fn_flatten(vals: List[Any]) -> List[Any]:
    xs = vals[0]
    if not isinstance(xs, list):
        raise TransformError("flatten() requires a list")
    _check_list(xs)
    out: List[Any] = []
    for item in xs:
        if isinstance(item, list):
            if len(out) + len(item) > MAX_LIST_ITEMS:
                raise TransformError(f"list exceeds {MAX_LIST_ITEMS} items")
            out.extend(item)
        else:
            if len(out) + 1 > MAX_LIST_ITEMS:
                raise TransformError(f"list exceeds {MAX_LIST_ITEMS} items")
            out.append(item)
    return out


def _fn_merge(vals: List[Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for obj in vals:
        if not isinstance(obj, Mapping):
            raise TransformError("merge() requires objects")
        for k, v in obj.items():
            out[str(k)] = v
            if len(out) > MAX_OBJECT_KEYS:
                raise TransformError(f"object exceeds {MAX_OBJECT_KEYS} keys")
    return out


def _fn_pick(vals: List[Any], *, omit: bool = False) -> Dict[str, Any]:
    obj, keys = vals[0], vals[1]
    if not isinstance(obj, Mapping) or not isinstance(keys, list):
        raise TransformError("pick/omit() requires (object, list)")
    _check_list(keys)
    wanted = {str(k) for k in keys}
    return _check_obj({k: v for k, v in obj.items() if (k not in wanted if omit else k in wanted)})


def _fn_parse_json(vals: List[Any]) -> Any:
    raw = vals[0]
    if not isinstance(raw, str):
        raise TransformError("parse_json() requires text")
    _check_str(raw)
    try:
        parsed = json.loads(raw, parse_constant=_reject_nan)
    except ValueError as err:
        raise TransformError("invalid JSON text") from err
    _validate_json_value(parsed)
    return parsed


def _fn_to_json(vals: List[Any]) -> str:
    _validate_json_value(vals[0], 0, [MAX_STRING_BYTES])
    try:
        return _check_str(json.dumps(vals[0], separators=(",", ":"), allow_nan=False))
    except (TypeError, ValueError, OverflowError) as err:
        raise TransformError("value is not serializable JSON") from err


def _fn_slice(vals: List[Any]) -> Any:
    target = vals[0]
    if not isinstance(target, (str, list)):
        raise TransformError("slice() expects text or list")
    for bound in vals[1:]:
        if type(bound) is not int:
            raise TransformError("slice() bounds must be integers")
    start = vals[1]
    end = vals[2] if len(vals) == 3 else None
    result = target[start:end]
    return _check_str(result) if isinstance(result, str) else _check_list(result)


def _fn_round(vals: List[Any]) -> int | float:
    num = vals[0]
    if not _is_num(num):
        raise TransformError("round() expects a number")
    if len(vals) == 1:
        return round(num)
    digits = vals[1]
    if type(digits) is not int or not -20 <= digits <= 20:
        raise TransformError("round() digits must be an integer in -20..20")
    return round(num, digits)


def _fn_time_add(vals: List[Any], *, days: bool) -> str:
    try:
        base = kinds.as_time(vals[0])
    except ValueError as err:
        raise TransformError("invalid timezone-aware timestamp") from err
    if not _is_num(vals[1]):
        raise TransformError("time offset must be a number")
    try:
        delta = timedelta(days=vals[1]) if days else timedelta(seconds=vals[1])
        return (base + delta).isoformat()
    except (OverflowError, ValueError) as err:
        raise TransformError("time offset out of range") from err


def _fn_diff_seconds(vals: List[Any]) -> float:
    try:
        return (kinds.as_time(vals[0]) - kinds.as_time(vals[1])).total_seconds()
    except ValueError as err:
        raise TransformError("invalid timezone-aware timestamp") from err


_PURE_FNS: Dict[str, Callable[[List[Any]], Any]] = {
    "lower": lambda v: _check_str(v[0].lower()) if isinstance(v[0], str) else _fail("lower() expects text"),
    "upper": lambda v: _check_str(v[0].upper()) if isinstance(v[0], str) else _fail("upper() expects text"),
    "trim": lambda v: _check_str(v[0].strip()) if isinstance(v[0], str) else _fail("trim() expects text"),
    "replace": _fn_replace,
    "split": _fn_split,
    "join": _fn_join,
    "slice": _fn_slice,
    "length": lambda v: len(v[0]) if isinstance(v[0], (str, list, Mapping)) else _fail("length() expects text, list, or object"),
    "len": lambda v: len(v[0]) if isinstance(v[0], (str, list, Mapping)) else _fail("len() expects text, list, or object"),
    "concat": _fn_concat,
    "format_number": _fn_format_number,
    "starts_with": lambda v: v[0].startswith(v[1]) if isinstance(v[0], str) and isinstance(v[1], str) else _fail("starts_with() expects text"),
    "ends_with": lambda v: v[0].endswith(v[1]) if isinstance(v[0], str) and isinstance(v[1], str) else _fail("ends_with() expects text"),
    "contains": lambda v: (v[1] in v[0]) if isinstance(v[0], str) and isinstance(v[1], str) else (any(_strict_eq(x, v[1]) for x in v[0]) if isinstance(v[0], list) else _fail("contains() expects text or list")),
    "round": _fn_round,
    "floor": lambda v: math.floor(v[0]) if _is_num(v[0]) else _fail("floor() expects a number"),
    "ceil": lambda v: math.ceil(v[0]) if _is_num(v[0]) else _fail("ceil() expects a number"),
    "abs": lambda v: abs(v[0]) if _is_num(v[0]) else _fail("abs() expects a number"),
    "min": lambda v: _fn_minmax(v, pick_max=False),
    "max": lambda v: _fn_minmax(v, pick_max=True),
    "parse_number": _fn_parse_number,
    "to_number": _fn_parse_number,
    "to_text": lambda v: _check_str("true" if v[0] is True else "false" if v[0] is False else "" if v[0] is None else str(v[0])),
    "to_bool": _fn_to_bool,
    "parse_json": _fn_parse_json,
    "to_json": _fn_to_json,
    "sum": _fn_sum,
    "count": lambda v: len(_check_list(v[0])) if isinstance(v[0], list) else _fail("count() expects a list"),
    "first": lambda v: v[0][0] if isinstance(v[0], list) and v[0] else _fail("first() expects a non-empty list"),
    "last": lambda v: v[0][-1] if isinstance(v[0], list) and v[0] else _fail("last() expects a non-empty list"),
    "unique": _fn_unique,
    "pluck": _fn_pluck,
    "flatten": _fn_flatten,
    "keys": lambda v: _check_list([str(k) for k in v[0].keys()]) if isinstance(v[0], Mapping) else _fail("keys() expects an object"),
    "values": lambda v: _check_list(list(v[0].values())) if isinstance(v[0], Mapping) else _fail("values() expects an object"),
    "parse_time": lambda v: kinds.as_time(v[0]).isoformat(),
    "add_seconds": lambda v: _fn_time_add(v, days=False),
    "add_days": lambda v: _fn_time_add(v, days=True),
    "diff_seconds": _fn_diff_seconds,
    "get": lambda v: v[0].get(str(v[1]), v[2] if len(v) == 3 else None) if isinstance(v[0], Mapping) else _fail("get() expects an object"),
    "pick": lambda v: _fn_pick(v, omit=False),
    "omit": lambda v: _fn_pick(v, omit=True),
    "merge": _fn_merge,
    "is_type": lambda v: _type_name(v[0]) == v[1],
}


def _fail(msg: str) -> Any:
    raise TransformError(msg)


def evaluate_step(
    transform_block: Mapping[str, Any],
    gives: Mapping[str, Any],
    facts: Mapping[str, Any],
) -> Dict[str, Any]:
    """Execute ``transform.sets`` synchronously with bounded op/size caps and strict ``gives`` validation."""
    _check_json_depth(facts)
    known = frozenset(facts.keys())
    evaluator = _Eval()
    outputs: Dict[str, Any] = {}
    for key, expr in transform_block["sets"].items():
        node = parse_expression(expr, known)
        val = evaluator.run(node, facts)
        if isinstance(val, str):
            _check_str(val)
        elif isinstance(val, list):
            _check_list(val)
        elif isinstance(val, Mapping):
            _check_obj(dict(val))
        if gives[key] == kinds.JSON:
            _validate_json_value(val)
        outputs[key] = kinds.fit(val, gives[key], key)
    encoded = json.dumps(outputs, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_OUTPUT_BYTES:
        raise TransformError(f"transform output exceeds {MAX_OUTPUT_BYTES} bytes")
    return outputs


__all__ = [
    "DYNAMIC",
    "MAX_AST_DEPTH",
    "MAX_AST_NODES",
    "MAX_EVAL_OPS",
    "MAX_FORMAT_DECIMALS",
    "MAX_JSON_DEPTH",
    "MAX_LIST_ITEMS",
    "MAX_OBJECT_KEYS",
    "MAX_OUTPUT_BYTES",
    "MAX_SOURCE_CHARS",
    "MAX_STRING_BYTES",
    "MIN_FORMAT_DECIMALS",
    "TransformCompileError",
    "TransformError",
    "check_step",
    "evaluate_step",
    "parse_expression",
    "references",
]
