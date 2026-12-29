"""Static type inference and compile-time checking for ``transform`` expressions."""
from __future__ import annotations

from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence

from services.workflow_engine.format import kinds
from services.workflow_engine.format.errors import Path, WrongType
from services.workflow_engine.format.spec import FIELD_NAME
from services.workflow_engine.format.transform_parser import (
    DYNAMIC,
    MAX_FORMAT_DECIMALS,
    MIN_FORMAT_DECIMALS,
    NULL_KIND,
    TransformCompileError,
    VALID_IS_TYPES,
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
    _collect_refs,
    parse_expression,
)

# --- Static type inference -----------------------------------------------------------------------------------------------

def _is_dynamic(k: Any) -> bool:
    return k == DYNAMIC


def _is_json_or_dyn(k: Any) -> bool:
    return k == DYNAMIC or k == kinds.JSON


def _is_list(k: Any) -> bool:
    return isinstance(k, Mapping) and kinds.LIST_OF in k


def _is_struct(k: Any) -> bool:
    return isinstance(k, Mapping) and kinds.LIST_OF not in k and kinds.ONE_OF not in k


def _compatible(wanted: Any, inferred: Any) -> bool:
    if inferred == DYNAMIC:
        return True
    if wanted == kinds.JSON:
        return inferred != NULL_KIND
    if inferred == NULL_KIND:
        return False
    if _is_list(wanted) and _is_list(inferred):
        return _compatible(wanted[kinds.LIST_OF], inferred[kinds.LIST_OF])
    return kinds.accepts(wanted, inferred)


def _require_kind(inferred: Any, expected: Any, msg: str) -> None:
    if inferred == DYNAMIC:
        return
    if expected == kinds.NUMBER and inferred == kinds.NUMBER:
        return
    if expected == kinds.TEXT and (inferred == kinds.TEXT or _is_one_of_type(inferred, str)):
        return
    if expected == kinds.YES_NO and inferred == kinds.YES_NO:
        return
    if expected == kinds.TIME and inferred == kinds.TIME:
        return
    if expected == "list" and _is_list(inferred):
        return
    if expected == "object" and _is_struct(inferred):
        return
    raise TransformCompileError(f"{msg} (got {kinds.said(inferred) if inferred not in (DYNAMIC, NULL_KIND) else inferred})")


def _is_one_of_type(k: Any, py_type: type) -> bool:
    return isinstance(k, Mapping) and kinds.ONE_OF in k and all(isinstance(v, py_type) and not isinstance(v, bool) for v in k[kinds.ONE_OF])


def _infer_var(node: _Var, env: Mapping[str, Any]) -> Any:
    if node.name not in env:
        raise TransformCompileError(f"unknown reference {node.name!r}")
    return env[node.name]


def _infer_obj(node: _Obj, env: Mapping[str, Any]) -> Any:
    return {k: _infer(v, env) for k, v in node.pairs} if node.pairs else kinds.JSON


def _infer(node: Any, env: Mapping[str, Any]) -> Any:
    dispatch: Dict[type, Callable[[Any, Mapping[str, Any]], Any]] = {
        _Lit: lambda n, _e: _infer_lit(n.value),
        _Var: _infer_var,
        _Attr: _infer_attr,
        _Index: _infer_index,
        _Unary: _infer_unary,
        _Bin: _infer_bin,
        _List: _infer_list,
        _Obj: _infer_obj,
        _Call: _infer_call,
    }
    handler = dispatch.get(type(node))
    if handler is None:
        raise TransformCompileError("unexpected lambda expression outside map/filter/sort_by")
    return handler(node, env)


def _infer_lit(val: Any) -> Any:
    if val is None:
        return NULL_KIND
    if isinstance(val, bool):
        return kinds.YES_NO
    if isinstance(val, (int, float)):
        return kinds.NUMBER
    return kinds.TEXT


def _infer_attr(node: _Attr, env: Mapping[str, Any]) -> Any:
    base_k = _infer(node.base, env)
    if _is_json_or_dyn(base_k):
        return DYNAMIC
    if _is_struct(base_k) and node.field in base_k:
        return base_k[node.field]
    raise TransformCompileError(f"no field {node.field!r} on {kinds.said(base_k)}")


def _infer_index(node: _Index, env: Mapping[str, Any]) -> Any:
    base_k = _infer(node.base, env)
    idx_k = _infer(node.idx, env)
    _require_kind(idx_k, kinds.NUMBER, "list index must be a number")
    if _is_json_or_dyn(base_k):
        return DYNAMIC
    if _is_list(base_k):
        return base_k[kinds.LIST_OF]
    raise TransformCompileError(f"cannot index into {kinds.said(base_k)}")


def _infer_unary(node: _Unary, env: Mapping[str, Any]) -> Any:
    k = _infer(node.expr, env)
    if node.op == "not":
        _require_kind(k, kinds.YES_NO, "'not' requires yes/no")
        return kinds.YES_NO
    _require_kind(k, kinds.NUMBER, "unary '-' requires a number")
    return kinds.NUMBER


def _infer_bin(node: _Bin, env: Mapping[str, Any]) -> Any:
    lk, rk = _infer(node.left, env), _infer(node.right, env)
    if node.op in ("and", "or"):
        _require_kind(lk, kinds.YES_NO, f"'{node.op}' left operand must be yes/no")
        _require_kind(rk, kinds.YES_NO, f"'{node.op}' right operand must be yes/no")
        return kinds.YES_NO
    if node.op in ("+", "-", "*", "/", "%"):
        _require_kind(lk, kinds.NUMBER, f"'{node.op}' left operand must be a number")
        _require_kind(rk, kinds.NUMBER, f"'{node.op}' right operand must be a number")
        return kinds.NUMBER
    if node.op in ("<", "<=", ">", ">="):
        if lk != DYNAMIC and rk != DYNAMIC and lk != rk:
            raise TransformCompileError(f"cannot compare {kinds.said(lk)} and {kinds.said(rk)} with '{node.op}'")
        return kinds.YES_NO
    return kinds.YES_NO


def _infer_list(node: _List, env: Mapping[str, Any]) -> Any:
    if not node.items:
        return {kinds.LIST_OF: DYNAMIC}
    kinds_seen = [_infer(item, env) for item in node.items]
    first = kinds_seen[0]
    if all(k == first for k in kinds_seen):
        return {kinds.LIST_OF: first}
    return {kinds.LIST_OF: DYNAMIC}


def _infer_call(node: _Call, env: Mapping[str, Any]) -> Any:
    fn = _TYPE_RULES.get(node.name)
    if fn is None:
        raise TransformCompileError(f"function {node.name!r} is not allowlisted in transform")
    return fn(node.args, env)


def _arity(name: str, args: Sequence[Any], lo: int, hi: Optional[int] = None) -> None:
    top = lo if hi is None else hi
    if len(args) < lo or (hi is not None and len(args) > top):
        span = str(lo) if hi is None else f"{lo}..{top}"
        raise TransformCompileError(f"{name}() expects {span} argument(s), got {len(args)}")


def _t_str_to_str(name: str, n_args: int = 1) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, n_args, n_args)
        for arg in args:
            _require_kind(_infer(arg, env), kinds.TEXT, f"{name}() expects text")
        return kinds.TEXT
    return check


def _t_num_to_num(name: str, lo: int = 1, hi: int = 1) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, lo, hi)
        for arg in args:
            _require_kind(_infer(arg, env), kinds.NUMBER, f"{name}() expects a number")
        return kinds.NUMBER
    return check


def _t_format_number(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("format_number", args, 2, 2)
    _require_kind(_infer(args[0], env), kinds.NUMBER, "format_number() value must be a number")
    _require_kind(_infer(args[1], env), kinds.NUMBER, "format_number() decimals must be a number")
    if isinstance(args[1], _Unary) and args[1].op == "-" and isinstance(args[1].expr, _Lit):
        raise TransformCompileError(f"format_number() decimals must be an integer in {MIN_FORMAT_DECIMALS}..{MAX_FORMAT_DECIMALS}")
    if isinstance(args[1], _Lit):
        d = args[1].value
        if type(d) is not int or not MIN_FORMAT_DECIMALS <= d <= MAX_FORMAT_DECIMALS:
            raise TransformCompileError(f"format_number() decimals must be an integer in {MIN_FORMAT_DECIMALS}..{MAX_FORMAT_DECIMALS}")
    return kinds.TEXT


def _t_parse_number(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("parse_number", args, 1, 1)
    k = _infer(args[0], env)
    if k != DYNAMIC and k != kinds.TEXT and not _is_one_of_type(k, str):
        raise TransformCompileError(f"parse_number() expects text, got {kinds.said(k)}")
    return kinds.NUMBER


def _t_concat(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("concat", args, 1, None)
    for arg in args:
        _require_kind(_infer(arg, env), kinds.TEXT, "concat() arguments must be text")
    return kinds.TEXT


def _t_split(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("split", args, 2, 2)
    _require_kind(_infer(args[0], env), kinds.TEXT, "split() input must be text")
    _require_kind(_infer(args[1], env), kinds.TEXT, "split() separator must be text")
    return {kinds.LIST_OF: kinds.TEXT}


def _t_join(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("join", args, 2, 2)
    _require_kind(_infer(args[0], env), "list", "join() first argument must be a list")
    _require_kind(_infer(args[1], env), kinds.TEXT, "join() separator must be text")
    return kinds.TEXT


def _t_slice(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("slice", args, 2, 3)
    k = _infer(args[0], env)
    if k != DYNAMIC and k != kinds.TEXT and not _is_list(k):
        raise TransformCompileError(f"slice() expects text or list, got {kinds.said(k)}")
    for arg in args[1:]:
        _require_kind(_infer(arg, env), kinds.NUMBER, "slice() bounds must be numbers")
    return k


def _t_len(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("length", args, 1, 1)
    k = _infer(args[0], env)
    if k != DYNAMIC and k != kinds.TEXT and not _is_list(k) and not _is_struct(k) and k != kinds.JSON:
        raise TransformCompileError(f"length() expects text, list, or object, got {kinds.said(k)}")
    return kinds.NUMBER


def _t_contains_str_or_list(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("contains", args, 2, 2)
    k = _infer(args[0], env)
    if k != DYNAMIC and k != kinds.TEXT and not _is_list(k) and not _is_one_of_type(k, str):
        raise TransformCompileError(f"contains() expects text or list, got {kinds.said(k)}")
    _infer(args[1], env)
    return kinds.YES_NO


def _t_starts_ends(name: str) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, 2, 2)
        _require_kind(_infer(args[0], env), kinds.TEXT, f"{name}() expects text")
        _require_kind(_infer(args[1], env), kinds.TEXT, f"{name}() expects text")
        return kinds.YES_NO
    return check


def _t_minmax(name: str) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, 1, None)
        if len(args) == 1:
            _require_kind(_infer(args[0], env), "list", f"{name}() single argument must be a list")
            return kinds.NUMBER
        for arg in args:
            _require_kind(_infer(arg, env), kinds.NUMBER, f"{name}() arguments must be numbers")
        return kinds.NUMBER
    return check


def _t_map(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("map", args, 2, 2)
    xs_k = _infer(args[0], env)
    if not _is_json_or_dyn(xs_k):
        _require_kind(xs_k, "list", "map() first argument must be a list")
    if not isinstance(args[1], _Lambda):
        raise TransformCompileError("map() second argument must be a lambda `item => expr`")
    elem_k = xs_k[kinds.LIST_OF] if _is_list(xs_k) else DYNAMIC
    return {kinds.LIST_OF: _infer(args[1].body, {**env, args[1].param: elem_k})}


def _t_filter(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("filter", args, 2, 2)
    xs_k = _infer(args[0], env)
    if not _is_json_or_dyn(xs_k):
        _require_kind(xs_k, "list", "filter() first argument must be a list")
    if not isinstance(args[1], _Lambda):
        raise TransformCompileError("filter() second argument must be a lambda `item => predicate`")
    elem_k = xs_k[kinds.LIST_OF] if _is_list(xs_k) else DYNAMIC
    pred_k = _infer(args[1].body, {**env, args[1].param: elem_k})
    _require_kind(pred_k, kinds.YES_NO, "filter() predicate must be yes/no")
    return {kinds.LIST_OF: elem_k}


def _t_sum(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("sum", args, 1, 1)
    xs_k = _infer(args[0], env)
    if not _is_json_or_dyn(xs_k):
        _require_kind(xs_k, "list", "sum() argument must be a list")
    if _is_list(xs_k):
        _require_kind(xs_k[kinds.LIST_OF], kinds.NUMBER, "sum() list elements must be numbers")
    return kinds.NUMBER


def _t_list_num(name: str) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, 1, 1)
        xs_k = _infer(args[0], env)
        if not _is_json_or_dyn(xs_k):
            _require_kind(xs_k, "list", f"{name}() argument must be a list")
        return kinds.NUMBER
    return check


def _t_list_elem(name: str) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, 1, 1)
        xs_k = _infer(args[0], env)
        if _is_json_or_dyn(xs_k):
            return DYNAMIC
        _require_kind(xs_k, "list", f"{name}() argument must be a list")
        return xs_k[kinds.LIST_OF]
    return check


def _t_list_keep(name: str) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, 1, 1)
        xs_k = _infer(args[0], env)
        if _is_json_or_dyn(xs_k):
            return {kinds.LIST_OF: DYNAMIC}
        _require_kind(xs_k, "list", f"{name}() argument must be a list")
        return xs_k
    return check


def _t_pluck(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("pluck", args, 2, 2)
    xs_k = _infer(args[0], env)
    if not _is_json_or_dyn(xs_k):
        _require_kind(xs_k, "list", "pluck() first argument must be a list")
    _require_kind(_infer(args[1], env), kinds.TEXT, "pluck() key must be text")
    return {kinds.LIST_OF: DYNAMIC}


def _t_sort_by(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("sort_by", args, 2, 2)
    xs_k = _infer(args[0], env)
    if not _is_json_or_dyn(xs_k):
        _require_kind(xs_k, "list", "sort_by() first argument must be a list")
    if isinstance(args[1], _Lambda):
        elem_k = xs_k[kinds.LIST_OF] if _is_list(xs_k) else DYNAMIC
        _infer(args[1].body, {**env, args[1].param: elem_k})
    else:
        _require_kind(_infer(args[1], env), kinds.TEXT, "sort_by() key must be text or lambda")
    return xs_k if _is_list(xs_k) else {kinds.LIST_OF: DYNAMIC}


def _t_flatten(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("flatten", args, 1, 1)
    xs_k = _infer(args[0], env)
    if not _is_json_or_dyn(xs_k):
        _require_kind(xs_k, "list", "flatten() argument must be a list")
    return {kinds.LIST_OF: DYNAMIC}


def _t_if(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("if", args, 3, 3)
    _require_kind(_infer(args[0], env), kinds.YES_NO, "if() condition must be yes/no")
    tk, ek = _infer(args[1], env), _infer(args[2], env)
    if tk == DYNAMIC or ek == DYNAMIC:
        return DYNAMIC
    if tk != ek:
        raise TransformCompileError(f"if() branches must have the same kind ({kinds.said(tk)} vs {kinds.said(ek)})")
    return tk


def _t_is_type(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("is_type", args, 2, 2)
    _infer(args[0], env)
    if not isinstance(args[1], _Lit) or args[1].value not in VALID_IS_TYPES:
        raise TransformCompileError(f"is_type() type name must be one of {', '.join(sorted(VALID_IS_TYPES))}")
    return kinds.YES_NO


def _t_coalesce(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("coalesce", args, 1, None)
    seen = [_infer(arg, env) for arg in args]
    non_null = [k for k in seen if k != NULL_KIND]
    if not non_null:
        return NULL_KIND
    if any(k == DYNAMIC for k in non_null):
        return DYNAMIC
    return non_null[0] if all(k == non_null[0] for k in non_null) else DYNAMIC


def _t_obj_keys_vals(name: str) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, 1, 1)
        k = _infer(args[0], env)
        if not _is_json_or_dyn(k):
            _require_kind(k, "object", f"{name}() argument must be an object")
        return {kinds.LIST_OF: kinds.TEXT if name == "keys" else DYNAMIC}
    return check


def _t_time_add(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("add_time", args, 2, 2)
    _require_kind(_infer(args[0], env), kinds.TIME, "time must be a time value")
    _require_kind(_infer(args[1], env), kinds.NUMBER, "offset must be a number")
    return kinds.TIME


def _t_diff_seconds(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("diff_seconds", args, 2, 2)
    _require_kind(_infer(args[0], env), kinds.TIME, "diff_seconds() arguments must be times")
    _require_kind(_infer(args[1], env), kinds.TIME, "diff_seconds() arguments must be times")
    return kinds.NUMBER


def _t_get(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("get", args, 2, 3)
    k = _infer(args[0], env)
    if not _is_json_or_dyn(k):
        _require_kind(k, "object", "get() first argument must be an object")
    _require_kind(_infer(args[1], env), kinds.TEXT, "get() key must be text")
    if len(args) == 3:
        return _infer(args[2], env)
    return DYNAMIC


def _t_pick_omit(name: str) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, 2, 2)
        k = _infer(args[0], env)
        if not _is_json_or_dyn(k):
            _require_kind(k, "object", f"{name}() first argument must be an object")
        _require_kind(_infer(args[1], env), "list", f"{name}() keys must be a list of text")
        return kinds.JSON
    return check


def _t_merge(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("merge", args, 1, None)
    for arg in args:
        k = _infer(arg, env)
        if not _is_json_or_dyn(k):
            _require_kind(k, "object", "merge() arguments must be objects")
    return kinds.JSON


def _t_parse_json(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("parse_json", args, 1, 1)
    _require_kind(_infer(args[0], env), kinds.TEXT, "parse_json() expects text")
    return DYNAMIC


def _t_parse_time(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
    _arity("parse_time", args, 1, 1)
    _require_kind(_infer(args[0], env), kinds.TEXT, "parse_time() expects text")
    return kinds.TIME


def _t_any_to(target: Any, name: str) -> Callable[[Sequence[Any], Mapping[str, Any]], Any]:
    def check(args: Sequence[Any], env: Mapping[str, Any]) -> Any:
        _arity(name, args, 1, 1)
        _infer(args[0], env)
        return target
    return check


_TYPE_RULES: Dict[str, Callable[[Sequence[Any], Mapping[str, Any]], Any]] = {
    "lower": _t_str_to_str("lower"), "upper": _t_str_to_str("upper"), "trim": _t_str_to_str("trim"),
    "replace": _t_str_to_str("replace", 3), "split": _t_split, "join": _t_join,
    "slice": _t_slice, "length": _t_len, "len": _t_len, "concat": _t_concat,
    "format_number": _t_format_number, "starts_with": _t_starts_ends("starts_with"),
    "ends_with": _t_starts_ends("ends_with"), "contains": _t_contains_str_or_list,
    "round": _t_num_to_num("round", 1, 2), "floor": _t_num_to_num("floor"),
    "ceil": _t_num_to_num("ceil"), "abs": _t_num_to_num("abs"),
    "min": _t_minmax("min"), "max": _t_minmax("max"),
    "parse_number": _t_parse_number, "to_number": _t_parse_number,
    "to_text": _t_any_to(kinds.TEXT, "to_text"), "to_bool": _t_any_to(kinds.YES_NO, "to_bool"),
    "parse_json": _t_parse_json,
    "to_json": _t_any_to(kinds.TEXT, "to_json"),
    "map": _t_map, "filter": _t_filter, "sum": _t_sum, "count": _t_list_num("count"),
    "first": _t_list_elem("first"), "last": _t_list_elem("last"),
    "unique": _t_list_keep("unique"), "pluck": _t_pluck, "sort_by": _t_sort_by,
    "flatten": _t_flatten, "keys": _t_obj_keys_vals("keys"), "values": _t_obj_keys_vals("values"),
    "parse_time": _t_parse_time,
    "add_seconds": _t_time_add, "add_days": _t_time_add, "diff_seconds": _t_diff_seconds,
    "get": _t_get, "pick": _t_pick_omit("pick"), "omit": _t_pick_omit("omit"),
    "merge": _t_merge, "coalesce": _t_coalesce, "default": _t_coalesce,
    "if": _t_if, "is_type": _t_is_type,
}


def check_step(
    transform_block: Mapping[str, Any],
    gives: Mapping[str, Any],
    kind_at: Callable[[str, Path], Any],
    where: str,
    path: Path,
    known_names: FrozenSet[str] = frozenset(),
) -> None:
    """Statically parse and type-check every ``transform.sets`` expression against ``gives``."""
    sets = transform_block["sets"]
    for key, expr in sets.items():
        expr_path = (*path, "sets", key)
        if not FIELD_NAME.fullmatch(str(key)):
            raise TransformCompileError(f"{where}: invalid output name {key!r}", expr_path)
        node = parse_expression(expr, known_names)
        refs: List[str] = []
        _collect_refs(node, frozenset(), refs)
        env = _build_type_env(refs, kind_at, expr_path)
        inferred = _infer(node, env)
        wanted = gives[key]
        if not _compatible(wanted, inferred):
            raise TransformCompileError(
                f"{where}: {key} should be {kinds.said(wanted)}, and expression gives {kinds.said(inferred) if inferred not in (DYNAMIC, NULL_KIND) else inferred}",
                expr_path,
            )


def _build_type_env(refs: List[str], kind_at: Callable[[str, Path], Any], path: Path) -> Dict[str, Any]:
    env: Dict[str, Any] = {}
    for ref in refs:
        root, *rest = ref.split(".")
        if root not in env:
            try:
                env[root] = kind_at(root, path)
            except WrongType:
                env[root] = _build_step_struct(ref, rest, kind_at, path)
        elif rest and isinstance(env[root], Mapping) and kinds.LIST_OF not in env[root] and kinds.ONE_OF not in env[root]:
            _merge_ref_type(env[root], rest, ref, kind_at, path)
    return env


def _safe_leaf_kind(ref: str, kind_at: Callable[[str, Path], Any], path: Path) -> Any:
    """Resolve ``ref`` kind, stopping cleanly at any ``json`` ancestor so subfields infer as ``DYNAMIC``."""
    parts = ref.split(".")
    try:
        return kind_at(ref, path)
    except WrongType:
        for idx in range(len(parts) - 1, 0, -1):
            prefix = ".".join(parts[:idx])
            try:
                pk = kind_at(prefix, path)
            except WrongType:
                continue
            if pk == kinds.JSON:
                return DYNAMIC
            raise
        raise


def _build_step_struct(ref: str, rest: List[str], kind_at: Callable[[str, Path], Any], path: Path) -> Any:
    if not rest:
        return kind_at(ref, path)
    leaf = _safe_leaf_kind(ref, kind_at, path)
    nested: Any = leaf
    for part in reversed(rest):
        nested = {part: nested}
    return nested


def _merge_ref_type(target: Dict[str, Any], rest: List[str], ref: str, kind_at: Callable[[str, Path], Any], path: Path) -> None:
    cur: Dict[str, Any] = target
    for part in rest[:-1]:
        nxt = cur.get(part)
        if nxt == kinds.JSON or nxt == DYNAMIC:
            return
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[rest[-1]] = _safe_leaf_kind(ref, kind_at, path)


