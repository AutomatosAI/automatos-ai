"""Pure-stdlib deterministic ``transform`` parser, static type inferrer, and bounded evaluator.

Never uses ``eval``, ``exec``, ``compile``, or ``getattr``. Every path lookup checks
``Mapping`` keys only and rejects segments starting with ``_``. Hard DoS limits apply
at compile time and on every intermediate and final evaluator operation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, FrozenSet, Iterator, List, Mapping, Optional, Tuple

from services.workflow_engine.format.errors import Fault, Path

MAX_SOURCE_CHARS = 2_048
MAX_AST_NODES = 256
MAX_AST_DEPTH = 16
MAX_JSON_DEPTH = 24
MAX_STRING_BYTES = 64 * 1024
MAX_LIST_ITEMS = 1_000
MAX_OBJECT_KEYS = 1_000
MAX_EVAL_OPS = 10_000
MAX_OUTPUT_BYTES = 256 * 1024
MIN_FORMAT_DECIMALS = 0
MAX_FORMAT_DECIMALS = 20

# Sentinel representing a value unpacked from untyped `json` (checked at runtime via `kinds.fit`).
DYNAMIC: Any = "__dynamic_json__"
NULL_KIND: Any = "__null__"
VALID_IS_TYPES = frozenset({"text", "number", "yes/no", "time", "list", "object", "null"})


class TransformCompileError(Fault):
    """Compile-time syntax, safety, or static type error inside ``transform.sets``."""


class TransformError(RuntimeError):
    """Runtime DoS, arithmetic, coercion, or lookup error inside ``transform.sets``."""


# --- Lexer ---------------------------------------------------------------------------------------------------------------

_KEYWORDS = frozenset({"true", "false", "null", "and", "or", "not"})
_TWO_CHAR_OPS = frozenset({"==", "!=", "<=", ">=", "=>"})
_ONE_CHAR_OPS = frozenset("+-*/%<>=(),[]{}:.")


@dataclass(frozen=True)
class _Tok:
    kind: str  # NUM, STR, IDENT, KW, OP, EOF
    val: Any
    pos: int


def _next_token(src: str, i: int, known_names: FrozenSet[str]) -> Tuple[_Tok, int]:
    ch = src[i]
    if ch in ("'", '"'):
        return _read_string(src, i)
    if ch.isdigit():
        return _read_number(src, i)
    if ch.isalpha() or ch == "_":
        return _read_ident(src, i, known_names)
    if src[i:i + 2] in _TWO_CHAR_OPS:
        return _Tok("OP", src[i:i + 2], i), i + 2
    if ch in _ONE_CHAR_OPS:
        return _Tok("OP", ch, i), i + 1
    raise TransformCompileError(f"unexpected character {ch!r} at position {i}")


def _tokenize(src: str, known_names: FrozenSet[str] = frozenset()) -> List[_Tok]:
    if not isinstance(src, str) or not src.strip():
        raise TransformCompileError("transform expression must be non-empty text")
    if len(src) > MAX_SOURCE_CHARS:
        raise TransformCompileError(f"transform expression exceeds {MAX_SOURCE_CHARS} characters")
    out: List[_Tok] = []
    i, n = 0, len(src)
    while i < n:
        if src[i].isspace():
            i += 1
            continue
        tok, i = _next_token(src, i, known_names)
        out.append(tok)
    out.append(_Tok("EOF", None, n))
    return out


_STR_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "'": "'", '"': '"'}


def _read_string(src: str, start: int) -> Tuple[_Tok, int]:
    quote, i, n = src[start], start + 1, len(src)
    chars: List[str] = []
    while i < n:
        ch = src[i]
        if ch == quote:
            return _Tok("STR", "".join(chars), start), i + 1
        if ch == "\\":
            i += 1
            if i >= n or src[i] not in _STR_ESCAPES:
                raise TransformCompileError(f"invalid escape sequence at position {i - 1}")
            chars.append(_STR_ESCAPES[src[i]])
        else:
            chars.append(ch)
        i += 1
    raise TransformCompileError(f"unterminated string at position {start}")


def _read_number(src: str, start: int) -> Tuple[_Tok, int]:
    i, n, is_float = start, len(src), False
    while i < n and src[i].isdigit():
        i += 1
    if i < n and src[i] == "." and i + 1 < n and src[i + 1].isdigit():
        is_float = True
        i += 1
        while i < n and src[i].isdigit():
            i += 1
    if i < n and src[i] in ("e", "E"):
        is_float = True
        i += 1
        if i < n and src[i] in ("+", "-"):
            i += 1
        exp_start = i
        while i < n and src[i].isdigit():
            i += 1
        if i == exp_start:
            raise TransformCompileError(f"invalid exponent at position {start}")
    raw = src[start:i]
    try:
        val: int | float = float(raw) if is_float else int(raw)
        finite = math.isfinite(val)
    except (ValueError, OverflowError) as err:
        raise TransformCompileError(f"number out of range {raw[:32]!r}") from err
    if not finite:
        raise TransformCompileError(f"non-finite number {raw[:32]!r}")
    return _Tok("NUM", val, start), i


def _read_ident(src: str, start: int, known_names: FrozenSet[str]) -> Tuple[_Tok, int]:
    n = len(src)
    if known_names:
        best = _match_known_hyphenated(src, start, known_names)
        if best is not None:
            return _Tok("IDENT", best, start), start + len(best)
    i = start
    while i < n and (src[i].isalnum() or src[i] == "_"):
        i += 1
    word = src[start:i]
    return _Tok("KW" if word in _KEYWORDS else "IDENT", word, start), i


def _match_known_hyphenated(src: str, start: int, known_names: FrozenSet[str]) -> Optional[str]:
    candidates = [name for name in known_names if "-" in name and src.startswith(name, start)]
    candidates.sort(key=len, reverse=True)
    for name in candidates:
        end = start + len(name)
        if end == len(src) or not (src[end].isalnum() or src[end] in ("_", "-")):
            return name
    return None


# --- AST -----------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Lit:
    value: Any


@dataclass(frozen=True)
class _Var:
    name: str


@dataclass(frozen=True)
class _Attr:
    base: Any
    field: str


@dataclass(frozen=True)
class _Index:
    base: Any
    idx: Any


@dataclass(frozen=True)
class _Unary:
    op: str
    expr: Any


@dataclass(frozen=True)
class _Bin:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class _List:
    items: Tuple[Any, ...]


@dataclass(frozen=True)
class _Obj:
    pairs: Tuple[Tuple[str, Any], ...]


@dataclass(frozen=True)
class _Lambda:
    param: str
    body: Any


@dataclass(frozen=True)
class _Call:
    name: str
    args: Tuple[Any, ...]


# --- Parser --------------------------------------------------------------------------------------------------------------

class _Parser:
    def __init__(self, tokens: List[_Tok]) -> None:
        self.toks = tokens
        self.pos = 0
        self.nodes = 0

    def _bump(self) -> None:
        self.nodes += 1
        if self.nodes > MAX_AST_NODES:
            raise TransformCompileError(f"transform expression exceeds {MAX_AST_NODES} AST nodes")

    def _depth(self, depth: int) -> None:
        if depth > MAX_AST_DEPTH:
            raise TransformCompileError(f"transform expression exceeds nesting depth {MAX_AST_DEPTH}")

    def _peek(self, offset: int = 0) -> _Tok:
        idx = self.pos + offset
        return self.toks[idx] if idx < len(self.toks) else self.toks[-1]

    def _take(self) -> _Tok:
        tok = self._peek()
        self.pos += 1
        return tok

    def _expect_op(self, op: str) -> None:
        tok = self._take()
        if tok.kind != "OP" or tok.val != op:
            raise TransformCompileError(f"expected {op!r}, got {tok.val!r} at position {tok.pos}")

    def parse(self) -> Any:
        node = self._or(0)
        if self._peek().kind != "EOF":
            tok = self._peek()
            raise TransformCompileError(f"unexpected {tok.val!r} at position {tok.pos}")
        return node

    def _or(self, depth: int) -> Any:
        self._depth(depth)
        left = self._and(depth)
        while self._peek().kind == "KW" and self._peek().val == "or":
            self._take()
            self._bump()
            left = _Bin("or", left, self._and(depth + 1))
        return left

    def _and(self, depth: int) -> Any:
        left = self._not(depth)
        while self._peek().kind == "KW" and self._peek().val == "and":
            self._take()
            self._bump()
            left = _Bin("and", left, self._not(depth + 1))
        return left

    def _not(self, depth: int) -> Any:
        self._depth(depth)
        if self._peek().kind == "KW" and self._peek().val == "not":
            self._take()
            self._bump()
            return _Unary("not", self._not(depth + 1))
        return self._cmp(depth)

    def _cmp(self, depth: int) -> Any:
        left = self._add(depth)
        tok = self._peek()
        if tok.kind == "OP" and tok.val in ("==", "!=", "<", "<=", ">", ">="):
            self._take()
            self._bump()
            return _Bin(tok.val, left, self._add(depth + 1))
        return left

    def _add(self, depth: int) -> Any:
        left = self._mul(depth)
        while self._peek().kind == "OP" and self._peek().val in ("+", "-"):
            op = self._take().val
            self._bump()
            left = _Bin(op, left, self._mul(depth + 1))
        return left

    def _mul(self, depth: int) -> Any:
        left = self._unary(depth)
        while self._peek().kind == "OP" and self._peek().val in ("*", "/", "%"):
            op = self._take().val
            self._bump()
            left = _Bin(op, left, self._unary(depth + 1))
        return left

    def _unary(self, depth: int) -> Any:
        self._depth(depth)
        if self._peek().kind == "OP" and self._peek().val == "-":
            self._take()
            self._bump()
            return _Unary("-", self._unary(depth + 1))
        return self._postfix(depth)

    def _postfix(self, depth: int) -> Any:
        node = self._primary(depth)
        while True:
            tok = self._peek()
            if tok.kind == "OP" and tok.val == ".":
                self._take()
                name = self._take()
                if name.kind not in ("IDENT", "KW"):
                    raise TransformCompileError(f"expected field name after '.', got {name.val!r}")
                if str(name.val).startswith("_"):
                    raise TransformCompileError(f"field {name.val!r} starting with '_' is forbidden")
                self._bump()
                node = _Attr(node, str(name.val))
            elif tok.kind == "OP" and tok.val == "[":
                self._take()
                idx_node = self._or(depth + 1)
                self._expect_op("]")
                self._bump()
                node = _Index(node, idx_node)
            else:
                return node

    def _primary(self, depth: int) -> Any:
        self._depth(depth)
        tok = self._peek()
        if tok.kind == "NUM" or tok.kind == "STR":
            self._bump()
            return _Lit(self._take().val)
        if tok.kind == "KW" and tok.val in ("true", "false", "null"):
            self._bump()
            val = {"true": True, "false": False, "null": None}[self._take().val]
            return _Lit(val)
        if tok.kind == "OP" and tok.val == "(":
            self._take()
            inner = self._or(depth + 1)
            self._expect_op(")")
            return inner
        if tok.kind == "OP" and tok.val == "[":
            return self._list_lit(depth + 1)
        if tok.kind == "OP" and tok.val == "{":
            return self._obj_lit(depth + 1)
        if tok.kind == "IDENT":
            return self._ident_or_call(depth)
        raise TransformCompileError(f"unexpected {tok.val!r} at position {tok.pos}")

    def _ident_or_call(self, depth: int) -> Any:
        name = self._take().val
        if name.startswith("_"):
            raise TransformCompileError(f"identifier {name!r} starting with '_' is forbidden")
        if self._peek().kind == "OP" and self._peek().val == "(":
            self._take()
            args = self._call_args(depth + 1)
            self._bump()
            return _Call(name, tuple(args))
        self._bump()
        return _Var(name)

    def _call_args(self, depth: int) -> List[Any]:
        args: List[Any] = []
        if self._peek().kind == "OP" and self._peek().val == ")":
            self._take()
            return args
        while True:
            args.append(self._call_arg(depth))
            if self._peek().kind == "OP" and self._peek().val == ",":
                self._take()
                continue
            self._expect_op(")")
            return args

    def _call_arg(self, depth: int) -> Any:
        if (
            self._peek().kind == "IDENT"
            and self._peek(1).kind == "OP"
            and self._peek(1).val == "=>"
        ):
            param = self._take().val
            if param.startswith("_"):
                raise TransformCompileError(f"parameter {param!r} starting with '_' is forbidden")
            self._take()
            self._bump()
            return _Lambda(param, self._or(depth + 1))
        return self._or(depth)

    def _list_lit(self, depth: int) -> _List:
        self._take()
        items: List[Any] = []
        if not (self._peek().kind == "OP" and self._peek().val == "]"):
            while True:
                items.append(self._or(depth))
                if len(items) > MAX_LIST_ITEMS:
                    raise TransformCompileError(f"list literal exceeds {MAX_LIST_ITEMS} items")
                if self._peek().kind == "OP" and self._peek().val == ",":
                    self._take()
                    continue
                break
        self._expect_op("]")
        self._bump()
        return _List(tuple(items))

    def _obj_lit(self, depth: int) -> _Obj:
        self._take()
        pairs: List[Tuple[str, Any]] = []
        if not (self._peek().kind == "OP" and self._peek().val == "}"):
            while True:
                key_tok = self._take()
                if key_tok.kind not in ("STR", "IDENT", "KW"):
                    raise TransformCompileError(f"expected object key, got {key_tok.val!r}")
                key = str(key_tok.val)
                if key.startswith("_"):
                    raise TransformCompileError(f"object key {key!r} starting with '_' is forbidden")
                self._expect_op(":")
                pairs.append((key, self._or(depth)))
                if len(pairs) > MAX_OBJECT_KEYS:
                    raise TransformCompileError(f"object literal exceeds {MAX_OBJECT_KEYS} keys")
                if self._peek().kind == "OP" and self._peek().val == ",":
                    self._take()
                    continue
                break
        self._expect_op("}")
        self._bump()
        return _Obj(tuple(pairs))


# --- References extraction -----------------------------------------------------------------------------------------------

def _child_nodes(node: Any) -> Iterator[Any]:
    if isinstance(node, _Index):
        yield from (node.base, node.idx)
        return
    if isinstance(node, _Bin):
        yield from (node.left, node.right)
        return
    if isinstance(node, _Unary):
        yield node.expr
        return
    if isinstance(node, _List):
        yield from node.items
        return
    if isinstance(node, _Call):
        yield from node.args
        return
    if isinstance(node, _Obj):
        for _, val in node.pairs:
            yield val


def _collect_refs(node: Any, bound: FrozenSet[str], out: List[str]) -> None:
    if isinstance(node, _Var):
        if node.name not in bound:
            out.append(node.name)
        return
    if isinstance(node, _Attr):
        path = _static_path(node, bound)
        out.append(path) if path is not None else _collect_refs(node.base, bound, out)
        return
    if isinstance(node, _Lambda):
        _collect_refs(node.body, bound | {node.param}, out)
        return
    for child in _child_nodes(node):
        _collect_refs(child, bound, out)


def _static_path(node: Any, bound: FrozenSet[str]) -> Optional[str]:
    parts: List[str] = []
    cur = node
    while isinstance(cur, _Attr):
        parts.append(cur.field)
        cur = cur.base
    if isinstance(cur, _Var) and cur.name not in bound:
        parts.append(cur.name)
        return ".".join(reversed(parts))
    return None


def parse_expression(src: str, known_names: FrozenSet[str] = frozenset()) -> Any:
    """Parse ``src`` into a validated AST."""
    return _Parser(_tokenize(src, known_names)).parse()


def references(transform_block: Mapping[str, Any], known_names: FrozenSet[str] = frozenset()) -> Iterator[Tuple[Path, str]]:
    """Yield ``((sets, key), ref_path)`` for every external reference inside ``transform.sets``."""
    sets = transform_block.get("sets")
    if not isinstance(sets, Mapping):
        return
    for key, expr in sets.items():
        if not isinstance(expr, str):
            continue
        ast_node = parse_expression(expr, known_names)
        found: List[str] = []
        _collect_refs(ast_node, frozenset(), found)
        for ref in found:
            yield ("transform", "sets", key), ref

