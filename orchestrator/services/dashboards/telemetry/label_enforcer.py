"""PRD-308 §5.2 (D2): fail-closed tenant label enforcement for PromQL and LogQL feeds.

Every PromQL vector selector and LogQL stream selector is tokenized and rewritten so the
connection's locked tenant selector (``<label>="<v>"`` for one value, or regex-escaped
``<label>=~"^(v1|v2)$"`` for 2..20 values) is present on every data read.

Any attempt to override, negate, regex-match, drop, or relabel ``tenant_label`` — or any
forbidden function/modifier (``label_replace``, ``label_join``, ``absent``,
``absent_over_time``, ``info``, ``count_values`` targeting ``tenant_label``, ``@``,
comments, unbalanced delimiters, empty/zero-selector queries) — raises
``QueryScopeRefused`` before a single byte leaves the host.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
SAFE_TENANT_VAL_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")
PROMQL_DURATION_RE = re.compile(r"^(?:\d+(?:ms|[smhdwy]))+$")
MAX_TENANT_VALUES = 20

# Grammatical PromQL keyword classes (never blindly skipped when used as bare metric names).
PROMQL_AGGREGATORS = frozenset({
    "sum", "min", "max", "avg", "group", "stddev", "stdvar", "count", "count_values",
    "bottomk", "topk", "quantile", "limitk", "limit_ratio",
})
PROMQL_CLAUSE_MODIFIERS = frozenset({"by", "without", "on", "ignoring", "group_left", "group_right"})
PROMQL_BINOP_CLAUSE_MODIFIERS = frozenset({"on", "ignoring", "group_left", "group_right"})
PROMQL_ON_IGNORING = frozenset({"on", "ignoring"})
PROMQL_BINOP_KEYWORDS = frozenset({"and", "or", "unless", "atan2"})
PROMQL_SCALAR_CONSTS = frozenset({"inf", "nan"})
PROMQL_COMPARE_OPS = frozenset({"==", "!=", "<", "<=", ">", ">="})
PROMQL_BINARY_ONLY_OPS = frozenset({"*", "/", "%", "^", "==", "!=", "<", "<=", ">", ">="})
PROMQL_FORBIDDEN_FUNCS = frozenset({
    "label_replace", "label_join", "absent", "absent_over_time", "info",
})
MATCHER_OPS = ("=~", "!~", "!=", "=")
_GO_SIMPLE_ESCAPES = {
    "a": "\a", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v",
    "\\": "\\", '"': '"', "'": "'",
}
_GO_ESC_RE = re.compile(
    r"\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|([0-7]{3})|([abfnrtv\\\"']))"
)

ASTEnforcerHook = Callable[[str, str, str, Tuple[str, ...]], str]
_AST_HOOK: Optional[ASTEnforcerHook] = None


class QueryScopeRefused(ValueError):
    """Raised when a PromQL/LogQL query violates tenant scoping or syntax rules."""


@dataclass(frozen=True)
class Token:
    kind: str  # IDENT, NUMBER, STRING, OP, PUNCT, SPACE
    value: str
    pos: int


@dataclass
class _PromState:
    bracket_depth: int = 0
    prev_ended_operand: bool = False
    prev_was_selector: bool = False
    selectors: int = 0


def register_ast_hook(hook: Optional[ASTEnforcerHook]) -> None:
    """Register (or clear) an optional external AST enforcer hook (D2)."""
    global _AST_HOOK
    _AST_HOOK = hook


def validate_tenant_scope(label: str, values: Sequence[str]) -> Tuple[str, Tuple[str, ...]]:
    """Validate ``tenant_label`` and 1..20 ``tenant_values``; return normalized pair."""
    if not isinstance(label, str) or not LABEL_NAME_RE.match(label):
        raise QueryScopeRefused(f"Invalid tenant label name: {label!r}")
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise QueryScopeRefused("tenant_values must be a non-empty list of strings")
    cleaned: List[str] = []
    seen = set()
    for raw in values:
        if not isinstance(raw, str) or not SAFE_TENANT_VAL_RE.match(raw):
            raise QueryScopeRefused(f"Invalid tenant label value: {raw!r}")
        if raw not in seen:
            seen.add(raw)
            cleaned.append(raw)
    if not 1 <= len(cleaned) <= MAX_TENANT_VALUES:
        raise QueryScopeRefused(f"tenant_values must contain 1 to {MAX_TENANT_VALUES} entries")
    return label, tuple(cleaned)


def tenant_matcher_expr(label: str, values: Sequence[str]) -> str:
    """Return ``label="v"`` for 1 value or regex-escaped ``label=~"^(v1|v2)$"`` for N values."""
    clean_label, clean_values = validate_tenant_scope(label, values)
    if len(clean_values) == 1:
        return f'{clean_label}="{clean_values[0]}"'
    escaped = "|".join(re.escape(v) for v in clean_values)
    quoted = escaped.replace("\\", "\\\\")
    return f'{clean_label}=~"^({quoted})$"'


def _is_ascii_ident_start(ch: str) -> bool:
    return ch.isascii() and (ch.isalpha() or ch in "_:")


def _is_ascii_ident_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "_:")


def _scan_string(query: str, start: int) -> Tuple[str, int]:
    quote = query[start]
    i, n = start + 1, len(query)
    while i < n:
        ch = query[i]
        if quote != "`" and ch == "\\":
            i += 2
            continue
        if ch == quote:
            return query[start : i + 1], i + 1
        i += 1
    raise QueryScopeRefused("Unclosed string literal in query")


def _decode_go_escape(match: re.Match[str]) -> str:
    hex2, hex4, hex8, oct3, simple = match.groups()
    if simple is not None:
        return _GO_SIMPLE_ESCAPES[simple]
    if oct3 is not None:
        return chr(int(oct3, 8))
    code = int(hex2 or hex4 or hex8, 16)
    if code > 0x10FFFF:
        raise QueryScopeRefused("Invalid unicode escape sequence in string literal")
    return chr(code)


def _unescape_string(lit: str) -> str:
    """Decode Go-style string literal escapes (``\\xHH``, ``\\uHHHH``, ``\\UHHHHHHHH``, octal)."""
    if len(lit) < 2:
        return ""
    inner = lit[1:-1]
    if lit[0] == "`":
        return inner
    return _GO_ESC_RE.sub(_decode_go_escape, inner)


def _scan_while(query: str, start: int, pred: Callable[[str], bool]) -> Tuple[str, int]:
    j, n = start + 1, len(query)
    while j < n and pred(query[j]):
        j += 1
    return query[start:j], j


def _is_number_start(query: str, i: int) -> bool:
    ch = query[i]
    if not ch.isascii():
        return False
    return ch.isdigit() or (ch == "." and i + 1 < len(query) and query[i + 1].isdigit())


def _is_number_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "._")


def _next_token(query: str, i: int) -> Tuple[Token, int]:
    ch = query[i]
    if ch == "#":
        raise QueryScopeRefused("Comments are not permitted in scoped dashboard queries")
    if ch == "@":
        raise QueryScopeRefused("The '@' modifier is not permitted in scoped dashboard queries")
    if ch.isspace():
        text, nxt = _scan_while(query, i, str.isspace)
        return Token("SPACE", text, i), nxt
    if ch in ('"', "'", "`"):
        lit, nxt = _scan_string(query, i)
        return Token("STRING", lit, i), nxt
    if query[i : i + 2] in ("=~", "!~", "!=", "==", "<=", ">=", "|=", "|~"):
        return Token("OP", query[i : i + 2], i), i + 2
    if ch in "{}()[],|":
        return Token("PUNCT", ch, i), i + 1
    if ch in "+-*/%^<>=":
        return Token("OP", ch, i), i + 1
    if _is_number_start(query, i):
        text, nxt = _scan_while(query, i, _is_number_char)
        return Token("NUMBER", text, i), nxt
    if _is_ascii_ident_start(ch):
        text, nxt = _scan_while(query, i, _is_ascii_ident_char)
        return Token("IDENT", text, i), nxt
    raise QueryScopeRefused(f"Unsupported character {ch!r} at position {i}")


def _tokenize(query: str) -> List[Token]:
    tokens: List[Token] = []
    i, n = 0, len(query)
    while i < n:
        tok, i = _next_token(query, i)
        tokens.append(tok)
    return tokens


def _check_balanced(tokens: Sequence[Token]) -> None:
    pairs = {"(": ")", "{": "}", "[": "]"}
    closers = set(pairs.values())
    stack: List[str] = []
    for tok in tokens:
        if tok.kind != "PUNCT":
            continue
        if tok.value in pairs:
            stack.append(pairs[tok.value])
        elif tok.value in closers:
            if not stack or stack.pop() != tok.value:
                raise QueryScopeRefused(f"Unbalanced {tok.value!r} in query")
    if stack:
        raise QueryScopeRefused("Unclosed delimiter in query")


def _find_matching_delim(tokens: Sequence[Token], open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for idx in range(open_idx, len(tokens)):
        tok = tokens[idx]
        if tok.kind == "PUNCT" and tok.value == open_ch:
            depth += 1
        elif tok.kind == "PUNCT" and tok.value == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    raise QueryScopeRefused(f"Unclosed {open_ch!r} in query")


def _split_matchers(inner_tokens: Sequence[Token]) -> List[List[Token]]:
    parts: List[List[Token]] = []
    current: List[Token] = []
    for tok in inner_tokens:
        if tok.kind == "SPACE":
            continue
        if tok.kind == "PUNCT" and tok.value == ",":
            if current:
                parts.append(current)
                current = []
            continue
        current.append(tok)
    if current:
        parts.append(current)
    return parts


def _rewrite_selector_body(inner_tokens: Sequence[Token], tenant_label: str, matcher_expr: str) -> str:
    """Validate every label matcher inside ``{...}`` and inject ``matcher_expr``."""
    parts = _split_matchers(inner_tokens)
    kept: List[str] = []
    for part in parts:
        if len(part) != 3:
            raise QueryScopeRefused("Malformed label matcher inside selector")
        name_tok, op_tok, val_tok = part
        if name_tok.kind != "IDENT" or not LABEL_NAME_RE.match(name_tok.value):
            raise QueryScopeRefused(f"Invalid label name in selector: {name_tok.value!r}")
        if op_tok.kind != "OP" or op_tok.value not in MATCHER_OPS:
            raise QueryScopeRefused(f"Invalid matcher operator in selector: {op_tok.value!r}")
        if val_tok.kind != "STRING":
            raise QueryScopeRefused("Label matcher value must be a quoted string literal")
        if name_tok.value == tenant_label:
            raise QueryScopeRefused(
                f"Query may not specify or override protected tenant label {tenant_label!r}"
            )
        kept.append(f"{name_tok.value}{op_tok.value}{val_tok.value}")
    kept.append(matcher_expr)
    return ",".join(kept)


def _prev_sig_idx(tokens: Sequence[Token], idx: int) -> Optional[int]:
    for j in range(idx - 1, -1, -1):
        if tokens[j].kind != "SPACE":
            return j
    return None


def _prev_sig(tokens: Sequence[Token], idx: int) -> Optional[Token]:
    j = _prev_sig_idx(tokens, idx)
    return tokens[j] if j is not None else None


def _next_sig_idx(tokens: Sequence[Token], idx: int) -> Optional[int]:
    for j in range(idx, len(tokens)):
        if tokens[j].kind != "SPACE":
            return j
    return None


def _next_sig(tokens: Sequence[Token], idx: int) -> Optional[Token]:
    j = _next_sig_idx(tokens, idx)
    return tokens[j] if j is not None else None


def _clause_modifier_before(tokens: Sequence[Token], open_paren_idx: int) -> Optional[str]:
    before = _prev_sig(tokens, open_paren_idx)
    if before and before.kind == "IDENT" and before.value.lower() in PROMQL_CLAUSE_MODIFIERS:
        return before.value.lower()
    return None


def _paren_clause_owner(tokens: Sequence[Token], close_paren_idx: int) -> Optional[str]:
    """If ``tokens[close_paren_idx]`` is ``)`` closing a clause modifier, return that modifier name."""
    depth = 0
    for j in range(close_paren_idx, -1, -1):
        tok = tokens[j]
        if tok.kind != "PUNCT":
            continue
        if tok.value == ")":
            depth += 1
        elif tok.value == "(":
            depth -= 1
            if depth == 0:
                return _clause_modifier_before(tokens, j)
    return None


def _in_label_list_parens(tokens: Sequence[Token], idx: int) -> bool:
    """True when ``tokens[idx]`` is inside ``by (...)`` / ``without (...)`` / ``on (...)``."""
    depth = 0
    for j in range(idx - 1, -1, -1):
        tok = tokens[j]
        if tok.kind == "PUNCT" and tok.value == ")":
            depth += 1
        elif tok.kind == "PUNCT" and tok.value == "(":
            if depth == 0:
                before = _prev_sig(tokens, j)
                return bool(before and before.kind == "IDENT" and before.value.lower() in PROMQL_CLAUSE_MODIFIERS)
            depth -= 1
    return False


def _count_values_open_paren(tokens: Sequence[Token], idx: int) -> Optional[int]:
    """Locate ``(`` for ``count_values(...)`` or ``count_values by (...) (...)``."""
    nxt_idx = _next_sig_idx(tokens, idx + 1)
    if nxt_idx is None:
        return None
    nxt = tokens[nxt_idx]
    if nxt.kind == "PUNCT" and nxt.value == "(":
        return nxt_idx
    if nxt.kind == "IDENT" and nxt.value.lower() in ("by", "without"):
        mod_open = _next_sig_idx(tokens, nxt_idx + 1)
        if mod_open is not None and tokens[mod_open].kind == "PUNCT" and tokens[mod_open].value == "(":
            mod_close = _find_matching_delim(tokens, mod_open, "(", ")")
            call_open = _next_sig_idx(tokens, mod_close + 1)
            if call_open is not None and tokens[call_open].kind == "PUNCT" and tokens[call_open].value == "(":
                return call_open
    return None


def _check_forbidden_call(tokens: Sequence[Token], idx: int, tenant_label: str) -> None:
    """Reject forbidden functions and ``count_values [by/without (...)] ("<tenant_label>", ...)``."""
    tok = tokens[idx]
    lower = tok.value.lower()
    if lower in PROMQL_FORBIDDEN_FUNCS:
        nxt = _next_sig(tokens, idx + 1)
        if nxt and nxt.kind == "PUNCT" and nxt.value == "(":
            raise QueryScopeRefused(f"Function {tok.value!r} is forbidden in tenant-scoped queries")
        return
    if lower != "count_values":
        return
    open_paren = _count_values_open_paren(tokens, idx)
    if open_paren is None:
        return
    arg_idx = _next_sig_idx(tokens, open_paren + 1)
    if arg_idx is None or tokens[arg_idx].kind != "STRING":
        raise QueryScopeRefused("count_values must specify a string label name")
    if _unescape_string(tokens[arg_idx].value) == tenant_label:
        raise QueryScopeRefused(f"count_values may not overwrite protected tenant label {tenant_label!r}")


def _can_follow_binop_or_bool(nxt: Optional[Token]) -> bool:
    if nxt is None:
        return False
    if nxt.kind == "PUNCT" and nxt.value in (")", "]", ","):
        return False
    if nxt.kind == "OP" and nxt.value in PROMQL_BINARY_ONLY_OPS:
        return False
    return not (nxt.kind == "IDENT" and nxt.value.lower() in PROMQL_BINOP_KEYWORDS)


def _is_offset_keyword(tokens: Sequence[Token], idx: int, state: _PromState) -> bool:
    if not state.prev_was_selector:
        return False
    nxt_idx = _next_sig_idx(tokens, idx + 1)
    if nxt_idx is None:
        return False
    if tokens[nxt_idx].kind == "OP" and tokens[nxt_idx].value == "-":
        nxt_idx = _next_sig_idx(tokens, nxt_idx + 1)
        if nxt_idx is None:
            return False
    dur_tok = tokens[nxt_idx]
    return dur_tok.kind == "NUMBER" and bool(PROMQL_DURATION_RE.match(dur_tok.value))


def _is_clause_modifier_keyword(tokens: Sequence[Token], idx: int, lower: str) -> bool:
    nxt = _next_sig(tokens, idx + 1)
    if nxt and nxt.kind == "PUNCT" and nxt.value == "(":
        return True
    if lower not in ("group_left", "group_right"):
        return False
    prev_idx = _prev_sig_idx(tokens, idx)
    if prev_idx is None or tokens[prev_idx].kind != "PUNCT" or tokens[prev_idx].value != ")":
        return False
    return _paren_clause_owner(tokens, prev_idx) in PROMQL_ON_IGNORING


def _is_grammatical_promql_keyword(tokens: Sequence[Token], idx: int, lower: str, state: _PromState) -> bool:
    """True ONLY when ``lower`` appears in a genuine PromQL keyword/operator slot."""
    prev = _prev_sig(tokens, idx)
    nxt = _next_sig(tokens, idx + 1)
    if lower in PROMQL_AGGREGATORS:
        return bool(nxt and (
            (nxt.kind == "PUNCT" and nxt.value == "(")
            or (nxt.kind == "IDENT" and nxt.value.lower() in ("by", "without"))
        ))
    if lower in PROMQL_CLAUSE_MODIFIERS:
        return _is_clause_modifier_keyword(tokens, idx, lower)
    if lower in PROMQL_BINOP_KEYWORDS:
        return state.prev_ended_operand and _can_follow_binop_or_bool(nxt)
    if lower == "offset":
        return _is_offset_keyword(tokens, idx, state)
    if lower == "bool":
        return bool(prev and prev.kind == "OP" and prev.value in PROMQL_COMPARE_OPS) and _can_follow_binop_or_bool(nxt)
    if lower in PROMQL_SCALAR_CONSTS:
        return not bool(nxt and nxt.kind == "PUNCT" and nxt.value in ("{", "["))
    return False


def _rewrite_promql_ident(
    tokens: Sequence[Token], idx: int, tenant_label: str, matcher_expr: str, state: _PromState
) -> Tuple[str, bool]:
    """Return ``(emitted_text, was_rewritten_as_metric)``."""
    tok = tokens[idx]
    lower = tok.value.lower()
    _check_forbidden_call(tokens, idx, tenant_label)
    nxt = _next_sig(tokens, idx + 1)
    is_func = bool(nxt and nxt.kind == "PUNCT" and nxt.value == "(")
    is_brace = bool(nxt and nxt.kind == "PUNCT" and nxt.value == "{")
    if is_func or is_brace or _in_label_list_parens(tokens, idx) or _is_grammatical_promql_keyword(tokens, idx, lower, state):
        return tok.value, False
    if METRIC_NAME_RE.match(tok.value):
        return f"{tok.value}{{{matcher_expr}}}", True
    raise QueryScopeRefused(f"Unrecognized PromQL identifier: {tok.value!r}")


def _update_prom_state_for_token(tokens: Sequence[Token], idx: int, tok: Token, state: _PromState) -> None:
    if tok.kind == "SPACE":
        return
    if tok.kind in ("NUMBER", "STRING"):
        state.prev_ended_operand, state.prev_was_selector = True, False
    elif tok.kind == "PUNCT" and tok.value == ")":
        is_binop_clause = _paren_clause_owner(tokens, idx) in PROMQL_BINOP_CLAUSE_MODIFIERS
        state.prev_ended_operand = not is_binop_clause
        state.prev_was_selector = False
    else:
        state.prev_ended_operand, state.prev_was_selector = False, False


def _step_promql_token(
    tokens: Sequence[Token], i: int, state: _PromState, label: str, matcher_expr: str
) -> Tuple[str, int]:
    tok = tokens[i]
    if tok.kind == "PUNCT" and tok.value == "[":
        state.bracket_depth += 1
        return tok.value, i + 1
    if tok.kind == "PUNCT" and tok.value == "]":
        state.bracket_depth = max(0, state.bracket_depth - 1)
        if state.bracket_depth == 0:
            state.prev_ended_operand, state.prev_was_selector = True, True
        return tok.value, i + 1
    if state.bracket_depth > 0:
        return tok.value, i + 1
    if tok.kind == "PUNCT" and tok.value == "{":
        close_idx = _find_matching_delim(tokens, i, "{", "}")
        rewritten = "{" + _rewrite_selector_body(tokens[i + 1 : close_idx], label, matcher_expr) + "}"
        state.selectors += 1
        state.prev_ended_operand, state.prev_was_selector = True, True
        return rewritten, close_idx + 1
    if tok.kind == "IDENT":
        text, is_metric = _rewrite_promql_ident(tokens, i, label, matcher_expr, state)
        if is_metric:
            state.selectors += 1
            state.prev_ended_operand, state.prev_was_selector = True, True
        else:
            is_scalar = tok.value.lower() in PROMQL_SCALAR_CONSTS
            state.prev_ended_operand, state.prev_was_selector = is_scalar, False
        return text, i + 1
    _update_prom_state_for_token(tokens, i, tok, state)
    return tok.value, i + 1


def enforce_promql_tenant(query: str, tenant_label: str, tenant_values: Sequence[str]) -> str:
    """Parse PromQL and enforce the workspace's tenant matcher on every vector selector."""
    label, values = validate_tenant_scope(tenant_label, tenant_values)
    cleaned = (query or "").strip()
    if not cleaned:
        raise QueryScopeRefused("PromQL query must not be empty")
    if _AST_HOOK is not None:
        return _AST_HOOK("prometheus", cleaned, label, values)
    tokens = _tokenize(cleaned)
    _check_balanced(tokens)
    matcher_expr = tenant_matcher_expr(label, values)

    out: List[str] = []
    state = _PromState()
    i, n = 0, len(tokens)
    while i < n:
        text, i = _step_promql_token(tokens, i, state, label, matcher_expr)
        out.append(text)
    if state.selectors == 0:
        raise QueryScopeRefused("PromQL query must select at least one metric series")
    return "".join(out)


def _is_stage_boundary(tok: Token, depth: int) -> bool:
    if depth != 0:
        return False
    if tok.kind == "PUNCT" and tok.value in ("|", ")", "]", "["):
        return True
    return tok.kind == "OP" and tok.value in ("|=", "|~")


def _pipeline_stages(sig: Sequence[Token]) -> List[List[Token]]:
    """Return bounded token slices following each ``|`` pipeline separator."""
    stages: List[List[Token]] = []
    i, n = 0, len(sig)
    while i < n:
        if not (sig[i].kind == "PUNCT" and sig[i].value == "|"):
            i += 1
            continue
        stage: List[Token] = []
        depth, j = 0, i + 1
        while j < n:
            tok = sig[j]
            if _is_stage_boundary(tok, depth):
                break
            if tok.kind == "PUNCT" and tok.value == "(":
                depth += 1
            elif tok.kind == "PUNCT" and tok.value == ")":
                depth = max(0, depth - 1)
            stage.append(tok)
            j += 1
        if stage:
            stages.append(stage)
        i = j if j > i + 1 else i + 1
    return stages


def _stage_names_label(stage: Sequence[Token], tenant_label: str) -> bool:
    return any(tok.kind == "IDENT" and tok.value == tenant_label for tok in stage[1:])


def _keep_unconditionally_preserves(stage: Sequence[Token], tenant_label: str) -> bool:
    """True iff ``| keep ...`` lists bare ``tenant_label`` separated cleanly by commas."""
    for idx in range(1, len(stage)):
        tok = stage[idx]
        if tok.kind != "IDENT" or tok.value != tenant_label:
            continue
        prev_ok = idx == 1 or (stage[idx - 1].kind == "PUNCT" and stage[idx - 1].value == ",")
        next_ok = idx + 1 == len(stage) or (stage[idx + 1].kind == "PUNCT" and stage[idx + 1].value == ",")
        if prev_ok and next_ok:
            return True
    return False


def _check_regex_or_pattern_stage(name: str, stage: Sequence[Token], tenant_label: str) -> None:
    needles_re = (f"(?P<{tenant_label}>", f"(?<{tenant_label}>")
    needle_pat = f"<{tenant_label}>"
    for tok in stage[1:]:
        if tok.kind != "STRING":
            continue
        raw = _unescape_string(tok.value)
        if (name == "regexp" and any(n in raw for n in needles_re)) or (name == "pattern" and needle_pat in raw):
            raise QueryScopeRefused(f"LogQL {name} may not capture protected tenant label {tenant_label!r}")


def _check_logql_stage(stage: Sequence[Token], tenant_label: str) -> None:
    if stage[0].kind != "IDENT":
        return
    name = stage[0].value.lower()
    if name == "unpack":
        raise QueryScopeRefused("LogQL 'unpack' is forbidden in tenant-scoped queries")
    if name == "label_format" and _stage_names_label(stage, tenant_label):
        raise QueryScopeRefused(f"LogQL label_format may not modify tenant label {tenant_label!r}")
    if name == "drop" and _stage_names_label(stage, tenant_label):
        raise QueryScopeRefused(f"LogQL drop may not remove tenant label {tenant_label!r}")
    if name == "keep" and not _keep_unconditionally_preserves(stage, tenant_label):
        raise QueryScopeRefused(f"LogQL keep must unconditionally preserve tenant label {tenant_label!r}")
    if name in ("json", "logfmt") and _stage_names_label(stage, tenant_label):
        raise QueryScopeRefused(f"LogQL {name} may not overwrite tenant label {tenant_label!r}")
    if name in ("regexp", "pattern"):
        _check_regex_or_pattern_stage(name, stage, tenant_label)


def _check_logql_pipeline(tokens: Sequence[Token], tenant_label: str) -> None:
    for idx, tok in enumerate(tokens):
        if tok.kind == "IDENT":
            _check_forbidden_call(tokens, idx, tenant_label)
    sig = [t for t in tokens if t.kind != "SPACE"]
    for stage in _pipeline_stages(sig):
        _check_logql_stage(stage, tenant_label)


def _step_logql_token(
    tokens: Sequence[Token], i: int, bracket_depth: int, label: str, matcher_expr: str
) -> Tuple[str, int, int, int]:
    tok = tokens[i]
    if tok.kind == "PUNCT" and tok.value == "[":
        return tok.value, i + 1, bracket_depth + 1, 0
    if tok.kind == "PUNCT" and tok.value == "]":
        return tok.value, i + 1, max(0, bracket_depth - 1), 0
    if bracket_depth > 0:
        return tok.value, i + 1, bracket_depth, 0
    if tok.kind == "PUNCT" and tok.value == "{":
        close_idx = _find_matching_delim(tokens, i, "{", "}")
        rewritten = "{" + _rewrite_selector_body(tokens[i + 1 : close_idx], label, matcher_expr) + "}"
        return rewritten, close_idx + 1, bracket_depth, 1
    return tok.value, i + 1, bracket_depth, 0


def enforce_logql_tenant(query: str, tenant_label: str, tenant_values: Sequence[str]) -> str:
    """Parse LogQL and enforce the workspace's tenant matcher on every stream selector."""
    label, values = validate_tenant_scope(tenant_label, tenant_values)
    cleaned = (query or "").strip()
    if not cleaned:
        raise QueryScopeRefused("LogQL query must not be empty")
    if _AST_HOOK is not None:
        return _AST_HOOK("loki", cleaned, label, values)
    tokens = _tokenize(cleaned)
    _check_balanced(tokens)
    _check_logql_pipeline(tokens, label)
    matcher_expr = tenant_matcher_expr(label, values)

    out: List[str] = []
    i, n, selector_count, bracket_depth = 0, len(tokens), 0, 0
    while i < n:
        text, i, bracket_depth, added = _step_logql_token(tokens, i, bracket_depth, label, matcher_expr)
        out.append(text)
        selector_count += added
    if selector_count == 0:
        raise QueryScopeRefused("LogQL query must contain at least one stream selector")
    return "".join(out)


def enforce_query_tenant(engine: str, query: str, tenant_label: str, tenant_values: Sequence[str]) -> str:
    """Dispatch tenant label enforcement by telemetry engine."""
    if engine == "prometheus":
        return enforce_promql_tenant(query, tenant_label, tenant_values)
    if engine == "loki":
        return enforce_logql_tenant(query, tenant_label, tenant_values)
    raise QueryScopeRefused(f"Unsupported telemetry engine: {engine!r}")


__all__ = [
    "ASTEnforcerHook", "LABEL_NAME_RE", "MAX_TENANT_VALUES", "SAFE_TENANT_VAL_RE",
    "QueryScopeRefused", "enforce_logql_tenant", "enforce_promql_tenant", "enforce_query_tenant",
    "register_ast_hook", "tenant_matcher_expr", "validate_tenant_scope",
]
