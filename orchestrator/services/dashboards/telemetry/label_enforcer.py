"""PRD-308 §5.2 (D2): fail-closed tenant label enforcement for PromQL and LogQL feeds.

Every PromQL vector selector and LogQL stream selector is tokenized and rewritten so the
connection's locked tenant selector (``<label>="<v>"`` for one value, or regex-escaped
``<label>=~"^(v1|v2)$"`` for 2..20 values) is present on every data read.

Any attempt to override, negate, regex-match, drop, or relabel ``tenant_label`` — or any
forbidden function/modifier (``label_replace``, ``label_join``, ``absent``,
``absent_over_time``, ``@``, comments, unbalanced delimiters, empty/zero-selector queries) —
raises ``QueryScopeRefused`` before a single byte leaves the host.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
SAFE_TENANT_VAL_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")
MAX_TENANT_VALUES = 20

# PromQL keywords/aggregators that are NOT metric names.
PROMQL_KEYWORDS = frozenset({
    "and", "or", "unless", "by", "without", "on", "ignoring", "group_left", "group_right",
    "bool", "offset", "atan2", "inf", "nan",
    "sum", "min", "max", "avg", "group", "stddev", "stdvar", "count", "count_values",
    "bottomk", "topk", "quantile", "limitk", "limit_ratio",
})
PROMQL_FORBIDDEN_FUNCS = frozenset({
    "label_replace", "label_join", "absent", "absent_over_time",
})
LOGQL_LABEL_LIST_MODIFIERS = frozenset({"by", "without", "on", "ignoring", "group_left", "group_right"})
MATCHER_OPS = ("=~", "!~", "!=", "=")

ASTEnforcerHook = Callable[[str, str, str, Tuple[str, ...]], str]
_AST_HOOK: Optional[ASTEnforcerHook] = None


class QueryScopeRefused(ValueError):
    """Raised when a PromQL/LogQL query violates tenant scoping or syntax rules."""


@dataclass(frozen=True)
class Token:
    kind: str  # IDENT, NUMBER, STRING, OP, PUNCT, SPACE
    value: str
    pos: int


def register_ast_hook(hook: Optional[ASTEnforcerHook]) -> None:
    """Register (or clear) an optional Enterprise AST enforcer hook (D2)."""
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
    # Double-escape backslashes for PromQL/LogQL double-quoted string literal.
    quoted = escaped.replace("\\", "\\\\")
    return f'{clean_label}=~"^({quoted})$"'


def _scan_string(query: str, start: int) -> Tuple[str, int]:
    quote = query[start]
    i = start + 1
    n = len(query)
    while i < n:
        ch = query[i]
        if quote != "`" and ch == "\\":
            i += 2
            continue
        if ch == quote:
            return query[start : i + 1], i + 1
        i += 1
    raise QueryScopeRefused("Unclosed string literal in query")


def _next_token(query: str, i: int) -> Tuple[Token, int]:
    ch, n = query[i], len(query)
    if ch == "#":
        raise QueryScopeRefused("Comments are not permitted in scoped dashboard queries")
    if ch == "@":
        raise QueryScopeRefused("The '@' modifier is not permitted in scoped dashboard queries")
    if ch.isspace():
        j = i + 1
        while j < n and query[j].isspace():
            j += 1
        return Token("SPACE", query[i:j], i), j
    if ch in ('"', "'", "`"):
        lit, nxt = _scan_string(query, i)
        return Token("STRING", lit, i), nxt
    if query[i : i + 2] in ("=~", "!~", "!=", "==", "<=", ">=", "|=", "|~"):
        return Token("OP", query[i : i + 2], i), i + 2
    if ch in "{}()[],|":
        return Token("PUNCT", ch, i), i + 1
    if ch in "+-*/%^<>=":
        return Token("OP", ch, i), i + 1
    if ch.isdigit() or (ch == "." and i + 1 < n and query[i + 1].isdigit()):
        j = i + 1
        while j < n and (query[j].isalnum() or query[j] in "._"):
            j += 1
        return Token("NUMBER", query[i:j], i), j
    if ch.isalpha() or ch in "_:":
        j = i + 1
        while j < n and (query[j].isalnum() or query[j] in "_:"):
            j += 1
        return Token("IDENT", query[i:j], i), j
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


def _find_matching_brace(tokens: Sequence[Token], open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(tokens)):
        tok = tokens[idx]
        if tok.kind == "PUNCT" and tok.value == "{":
            depth += 1
        elif tok.kind == "PUNCT" and tok.value == "}":
            depth -= 1
            if depth == 0:
                return idx
    raise QueryScopeRefused("Unclosed '{' selector in query")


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


def _prev_sig(tokens: Sequence[Token], idx: int) -> Optional[Token]:
    for j in range(idx - 1, -1, -1):
        if tokens[j].kind != "SPACE":
            return tokens[j]
    return None


def _next_sig(tokens: Sequence[Token], idx: int) -> Optional[Token]:
    for j in range(idx, len(tokens)):
        if tokens[j].kind != "SPACE":
            return tokens[j]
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
                return bool(before and before.kind == "IDENT" and before.value.lower() in LOGQL_LABEL_LIST_MODIFIERS)
            depth -= 1
    return False


def _rewrite_promql_ident(tokens: Sequence[Token], idx: int, matcher_expr: str) -> Tuple[str, int]:
    tok = tokens[idx]
    lower = tok.value.lower()
    nxt = _next_sig(tokens, idx + 1)
    is_func = bool(nxt and nxt.kind == "PUNCT" and nxt.value == "(")
    if lower in PROMQL_FORBIDDEN_FUNCS and is_func:
        raise QueryScopeRefused(f"Function {tok.value!r} is forbidden in tenant-scoped PromQL")
    is_brace = bool(nxt and nxt.kind == "PUNCT" and nxt.value == "{")
    if is_func or is_brace or lower in PROMQL_KEYWORDS or _in_label_list_parens(tokens, idx):
        return tok.value, 0
    if METRIC_NAME_RE.match(tok.value):
        return f"{tok.value}{{{matcher_expr}}}", 1
    return tok.value, 0


def _step_promql_token(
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
        close_idx = _find_matching_brace(tokens, i)
        rewritten = "{" + _rewrite_selector_body(tokens[i + 1 : close_idx], label, matcher_expr) + "}"
        return rewritten, close_idx + 1, bracket_depth, 1
    if tok.kind == "IDENT":
        text, added = _rewrite_promql_ident(tokens, i, matcher_expr)
        return text, i + 1, bracket_depth, added
    return tok.value, i + 1, bracket_depth, 0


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
    i, n, selector_count, bracket_depth = 0, len(tokens), 0, 0
    while i < n:
        text, i, bracket_depth, added = _step_promql_token(tokens, i, bracket_depth, label, matcher_expr)
        out.append(text)
        selector_count += added
    if selector_count == 0:
        raise QueryScopeRefused("PromQL query must select at least one metric series")
    return "".join(out)


def _pipeline_stages(sig: Sequence[Token]) -> List[List[Token]]:
    """Return token slices following each ``|`` pipeline separator."""
    stages: List[List[Token]] = []
    i, n = 0, len(sig)
    while i < n:
        if sig[i].kind == "PUNCT" and sig[i].value == "|":
            stage: List[Token] = []
            j = i + 1
            while j < n and not (sig[j].kind == "PUNCT" and sig[j].value == "|"):
                stage.append(sig[j])
                j += 1
            if stage:
                stages.append(stage)
            i = j
            continue
        i += 1
    return stages


def _stage_assigns_label(stage: Sequence[Token], tenant_label: str) -> bool:
    for idx in range(1, len(stage) - 1):
        if stage[idx].kind == "IDENT" and stage[idx].value == tenant_label:
            if stage[idx + 1].kind == "OP" and stage[idx + 1].value == "=":
                return True
    return False


def _stage_names_label(stage: Sequence[Token], tenant_label: str) -> bool:
    return any(tok.kind == "IDENT" and tok.value == tenant_label for tok in stage[1:])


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
    if name == "keep" and not _stage_names_label(stage, tenant_label):
        raise QueryScopeRefused(f"LogQL keep must preserve tenant label {tenant_label!r}")
    if name in ("json", "logfmt") and _stage_assigns_label(stage, tenant_label):
        raise QueryScopeRefused(f"LogQL {name} may not overwrite tenant label {tenant_label!r}")


def _check_logql_pipeline(tokens: Sequence[Token], tenant_label: str) -> None:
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
        close_idx = _find_matching_brace(tokens, i)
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
