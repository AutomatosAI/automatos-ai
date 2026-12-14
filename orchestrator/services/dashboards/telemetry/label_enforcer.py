"""Fail-closed tenant label enforcement for PromQL and LogQL dashboard feeds.

Every vector selector (PromQL) and stream selector (LogQL) is tokenized and
rewritten so the workspace's mandatory tenant matcher (`<label>="<value>"`) is
present on every data read. Any attempt to override, negate, regex-match, or
relabel the tenant label — or any malformed/unbalanced query — raises
`QueryScopeRefused` before a single byte is sent to Prometheus or Loki.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Sequence, Tuple

LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
SAFE_TENANT_VAL_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")

# PromQL functions/keywords that are NOT metric names even when followed by `(`.
PROMQL_KEYWORDS = frozenset({
    "and", "or", "unless", "by", "without", "on", "ignoring", "group_left", "group_right",
    "bool", "offset", "atan2", "inf", "nan",
    "sum", "min", "max", "avg", "group", "stddev", "stdvar", "count", "count_values",
    "bottomk", "topk", "quantile", "limitk", "limit_ratio",
})
PROMQL_FORBIDDEN_FUNCS = frozenset({"label_replace", "label_join"})
MATCHER_OPS = ("=~", "!~", "!=", "=")


class QueryScopeRefused(ValueError):
    """Raised when a PromQL/LogQL query violates tenant scoping or syntax rules."""


@dataclass(frozen=True)
class Token:
    kind: str  # IDENT, NUMBER, STRING, OP, PUNCT, SPACE
    value: str
    pos: int


def _validate_tenant_pair(label: str, value: str) -> Tuple[str, str]:
    if not LABEL_NAME_RE.match(label):
        raise QueryScopeRefused(f"Invalid tenant label name: {label!r}")
    if not SAFE_TENANT_VAL_RE.match(value):
        raise QueryScopeRefused(f"Invalid tenant label value: {value!r}")
    return label, value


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
    """Tokenize PromQL/LogQL into strings, identifiers, numbers, ops, and punct."""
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


def _sig_tokens(tokens: Sequence[Token]) -> List[Tuple[int, Token]]:
    return [(idx, tok) for idx, tok in enumerate(tokens) if tok.kind != "SPACE"]


def _unescape_string(lit: str) -> str:
    quote = lit[0]
    inner = lit[1:-1]
    if quote == "`":
        return inner
    return re.sub(r"\\(.)", r"\1", inner)


def _rewrite_selector_body(inner_tokens: Sequence[Token], tenant_label: str, tenant_value: str) -> str:
    """Validate label matchers inside `{...}` and return rewritten matcher body with tenant enforced."""
    sig = [t for t in inner_tokens if t.kind != "SPACE"]
    if not sig:
        return f'{tenant_label}="{tenant_value}"'
    groups: List[List[Token]] = [[]]
    for tok in sig:
        if tok.kind == "PUNCT" and tok.value == ",":
            groups.append([])
        else:
            groups[-1].append(tok)
    kept: List[str] = []
    for grp in groups:
        if not grp:
            continue
        if len(grp) != 3 or grp[0].kind != "IDENT" or grp[1].value not in MATCHER_OPS or grp[2].kind != "STRING":
            raise QueryScopeRefused("Malformed label matcher inside selector")
        lbl, op, raw_val = grp[0].value, grp[1].value, grp[2].value
        if lbl == tenant_label:
            if op != "=" or _unescape_string(raw_val) != tenant_value:
                raise QueryScopeRefused(f"Query attempted to override tenant label {tenant_label!r}")
            continue
        kept.append(f"{lbl}{op}{raw_val}")
    kept.append(f'{tenant_label}="{tenant_value}"')
    return ", ".join(kept)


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
    raise QueryScopeRefused("Unclosed '{' in selector")


def _next_sig(tokens: Sequence[Token], start: int) -> Token | None:
    for idx in range(start, len(tokens)):
        if tokens[idx].kind != "SPACE":
            return tokens[idx]
    return None


def _prev_sig(tokens: Sequence[Token], start: int) -> Token | None:
    for idx in range(start, -1, -1):
        if tokens[idx].kind != "SPACE":
            return tokens[idx]
    return None


def _in_label_list_parens(tokens: Sequence[Token], idx: int) -> bool:
    """True when `idx` sits inside `by(...)`, `without(...)`, `on(...)`, `ignoring(...)`, `group_left(...)`."""
    depth = 0
    for j in range(idx - 1, -1, -1):
        tok = tokens[j]
        if tok.kind == "PUNCT" and tok.value == ")":
            depth += 1
        elif tok.kind == "PUNCT" and tok.value == "(":
            if depth == 0:
                prev = _prev_sig(tokens, j - 1)
                return bool(
                    prev and prev.kind == "IDENT" and prev.value.lower() in {
                        "by", "without", "on", "ignoring", "group_left", "group_right",
                    }
                )
            depth -= 1
    return False


def _rewrite_promql_ident(tokens: Sequence[Token], idx: int, label: str, value: str) -> Tuple[str, int]:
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
        return f'{tok.value}{{{label}="{value}"}}', 1
    return tok.value, 0


def _step_promql_token(
    tokens: Sequence[Token], i: int, bracket_depth: int, label: str, value: str
) -> Tuple[str, int, int, int]:
    """Process one PromQL token; return `(emitted_text, next_index, new_bracket_depth, selectors_added)`."""
    tok = tokens[i]
    if tok.kind == "PUNCT" and tok.value == "[":
        return tok.value, i + 1, bracket_depth + 1, 0
    if tok.kind == "PUNCT" and tok.value == "]":
        return tok.value, i + 1, max(0, bracket_depth - 1), 0
    if bracket_depth > 0:
        return tok.value, i + 1, bracket_depth, 0
    if tok.kind == "PUNCT" and tok.value == "{":
        close_idx = _find_matching_brace(tokens, i)
        rewritten = "{" + _rewrite_selector_body(tokens[i + 1 : close_idx], label, value) + "}"
        return rewritten, close_idx + 1, bracket_depth, 1
    if tok.kind == "IDENT":
        text, added = _rewrite_promql_ident(tokens, i, label, value)
        return text, i + 1, bracket_depth, added
    return tok.value, i + 1, bracket_depth, 0


def enforce_promql_tenant(query: str, tenant_label: str, tenant_value: str) -> str:
    """Parse PromQL and enforce `<tenant_label>="<tenant_value>"` on every vector selector."""
    label, value = _validate_tenant_pair(tenant_label, tenant_value)
    cleaned = (query or "").strip()
    if not cleaned:
        raise QueryScopeRefused("PromQL query must not be empty")
    tokens = _tokenize(cleaned)
    _check_balanced(tokens)

    out: List[str] = []
    i, n, selector_count, bracket_depth = 0, len(tokens), 0, 0
    while i < n:
        text, i, bracket_depth, added = _step_promql_token(tokens, i, bracket_depth, label, value)
        out.append(text)
        selector_count += added
    if selector_count == 0:
        raise QueryScopeRefused("PromQL query must select at least one metric series")
    return "".join(out)


def _check_logql_label_format(tokens: Sequence[Token], tenant_label: str) -> None:
    sig = [t for t in tokens if t.kind != "SPACE"]
    for idx, tok in enumerate(sig):
        if tok.kind == "IDENT" and tok.value == "label_format":
            for look in sig[idx + 1 :]:
                if look.kind == "PUNCT" and look.value == "|":
                    break
                if look.kind == "IDENT" and look.value == tenant_label:
                    raise QueryScopeRefused(f"LogQL label_format may not modify tenant label {tenant_label!r}")


def enforce_logql_tenant(query: str, tenant_label: str, tenant_value: str) -> str:
    """Parse LogQL and enforce `<tenant_label>="<tenant_value>"` on every stream selector."""
    label, value = _validate_tenant_pair(tenant_label, tenant_value)
    cleaned = (query or "").strip()
    if not cleaned:
        raise QueryScopeRefused("LogQL query must not be empty")
    tokens = _tokenize(cleaned)
    _check_balanced(tokens)
    _check_logql_label_format(tokens, label)

    out: List[str] = []
    i, n = 0, len(tokens)
    selector_count = 0
    bracket_depth = 0
    while i < n:
        tok = tokens[i]
        if tok.kind == "PUNCT" and tok.value == "[":
            bracket_depth += 1
            out.append(tok.value)
            i += 1
            continue
        if tok.kind == "PUNCT" and tok.value == "]":
            bracket_depth = max(0, bracket_depth - 1)
            out.append(tok.value)
            i += 1
            continue
        if bracket_depth > 0:
            out.append(tok.value)
            i += 1
            continue
        if tok.kind == "PUNCT" and tok.value == "{":
            close_idx = _find_matching_brace(tokens, i)
            rewritten = _rewrite_selector_body(tokens[i + 1 : close_idx], label, value)
            out.append("{" + rewritten + "}")
            selector_count += 1
            i = close_idx + 1
            continue
        out.append(tok.value)
        i += 1
    if selector_count == 0:
        raise QueryScopeRefused("LogQL query must contain at least one stream selector")
    return "".join(out)
