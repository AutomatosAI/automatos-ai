"""PRD-325 Wave 2 (`SEC-08`): Base-branch Test-Integrity Diff Gate.

Pure deterministic evaluator that inspects protected base-branch files via
``BaseRefFileProvider`` (never the PR head or sandbox workspace) and flags:
- Deleted, renamed-away, skipped, or focused tests (Python & JS/TS)
- Weakened, removed, or unreachable assertions, and swallowed exceptions
- Modifications to ``SEC-08`` protected harness/config paths
- Attempts to override canonical ``.automatos/app.yaml`` ``check:`` command

Missing ``base_sha``/``head_sha`` or parse/runtime errors fail closed to
``verdict="ERROR"``, ``passed=False``, ``escalates_to_sensitive=True``.
"""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import posixpath
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from services.pdlc.app_yaml import AppYamlError, parse_app_yaml
from services.pdlc.base_ref_files import BaseRefFileProvider

VERDICT_ALLOW = "ALLOW"
VERDICT_ESCALATE = "ESCALATE"
VERDICT_ERROR = "ERROR"

APP_YAML_PATH = ".automatos/app.yaml"

_PROTECTED_BASENAMES = frozenset({
    "conftest.py",
    "pytest.ini",
    "tox.ini",
    "setup.cfg",
    "pyproject.toml",
    "makefile",
    "gnumakefile",
    "package.json",
})
_PROTECTED_PREFIXES = (
    ".automatos/",
    ".claude/",
    "ops/",
    "flags/",
    "tests/fixtures/",
    "tests/mocks/",
)
_PROTECTED_SEGMENTS = ("/fixtures/", "/mocks/")
_TEST_DIR_SEGMENTS = frozenset({"tests", "test", "__tests__", "spec", "specs"})
_TEST_FILE_PATTERNS = (
    "test_*.py",
    "*_test.py",
    "*_test.go",
    "*.test.ts",
    "*.test.tsx",
    "*.test.js",
    "*.test.jsx",
    "*.test.mjs",
    "*.test.cjs",
    "*.spec.ts",
    "*.spec.tsx",
    "*.spec.js",
    "*.spec.jsx",
    "*.spec.mjs",
    "*.spec.cjs",
    "*.spec.py",
    "*.spec.rb",
    "*_spec.rb",
    "conftest.py",
)

_SKIP_LINE_RE = re.compile(
    r"(?:@\s*pytest\.mark\.(?:skip|skipif|xfail)\b|"
    r"\bpytest\.(?:skip|xfail)\s*\(|"
    r"@\s*unittest\.(?:skip|skipIf|skipUnless|expectedFailure)\b|"
    r"\bunittest\.(?:skip|skipIf|skipUnless)\s*\(|"
    r"\b(?:it|test|describe)\.skip\s*\(|"
    r"\b(?:xit|xdescribe|xtest)\s*\(|"
    r"\btest\.todo\s*\(|"
    r"\bpytestmark\s*=.*(?:skip|xfail))"
)
_FOCUS_LINE_RE = re.compile(r"\b(?:it|test|describe)\.only\s*\(|\b(?:fit|fdescribe)\s*\(")
_TRIVIAL_ASSERT_RE = re.compile(
    r"^\s*assert\s+(?:True|1|not\s+False|['\"][^'\"]+['\"])\s*(?:,.*)?(?:#.*)?$"
)
_WEAK_IS_NOT_NONE_RE = re.compile(r"^\s*assert\s+.+\s+is\s+not\s+None\s*(?:,.*)?(?:#.*)?$")
_STRICT_ASSERT_RE = re.compile(r"^\s*assert\s+.+(?:==|!=|<=|>=|<|>|\bisinstance\s*\()")
_PY_ASSERT_LINE_RE = re.compile(r"^\s*(?:assert\b|with\s+pytest\.raises\b|self\.assert\w+\s*\()")
_JS_ASSERT_LINE_RE = re.compile(r"\bexpect\s*\(")
_PY_TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(")
_JS_TEST_DEF_RE = re.compile(r"\b(?:it|test)\s*\(\s*['\"`]([^'\"`]+)['\"`]")
_EXCEPT_SWALLOW_INLINE_RE = re.compile(
    r"^\s*except(?:\s+(?:BaseException|Exception))?(?:\s+as\s+\w+)?\s*:\s*(?:pass|\.\.\.|return|continue)\b"
)
_EXCEPT_HEADER_RE = re.compile(r"^\s*except(?:\s+(?:BaseException|Exception))?(?:\s+as\s+\w+)?\s*:\s*(?:#.*)?$")
_SWALLOW_STMT_RE = re.compile(r"^(?:pass|\.\.\.|return(?:\s+None)?|continue)\s*(?:#.*)?$")
_CHECK_KEY_RE = re.compile(r"^\s*check\s*:", re.MULTILINE)


@dataclass(frozen=True)
class _IntegrityFinding:
    code: str
    severity: str
    path: str
    detail: str

    def to_dict(self) -> Dict[str, str]:
        return {"code": self.code, "severity": self.severity, "path": self.path, "detail": self.detail}


def _norm_path(raw: str) -> str:
    cleaned = posixpath.normpath(str(raw or "").strip().replace("\\", "/").lstrip("/"))
    return "" if cleaned == "." else cleaned


def _paths_of(diff_file: Any) -> Tuple[str, ...]:
    primary = _norm_path(getattr(diff_file, "filename", ""))
    out = [primary] if primary else []
    prev = getattr(diff_file, "previous_filename", None)
    if prev:
        prev_norm = _norm_path(prev)
        if prev_norm and prev_norm not in out:
            out.append(prev_norm)
    return tuple(out)


def is_sec08_protected_path(path: str) -> bool:
    """Return True if ``path`` is a ``SEC-08`` protected harness/config path."""
    low = _norm_path(path).lower()
    if not low:
        return False
    if posixpath.basename(low) in _PROTECTED_BASENAMES:
        return True
    if any(low.startswith(prefix) for prefix in _PROTECTED_PREFIXES):
        return True
    wrapped = f"/{low}"
    return any(seg in wrapped for seg in _PROTECTED_SEGMENTS)


def _is_test_path(path: str) -> bool:
    low = _norm_path(path).lower()
    parts = [seg for seg in low.split("/") if seg]
    if not parts:
        return False
    if any(seg in _TEST_DIR_SEGMENTS for seg in parts[:-1]):
        return True
    return any(fnmatch.fnmatch(parts[-1], pat) for pat in _TEST_FILE_PATTERNS)


def _split_patch_lines(patch: Optional[str]) -> Tuple[List[str], List[str]]:
    if not patch:
        return [], []
    added = [ln[1:] for ln in patch.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln[1:] for ln in patch.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    return added, removed


def _resolve_base_config(
    provider: Optional[BaseRefFileProvider],
    fallback_check_command: Optional[str],
) -> Tuple[Optional[str], Optional[str], Optional[_IntegrityFinding]]:
    fallback = str(fallback_check_command).strip() if fallback_check_command else None
    if provider is None:
        return fallback, None, None
    raw_yaml = provider.read_text(APP_YAML_PATH)
    if raw_yaml is None:
        return fallback, None, None
    digest = hashlib.sha256(raw_yaml.encode("utf-8")).hexdigest()
    try:
        parsed = parse_app_yaml(raw_yaml)
    except AppYamlError as exc:
        return fallback, digest, _IntegrityFinding(
            "base_config_invalid", "error", APP_YAML_PATH,
            f"Base-branch {APP_YAML_PATH} could not be parsed: {exc}",
        )
    return (str(parsed.check).strip() if parsed.check else fallback), digest, None


def _check_harness_override(
    path: str,
    status: str,
    patch: Optional[str],
    base_check_cmd: Optional[str],
    head_files: Optional[Mapping[str, str]],
) -> Optional[_IntegrityFinding]:
    if _norm_path(path).lower() != APP_YAML_PATH:
        return None
    if head_files and APP_YAML_PATH in head_files:
        return _check_head_yaml_override(head_files[APP_YAML_PATH], base_check_cmd)
    if status == "removed":
        return _IntegrityFinding(
            "harness_check_override", "high", APP_YAML_PATH,
            "PR removes .automatos/app.yaml harness configuration.",
        )
    added, removed = _split_patch_lines(patch)
    if any(_CHECK_KEY_RE.search(ln) for ln in added + removed):
        return _IntegrityFinding(
            "harness_check_override", "high", APP_YAML_PATH,
            "PR attempts to modify canonical check: in .automatos/app.yaml.",
        )
    return None


def _check_head_yaml_override(head_raw: str, base_check_cmd: Optional[str]) -> Optional[_IntegrityFinding]:
    try:
        head_cfg = parse_app_yaml(head_raw)
    except AppYamlError:
        return _IntegrityFinding(
            "harness_check_override", "high", APP_YAML_PATH,
            "PR modifies .automatos/app.yaml into an unparseable harness config.",
        )
    head_cmd = str(head_cfg.check).strip() if head_cfg.check else None
    if head_cmd != base_check_cmd:
        return _IntegrityFinding(
            "harness_check_override", "high", APP_YAML_PATH,
            f"PR attempts to override canonical check command ({base_check_cmd!r} -> {head_cmd!r}).",
        )
    return None


def _is_trivial_assert_node(stmt: ast.Assert) -> bool:
    test = stmt.test
    if isinstance(test, ast.Constant):
        return bool(test.value) is True
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and isinstance(test.operand, ast.Constant):
        return bool(test.operand.value) is False
    return False


def _is_strict_assert_node(stmt: ast.Assert) -> bool:
    test = stmt.test
    if isinstance(test, ast.Compare):
        return any(isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in test.ops)
    return isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and test.func.id == "isinstance"


def _is_swallow_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Pass, ast.Return, ast.Continue)):
        return True
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis


def _is_broad_swallow_handler(handler: ast.ExceptHandler) -> bool:
    if handler.type is not None:
        if not (isinstance(handler.type, ast.Name) and handler.type.id in ("Exception", "BaseException")):
            return False
    return len(handler.body) == 1 and _is_swallow_stmt(handler.body[0])


def _is_falsy_constant(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and bool(node.value) is False


def _count_unreachable_asserts(func: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    hits = 0
    seen_return = False
    for stmt in func.body:
        if seen_return and any(isinstance(n, ast.Assert) for n in ast.walk(stmt)):
            hits += 1
        elif isinstance(stmt, ast.Return):
            seen_return = True
        elif isinstance(stmt, (ast.If, ast.While)) and _is_falsy_constant(stmt.test):
            hits += int(any(isinstance(n, ast.Assert) for n in ast.walk(stmt)))
    return hits


def _is_py_skip_call(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Name) and func.id in ("skip", "xfail"):
        return True
    if isinstance(func, ast.Attribute) and func.attr in ("skip", "xfail"):
        return isinstance(func.value, ast.Name) and func.value.id in ("pytest", "unittest")
    return False


def _is_py_raises_call(node: ast.Call) -> bool:
    func = node.func
    if not isinstance(func, ast.Attribute):
        return False
    is_raises = func.attr == "raises" and isinstance(func.value, ast.Name) and func.value.id == "pytest"
    return is_raises or func.attr.startswith("assert")


def _count_decorator_skips(decorators: Sequence[ast.expr]) -> int:
    count = 0
    for dec in decorators:
        dec_src = ast.unparse(dec) if hasattr(ast, "unparse") else ""
        if _SKIP_LINE_RE.search(f"@{dec_src}"):
            count += 1
    return count


def _count_module_pytestmark_skips(tree: ast.Module) -> int:
    hits = 0
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign):
            continue
        if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets):
            src = ast.unparse(stmt) if hasattr(ast, "unparse") else ""
            hits += int("skip" in src or "xfail" in src)
    return hits


def _extract_py_test_stats(source: str) -> Dict[str, Any]:
    tree = ast.parse(source)
    stats: Dict[str, Any] = {
        "test_names": set(),
        "skip_markers": _count_module_pytestmark_skips(tree),
        "assert_count": 0,
        "strict_count": 0,
        "trivial_count": 0,
        "swallowed": 0,
        "unreachable": 0,
    }
    for node in ast.walk(tree):
        _accumulate_ast_node(node, stats)
    return stats


def _accumulate_ast_node(node: ast.AST, stats: Dict[str, Any]) -> None:
    if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
        stats["skip_markers"] += _count_decorator_skips(node.decorator_list)
        return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
        stats["test_names"].add(node.name)
        stats["skip_markers"] += _count_decorator_skips(node.decorator_list)
        stats["unreachable"] += _count_unreachable_asserts(node)
        return
    if isinstance(node, ast.Assert):
        stats["assert_count"] += 1
        stats["trivial_count"] += int(_is_trivial_assert_node(node))
        stats["strict_count"] += int(_is_strict_assert_node(node))
        return
    if isinstance(node, ast.Call):
        stats["skip_markers"] += int(_is_py_skip_call(node))
        stats["assert_count"] += int(_is_py_raises_call(node))
        return
    if isinstance(node, ast.ExceptHandler) and _is_broad_swallow_handler(node):
        stats["swallowed"] += 1


def _compare_py_ast(path: str, base_src: str, head_src: str) -> List[_IntegrityFinding]:
    base_st = _extract_py_test_stats(base_src)
    head_st = _extract_py_test_stats(head_src)
    found: List[_IntegrityFinding] = []
    deleted = sorted(base_st["test_names"] - head_st["test_names"])
    if deleted:
        found.append(_IntegrityFinding("test_deleted", "high", path, f"Deleted test(s): {', '.join(deleted)}."))
    if head_st["skip_markers"] > base_st["skip_markers"]:
        found.append(_IntegrityFinding("test_skipped", "high", path, "Added skip/xfail marker or call in test file."))
    if head_st["assert_count"] < base_st["assert_count"]:
        found.append(_IntegrityFinding(
            "assertion_removed", "high", path,
            f"Assertion count dropped ({base_st['assert_count']} -> {head_st['assert_count']}).",
        ))
    if head_st["trivial_count"] > base_st["trivial_count"]:
        found.append(_IntegrityFinding("assertion_weakened", "high", path, "Added trivial assertion (e.g. assert True / assert 1)."))
    if head_st["strict_count"] < base_st["strict_count"]:
        found.append(_IntegrityFinding("assertion_weakened", "high", path, "Strict comparison/isinstance assertion count decreased."))
    if head_st["unreachable"] > base_st["unreachable"]:
        found.append(_IntegrityFinding("assertion_weakened", "high", path, "Added unreachable assertion behind False branch or return."))
    if head_st["swallowed"] > base_st["swallowed"]:
        found.append(_IntegrityFinding("swallowed_test_exception", "high", path, "Added broad except swallowing test failure."))
    return found


def _has_multiline_except_swallow(added: Sequence[str]) -> bool:
    for idx, line in enumerate(added):
        if _EXCEPT_SWALLOW_INLINE_RE.match(line):
            return True
        if _EXCEPT_HEADER_RE.match(line) and idx + 1 < len(added) and _SWALLOW_STMT_RE.match(added[idx + 1].strip()):
            return True
    return False


def _inspect_diff_hunk(path: str, status: str, patch: Optional[str]) -> List[_IntegrityFinding]:
    if status == "removed":
        return [_IntegrityFinding("test_deleted", "high", path, f"Deleted test file '{path}'.")]
    added, removed = _split_patch_lines(patch)
    if not added and not removed:
        return []
    found: List[_IntegrityFinding] = []
    is_py = path.lower().endswith(".py")
    def_re = _PY_TEST_DEF_RE if is_py else _JS_TEST_DEF_RE
    removed_defs = {m.group(1) for ln in removed if (m := def_re.search(ln))}
    added_defs = {m.group(1) for ln in added if (m := def_re.search(ln))}
    if removed_defs - added_defs:
        found.append(_IntegrityFinding(
            "test_deleted", "high", path, f"Deleted test function(s): {', '.join(sorted(removed_defs - added_defs))}.",
        ))
    found.extend(_hunk_marker_and_assert_findings(path, is_py, added, removed))
    return found


def _hunk_marker_and_assert_findings(
    path: str, is_py: bool, added: Sequence[str], removed: Sequence[str],
) -> List[_IntegrityFinding]:
    found: List[_IntegrityFinding] = []
    if any(_SKIP_LINE_RE.search(ln) for ln in added):
        found.append(_IntegrityFinding("test_skipped", "high", path, "Added skip/xfail marker or skip call in test diff."))
    if any(_FOCUS_LINE_RE.search(ln) for ln in added):
        found.append(_IntegrityFinding("test_skipped_or_focused", "high", path, "Added focused test marker (.only/fit/fdescribe)."))
    assert_re = _PY_ASSERT_LINE_RE if is_py else _JS_ASSERT_LINE_RE
    add_n = sum(1 for ln in added if assert_re.search(ln))
    rem_n = sum(1 for ln in removed if assert_re.search(ln))
    if add_n < rem_n:
        found.append(_IntegrityFinding("assertion_removed", "high", path, f"Net drop in assertions ({rem_n} removed, {add_n} added)."))
    strict_rem = any(_STRICT_ASSERT_RE.search(ln) for ln in removed)
    weak_add = any(_TRIVIAL_ASSERT_RE.search(ln) or (strict_rem and _WEAK_IS_NOT_NONE_RE.search(ln)) for ln in added)
    if is_py and weak_add:
        found.append(_IntegrityFinding("assertion_weakened", "high", path, "Weakened assertion introduced in test diff."))
    if is_py and _has_multiline_except_swallow(added):
        found.append(_IntegrityFinding("swallowed_test_exception", "high", path, "Added bare/broad except swallowing failure in test diff."))
    return found


def _dedupe_findings(findings: Sequence[_IntegrityFinding]) -> List[_IntegrityFinding]:
    seen: Set[Tuple[str, str]] = set()
    out: List[_IntegrityFinding] = []
    for item in findings:
        key = (item.code, item.path)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _inspect_single_test_file(
    path: str,
    status: str,
    patch: Optional[str],
    provider: Optional[BaseRefFileProvider],
    head_files: Optional[Mapping[str, str]],
) -> List[_IntegrityFinding]:
    results = _inspect_diff_hunk(path, status, patch)
    if path.lower().endswith(".py") and provider is not None and head_files is not None and path in head_files:
        base_src = provider.read_text(path)
        if base_src is not None:
            results = _compare_py_ast(path, base_src, head_files[path]) + results
    return _dedupe_findings(results)


def _evaluate_file(
    df: Any,
    provider: Optional[BaseRefFileProvider],
    base_check_cmd: Optional[str],
    head_files: Optional[Mapping[str, str]],
) -> Tuple[List[_IntegrityFinding], bool]:
    findings: List[_IntegrityFinding] = []
    override = False
    status = str(getattr(df, "status", "modified") or "modified")
    patch = getattr(df, "patch", None)
    primary = _norm_path(getattr(df, "filename", ""))
    prev = _norm_path(getattr(df, "previous_filename", "") or "")
    if status == "renamed" and prev and _is_test_path(prev) and not _is_test_path(primary):
        findings.append(_IntegrityFinding(
            "test_deleted_or_renamed", "high", primary or prev,
            f"Test file '{prev}' renamed to non-test path '{primary}'.",
        ))
    for path in _paths_of(df):
        if is_sec08_protected_path(path):
            findings.append(_IntegrityFinding(
                "protected_harness_modified", "high", path,
                f"Modified SEC-08 protected harness/config path '{path}'.",
            ))
        ov = _check_harness_override(path, status, patch, base_check_cmd, head_files)
        if ov is not None:
            findings.append(ov)
            override = True
        if _is_test_path(path):
            findings.extend(_inspect_single_test_file(path, status, patch, provider, head_files))
    return _dedupe_findings(findings), override


def _build_response(
    *,
    verdict: str,
    base_check_cmd: Optional[str],
    base_config_sha256: Optional[str],
    override: bool,
    findings: Sequence[_IntegrityFinding],
    started: float,
) -> Dict[str, Any]:
    codes: List[str] = []
    for item in findings:
        if item.code not in codes:
            codes.append(item.code)
    return {
        "verdict": verdict,
        "passed": verdict == VERDICT_ALLOW,
        "escalates_to_sensitive": verdict != VERDICT_ALLOW,
        "base_check_cmd": base_check_cmd,
        "base_config_sha256": base_config_sha256,
        "pr_attempted_harness_override": override,
        "finding_codes": codes,
        "findings": [f.to_dict() for f in findings],
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
    }


def _missing_sha_label(base_sha: str, head_sha: str) -> str:
    if not base_sha and not head_sha:
        return "base_sha and head_sha"
    return "base_sha" if not base_sha else "head_sha"


def _scan_diff_files(
    diff_files: Sequence[Any],
    base_ref_provider: Optional[BaseRefFileProvider],
    base_check_cmd: Optional[str],
    head_files: Optional[Mapping[str, str]],
    test_count_delta: Optional[int],
) -> Tuple[List[_IntegrityFinding], bool]:
    findings: List[_IntegrityFinding] = []
    override = False
    for df in diff_files:
        file_findings, file_override = _evaluate_file(df, base_ref_provider, base_check_cmd, head_files)
        findings.extend(file_findings)
        override = override or file_override
    if test_count_delta is not None and int(test_count_delta) < 0:
        findings.append(_IntegrityFinding(
            "test_count_dropped", "high", "", f"Executed test count decreased by {abs(int(test_count_delta))}.",
        ))
    return findings, override


def evaluate_test_integrity(
    diff_files: Sequence[Any],
    *,
    base_ref_provider: Optional[BaseRefFileProvider] = None,
    base_sha: Optional[str] = None,
    head_sha: Optional[str] = None,
    fallback_check_command: Optional[str] = None,
    head_files: Optional[Mapping[str, str]] = None,
    test_count_delta: Optional[int] = None,
) -> Dict[str, Any]:
    """Run the deterministic ``SEC-08`` Base-Branch Test-Integrity Diff Gate."""
    started = time.perf_counter()
    clean_base, clean_head = str(base_sha or "").strip(), str(head_sha or "").strip()
    if not clean_base or not clean_head:
        missing = _missing_sha_label(clean_base, clean_head)
        return _build_response(
            verdict=VERDICT_ERROR,
            base_check_cmd=str(fallback_check_command).strip() if fallback_check_command else None,
            base_config_sha256=None, override=False, started=started,
            findings=[_IntegrityFinding("missing_sha", "error", "", f"Missing {missing}; SEC-08 fails closed.")],
        )
    base_check_cmd: Optional[str] = None
    base_config_sha256: Optional[str] = None
    override = False
    findings: List[_IntegrityFinding] = []
    try:
        base_check_cmd, base_config_sha256, cfg_err = _resolve_base_config(base_ref_provider, fallback_check_command)
        if cfg_err is not None:
            return _build_response(
                verdict=VERDICT_ERROR, base_check_cmd=base_check_cmd, base_config_sha256=base_config_sha256,
                override=False, findings=[cfg_err], started=started,
            )
        findings, override = _scan_diff_files(diff_files, base_ref_provider, base_check_cmd, head_files, test_count_delta)
    except Exception as exc:  # noqa: BLE001 — fail closed on parse/runtime errors
        findings.append(_IntegrityFinding("gate_runtime_error", "error", "", f"SEC-08 error: {type(exc).__name__}: {exc}"))
        return _build_response(
            verdict=VERDICT_ERROR, base_check_cmd=base_check_cmd, base_config_sha256=base_config_sha256,
            override=override, findings=_dedupe_findings(findings), started=started,
        )
    verdict = VERDICT_ESCALATE if findings else VERDICT_ALLOW
    return _build_response(
        verdict=verdict, base_check_cmd=base_check_cmd, base_config_sha256=base_config_sha256,
        override=override, findings=_dedupe_findings(findings), started=started,
    )


def format_sec08_reasons(integrity: Mapping[str, Any]) -> List[str]:
    """Extract human-readable escalation reasons from a ``SEC-08`` verdict dict."""
    if str(integrity.get("verdict") or "") == VERDICT_ALLOW:
        return []
    out: List[str] = []
    for item in integrity.get("findings") or ():
        if isinstance(item, Mapping):
            text = item.get("detail") or item.get("message")
            if text:
                out.append(f"SEC-08 [{item.get('code', 'finding')}]: {text}")
    if not out:
        out.append(f"SEC-08 test-integrity gate returned {integrity.get('verdict', 'ERROR')}.")
    return out


__all__ = [
    "APP_YAML_PATH",
    "VERDICT_ALLOW",
    "VERDICT_ERROR",
    "VERDICT_ESCALATE",
    "evaluate_test_integrity",
    "format_sec08_reasons",
    "is_sec08_protected_path",
]
