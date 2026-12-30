"""PRD-325 Wave 1: AST import/symbol graph, 1-hop neighbor ranking, and path-matched standards.

Reuses ``BaseRefFileProvider`` for all protected-branch standards reads (never PR head or
coding sandbox) and ``networkx.DiGraph`` + ``nx.pagerank`` (matching ``PageRankRanker``).
"""

from __future__ import annotations

import ast
import fnmatch
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx

from services.pdlc.base_ref_files import BaseRefFileProvider
from services.pdlc.pr_diff_mapper import DEFAULT_IGNORED_PATTERNS

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def is_ignored_path(path: str, extra_globs: Sequence[str] = ()) -> bool:
    """Return True if ``path`` matches ``pr_diff_mapper.DEFAULT_IGNORED_PATTERNS`` or ``extra_globs``."""
    posix = path.replace("\\", "/")
    if any(pat.search(posix) for pat in DEFAULT_IGNORED_PATTERNS):
        return True
    name = PurePosixPath(posix).name
    return any(fnmatch.fnmatch(posix, g) or fnmatch.fnmatch(name, g) for g in extra_globs)


@dataclass(frozen=True)
class ParsedFileGraph:
    path: str
    imports: Tuple[str, ...]
    defined_symbols: Tuple[str, ...]
    stub: str
    calls: Tuple[str, ...]


@dataclass(frozen=True)
class StandardRule:
    """Path-scoped markdown heading slice rule targeting protected-branch standards docs."""

    rule_id: str
    source_path: str
    path_globs: Tuple[str, ...]
    section_headings: Tuple[str, ...]
    priority_boost: float = 0.0


DEFAULT_STANDARD_RULES: Tuple[StandardRule, ...] = (
    StandardRule(
        rule_id="agents_hard_rules",
        source_path="AGENTS.md",
        path_globs=("orchestrator/**", "frontend/**", "clients/**"),
        section_headings=("## Hard rules", "## Code shape"),
        priority_boost=0.4,
    ),
    StandardRule(
        rule_id="agents_security_rules",
        source_path="AGENTS.md",
        path_globs=(
            "*webhook*", "*signature*", "*security*", "*rotation*",
            "*credential*", "orchestrator/api/**", "orchestrator/core/security/**",
        ),
        section_headings=("## Security", "## Errors and inputs"),
        priority_boost=0.8,
    ),
    StandardRule(
        rule_id="migration_reviewer",
        source_path=".claude/agents/migration-reviewer.md",
        path_globs=("*alembic/versions/*", "*init_test_db.py", "*alerts*", "*migration*"),
        section_headings=(),
        priority_boost=0.9,
    ),
    StandardRule(
        rule_id="claude_reuse_rules",
        source_path="CLAUDE.md",
        path_globs=("orchestrator/services/**", "orchestrator/modules/**"),
        section_headings=("## 2. Default mindset: REUSE over BUILD", "## 5. Replace cleanly"),
        priority_boost=0.2,
    ),
    StandardRule(
        rule_id="agents_tests_rule",
        source_path="AGENTS.md",
        path_globs=("orchestrator/tests/**", "*test_*.py"),
        section_headings=("## Tests",),
        priority_boost=0.1,
    ),
)


def _format_arg_list(args: ast.arguments) -> str:
    parts: List[str] = []
    pos_args = list(args.posonlyargs) + list(args.args)
    defaults_offset = len(pos_args) - len(args.defaults)
    for idx, arg in enumerate(pos_args):
        text = arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation is not None else "")
        parts.append(text + ("=..." if idx >= defaults_offset else ""))
    if args.vararg is not None:
        parts.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    for arg in args.kwonlyargs:
        parts.append(arg.arg + (f": {ast.unparse(arg.annotation)}" if arg.annotation is not None else ""))
    if args.kwarg is not None:
        parts.append(f"**{args.kwarg.arg}")
    return ", ".join(parts)


def _const_signature(name: str, value: Optional[ast.expr], annotation: Optional[ast.expr] = None) -> List[str]:
    if not (name.isupper() or name == "EXPECTED_HEAD" or name.endswith("_SQL")):
        return []
    rhs = ast.unparse(value) if value is not None else "..."
    if len(rhs) > 100:
        rhs = rhs[:97] + "..."
    ann = f": {ast.unparse(annotation)}" if annotation is not None else ""
    return [f"{name}{ann} = {rhs}"]


def _node_signature_lines(node: ast.stmt) -> List[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
        doc = ast.get_docstring(node)
        lines = [f"{prefix} {node.name}({_format_arg_list(node.args)}){ret}: ..."]
        if doc:
            lines.append(f'    """{doc.splitlines()[0].strip()[:110]}"""')
        return lines
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        lines = [f"class {node.name}({bases}):" if bases else f"class {node.name}:"]
        methods = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
        for m in methods[:12]:
            lines.extend("    " + ml for ml in _node_signature_lines(m)[:1])
        if len(methods) > 12:
            lines.append(f"    # ... (+{len(methods) - 12} more methods)")
        return lines
    if isinstance(node, ast.Assign):
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if len(names) == 1:
            return _const_signature(names[0], node.value)
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return _const_signature(node.target.id, node.value, node.annotation)
    return []


def _call_target_name(node: ast.Call) -> Optional[str]:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _record_ast_node(node: ast.AST, imports: Set[str], calls: Set[str]) -> None:
    if isinstance(node, ast.Import):
        imports.update(a.name for a in node.names)
        return
    if isinstance(node, ast.ImportFrom) and node.module:
        imports.add(node.module)
        imports.update(f"{node.module}.{a.name}" for a in node.names if a.name != "*")
        return
    if isinstance(node, ast.Call):
        target = _call_target_name(node)
        if target:
            calls.add(target)


def _collect_imports_and_calls(tree: ast.AST) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    imports: Set[str] = set()
    calls: Set[str] = set()
    for node in ast.walk(tree):
        _record_ast_node(node, imports, calls)
    return tuple(sorted(imports)), tuple(sorted(calls))


def parse_python_file(rel_path: str, content: str, *, max_stub_lines: int = 35) -> ParsedFileGraph:
    """Parse Python AST into symbols, imports, calls, and a compact signature stub."""
    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError:
        snippet = "\n".join(content.splitlines()[:20])
        return ParsedFileGraph(rel_path, (), (), f"# {rel_path} (syntax fallback)\n{snippet}", ())
    imports, calls = _collect_imports_and_calls(tree)
    defined: List[str] = []
    stub_lines: List[str] = [f"# {rel_path}"]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.append(node.name)
            stub_lines.extend(_node_signature_lines(node))
        elif isinstance(node, ast.Assign):
            defined.extend(t.id for t in node.targets if isinstance(t, ast.Name))
            stub_lines.extend(_node_signature_lines(node))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.append(node.target.id)
            stub_lines.extend(_node_signature_lines(node))
    if max_stub_lines > 0 and len(stub_lines) > max_stub_lines:
        stub_lines = [*stub_lines[:max_stub_lines], f"# ... (+{len(stub_lines) - max_stub_lines} more signature lines)"]
    return ParsedFileGraph(rel_path, imports, tuple(dict.fromkeys(defined)), "\n".join(stub_lines), calls)


def build_symbol_slice(rel_path: str, content: str, focus_terms: Sequence[str], max_lines: int = 80) -> str:
    """Extract module header plus tight windows around lines matching ``focus_terms``."""
    lines = content.splitlines()
    if len(lines) <= max_lines:
        return content
    header_limit = min(22, max_lines // 3, len(lines))
    selected: Set[int] = set(range(header_limit))
    terms = [t for t in focus_terms if len(t) >= 3]
    for term in terms:
        tl = term.lower()
        hits = [i for i, ln in enumerate(lines) if tl in ln.lower()]
        hits.sort(key=lambda i: (0 if lines[i].lstrip().startswith(("def ", "async def ", "class ")) else 1, i))
        for m in hits[:3]:
            for ctx in range(max(0, m - 1), min(len(lines), m + 4)):
                if len(selected) < max_lines:
                    selected.add(ctx)
    if len(selected) <= header_limit:
        selected.update(range(min(max_lines, len(lines))))
    ordered = sorted(selected)[:max_lines]
    out: List[str] = [f"# {rel_path} (focused slice, {len(ordered)}/{len(lines)} lines)"]
    prev = -2
    for idx in ordered:
        if idx > prev + 1:
            out.append("...")
        out.append(f"{idx + 1}: {lines[idx]}")
        prev = idx
    return "\n".join(out)


def _module_candidates(mod: str, source_root: str = "orchestrator") -> List[str]:
    parts = mod.replace(".", "/")
    cands = [f"{parts}.py", f"{parts}/__init__.py"]
    if source_root:
        cands.extend([f"{source_root}/{parts}.py", f"{source_root}/{parts}/__init__.py"])
    return cands


def build_import_graph(
    provider: BaseRefFileProvider,
    scope_files: Sequence[str],
    *,
    source_root: str = "orchestrator",
) -> Tuple[nx.DiGraph, Dict[str, ParsedFileGraph]]:
    """Build directed file-level import graph from ``provider``."""
    file_set = set(scope_files)
    parsed_map: Dict[str, ParsedFileGraph] = {}
    graph = nx.DiGraph()
    for rel in sorted(file_set):
        graph.add_node(rel)
        if rel.endswith(".py"):
            txt = provider.read_text(rel)
            if txt is not None:
                parsed_map[rel] = parse_python_file(rel, txt)
    for rel, info in parsed_map.items():
        for imp in info.imports:
            for cand in _module_candidates(imp, source_root=source_root):
                if cand in file_set and cand != rel:
                    graph.add_edge(rel, cand, kind="imports")
                    break
    return graph, parsed_map


def _compute_pagerank(graph: nx.DiGraph) -> Dict[str, float]:
    if not graph.nodes:
        return {}
    if not graph.edges:
        return {n: 1.0 / len(graph.nodes) for n in graph.nodes}
    try:
        return nx.pagerank(graph, alpha=0.85)
    except nx.NetworkXError:
        denom = sum(dict(graph.degree()).values()) + len(graph)
        return {n: (graph.degree(n) + 1) / (denom or 1) for n in graph.nodes}


def _record_neighbor(
    scores: Dict[str, Tuple[float, Set[str]]],
    pr: Dict[str, float],
    touched_set: Set[str],
    path: str,
    bonus: float,
    reason: str,
) -> None:
    if path in touched_set:
        return
    cur, reasons = scores.get(path, (pr.get(path, 0.0), set()))
    scores[path] = (cur + bonus, reasons | {reason})


def _collect_graph_neighbors(
    graph: nx.DiGraph,
    touched_files: Sequence[str],
    touched_set: Set[str],
    scores: Dict[str, Tuple[float, Set[str]]],
    pr: Dict[str, float],
) -> None:
    for tf in touched_files:
        if tf not in graph:
            continue
        name = PurePosixPath(tf).name
        succ, pred = set(graph.successors(tf)), set(graph.predecessors(tf))
        for dep in sorted(succ):
            _record_neighbor(scores, pr, touched_set, dep, 0.50, f"imported_by:{name}")
        for caller in sorted(pred):
            _record_neighbor(scores, pr, touched_set, caller, 0.45, f"imports:{name}")
        for cyc in sorted(succ & pred):
            _record_neighbor(scores, pr, touched_set, cyc, 1.00, f"cycle_with:{name}")


def _collect_ref_neighbors(
    provider: BaseRefFileProvider,
    candidate_files: Sequence[str],
    terms: Sequence[str],
    touched_set: Set[str],
    scores: Dict[str, Tuple[float, Set[str]]],
    pr: Dict[str, float],
) -> None:
    for path in sorted(candidate_files):
        if path in touched_set:
            continue
        txt = provider.read_text(path)
        if not txt:
            continue
        hits = [t for t in terms if t in txt]
        if hits:
            _record_neighbor(scores, pr, touched_set, path, 0.30 + 0.15 * min(len(hits), 4), f"refs:{','.join(sorted(hits)[:3])}")


def discover_1hop_neighbors(
    graph: nx.DiGraph,
    touched_files: Sequence[str],
    *,
    focus_terms: Sequence[str] = (),
    provider: Optional[BaseRefFileProvider] = None,
    candidate_files: Sequence[str] = (),
) -> List[Tuple[str, float, str]]:
    """Return sorted ``(path, score, relation_reason)`` for 1-hop neighbors."""
    touched_set = set(touched_files)
    pr = _compute_pagerank(graph)
    scores: Dict[str, Tuple[float, Set[str]]] = {}
    _collect_graph_neighbors(graph, touched_files, touched_set, scores, pr)
    terms = [t for t in focus_terms if len(t) >= 6]
    if provider is not None and terms and candidate_files:
        _collect_ref_neighbors(provider, candidate_files, terms, touched_set, scores, pr)
    ranked = [(p, round(sc, 6), ";".join(sorted(rs))) for p, (sc, rs) in scores.items()]
    ranked.sort(key=lambda x: (-x[1], x[0]))
    return ranked


def extract_markdown_sections(text: str, headings: Sequence[str]) -> str:
    """Extract only requested markdown sections (by heading prefix) from ``text``."""
    if not headings:
        return text.strip()
    lines = text.splitlines()
    blocks: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if any(line.strip().startswith(h) for h in headings):
            level = len(line) - len(line.lstrip("#"))
            buf = [line]
            i += 1
            while i < len(lines):
                stripped = lines[i].lstrip()
                if stripped.startswith("#") and (len(stripped) - len(stripped.lstrip("#"))) <= level:
                    break
                buf.append(lines[i])
                i += 1
            blocks.append("\n".join(buf).strip())
            continue
        i += 1
    return "\n\n".join(blocks).strip()


_ROOT_STANDARDS_FALLBACK: Tuple[Tuple[str, str], ...] = (
    ("repo_agents_md", "AGENTS.md"),
    ("repo_claude_md", "CLAUDE.md"),
)
_MAX_FALLBACK_STANDARDS_BYTES = 8 * 1024


def _cap_fallback_text(raw: str, max_bytes: int = _MAX_FALLBACK_STANDARDS_BYTES) -> str:
    text = raw.strip()
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    clipped = text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    last_nl = clipped.rfind("\n")
    return clipped[:last_nl].strip() if last_nl > 0 else clipped.strip()


def match_standards(
    provider: BaseRefFileProvider,
    touched_files: Sequence[str],
    rules: Sequence[StandardRule] = DEFAULT_STANDARD_RULES,
) -> List[Tuple[StandardRule, str, str]]:
    """Read path-matched standards strictly from ``provider`` (protected base ref only)."""
    matched: List[Tuple[StandardRule, str, str]] = []
    for rule in rules:
        hits = [
            f for f in touched_files
            if any(fnmatch.fnmatch(f, g) or fnmatch.fnmatch(PurePosixPath(f).name, g) for g in rule.path_globs)
        ]
        if not hits:
            continue
        raw = provider.read_text(rule.source_path)
        if not raw:
            continue
        content = extract_markdown_sections(raw, rule.section_headings)
        if content:
            reason = f"matched:{','.join(sorted(PurePosixPath(h).name for h in hits)[:3])}"
            matched.append((rule, content, reason))
    # Fallback strictly when none of the targeted rules matched (external repo layouts):
    # include bounded root AGENTS.md / CLAUDE.md from the protected base_ref provider.
    if not matched and touched_files and rules is DEFAULT_STANDARD_RULES:
        for rule_id, source_path in _ROOT_STANDARDS_FALLBACK:
            raw = provider.read_text(source_path)
            if not raw or not raw.strip():
                continue
            fallback_rule = StandardRule(
                rule_id=rule_id,
                source_path=source_path,
                path_globs=("*",),
                section_headings=(),
                priority_boost=0.35,
            )
            matched.append((fallback_rule, _cap_fallback_text(raw), f"repo_root:{source_path}"))
    return matched


__all__ = [
    "DEFAULT_STANDARD_RULES",
    "ParsedFileGraph",
    "StandardRule",
    "build_import_graph",
    "build_symbol_slice",
    "discover_1hop_neighbors",
    "extract_markdown_sections",
    "is_ignored_path",
    "match_standards",
    "parse_python_file",
]
