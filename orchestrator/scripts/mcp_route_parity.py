"""PRD-299 US-105 (§5.7): which platform action or reason covers each backend route.

The committed route manifest (``reports/route-manifest.json``) lists every route the API serves.
PRD-299 makes a server key able to drive a workspace over MCP, and the owner chose "wide": each
route has to end up covered by a platform action a key can call, or carry a reason from a closed
list. ``contracts/mcp-route-parity.json`` holds the rules that say which. A route no rule matches
is *pending*, and ``contracts/mcp-route-parity-baseline.json`` lists today's pending routes so a
test can hold the list to shrinking only.

A rule is ``{"match": PATTERN, "action": NAME}`` or ``{"match": PATTERN, "reason": REASON}``. A
pattern is one of:

* ``METHOD /exact/path``: one route;
* ``/exact/path``: every method of that path;
* ``/prefix/**``: every route under the prefix, any method (the prefix path itself is not under it);
* ``METHOD /prefix/**``: the same, for one method.

Paths are written as the manifest writes them, ``{param}`` segments included. A route that has no
method at all (a WebSocket endpoint) is written ``NONE /path`` when it needs a method.

The most specific rule that matches a route wins: an exact path beats a prefix, a longer prefix
beats a shorter one, and for the same path a rule that names a method beats one that does not. Two
rules that tie for a route are an error.

This file is standard library only and imports nothing from the app, so it runs without the
app's dependencies, from the ``orchestrator`` directory::

    python3 -m scripts.mcp_route_parity                    # counts, then the pending routes
    python3 -m scripts.mcp_route_parity --write-baseline   # rewrite the baseline from the rules
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

ORCH_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ORCH_ROOT / "reports" / "route-manifest.json"
RULES_PATH = ORCH_ROOT / "contracts" / "mcp-route-parity.json"
BASELINE_PATH = ORCH_ROOT / "contracts" / "mcp-route-parity-baseline.json"

# PRD-299 §5.7. "pending" is deliberately not here: it lives only in the baseline, which can only shrink.
CLOSED_REASONS: Tuple[str, ...] = (
    "a-person-only",
    "platform-admin",
    "keys-and-secrets",
    "money",
    "inbound",
    "public-or-widget",
    "plumbing",
    "streams",
    "device",
    "apps",
    "a-modules-own-key",
    "another-action",
    "past-a-keys-reads",
    "file-bytes",
    "superseded",
)

HTTP_METHODS: FrozenSet[str] = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
NO_METHOD = "NONE"  # how a route with no HTTP method (a WebSocket endpoint) is labelled
PREFIX_MARK = "/**"
ACTION_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
RULE_KEYS: FrozenSet[str] = frozenset({"match", "action", "reason"})
DOCUMENT_KEYS: FrozenSet[str] = frozenset({"reasons", "rules"})

Route = Tuple[str, str]  # (method, path); the method is "" for a route with none


class RuleError(ValueError):
    """The rules file, or one rule in it, is not valid."""


class TieError(RuleError):
    """Two rules of the same specificity match one route."""


@dataclass(frozen=True)
class Pattern:
    """One parsed ``match`` string."""

    raw: str
    method: Optional[str]
    path: str  # the exact path, or the prefix without its "/**"
    is_prefix: bool

    def matches(self, method: str, path: str) -> bool:
        if self.method is not None and self.method != (method or NO_METHOD):
            return False
        if self.is_prefix:
            return path.startswith(self.path + "/")
        return path == self.path

    def rank(self) -> Tuple[int, int, int]:
        """Higher wins: exact before prefix, then a longer prefix, then a named method."""
        exact = 0 if self.is_prefix else 1
        depth = self.path.count("/") if self.is_prefix else 0
        return (exact, depth, 1 if self.method is not None else 0)


@dataclass(frozen=True)
class Rule:
    """A pattern and what covers the routes it matches: an action, or a reason."""

    pattern: Pattern
    action: Optional[str]
    reason: Optional[str]


def parse_pattern(raw: Any) -> Pattern:
    """Parse a ``match`` string, or raise ``RuleError`` naming it."""
    if not isinstance(raw, str) or not raw.strip() or raw != raw.strip():
        raise RuleError(f"A match must be a non-empty string with no outer spaces: {raw!r}")
    head, _, tail = raw.partition(" ")
    method, path = (head, tail) if tail else (None, head)
    if method is not None and method not in HTTP_METHODS and method != NO_METHOD:
        raise RuleError(f"Match {raw!r} names a method that is not one of {sorted(HTTP_METHODS | {NO_METHOD})}")
    if not path.startswith("/") or " " in path:
        raise RuleError(f"Match {raw!r} needs one path that starts with '/'")
    is_prefix = path.endswith(PREFIX_MARK)
    body = path[: -len(PREFIX_MARK)] if is_prefix else path
    if "*" in body or (is_prefix and not body):
        raise RuleError(f"Match {raw!r}: '**' may only end a non-empty prefix, as in '/api/admin/**'")
    return Pattern(raw=raw, method=method, path=body, is_prefix=is_prefix)


def parse_rule(entry: Any) -> Rule:
    """Validate one rule object and build it."""
    if not isinstance(entry, dict) or set(entry) - RULE_KEYS or "match" not in entry:
        raise RuleError(f"A rule is an object with 'match' and one of 'action' or 'reason': {entry!r}")
    pattern = parse_pattern(entry["match"])
    action, reason = entry.get("action"), entry.get("reason")
    if (action is None) == (reason is None):
        raise RuleError(f"Rule {pattern.raw!r} needs exactly one of 'action' or 'reason'")
    if reason is not None and reason not in CLOSED_REASONS:
        raise RuleError(f"Rule {pattern.raw!r} names reason {reason!r}, which is not one of {list(CLOSED_REASONS)}")
    if action is not None and not (isinstance(action, str) and ACTION_NAME.match(action)):
        raise RuleError(f"Rule {pattern.raw!r} names an action that is not a platform action name: {action!r}")
    return Rule(pattern=pattern, action=action, reason=reason)


def parse_rules(document: Any) -> List[Rule]:
    """The rules of a loaded rules document, validated."""
    if not isinstance(document, dict) or set(document) != DOCUMENT_KEYS:
        raise RuleError(f"The rules file is an object with exactly the keys {sorted(DOCUMENT_KEYS)}")
    if list(document["reasons"]) != list(CLOSED_REASONS):
        raise RuleError(f"'reasons' must be the closed list, in order: {list(CLOSED_REASONS)}")
    if not isinstance(document["rules"], list):
        raise RuleError("'rules' must be a list")
    return [parse_rule(entry) for entry in document["rules"]]


def load_rules(path: Path = RULES_PATH) -> List[Rule]:
    return parse_rules(json.loads(path.read_text(encoding="utf-8")))


def load_routes(path: Path = MANIFEST_PATH) -> List[Route]:
    """Every ``(method, path)`` in the committed manifest, in its order."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return [(entry["method"], entry["path"]) for entry in manifest["routes"]]


def load_baseline(path: Path = BASELINE_PATH) -> List[str]:
    return list(json.loads(path.read_text(encoding="utf-8"))["pending"])


def route_label(method: str, path: str) -> str:
    """The route as the baseline writes it: ``METHOD /path``."""
    return f"{method or NO_METHOD} {path}"


def winning_rule(rules: Iterable[Rule], method: str, path: str) -> Optional[Rule]:
    """The most specific rule matching the route, None when none does; ``TieError`` on a tie."""
    best: List[Rule] = []
    for rule in rules:
        if not rule.pattern.matches(method, path):
            continue
        if best and rule.pattern.rank() < best[0].pattern.rank():
            continue
        best = [rule] if not best or rule.pattern.rank() > best[0].pattern.rank() else best + [rule]
    if len(best) > 1:
        raise TieError(f"{route_label(method, path)} is matched equally by {[r.pattern.raw for r in best]}")
    return best[0] if best else None


def pending_routes(rules: Sequence[Rule], routes: Iterable[Route]) -> List[str]:
    """The labels of the routes no rule matches, sorted."""
    return sorted(route_label(m, p) for m, p in routes if winning_rule(rules, m, p) is None)


def undecided_routes(rules: Sequence[Rule], routes: Iterable[Route], baseline: Iterable[str]) -> List[str]:
    """The routes that have neither a rule nor a place in the baseline, sorted."""
    known = set(baseline)
    return [label for label in pending_routes(rules, routes) if label not in known]


def summarize(rules: Sequence[Rule], routes: Iterable[Route]) -> Tuple[Dict[str, int], int, List[str]]:
    """(routes per reason, routes mapped to an action, pending labels)."""
    by_reason: Counter = Counter()
    mapped = 0
    for method, path in routes:
        rule = winning_rule(rules, method, path)
        if rule is None:
            continue
        if rule.action is not None:
            mapped += 1
        else:
            by_reason[rule.reason] += 1
    return {reason: by_reason.get(reason, 0) for reason in CLOSED_REASONS}, mapped, pending_routes(rules, routes)


def baseline_document(rules: Sequence[Rule], routes: Iterable[Route]) -> Dict[str, List[str]]:
    return {"pending": pending_routes(rules, routes)}


def write_baseline(rules: Sequence[Rule], routes: Iterable[Route], path: Path = BASELINE_PATH) -> int:
    """Rewrite the baseline file from the rules; the number of pending routes."""
    document = baseline_document(rules, routes)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return len(document["pending"])


def render_report(by_reason: Dict[str, int], mapped: int, pending: Sequence[str], total: int) -> str:
    lines = [f"routes in the manifest: {total}"]
    lines += [f"  reason {reason}: {count}" for reason, count in by_reason.items()]
    lines += [f"mapped to an action: {mapped}", f"pending: {len(pending)}"]
    return "\n".join(lines + [f"  {label}" for label in pending])


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PRD-299 route parity: which action or reason covers each route.")
    parser.add_argument("--write-baseline", action="store_true", help="rewrite the baseline file from the current rules")
    args = parser.parse_args(argv)
    try:
        rules, routes = load_rules(), load_routes()
        if args.write_baseline:
            print(f"Wrote {write_baseline(rules, routes)} pending routes -> {BASELINE_PATH}")
            return 0
        print(render_report(*summarize(rules, routes), total=len(routes)))
    except RuleError as exc:
        print(f"mcp_route_parity: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
