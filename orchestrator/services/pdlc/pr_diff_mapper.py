"""PRD-323 Wave 1: Unified-diff hunk line mapper for GitHub inline PR review comments.

Translates unified diff hunks (``@@ -a,b +c,d @@``) into valid GitHub Pull Request
Review comment anchors ``(path, line, side="RIGHT"|"LEFT")``, filters lockfiles /
generated files / binaries / custom ignore globs, enforces a 32 KB byte cap, redacts
secrets, fences output as untrusted data (Rule 10), and demotes out-of-hunk findings
to the summary body so GitHub never rejects the review with HTTP 422.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from modules.tools.untrusted_output import BEGIN_MARKER, END_MARKER, fence_external_tool_output
from services.pdlc.app_check import redact_secrets

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
DIFF_HEADER_RE = re.compile(r'^diff --git (?:"a/((?:\\.|[^"\\])+)"|a/(.+?)) (?:"b/((?:\\.|[^"\\])+)"|b/(.+?))$')
SIMPLE_HEADER_RE = re.compile(r"^--- (.+?) \((added|modified|changed|deleted|renamed|copied|removed)\)$")
_BACKTICK_FENCE_RE = re.compile(r"^`{3,}(?:text)?$")
_SKIP_META_PREFIXES = (
    "diff --git",
    "index ",
    "--- ",
    "+++ ",
    "new file mode",
    "deleted file mode",
    "rename ",
    "similarity ",
)

DEFAULT_IGNORED_PATTERNS = (
    re.compile(
        r"(?:^|/)(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|"
        r"uv\.lock|Pipfile\.lock|Cargo\.lock|Gemfile\.lock|composer\.lock|go\.sum)$"
    ),
    re.compile(r"(?:^|/)(?:node_modules|dist|build|\.next|__pycache__|vendor)/"),
    re.compile(
        r"\.(?:min\.js|min\.css|map|pb\.go|pb2\.py|generated\.\w+|snap|"
        r"svg|png|jpg|jpeg|gif|webp|ico|woff2?|ttf|pdf|zip|tar\.gz)$",
        re.IGNORECASE,
    ),
)

MAX_DIFF_BYTES = 32 * 1024


@dataclass(frozen=True)
class FileDiffMap:
    """Valid inline review anchor lines parsed from one file's unified diff."""

    path: str
    status: str  # "added" | "modified" | "deleted" | "renamed"
    right_lines: frozenset[int]
    added_right_lines: frozenset[int]
    left_lines: frozenset[int]
    deleted_left_lines: frozenset[int]
    patch: str


@dataclass(frozen=True)
class MappedDiff:
    """Bounded, filtered collection of per-file diff hunk maps."""

    files: Dict[str, FileDiffMap]
    ignored_files: Tuple[str, ...]
    truncated: bool
    kept_bytes: int
    total_raw_bytes: int

    def is_valid_anchor(self, path: str, line: int, side: str = "RIGHT") -> bool:
        """Return True iff ``(path, line, side)`` lies inside a parsed hunk."""
        fmap = self.files.get(path)
        if fmap is None or isinstance(line, bool) or not isinstance(line, int) or line < 1:
            return False
        if side == "RIGHT":
            return line in fmap.right_lines
        if side == "LEFT":
            return line in fmap.left_lines
        return False

    def nearest_valid_right_line(self, path: str, line: int, max_distance: int = 3) -> Optional[int]:
        """Find nearest valid RIGHT line within ``max_distance`` (ties prefer added lines)."""
        fmap = self.files.get(path)
        if fmap is None or not fmap.right_lines or line < 1:
            return None
        if line in fmap.right_lines:
            return line
        candidates = [ln for ln in fmap.right_lines if abs(ln - line) <= max_distance]
        if not candidates:
            return None
        return min(candidates, key=lambda ln: (abs(ln - line), 0 if ln in fmap.added_right_lines else 1, ln))

    def format_for_llm(
        self,
        *,
        fenced: bool = True,
        source: str = "github:pr-diff",
        tool_name: str = "pr_diff_mapper",
        redact: bool = True,
        max_bytes: Optional[int] = MAX_DIFF_BYTES,
    ) -> str:
        """Render diff lines with explicit ``[R:N]`` / ``[L:N]`` markers for accurate LLM anchoring.

        Secret redaction runs independently inside each file section (including headers) so a
        multi-line secret marker in one file can never swallow headers of subsequent files.
        """
        parts: List[str] = []
        for path, fmap in self.files.items():
            header, body_lines = _format_file_for_llm(path, fmap)
            if redact:
                header = redact_secrets(header)
            body_text = "\n".join(body_lines)
            if redact and body_text:
                body_text = redact_secrets(body_text)
            parts.append(f"{header}\n{body_text}" if body_text else header)
        rendered = "\n".join(parts)
        if max_bytes is not None:
            rendered = _truncate_utf8(rendered, max_bytes)
        if fenced:
            return fence_external_tool_output(rendered, source=source, tool_name=tool_name)
        return rendered


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    notice = "\n[... diff truncated at byte budget ...]"
    notice_bytes = len(notice.encode("utf-8"))
    if max_bytes <= notice_bytes:
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    budget = max_bytes - notice_bytes
    clipped = encoded[:budget].decode("utf-8", errors="ignore")
    last_nl = clipped.rfind("\n")
    if last_nl > 0:
        clipped = clipped[:last_nl]
    return f"{clipped}{notice}"


_GIT_SIMPLE_ESCAPES = {
    "a": 0x07,
    "b": 0x08,
    "f": 0x0C,
    "n": 0x0A,
    "r": 0x0D,
    "t": 0x09,
    "v": 0x0B,
    "\\": 0x5C,
    '"': 0x22,
}


def _unescape_git_path(raw: str) -> str:
    """Decode Git C-style quoted path escapes including octal UTF-8 byte sequences."""
    out = bytearray()
    idx = 0
    length = len(raw)
    while idx < length:
        ch = raw[idx]
        if ch != "\\" or idx + 1 >= length:
            out.extend(ch.encode("utf-8"))
            idx += 1
            continue
        nxt = raw[idx + 1]
        if nxt in "01234567" and idx + 3 < length and all(c in "01234567" for c in raw[idx + 1 : idx + 4]):
            out.append(int(raw[idx + 1 : idx + 4], 8) & 0xFF)
            idx += 4
            continue
        if nxt in _GIT_SIMPLE_ESCAPES:
            out.append(_GIT_SIMPLE_ESCAPES[nxt])
        else:
            out.extend(nxt.encode("utf-8"))
        idx += 2
    return out.decode("utf-8", errors="replace")


def _parse_hunk_header(raw_line: str) -> Optional[Tuple[int, int, int, int]]:
    match = HUNK_RE.match(raw_line)
    if not match:
        return None
    old_start = int(match.group(1))
    old_count = int(match.group(2)) if match.group(2) is not None else 1
    new_start = int(match.group(3))
    new_count = int(match.group(4)) if match.group(4) is not None else 1
    return old_start, old_count, new_start, new_count


def _format_file_for_llm(path: str, fmap: FileDiffMap) -> Tuple[str, List[str]]:
    header = f"=== FILE: {path} ({fmap.status}) ==="
    out: List[str] = []
    old_no = new_no = rem_old = rem_new = 0
    for raw_line in fmap.patch.splitlines():
        in_hunk = rem_old > 0 or rem_new > 0
        if not in_hunk:
            hdr = _parse_hunk_header(raw_line)
            if hdr is not None:
                old_no, rem_old, new_no, rem_new = hdr
                out.append(raw_line)
                continue
            if raw_line.startswith(_SKIP_META_PREFIXES):
                continue
        marker, old_no, new_no, rem_old, rem_new = _annotate_diff_line(
            raw_line, old_no, new_no, rem_old, rem_new, in_hunk=in_hunk,
        )
        if marker is not None:
            out.append(marker)
    return header, out


def _annotate_diff_line(
    raw_line: str,
    old_no: int,
    new_no: int,
    rem_old: int,
    rem_new: int,
    *,
    in_hunk: bool,
) -> Tuple[Optional[str], int, int, int, int]:
    if not in_hunk:
        return None, old_no, new_no, rem_old, rem_new
    if raw_line.startswith("+"):
        return f"[R:{new_no}] +{raw_line[1:]}", old_no, new_no + 1, rem_old, max(0, rem_new - 1)
    if raw_line.startswith("-"):
        return f"[L:{old_no}] -{raw_line[1:]}", old_no + 1, new_no, max(0, rem_old - 1), rem_new
    if raw_line.startswith(" "):
        return f"[R:{new_no}]  {raw_line[1:]}", old_no + 1, new_no + 1, max(0, rem_old - 1), max(0, rem_new - 1)
    if raw_line.startswith("\\ No newline"):
        return raw_line, old_no, new_no, rem_old, rem_new
    return None, old_no, new_no, rem_old, rem_new


def is_ignored_file(path: str, extra_globs: Sequence[str] = ()) -> bool:
    """Return True if ``path`` matches built-in noise patterns or custom ``extra_globs``."""
    clean = path.lstrip("./")
    if any(pat.search(clean) for pat in DEFAULT_IGNORED_PATTERNS):
        return True
    return any(fnmatch.fnmatch(clean, glob) for glob in extra_globs if glob)


def _strip_outer_fences(raw_diff: str) -> str:
    """Unwrap one outer Rule 10 ``fence_external_tool_output`` envelope if present."""
    lines = raw_diff.splitlines()
    if len(lines) < 5:
        return raw_diff
    if not (lines[0].startswith(BEGIN_MARKER) and lines[-1].strip() == END_MARKER):
        return raw_diff
    open_ticks = lines[2].strip()
    close_ticks = lines[-2].strip()
    if _BACKTICK_FENCE_RE.match(open_ticks) and _BACKTICK_FENCE_RE.match(close_ticks):
        return "\n".join(lines[3:-2])
    return "\n".join(lines[1:-1])


def _step_hunk_line(
    raw_line: str,
    old_no: int,
    new_no: int,
    rem_old: int,
    rem_new: int,
    sets: Tuple[Set[int], Set[int], Set[int], Set[int]],
) -> Tuple[int, int, int, int]:
    right_lines, added_right, left_lines, deleted_left = sets
    if raw_line.startswith("+"):
        right_lines.add(new_no)
        added_right.add(new_no)
        return old_no, new_no + 1, rem_old, max(0, rem_new - 1)
    if raw_line.startswith("-"):
        left_lines.add(old_no)
        deleted_left.add(old_no)
        return old_no + 1, new_no, max(0, rem_old - 1), rem_new
    if raw_line.startswith(" "):
        right_lines.add(new_no)
        left_lines.add(old_no)
        return old_no + 1, new_no + 1, max(0, rem_old - 1), max(0, rem_new - 1)
    return old_no, new_no, rem_old, rem_new


def _parse_file_patch(path: str, status: str, lines: List[str]) -> Optional[FileDiffMap]:
    if any(ln.startswith(("Binary files ", "GIT binary patch", "[binary or omitted patch]")) for ln in lines):
        return None
    right_lines: Set[int] = set()
    added_right: Set[int] = set()
    left_lines: Set[int] = set()
    deleted_left: Set[int] = set()
    sets = (right_lines, added_right, left_lines, deleted_left)
    old_no = new_no = rem_old = rem_new = 0
    for raw_line in lines:
        if rem_old > 0 or rem_new > 0:
            old_no, new_no, rem_old, rem_new = _step_hunk_line(
                raw_line, old_no, new_no, rem_old, rem_new, sets,
            )
            continue
        hdr = _parse_hunk_header(raw_line)
        if hdr is not None:
            old_no, rem_old, new_no, rem_new = hdr
    return FileDiffMap(
        path=path,
        status=status,
        right_lines=frozenset(right_lines),
        added_right_lines=frozenset(added_right),
        left_lines=frozenset(left_lines),
        deleted_left_lines=frozenset(deleted_left),
        patch="\n".join(lines),
    )


def _advance_hunk_counts(line: str, rem_old: int, rem_new: int) -> Tuple[int, int]:
    if line.startswith("+"):
        return rem_old, max(0, rem_new - 1)
    if line.startswith("-"):
        return max(0, rem_old - 1), rem_new
    if line.startswith(" "):
        return max(0, rem_old - 1), max(0, rem_new - 1)
    return rem_old, rem_new


def _split_diff_sections(raw_diff: str) -> List[Tuple[str, str, List[str]]]:
    sections: List[Tuple[str, str, List[str]]] = []
    cur_path: Optional[str] = None
    cur_status = "modified"
    cur_lines: List[str] = []
    rem_old = rem_new = 0

    def _flush() -> None:
        if cur_path is not None:
            sections.append((cur_path, cur_status, cur_lines))

    for line in raw_diff.splitlines():
        if rem_old > 0 or rem_new > 0:
            # A real `diff --git ` line cannot appear inside a hunk (no +/-/space prefix).
            git_header = _match_git_header(line)
            if git_header is not None:
                _flush()
                cur_path, cur_status = git_header
                cur_lines = [line]
                rem_old = rem_new = 0
                continue
            cur_lines.append(line)
            rem_old, rem_new = _advance_hunk_counts(line, rem_old, rem_new)
            continue
        header = _match_section_header(line)
        if header is not None:
            _flush()
            cur_path, cur_status = header
            cur_lines = [line]
            continue
        if cur_path is None:
            continue
        cur_lines.append(line)
        hdr = _parse_hunk_header(line)
        if hdr is not None:
            _, rem_old, _, rem_new = hdr
        else:
            cur_status, cur_path = _update_section_meta(line, cur_status, cur_path)
    _flush()
    return sections


def _match_git_header(line: str) -> Optional[Tuple[str, str]]:
    git_match = DIFF_HEADER_RE.match(line)
    if not git_match:
        return None
    quoted_b, plain_b = git_match.group(3), git_match.group(4)
    path = _unescape_git_path(quoted_b) if quoted_b is not None else plain_b
    return path, "modified"


def _match_section_header(line: str) -> Optional[Tuple[str, str]]:
    git_header = _match_git_header(line)
    if git_header is not None:
        return git_header
    simple_match = SIMPLE_HEADER_RE.match(line)
    if simple_match:
        raw_status = simple_match.group(2)
        if raw_status == "removed":
            status = "deleted"
        elif raw_status == "changed":
            status = "modified"
        else:
            status = raw_status
        return simple_match.group(1), status
    return None


def _update_section_meta(line: str, status: str, path: str) -> Tuple[str, str]:
    if line.startswith("new file mode"):
        return "added", path
    if line.startswith("deleted file mode"):
        return "deleted", path
    if line.startswith("rename to "):
        return "renamed", line[len("rename to "):].strip()
    return status, path


def _partial_first_file_map(path: str, status: str, lines: List[str], max_bytes: int) -> Optional[FileDiffMap]:
    """Keep a line-bounded prefix of the first oversized file so review never receives empty diff."""
    prefix: List[str] = []
    used = 0
    for line in lines:
        add_bytes = len(line.encode("utf-8")) + (1 if prefix else 0)
        if used + add_bytes > max_bytes:
            break
        prefix.append(line)
        used += add_bytes
    if not prefix:
        return None
    fmap = _parse_file_patch(path, status, prefix)
    if fmap is None or not (fmap.right_lines or fmap.left_lines):
        return None
    return fmap


def parse_unified_diff(
    raw_diff: str,
    *,
    max_bytes: int = MAX_DIFF_BYTES,
    ignore_paths: Sequence[str] = (),
) -> MappedDiff:
    """Parse unified diff (``git diff`` or ``github.pr-diff`` format) into bounded hunk maps."""
    cleaned = _strip_outer_fences(raw_diff or "")
    total_raw_bytes = len(cleaned.encode("utf-8"))
    files: Dict[str, FileDiffMap] = {}
    ignored: List[str] = []
    kept_bytes = 0
    truncated = False

    for path, status, lines in _split_diff_sections(cleaned):
        if is_ignored_file(path, ignore_paths):
            ignored.append(path)
            continue
        fmap = _parse_file_patch(path, status, lines)
        if fmap is None:
            ignored.append(path)
            continue
        patch_bytes = len(fmap.patch.encode("utf-8"))
        if kept_bytes + patch_bytes > max_bytes:
            truncated = True
            if not files:
                partial = _partial_first_file_map(path, status, lines, max_bytes)
                if partial is not None:
                    files[path] = partial
                    kept_bytes = len(partial.patch.encode("utf-8"))
            break
        files[path] = fmap
        kept_bytes += patch_bytes

    return MappedDiff(
        files=files,
        ignored_files=tuple(ignored),
        truncated=truncated,
        kept_bytes=kept_bytes,
        total_raw_bytes=total_raw_bytes,
    )


def _anchor_single_finding(
    finding: Mapping[str, Any],
    mapped: MappedDiff,
    allow_snap_distance: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    path = str(finding.get("path") or "").strip()
    side = str(finding.get("side") or "RIGHT").upper()
    if side not in ("RIGHT", "LEFT"):
        return None, {**dict(finding), "demote_reason": "invalid_side"}
    raw_line = finding.get("line")
    if isinstance(raw_line, bool):
        return None, {**dict(finding), "demote_reason": "non_integer_line"}
    try:
        line = int(raw_line)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None, {**dict(finding), "demote_reason": "non_integer_line"}

    base = {
        "path": path,
        "side": side,
        "severity": str(finding.get("severity") or "minor").lower(),
        "title": redact_secrets(str(finding.get("title") or "").strip()),
        "body": redact_secrets(str(finding.get("body") or "").strip()),
    }
    if mapped.is_valid_anchor(path, line, side):
        return {**base, "line": line, "snapped": False}, None
    if side == "RIGHT" and allow_snap_distance > 0:
        snapped = mapped.nearest_valid_right_line(path, line, max_distance=allow_snap_distance)
        if snapped is not None:
            return {**base, "line": snapped, "snapped": True, "original_line": line}, None
    return None, {**dict(finding), "demote_reason": "out_of_hunk_or_ignored_file"}


def filter_and_anchor_findings(
    findings: Sequence[Mapping[str, Any]],
    mapped: MappedDiff,
    *,
    allow_snap_distance: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split findings into ``(anchored_inline, demoted_summary)`` with secret redaction.

    Prevents GitHub HTTP 422 by validating every ``(path, line, side)`` against parsed hunks.
    """
    inline: List[Dict[str, Any]] = []
    demoted: List[Dict[str, Any]] = []
    for item in findings:
        anchored, dropped = _anchor_single_finding(item, mapped, allow_snap_distance)
        if anchored is not None:
            inline.append(anchored)
        elif dropped is not None:
            demoted.append(dropped)
    return inline, demoted
