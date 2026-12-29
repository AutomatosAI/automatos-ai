"""Pure-stdlib linear-time Thompson NFA regex engine for ``when: {matches: ...}``.

Guarantees O(n * m) matching with zero backtracking. Patterns longer than 64 chars,
NFAs exceeding 128 states, backreferences, lookarounds, and nested unbounded
quantifiers are rejected at compile time. Runtime inputs longer than 512 chars
fail closed with ``RegexLimitError``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, List, Optional, Set, Tuple

MAX_PATTERN_CHARS = 64
MAX_NFA_STATES = 128
MAX_INPUT_CHARS = 512
MAX_REPEAT = 64

_WHITESPACE = frozenset(" \t\n\r\f\v")
_WORD = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_DIGITS = frozenset("0123456789")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "f": "\f", "v": "\v"}
_CLASS_PREDS: dict[str, Callable[[str], bool]] = {
    "d": lambda ch: ch in _DIGITS,
    "D": lambda ch: ch not in _DIGITS,
    "w": lambda ch: ch in _WORD,
    "W": lambda ch: ch not in _WORD,
    "s": lambda ch: ch in _WHITESPACE,
    "S": lambda ch: ch not in _WHITESPACE,
}
_META = frozenset(".\\+*?()[]{}|^$")


class UnsafePatternError(ValueError):
    """Raised when a regex pattern is invalid or violates safety bounds."""


class RegexLimitError(ValueError):
    """Raised when a runtime input exceeds ``MAX_INPUT_CHARS``."""


@dataclass
class _State:
    match: Optional[Callable[[str], bool]] = None
    anchor: Optional[str] = None  # "^" or "$"
    edges: List[int] = field(default_factory=list)
    accept: bool = False


@dataclass(frozen=True)
class CompiledPattern:
    """An immutable Thompson NFA ready for linear-time matching."""

    source: str
    start: int
    states: Tuple[_State, ...]

    def matches(self, text: str) -> bool:
        if not isinstance(text, str):
            raise RegexLimitError("matches requires text input")
        if len(text) > MAX_INPUT_CHARS:
            raise RegexLimitError(f"input length {len(text)} exceeds {MAX_INPUT_CHARS} chars")
        n = len(text)
        states = self.states
        current: Set[int] = set()
        for pos in range(n + 1):
            current.add(self.start)
            current = _closure(states, current, pos, n)
            if any(states[sid].accept for sid in current):
                return True
            if pos == n:
                break
            ch = text[pos]
            current = {
                nxt
                for sid in current
                if (pred := states[sid].match) is not None and pred(ch)
                for nxt in states[sid].edges
            }
        return False


def _closure(states: Tuple[_State, ...], seed: Set[int], pos: int, length: int) -> Set[int]:
    """Epsilon + anchor closure at string position ``pos``."""
    out: Set[int] = set()
    stack = list(seed)
    while stack:
        sid = stack.pop()
        if sid in out:
            continue
        out.add(sid)
        st = states[sid]
        if st.match is not None:
            continue
        if st.anchor == "^" and pos != 0:
            continue
        if st.anchor == "$" and pos != length:
            continue
        stack.extend(st.edges)
    return out


@dataclass(frozen=True)
class _Frag:
    start: int
    ends: Tuple[int, ...]


class _Builder:
    def __init__(self, source: str) -> None:
        self.src = source
        self.pos = 0
        self.states: List[_State] = []

    def _new(
        self,
        *,
        match: Optional[Callable[[str], bool]] = None,
        anchor: Optional[str] = None,
        edges: Optional[List[int]] = None,
    ) -> int:
        if len(self.states) >= MAX_NFA_STATES:
            raise UnsafePatternError(f"pattern exceeds {MAX_NFA_STATES} NFA states")
        sid = len(self.states)
        self.states.append(_State(match=match, anchor=anchor, edges=list(edges or ())))
        return sid

    def _patch(self, ends: Tuple[int, ...], target: int) -> None:
        for sid in ends:
            self.states[sid].edges.append(target)

    def _peek(self) -> Optional[str]:
        return self.src[self.pos] if self.pos < len(self.src) else None

    def _take(self) -> str:
        ch = self.src[self.pos]
        self.pos += 1
        return ch

    def build(self) -> CompiledPattern:
        start_pos = self.pos
        frag = self._parse_alt(depth=0)[0]
        if self._peek() is not None:
            raise UnsafePatternError(f"unexpected {self._peek()!r} at position {self.pos - start_pos}")
        accept = self._new()
        self.states[accept].accept = True
        self._patch(frag.ends, accept)
        return CompiledPattern(source=self.src, start=frag.start, states=tuple(self.states))

    def _parse_alt(self, depth: int) -> Tuple[_Frag, bool]:
        left, l_unb = self._parse_seq(depth)
        if self._peek() != "|":
            return left, l_unb
        starts = [left.start]
        ends = list(left.ends)
        any_unb = l_unb
        while self._peek() == "|":
            self._take()
            nxt, r_unb = self._parse_seq(depth)
            starts.append(nxt.start)
            ends.extend(nxt.ends)
            any_unb = any_unb or r_unb
        split = self._new(edges=starts)
        return _Frag(split, tuple(ends)), any_unb

    def _parse_seq(self, depth: int) -> Tuple[_Frag, bool]:
        items: List[_Frag] = []
        any_unb = False
        while (ch := self._peek()) is not None and ch not in ")|":
            frag, is_unb = self._parse_quantified(depth)
            items.append(frag)
            any_unb = any_unb or is_unb
        if not items:
            empty = self._new()
            return _Frag(empty, (empty,)), False
        head = items[0]
        for nxt in items[1:]:
            self._patch(head.ends, nxt.start)
            head = _Frag(head.start, nxt.ends)
        return head, any_unb

    def _parse_quantified(self, depth: int) -> Tuple[_Frag, bool]:
        atom_start = self.pos
        atom_frag, atom_unb = self._parse_atom(depth)
        quant = self._parse_quantifier()
        if quant is None:
            return atom_frag, atom_unb
        lo, hi = quant
        if atom_frag.start == atom_frag.ends[0] and self.states[atom_frag.start].anchor is not None:
            raise UnsafePatternError("cannot quantify an anchor")
        if hi is None and atom_unb:
            raise UnsafePatternError("nested unbounded quantifier is not allowed")
        if self._peek() == "?":
            raise UnsafePatternError("lazy quantifiers are not supported")
        raw = self.src[atom_start:self.pos - self._quant_len(quant)]
        if lo == 0 and hi is None:
            return self._star(atom_frag), True
        if lo == 1 and hi is None:
            return self._plus(atom_frag), True
        if lo == 0 and hi == 1:
            return self._opt(atom_frag), atom_unb
        return self._bounded(raw, depth, lo, hi), hi is None or atom_unb

    def _quant_len(self, quant: Tuple[int, Optional[int]]) -> int:
        # Walk backward only to find closing '}' when called right after _parse_quantifier.
        ch = self.src[self.pos - 1]
        if ch in "*+?":
            return 1
        idx = self.src.rfind("{", 0, self.pos)
        return self.pos - idx

    def _star(self, frag: _Frag) -> _Frag:
        split = self._new(edges=[frag.start])
        self._patch(frag.ends, split)
        return _Frag(split, (split,))

    def _plus(self, frag: _Frag) -> _Frag:
        split = self._new(edges=[frag.start])
        self._patch(frag.ends, split)
        return _Frag(frag.start, (split,))

    def _opt(self, frag: _Frag) -> _Frag:
        split = self._new(edges=[frag.start])
        return _Frag(split, (*frag.ends, split))

    def _bounded(self, raw: str, depth: int, lo: int, hi: Optional[int]) -> _Frag:
        parts: List[_Frag] = []
        for _ in range(lo):
            parts.append(self._clone_atom(raw, depth))
        if hi is None:
            parts.append(self._star(self._clone_atom(raw, depth)))
        else:
            for _ in range(hi - lo):
                parts.append(self._opt(self._clone_atom(raw, depth)))
        if not parts:
            empty = self._new()
            return _Frag(empty, (empty,))
        head = parts[0]
        for nxt in parts[1:]:
            self._patch(head.ends, nxt.start)
            head = _Frag(head.start, nxt.ends)
        return head

    def _clone_atom(self, raw: str, depth: int) -> _Frag:
        saved_src, saved_pos = self.src, self.pos
        try:
            self.src, self.pos = raw, 0
            frag, _ = self._parse_atom(depth)
            return frag
        finally:
            self.src, self.pos = saved_src, saved_pos

    def _parse_quantifier(self) -> Optional[Tuple[int, Optional[int]]]:
        ch = self._peek()
        if ch == "*":
            self._take()
            return (0, None)
        if ch == "+":
            self._take()
            return (1, None)
        if ch == "?":
            self._take()
            return (0, 1)
        if ch != "{":
            return None
        return self._parse_brace_quant()

    def _parse_brace_quant(self) -> Tuple[int, Optional[int]]:
        self._take()
        lo = self._read_uint()
        if lo is None:
            raise UnsafePatternError("invalid {m,n} quantifier")
        if self._peek() == "}":
            self._take()
            self._check_repeat(lo, lo)
            return (lo, lo)
        if self._peek() != ",":
            raise UnsafePatternError("expected ',' or '}' in quantifier")
        self._take()
        hi = self._read_uint()
        if self._peek() != "}":
            raise UnsafePatternError("unclosed '{' quantifier")
        self._take()
        self._check_repeat(lo, hi)
        return (lo, hi)

    def _read_uint(self) -> Optional[int]:
        start = self.pos
        while (ch := self._peek()) is not None and ch.isdigit():
            self._take()
        return int(self.src[start:self.pos]) if self.pos > start else None

    @staticmethod
    def _check_repeat(lo: int, hi: Optional[int]) -> None:
        if lo > MAX_REPEAT or (hi is not None and (hi > MAX_REPEAT or hi < lo)):
            raise UnsafePatternError(f"quantifier bounds must be in 0..{MAX_REPEAT} with m <= n")

    def _parse_atom(self, depth: int) -> Tuple[_Frag, bool]:
        ch = self._peek()
        if ch is None:
            raise UnsafePatternError("unexpected end of pattern")
        if ch == "(":
            return self._parse_group(depth)
        if ch == "[":
            return self._parse_class(), False
        if ch == "^" or ch == "$":
            self._take()
            sid = self._new(anchor=ch)
            return _Frag(sid, (sid,)), False
        if ch == ".":
            self._take()
            sid = self._new(match=lambda c: c != "\n")
            return _Frag(sid, (sid,)), False
        if ch == "\\":
            sid = self._new(match=self._parse_escape())
            return _Frag(sid, (sid,)), False
        if ch in "*+?{":
            raise UnsafePatternError(f"nothing to repeat before {ch!r}")
        if ch in ")]}":
            raise UnsafePatternError(f"unexpected {ch!r}")
        self._take()
        sid = self._new(match=lambda c, lit=ch: c == lit)
        return _Frag(sid, (sid,)), False

    def _parse_group(self, depth: int) -> Tuple[_Frag, bool]:
        if depth >= 16:
            raise UnsafePatternError("group nesting depth exceeded")
        self._take()
        if self._peek() == "?":
            self._take()
            if self._peek() != ":":
                raise UnsafePatternError("lookarounds and inline flags are not supported")
            self._take()
        frag, is_unb = self._parse_alt(depth + 1)
        if self._peek() != ")":
            raise UnsafePatternError("unclosed '(' group")
        self._take()
        return frag, is_unb

    def _parse_escape(self) -> Callable[[str], bool]:
        self._take()
        ch = self._peek()
        if ch is None:
            raise UnsafePatternError("trailing backslash")
        self._take()
        if ch.isdigit():
            raise UnsafePatternError("backreferences are not supported")
        if ch in _CLASS_PREDS:
            return _CLASS_PREDS[ch]
        if ch in _ESCAPES:
            lit = _ESCAPES[ch]
            return lambda c, target=lit: c == target
        if ch in _META or ch == "-":
            return lambda c, target=ch: c == target
        raise UnsafePatternError(f"unsupported escape \\{ch}")

    def _parse_class(self) -> _Frag:
        self._take()
        negated = self._peek() == "^"
        if negated:
            self._take()
        preds = self._read_class_items()
        if not preds:
            raise UnsafePatternError("empty character class")
        sid = self._new(match=lambda c, ps=tuple(preds), neg=negated: neg != any(p(c) for p in ps))
        return _Frag(sid, (sid,))

    def _read_class_items(self) -> List[Callable[[str], bool]]:
        preds: List[Callable[[str], bool]] = []
        while (ch := self._peek()) is not None and (ch != "]" or not preds):
            preds.append(self._read_class_item())
        if self._peek() != "]":
            raise UnsafePatternError("unclosed '[' character class")
        self._take()
        return preds

    def _read_class_item(self) -> Callable[[str], bool]:
        ch = self._take()
        if ch == "\\":
            return self._read_class_escape()
        if self._peek() == "-" and self.pos + 1 < len(self.src) and self.src[self.pos + 1] != "]":
            self._take()
            end_ch = self._read_range_end()
            if ord(ch) > ord(end_ch):
                raise UnsafePatternError(f"invalid character range {ch}-{end_ch}")
            lo, hi = ord(ch), ord(end_ch)
            return lambda c, a=lo, b=hi: a <= ord(c) <= b
        return lambda c, lit=ch: c == lit

    def _read_class_escape(self) -> Callable[[str], bool]:
        nxt = self._peek()
        if nxt is None:
            raise UnsafePatternError("trailing backslash in character class")
        self._take()
        if nxt.isdigit():
            raise UnsafePatternError("backreferences are not supported")
        if nxt in _CLASS_PREDS:
            return _CLASS_PREDS[nxt]
        target = _ESCAPES.get(nxt, nxt)
        if nxt not in _ESCAPES and nxt not in _META and nxt != "-":
            raise UnsafePatternError(f"unsupported escape \\{nxt}")
        return lambda c, lit=target: c == lit

    def _read_range_end(self) -> str:
        end = self._take()
        if end != "\\":
            return end
        nxt = self._peek()
        if nxt is None or nxt in _CLASS_PREDS or nxt.isdigit():
            raise UnsafePatternError("invalid range endpoint")
        self._take()
        return _ESCAPES.get(nxt, nxt)


@lru_cache(maxsize=256)
def compile_pattern(pattern: str) -> CompiledPattern:
    """Compile and cache ``pattern`` as a linear-time Thompson NFA."""
    if not isinstance(pattern, str) or not pattern:
        raise UnsafePatternError("pattern must be a non-empty string")
    if len(pattern) > MAX_PATTERN_CHARS:
        raise UnsafePatternError(f"pattern exceeds {MAX_PATTERN_CHARS} characters")
    return _Builder(pattern).build()


def matches(pattern: str, text: str) -> bool:
    """Return True if ``pattern`` matches anywhere in ``text`` in linear time."""
    return compile_pattern(pattern).matches(text)


__all__ = [
    "CompiledPattern",
    "MAX_INPUT_CHARS",
    "MAX_NFA_STATES",
    "MAX_PATTERN_CHARS",
    "RegexLimitError",
    "UnsafePatternError",
    "compile_pattern",
    "matches",
]
