"""Read YAML into plain values, and remember the line each one came from.

Stricter than a plain safe load, because people and models write these files: a field given twice, an alias, a tag and a
date that quietly becomes something else are all refused or left as text. Only ``true`` and ``false`` are yes and no."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

import yaml

from services.workflow_engine.format.errors import BadWorkflow, Path
from services.workflow_engine.format.spec import MAX_BYTES, MAX_DEPTH, MAX_NODES

Lines = Dict[Path, int]

_ADDRESS = re.compile(r"\b[a-z][a-z0-9+.-]{1,20}://", re.I)
_SECRET = re.compile(
    r"-----BEGIN|\b(?:gh[posu]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|sk-[A-Za-z0-9_-]{16,}|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|AKIA[A-Z0-9]{12,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
    r"|\b(?:password|passwd|secret|token|api[ _-]?key|client[ _-]?secret)\b['\"]?\s*[:=]\s*['\"]?[^\s$'\"{,}]{6,}", re.I)
_PLAIN = (("tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$"), "tf"),
          ("tag:yaml.org,2002:int", re.compile(r"^-?(?:0|[1-9][0-9]*)$"), "-0123456789"),
          ("tag:yaml.org,2002:float", re.compile(r"^-?(?:0|[1-9][0-9]*)\.[0-9]+$"), "-0123456789"),
          ("tag:yaml.org,2002:null", re.compile(r"^(?:~|null|)$"), ["~", "n", ""]))
_KNOWN = {tag for tag, _, _ in _PLAIN} | {"tag:yaml.org,2002:" + kind for kind in ("str", "map", "seq")}


class _Loader(yaml.SafeLoader):
    """Safe, bounded, and with no words that mean something they do not say."""

    yaml_implicit_resolvers: Dict[str, List[Tuple[str, Any]]] = {}

    def __init__(self, stream: Any) -> None:
        super().__init__(stream)
        self._nodes, self._depth = 0, 0

    def compose_node(self, parent: Any, index: Any) -> Any:
        event = self.peek_event()
        line = event.start_mark.line + 1
        if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None):
            raise BadWorkflow("this file uses an anchor or an alias. Write the value out", line)
        self._nodes += 1
        self._depth += 1
        if self._nodes > MAX_NODES or self._depth > MAX_DEPTH:
            raise BadWorkflow("this file is too big or too deep to be a workflow", line)
        node = super().compose_node(parent, index)
        self._depth -= 1
        return node


for _tag, _pattern, _first in _PLAIN:
    _Loader.add_implicit_resolver(_tag, _pattern, list(_first))


def read(text: str) -> Tuple[Any, Lines]:
    """The file's values, and the line of each by its path."""
    if len(text.encode("utf-8", "replace")) > MAX_BYTES:
        raise BadWorkflow(f"this file is over {MAX_BYTES // 1024} KB")
    loader = _Loader(text)
    try:
        node = loader.get_single_node()
        if node is None:
            raise BadWorkflow("this file is empty")
        lines: Lines = {}
        return _value(loader, node, (), lines), lines
    except yaml.YAMLError as problem:
        mark = getattr(problem, "problem_mark", None)
        said = getattr(problem, "problem", None) or "it is not valid YAML"
        raise BadWorkflow(f"this file cannot be read: {said}", mark.line + 1 if mark else None) from problem
    finally:
        loader.dispose()


def refuse_leaks(text: str) -> None:
    """For a file that is being saved. ``read`` does not ask: what counts as a secret may grow, and a saved file has to open."""
    for pattern, what in ((_SECRET, "a secret"), (_ADDRESS, "an address")):
        if found := pattern.search(text):
            line = text.count("\n", 0, found.start()) + 1
            raise BadWorkflow(f"this looks like {what}. Name a connection instead", line)


def node_at(text: str, path: Path) -> yaml.ScalarNode:
    """The one value at ``path`` as it stands in ``text``, with where it starts and ends. ``text`` has been read before."""
    loader = _Loader(text)
    try:
        node: Any = loader.get_single_node()
        for key in path:
            node = node.value[key] if isinstance(node, yaml.SequenceNode) else next(one for name, one in node.value if name.value == key)
        return node
    finally:
        loader.dispose()


def _value(loader: _Loader, node: Any, path: Path, lines: Lines) -> Any:
    line = lines[path] = node.start_mark.line + 1
    if node.tag not in _KNOWN:
        raise BadWorkflow(f"this file uses the tag {node.tag}. Leave it out", line)
    if isinstance(node, yaml.SequenceNode):
        return [_value(loader, one, (*path, number), lines) for number, one in enumerate(node.value)]
    if not isinstance(node, yaml.MappingNode):
        return loader.construct_object(node)
    found: Dict[str, Any] = {}
    for key_node, value_node in node.value:
        key, here = key_node.value, key_node.start_mark.line + 1
        if not isinstance(key_node, yaml.ScalarNode):
            raise BadWorkflow("a field's name has to be one word", here)
        if key in found:
            raise BadWorkflow(f"{key} is given twice", here)
        found[key] = _value(loader, value_node, (*path, key), lines)
        lines[(*path, key)] = here
    return found


def line_of(lines: Lines, path: Path) -> int:
    """The line of ``path``, or of the nearest thing around it."""
    while path and path not in lines:
        path = path[:-1]
    return lines.get(path, 1)
