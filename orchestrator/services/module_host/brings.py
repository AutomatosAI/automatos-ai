"""PRD-290 §5.2 (US-102) — what a module brings: the agent, Playbook and skill files of its ``marketplace-item`` part.

A ``marketplace-item`` part of data form lists files of two kinds:

* **a bundle document** (JSON text): an agent or a Playbook, checked with the Marketplace's own check
  (``marketplace_bundles.validate_bundle``). A plugin document is refused: a module's skill travels as a SKILL.md
  file, because a plugin document carries no skill text and its required ``scan`` is Automatos Cloud's verdict,
  which a module's author cannot honestly write. Any other type is refused too;
* **a SKILL.md file** (any path whose last segment is ``SKILL.md``): the frontmatter a workspace skill reads
  (``name``, required; ``description``, ``category``, ``tags``, ``version``) and one key of the module's own,
  ``agents``: who gets the skill, each an externalId of one of the module's agent documents or the word ``auto``.
  The static scanner a workspace skill passes (``plugin_security_scanner.quick_scan``) reads it: a critical finding
  refuses it, as ``POST /api/workspaces/{id}/skills/create`` does.

``check_brought`` reads every file of the part when a package is added with all its files (``content.check_content``)
and checks them together: no externalId twice, no two agents of one name, no two skills of one name, a Playbook's
agents only ``{"item": <externalId>}`` of the module's own agent documents, and a skill's ``agents`` only those or
``auto``. The first problem refuses the package (``ManifestRefused`` code ``item``) with a sentence that names the
file; nothing is stored then.

``read_item`` reads one file. Its answer depends on the file's path and text only, so it is kept per process by the
sha256 the manifest lists for the file (``brought_cache``): a stored package's documents are read once per process,
and never on a module that brings nothing.

Pure: no database, no route, nothing stored.
"""
from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

from services.marketplace_bundles.canonical import local_version, revision_of
from services.marketplace_bundles.errors import BundleError
from services.marketplace_bundles.validate import validate_bundle
from services.module_host.errors import ManifestRefused, shown
from services.module_host.manifest import Manifest, PartFile

ITEM_SOCKET = "marketplace-item"
SKILL_FILE_NAME = "SKILL.md"
KIND_AGENT, KIND_PLAYBOOK, KIND_SKILL = "agent", "playbook", "skill"
BUNDLE_KINDS = (KIND_AGENT, KIND_PLAYBOOK)
PLUGIN_TYPE = "plugin"
AUTO = "auto"
SKILL_AGENTS_KEY = "agents"
SKILL_NAME_MAX = 255
REFUSAL_CODE = "item"
CRITICAL = "critical"
ITEM_REF = "item"
CACHE_SIZE = 1024

NOT_JSON = ("The file {path} is not a JSON bundle document. A module brings its agents and Playbooks as bundle "
            "documents, and its skills as SKILL.md files.")
NOT_PASSED = "The file {path} is not a document the Marketplace's check passes: {problem}"
PLUGIN_REFUSED = ("The file {path} is a plugin document. A module's skill travels as a SKILL.md file: a plugin "
                  "document carries no skill text, and its scan is Automatos Cloud's verdict, which a module "
                  "cannot give itself.")
OTHER_TYPE = ("The file {path} is a bundle of type {kind}. A module brings agent and Playbook documents, and "
              "SKILL.md files.")
BAD_VERSION = "The file {path} has a version that can't be recorded here."
ID_TWICE = "The file {path} has the externalId of another of the module's documents: each has its own."
AGENT_NAME_TWICE = "The file {path} names its agent {name}, as another of the module's agents is named: each has its own name."
SKILL_NAME_TWICE = "The file {path} names its skill {name}, as another of the module's skills is named: each has its own name."
FOREIGN_AGENT = ("The file {path} names an agent ({local_id}) that is not one of the module's own agent documents. "
                 "A module's Playbook runs the module's agents, each named {{\"item\": <its externalId>}}.")
NO_FRONTMATTER = ("The file {path} has no frontmatter it can read. A module's SKILL.md starts with a --- block that "
                  "names the skill (name:).")
NO_SKILL_NAME = "The file {path} names no skill: its frontmatter's name is text of 1 to 255 characters."
BAD_AGENTS = ("The file {path} lists who gets the skill (agents:) as something other than a list of the module's "
              "agent documents, by externalId, or auto.")
UNKNOWN_SKILL_AGENT = ("The file {path} gives the skill to {value}, which is neither one of the module's agent "
                       "documents (by its externalId) nor auto.")
SKILL_BLOCKED = ("The file {path} holds something the skill scanner blocks ({what}, line {line}). Remove it, then "
                 "add the package again.")


@dataclass(frozen=True)
class ModuleSkill:
    """A SKILL.md a module brings: its name, its whole text (frontmatter and body, as a workspace skill stores it),
    the frontmatter's fields, who gets it (externalIds and/or ``auto``) and the rest of its frontmatter."""

    name: str
    text: str
    description: str
    category: Optional[str]
    tags: Optional[Tuple[str, ...]]
    version: Optional[str]
    agents: Tuple[str, ...]
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class Brought:
    """One file a module brings: its path and kind, the name a person sees, its key (an agent's or a Playbook's
    externalId, a skill's name), and for a bundle document the document, its revision and the version its rows
    carry; for a skill, the skill."""

    path: str
    kind: str
    name: str
    key: str
    document: Optional[Mapping[str, Any]] = None
    revision: Optional[str] = None
    version: Optional[str] = None
    skill: Optional[ModuleSkill] = None

    def preview(self, agent_names: Mapping[str, str] = MappingProxyType({})) -> Dict[str, Any]:
        """What the Modules screen shows before switching on: its kind, name and key; for an agent, what it carries
        (``agent_carries``); for a skill, who it is given to (``skill_given``), its agents named by ``agent_names``
        (the module's agent documents' names by externalId)."""
        shown: Dict[str, Any] = {"kind": self.kind, "name": self.name, "key": self.key}
        if self.kind == KIND_AGENT and self.document is not None:
            return {**shown, **agent_carries(self.document)}
        if self.kind == KIND_SKILL and self.skill is not None:
            return {**shown, **skill_given(self.skill, agent_names)}
        return shown


def agent_carries(document: Mapping[str, Any]) -> Dict[str, Any]:
    """What an agent document brings with it, as a person sees it before switching on: the apps and plugins it
    names, the shared persona it names (its slug, or None), and whether it carries a prompt of its own."""
    body = document.get(KIND_AGENT) or {}
    prompt = body.get("prompt") or {}
    return {"apps": [str(app) for app in body.get("apps") or []],
            "plugins": [str(plugin) for plugin in body.get("plugins") or []],
            "persona": body.get("persona") or None,
            "own_prompt": bool(prompt.get("custom") and str(prompt.get("text") or "").strip())}


def skill_given(skill: "ModuleSkill", agent_names: Mapping[str, str]) -> Dict[str, Any]:
    """Who a module's skill is given to: the module's agents by name, and whether it is given to Auto."""
    return {"given_to": [agent_names.get(agent, agent) for agent in skill.agents if agent != AUTO],
            "gives_to_auto": AUTO in skill.agents}


class _BroughtCache:
    """A bounded map of (path, sha256) to the file read from that text, safe across threadpool workers."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._items: "OrderedDict[Tuple[str, str], Brought]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Tuple[str, str]) -> Optional[Brought]:
        with self._lock:
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
            return found

    def put(self, key: Tuple[str, str], value: Brought) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


brought_cache = _BroughtCache(CACHE_SIZE)


def item_files(manifest: Manifest) -> Tuple[PartFile, ...]:
    """The files of the manifest's ``marketplace-item`` parts, in its order."""
    return tuple(listed for part in manifest.parts if part.socket == ITEM_SOCKET for listed in part.files)


def is_skill_file(path: str) -> bool:
    """Whether ``path`` names a SKILL.md file."""
    return path.rsplit("/", 1)[-1] == SKILL_FILE_NAME


def read_item(listed: PartFile, text: str) -> Brought:
    """The file ``listed`` (whose text, ``text``, matched its sha256), read; kept by its path and sha256.
    ``ManifestRefused`` ('item') naming the file when it is not a document a module may bring."""
    key = (listed.path, listed.sha256)
    cached = brought_cache.get(key)
    if cached is not None:
        return cached
    read = _read_skill(listed.path, text) if is_skill_file(listed.path) else _read_bundle(listed.path, text)
    brought_cache.put(key, read)
    return read


def check_brought(manifest: Manifest, files: Mapping[str, str]) -> Tuple[Brought, ...]:
    """Every file of the manifest's ``marketplace-item`` parts read (``read_item``) and checked together (module
    docstring). ``ManifestRefused`` ('item') naming the first file that breaks a rule."""
    return checked_together(tuple(read_item(listed, files[listed.path]) for listed in item_files(manifest)))


def checked_together(brought: Tuple[Brought, ...]) -> Tuple[Brought, ...]:
    """The files a module brings, each already read, checked together: each key and name once, each Playbook's
    agents and each skill's agents the module's own. ``ManifestRefused`` ('item') naming the first file that breaks
    a rule."""
    _check_keys(brought)
    agent_ids = frozenset(item.key for item in brought if item.kind == KIND_AGENT)
    for item in brought:
        if item.kind == KIND_PLAYBOOK:
            _check_playbook_agents(item, agent_ids)
        elif item.kind == KIND_SKILL:
            _check_skill_agents(item, agent_ids)
    return brought


def _refused(message: str, **values: Any) -> ManifestRefused:
    return ManifestRefused(REFUSAL_CODE, message.format(**{k: shown(v) for k, v in values.items()}))


def _read_bundle(path: str, text: str) -> Brought:
    try:
        document = json.loads(text)
    except ValueError:
        raise _refused(NOT_JSON, path=path) from None
    try:
        bundle = validate_bundle(document)
        revision = revision_of(bundle)
    except BundleError as error:
        raise ManifestRefused(REFUSAL_CODE, NOT_PASSED.format(path=shown(path), problem=error.message)) from None
    kind = bundle["type"]
    if kind == PLUGIN_TYPE:
        raise _refused(PLUGIN_REFUSED, path=path)
    if kind not in BUNDLE_KINDS:
        raise _refused(OTHER_TYPE, path=path, kind=kind)
    try:
        version = local_version(bundle["version"], revision)
    except BundleError:
        raise _refused(BAD_VERSION, path=path) from None
    return Brought(path=path, kind=kind, name=bundle["name"], key=bundle["externalId"],
                   document=MappingProxyType(bundle), revision=revision, version=version)


def _read_skill(path: str, text: str) -> Brought:
    frontmatter = _frontmatter(path, text)
    name = frontmatter.get("name")
    if not isinstance(name, str) or not 0 < len(name.strip()) <= SKILL_NAME_MAX:
        raise _refused(NO_SKILL_NAME, path=path)
    agents = frontmatter.get(SKILL_AGENTS_KEY, [])
    if not isinstance(agents, list) or not all(isinstance(agent, str) for agent in agents):
        raise _refused(BAD_AGENTS, path=path)
    _scan(path, text)
    skill = ModuleSkill(
        name=name.strip(), text=text, description=_text_or_none(frontmatter.get("description")) or "",
        category=_text_or_none(frontmatter.get("category")), tags=_tags(frontmatter.get("tags")),
        version=_text_or_none(frontmatter.get("version")), agents=tuple(dict.fromkeys(agents)),
        metadata=MappingProxyType({k: v for k, v in frontmatter.items() if k != SKILL_AGENTS_KEY}),
    )
    return Brought(path=path, kind=KIND_SKILL, name=skill.name, key=skill.name, skill=skill)


def _frontmatter(path: str, text: str) -> Dict[str, Any]:
    """The SKILL.md's frontmatter as a mapping (the reader workspace skills use); refused when it has none."""
    from modules.agents.services.skill_loader import parse_yaml_frontmatter

    data, _body = parse_yaml_frontmatter(text)
    if not isinstance(data, dict):
        raise _refused(NO_FRONTMATTER, path=path)
    return data


def _scan(path: str, text: str) -> None:
    """The static scanner a workspace skill passes: its first critical finding refuses the file."""
    from core.services.plugin_security_scanner import quick_scan

    blocking = [finding for finding in quick_scan(text, filename=path) if finding.severity == CRITICAL]
    if blocking:
        first = blocking[0]
        raise ManifestRefused(REFUSAL_CODE, SKILL_BLOCKED.format(path=shown(path), what=first.description,
                                                                  line=first.line))


def _text_or_none(value: Any) -> Optional[str]:
    return str(value) if isinstance(value, (str, int, float)) and str(value).strip() else None


def _tags(value: Any) -> Optional[Tuple[str, ...]]:
    if not isinstance(value, list):
        return None
    return tuple(str(tag) for tag in value if isinstance(tag, (str, int, float)))


def _check_keys(brought: Tuple[Brought, ...]) -> None:
    """No externalId twice; no two agents of one name; no two skills of one name (any case for names)."""
    seen_ids: set = set()
    seen_names: Dict[str, set] = {KIND_AGENT: set(), KIND_SKILL: set()}
    for item in brought:
        if item.kind in BUNDLE_KINDS:
            if item.key in seen_ids:
                raise _refused(ID_TWICE, path=item.path)
            seen_ids.add(item.key)
        names = seen_names.get(item.kind)
        if names is None:
            continue
        if item.name.lower() in names:
            message = AGENT_NAME_TWICE if item.kind == KIND_AGENT else SKILL_NAME_TWICE
            raise _refused(message, path=item.path, name=item.name)
        names.add(item.name.lower())


def _check_playbook_agents(item: Brought, agent_ids: frozenset) -> None:
    """Each of the Playbook's agents is ``{"item": <externalId>}`` of one of the module's agent documents. A
    reference of any other shape (not an object, or an ``item`` that is not text, such as a list) is refused the
    same way, naming the file."""
    refs: Any = item.document[KIND_PLAYBOOK]["agents"]
    for local_id, ref in (refs.items() if isinstance(refs, Mapping) else [(KIND_PLAYBOOK, refs)]):
        found = ref.get(ITEM_REF) if isinstance(ref, Mapping) else None
        if not isinstance(found, str) or found not in agent_ids:
            raise _refused(FOREIGN_AGENT, path=item.path, local_id=local_id)


def _check_skill_agents(item: Brought, agent_ids: frozenset) -> None:
    """Each of the skill's ``agents`` is one of the module's agent documents, by externalId, or ``auto``."""
    for agent in item.skill.agents:
        if agent != AUTO and agent not in agent_ids:
            raise _refused(UNKNOWN_SKILL_AGENT, path=item.path, value=agent)


def previews(brought: Tuple[Brought, ...]) -> List[Dict[str, Any]]:
    """What switching on adds, as the Modules screen shows it (``Brought.preview``), in the manifest's order."""
    names = {item.key: item.name for item in brought if item.kind == KIND_AGENT}
    return [item.preview(names) for item in brought]


__all__ = [
    "AUTO", "Brought", "ITEM_SOCKET", "KIND_AGENT", "KIND_PLAYBOOK", "KIND_SKILL", "ModuleSkill", "agent_carries",
    "brought_cache", "check_brought", "checked_together", "is_skill_file", "item_files", "previews", "read_item",
    "skill_given",
]
