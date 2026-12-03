"""PRD-290 §5.4 (US-201) — a module's room kinds, read from the file of its ``rooms`` part.

A ``rooms`` data part lists exactly one file, an ``automatos-room-kinds/v1`` document:

```json
{"format": "automatos-room-kinds/v1",
 "kinds": [{"name": "review", "label": "Review", "agents": ["<externalId>"], "auto": true}]}
```

``check_room_kinds`` reads every such file when a package is added with all its files (``content.check_content``),
first its **shape** with the bundle format's spec helpers and ``check_value`` (a key the format does not have, at any
depth, is refused), then its **meaning**:

* ``kinds``: 1 to ``KINDS_MAX`` kinds; each ``name`` once across the module's rooms files;
* ``name``: a lower-case letter, then up to 31 lower-case letters, digits or hyphens; and the kind's full name,
  ``<module id>/<name>``, fits a room's kind (``core.models.rooms.ROOM_KIND_MAX``);
* ``label``: plain text of 1 to ``LABEL_MAX`` characters that shows something and holds no control character;
* ``agents`` (optional, default none): up to ``AGENTS_MAX`` externalIds, each once, each one of THIS module's agent
  documents (``brings.check_brought``'s agents);
* ``auto`` (optional, default false): true or false: whether Auto joins a room of the kind.

The first problem is ``ManifestRefused("rooms", sentence)`` naming the file; nothing is stored then.

``stored_room_kinds(db, package, manifest)`` reads a stored package's kinds, each file once per process by the path
and sha256 the manifest lists for it (``kinds_cache``). A file that no longer reads is logged, and the module then
offers no kind.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Collection, Dict, Mapping, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from core.models.module_host import ModulePackage
from core.models.rooms import ROOM_KIND_MAX
from services.described_pages.labels import label_problem
from services.marketplace_bundles.errors import BundleError
from services.marketplace_bundles.schema import EXTERNAL_ID_LENGTH, EXTERNAL_ID_PATTERN, choice, flag, listing, obj, text
from services.marketplace_bundles.validate import check_value
from services.module_host.errors import ManifestRefused, shown
from services.module_host.manifest import ROOMS_SOCKET, Manifest, Part, PartFile

logger = logging.getLogger(__name__)

ROOM_KINDS_FORMAT = "automatos-room-kinds/v1"
REFUSAL_CODE = "rooms"
KIND_SEPARATOR = "/"
KIND_NAME_MAX = 32
KIND_NAME_PATTERN = r"[a-z][a-z0-9-]{0,31}"
KINDS_MAX = 20
LABEL_MAX = 60
AGENTS_MAX = 20
CACHE_SIZE = 256
WHERE = "document"
_KIND_NAME = re.compile(KIND_NAME_PATTERN)

ONE_FILE = ("{field} lists {count} files: a rooms part lists exactly one, its automatos-room-kinds/v1 document.")
NOT_JSON = "The rooms file {path} is not a JSON document."
NOT_STORED = "The rooms file {path} is not stored with the package."
OFF_FORMAT = "The rooms file {path} is off the format automatos-room-kinds/v1: {problem}"
NAME_TOO_LONG = ("The rooms file {path} names a kind {name}, and {full} is longer than a room's kind takes "
                 "({limit} characters): give it a shorter name.")
NAMED_TWICE = "The rooms file {path} names the kind {name} a second time: each kind's name appears once in the module."
BAD_LABEL = ("The rooms file {path} gives the kind {name} a label that shows nothing or holds a control character: a "
             "label is plain text a person can read.")
AGENT_TWICE = "The rooms file {path} lists the agent {value} twice in the kind {name}: each appears once."
NOT_AN_AGENT = ("The rooms file {path} puts the agent {value} in the kind {name}, and it is not one of the module's "
                "agent documents: a kind names the module's own agents by their externalId.")

KIND_SPEC = obj({
    "name": text(KIND_NAME_MAX, min_len=1, pattern=KIND_NAME_PATTERN),
    "label": text(LABEL_MAX, min_len=1),
    "agents": listing(text(EXTERNAL_ID_LENGTH, pattern=EXTERNAL_ID_PATTERN), AGENTS_MAX),
    "auto": flag(),
}, optional=("agents", "auto"))
DOCUMENT_SPEC = obj({"format": choice((ROOM_KINDS_FORMAT,)), "kinds": listing(KIND_SPEC, KINDS_MAX, min_items=1)})


@dataclass(frozen=True)
class RoomKind:
    """A module's room kind: its full name (``<module id>/<name>``, the room's ``room_kind``), the module, its own
    name, its label, the externalIds of the agents it adds, whether Auto joins, and the file that declares it."""

    kind: str
    module_id: str
    name: str
    label: str
    agents: Tuple[str, ...]
    auto: bool
    path: str

    def view(self) -> Dict[str, Any]:
        """The kind as the Rooms page offers it."""
        return {"name": self.kind, "label": self.label, "module": self.module_id, "auto": self.auto,
                "agents": len(self.agents)}


def full_kind(module_id: str, name: str) -> str:
    """``<module id>/<name>``: the kind a room of this module's kind ``name`` carries."""
    return f"{module_id}{KIND_SEPARATOR}{name}"


def split_kind(kind: Any) -> Optional[Tuple[str, str]]:
    """``(module id, name)`` for a text on the grammar ``<module id>/<name>`` that fits ``ROOM_KIND_MAX``; None
    otherwise. Whether that module is known, or on, is not asked here."""
    from services.module_host.ids import is_module_id

    if not isinstance(kind, str) or len(kind) > ROOM_KIND_MAX or KIND_SEPARATOR not in kind:
        return None
    module_id, _, name = kind.partition(KIND_SEPARATOR)
    if not is_module_id(module_id) or _KIND_NAME.fullmatch(name) is None:
        return None
    return module_id, name


def rooms_parts(manifest: Manifest) -> Tuple[Part, ...]:
    """The manifest's ``rooms`` parts, in its order."""
    return tuple(part for part in manifest.parts if part.socket == ROOMS_SOCKET)


def check_room_kinds(manifest: Manifest, files: Mapping[str, str],
                     agent_ids: Optional[Collection[str]]) -> Tuple[RoomKind, ...]:
    """Every rooms file of the manifest read and checked (module docstring), the kinds in its order. ``agent_ids``
    are the externalIds of the module's agent documents; None skips that one check (a stored package's, checked
    when it was added). ``ManifestRefused('rooms')`` naming the first file that breaks a rule."""
    kinds: Tuple[RoomKind, ...] = ()
    for part_index, part in enumerate(rooms_parts(manifest)):
        if len(part.files) != 1:
            raise ManifestRefused(REFUSAL_CODE, ONE_FILE.format(
                field=f"bundle.module.parts[{part_index}].files", count=len(part.files)))
        listed = part.files[0]
        kinds += read_kinds(manifest.id, listed, files.get(listed.path, ""))
    _check_names_once(kinds)
    if agent_ids is not None:
        for kind in kinds:
            _check_agents(kind, frozenset(agent_ids))
    return kinds


def read_kinds(module_id: str, listed: PartFile, body: str) -> Tuple[RoomKind, ...]:
    """The kinds of one rooms file (shape, names, labels, each agent once), kept by its path and sha256."""
    key = (module_id, listed.path, listed.sha256)
    cached = kinds_cache.get(key)
    if cached is not None:
        return cached
    document = _document(listed.path, body)
    kinds = tuple(_kind(module_id, listed.path, item) for item in document["kinds"])
    kinds_cache.put(key, kinds)
    return kinds


def _refused(message: str, **values: Any) -> ManifestRefused:
    return ManifestRefused(REFUSAL_CODE, message.format(**{k: shown(v) for k, v in values.items()}))


def _document(path: str, body: str) -> Mapping[str, Any]:
    try:
        document = json.loads(body)
    except ValueError:
        raise _refused(NOT_JSON, path=path) from None
    try:
        check_value(document, DOCUMENT_SPEC, WHERE)
    except BundleError as error:
        raise ManifestRefused(REFUSAL_CODE, OFF_FORMAT.format(path=shown(path), problem=error.message)) from None
    return document


def _kind(module_id: str, path: str, item: Mapping[str, Any]) -> RoomKind:
    name, label = item["name"], item["label"]
    kind = full_kind(module_id, name)
    if len(kind) > ROOM_KIND_MAX:
        raise ManifestRefused(REFUSAL_CODE, NAME_TOO_LONG.format(path=shown(path), name=shown(name), full=shown(kind),
                                                                 limit=ROOM_KIND_MAX))
    if label_problem(label) is not None:
        raise _refused(BAD_LABEL, path=path, name=name)
    agents = tuple(item.get("agents", ()))
    twice = next((agent for index, agent in enumerate(agents) if agent in agents[:index]), None)
    if twice is not None:
        raise _refused(AGENT_TWICE, path=path, value=twice, name=name)
    return RoomKind(kind=kind, module_id=module_id, name=name, label=label, agents=agents,
                    auto=bool(item.get("auto", False)), path=path)


def _check_names_once(kinds: Sequence[RoomKind]) -> None:
    seen = set()
    for kind in kinds:
        if kind.name in seen:
            raise _refused(NAMED_TWICE, path=kind.path, name=kind.name)
        seen.add(kind.name)


def _check_agents(kind: RoomKind, agent_ids: frozenset) -> None:
    for agent in kind.agents:
        if agent not in agent_ids:
            raise _refused(NOT_AN_AGENT, path=kind.path, value=agent, name=kind.name)


# --------------------------------------------------------------------------- a stored package's kinds


class _KindsCache:
    """A bounded map of (module id, path, sha256) to the kinds read from that file, safe across threadpool
    workers."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._items: "OrderedDict[Tuple[str, str, str], Tuple[RoomKind, ...]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Tuple[str, str, str]) -> Optional[Tuple[RoomKind, ...]]:
        with self._lock:
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
            return found

    def put(self, key: Tuple[str, str, str], value: Tuple[RoomKind, ...]) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self._size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


kinds_cache = _KindsCache(CACHE_SIZE)


def stored_room_kinds(db: Session, package: ModulePackage, manifest: Manifest,
                      left_out: Sequence[Part] = ()) -> Tuple[RoomKind, ...]:
    """The kinds the stored ``package`` offers, less those of a part left out (it waits for an absent optional
    module); () for a package stored without all its files, or whose rooms file no longer reads (logged)."""
    parts = [part for part in rooms_parts(manifest) if part not in left_out]
    if not parts or not package.all_files_stored:
        return ()
    listed = [item for part in parts for item in part.files]
    missing = [item for item in listed if kinds_cache.get((manifest.id, item.path, item.sha256)) is None]
    texts = _texts(db, package.module_id, missing)
    try:
        return tuple(kind for item in listed for kind in _file_kinds(db, package.module_id, manifest.id, item, texts))
    except ManifestRefused as refused:
        logger.warning("[module-host] the room kinds of %s no longer read (%s): it offers none", package.module_id,
                       refused.message)
        return ()


def _file_kinds(db: Session, module_id: str, manifest_id: str, listed: PartFile,
                texts: Mapping[str, str]) -> Tuple[RoomKind, ...]:
    """The kinds of one stored rooms file: from the cache; else from its text in ``texts``; else (it was cached when
    ``texts`` was read, and evicted since) from its text read again. A text the package does not hold is refused,
    never read as an empty document."""
    cached = kinds_cache.get((manifest_id, listed.path, listed.sha256))
    if cached is not None:
        return cached
    body = texts.get(listed.path)
    if body is None:
        body = _texts(db, module_id, [listed]).get(listed.path)
    if body is None:
        raise _refused(NOT_STORED, path=listed.path)
    return read_kinds(manifest_id, listed, body)


def _texts(db: Session, module_id: str, missing: Sequence[PartFile]) -> Dict[str, str]:
    """The stored texts of ``missing``, read as one JSON value each in one statement; {} when none is missing."""
    if not missing:
        return {}
    columns = [ModulePackage.files[item.path].astext for item in missing]
    row = db.query(*columns).filter(ModulePackage.module_id == module_id).first()
    if row is None:
        return {}
    return {item.path: body for item, body in zip(missing, row) if isinstance(body, str)}


__all__ = [
    "KINDS_MAX", "KIND_SEPARATOR", "ROOM_KINDS_FORMAT", "RoomKind", "check_room_kinds", "full_kind", "kinds_cache",
    "read_kinds", "rooms_parts", "split_kind", "stored_room_kinds",
]
