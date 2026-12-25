"""PRD-288 US-102 (§9.1) — a module's manifest, read: its shape, then its meaning.

``parse_manifest`` checks a manifest in two steps. Its **shape** is the Marketplace's own bundle check with the
``module`` type (``marketplace_bundles.validate_bundle``): the envelope, the body's keys, every type and every cap;
its refusal keeps the format's message. Its **meaning** is checked here, in §9.1's terms, and the first problem is
refused with a sentence that names the field and the name that broke the rule:

* the module's id is ``<namespace>.<slug>`` (``ids.py``);
* ``needs``: each id valid, none the module's own, none twice, none in both lists;
* each part's socket and form are known, and the socket takes that form (``records``, ``rooms`` and ``toolset``:
  data; ``screens``: data or built-in; ``service``: service). A ``toolset`` part's files are checked against their
  digest like every data part's (``check_files``) and nothing in core reads them: their format is the program's that
  serves them (PRD-290 §5.5). A ``rooms`` part's file is read by ``room_kinds.py`` (PRD-290 §5.4);
* a data part lists files; no other part does; a service part names its chart and images, and no other part does;
* a path is relative, with no empty, ``.`` or ``..`` segment, no backslash and no control character, and appears
  once in the manifest;
* a part's ``needs`` are ids from ``needs.optional``;
* only a ``screens`` part lists ``pages``: a built-in one lists 1 to 50, none naming a document (§10.4); a data one
  lists described pages, each naming its ``document``, one of that part's files, each file the document of exactly
  one page (§11.5, D40); each page's id and path are on their grammar and once in the manifest across both kinds,
  and its label is not empty (``manifest_pages.py``);
* every permission key is ``<id>:<name>`` and appears once; every scope is one core can give a server key
  (``core.auth.scopes.VALID_PERMISSIONS``, D15) and appears once.

A ``Manifest`` is frozen, and so is its ``raw`` document (mappings read-only, lists as tuples):
``manifest_document`` gives a plain copy to store, and ``manifest_digest`` is the sha256 of its canonical bytes
(``marketplace_bundles.canonical``), which a signature covers (``signature.py``). ``check_files`` checks a
package's files against the manifest; ``files_complete`` says whether every listed file is given.

Pure checks: no database, no route, nothing stored.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from core.auth.scopes import AUDIT_READ, VALID_PERMISSIONS
from services.marketplace_bundles.canonical import revision_of
from services.marketplace_bundles.errors import BundleError
from services.marketplace_bundles.schema import MODULE_TYPE, is_plain_text
from services.marketplace_bundles.validate import validate_bundle
from services.module_host.errors import ManifestRefused, shown
from services.module_host.ids import KEY_SEPARATOR, parse_module_id, permission_key_name
from services.module_host.manifest_pages import KIND_BUILT_IN, KIND_DESCRIBED, Page, check_pages_once, checked_pages

WHERE = "bundle.module"
SOCKETS: Tuple[str, ...] = (
    "theme", "marketplace-item", "partner-pack", "signal-source", "fix-template", "adapter", "metric-source",
    "records", "screens", "service", "rooms", "toolset", "workflows",
)
FORM_DATA, FORM_SERVICE, FORM_BUILT_IN = "data", "service", "built-in"
FORMS: Tuple[str, ...] = (FORM_DATA, FORM_SERVICE, FORM_BUILT_IN)
SCREENS_SOCKET = "screens"
ROOMS_SOCKET, TOOLSET_SOCKET, WORKFLOWS_SOCKET = "rooms", "toolset", "workflows"
# The sockets that take only some forms (§9.1); every other socket takes any form.
SOCKET_FORMS: Mapping[str, Tuple[str, ...]] = MappingProxyType({
    "records": (FORM_DATA,),
    SCREENS_SOCKET: (FORM_DATA, FORM_BUILT_IN),
    "service": (FORM_SERVICE,),
    ROOMS_SOCKET: (FORM_DATA,),  # PRD-290 §5.5
    TOOLSET_SOCKET: (FORM_DATA,),
    WORKFLOWS_SOCKET: (FORM_DATA,),  # PRD-320 US-404
})
# The kind of page a screens part of each form lists (§10.4, §11.5).
SCREENS_PAGE_KINDS: Mapping[str, str] = MappingProxyType({FORM_BUILT_IN: KIND_BUILT_IN, FORM_DATA: KIND_DESCRIBED})
SERVICE_KEYS: Tuple[str, ...] = ("chart", "images")
PATH_SEPARATOR = "/"
BAD_SEGMENTS = frozenset({"", ".", ".."})
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
TEXT_ENCODING = "utf-8"

NOT_A_MODULE = "The document is a bundle of type {value}, not a module's manifest (type \"module\")."
NEEDS_ITSELF = "{field} names the module itself, {value}: a module cannot need itself."
IN_BOTH = "{value} is in both needs.modules and needs.optional: a module needs another one either hard or soft."
LISTED_TWICE = "{field} lists {value} a second time: each appears once."
NOT_A_SOCKET = "{field} {value} is not a socket: use one of {allowed}."
NOT_A_FORM = "{field} {value} is not a form: use one of {allowed}."
WRONG_FORM = "{field} {value} is not a form the {socket} socket takes: it takes {allowed}."
DATA_NEEDS_FILES = "{field} lists no file: a data part (socket {socket}) lists 1 to 100 files."
FILES_ONLY_DATA = "{field} lists files on a part of form {value}: only a data part lists files."
SERVICE_NEEDS = "{field} is missing: a service part (socket {socket}) names its chart and its images."
ONLY_SERVICE = "{field} is set on a part of form {value}: only a service part names a chart and images."
NOT_OPTIONAL = "{field} {value} is not in needs.optional: a part waits only for a module the module needs softly."
NOT_RELATIVE = (
    "{field} {value} is not a relative path inside the package: no leading '/', no backslash, no control "
    "character and no empty, '.' or '..' segment."
)
OUTSIDE_ID = "{field} {value} is outside the module's id: a permission key is {prefix}<name>."
NOT_A_KEY_NAME = (
    "{field} {value} has a name off its form: after {prefix} comes a lower-case letter, then up to 31 lower-case "
    "letters, digits, '_' or '-'."
)
NOT_A_SCOPE = "{field} {value} is not a scope core can give a server key."
NOT_FILES = "A package's files are a map of each path the manifest lists to the file's text."
FILE_NOT_LISTED = "The package has a file {value} that the manifest does not list."
FILE_NOT_TEXT = "The package's file {value} is not text a row can hold."
FILE_WRONG_DIGEST = "The package's file {value} does not match the sha256 the manifest lists for it."


@dataclass(frozen=True)
class PartFile:
    """A file a data part lists: its relative path in the package and the sha256 of its UTF-8 text."""

    path: str
    sha256: str


@dataclass(frozen=True)
class Part:
    """One part of a module: the socket it fills, its form, its files (data), its chart and images (service), the
    optional modules it waits for, and its pages (a screens part's, built-in or described; empty on every other
    part)."""

    socket: str
    form: str
    files: Tuple[PartFile, ...]
    chart: Optional[str]
    images: Tuple[str, ...]
    needs: Tuple[str, ...]
    pages: Tuple[Page, ...] = ()


@dataclass(frozen=True)
class Manifest:
    """A manifest whose shape and meaning passed: the module card, its needs, parts, keys and scopes, and ``raw``,
    the document as it was read (read-only)."""

    id: str
    namespace: str
    slug: str
    version: str
    name: str
    description: str
    icon: str
    publisher: str
    core_range: str
    hard_needs: Tuple[str, ...]
    optional_needs: Tuple[str, ...]
    parts: Tuple[Part, ...]
    permissions: Tuple[str, ...]
    scopes: Tuple[str, ...]
    raw: Mapping[str, Any]

    @property
    def data_only(self) -> bool:
        """True when every part is a data part (core's default allows such a module, §9.5)."""
        return all(part.form == FORM_DATA for part in self.parts)

    @property
    def file_paths(self) -> Tuple[str, ...]:
        """Every file the manifest lists, in the order its parts list them."""
        return tuple(item.path for part in self.parts for item in part.files)

    @property
    def pages(self) -> Tuple[Page, ...]:
        """Every page of every part, built-in and described, in the manifest's order (§10.4, §11.5)."""
        return tuple(page for part in self.parts for page in part.pages)


# --------------------------------------------------------------------------- reading a manifest


def parse_manifest(data: Any) -> Manifest:
    """``data`` as a Manifest: its shape (``validate_bundle``, type ``module``), then its meaning (module docstring).

    Raises ``ManifestRefused`` on the first problem: code 'shape' with the format's own message, or the meaning's
    code with a sentence naming the field and the name.
    """
    bundle = _shaped(data)
    body = bundle[MODULE_TYPE]
    module_id = parse_module_id(body["id"], field=f"{WHERE}.id")
    own_id = str(module_id)
    hard, optional = _checked_needs(body["needs"], own_id)
    parts = _checked_parts(body["parts"], optional)
    return Manifest(
        id=own_id, namespace=module_id.namespace, slug=module_id.slug, version=bundle["version"],
        name=bundle["name"], description=bundle["description"], icon=bundle["icon"],
        publisher=bundle["publisher"]["name"], core_range=body["needs"]["core"], hard_needs=hard,
        optional_needs=optional, parts=parts, permissions=_checked_permissions(body["permissions"], own_id),
        scopes=_checked_scopes(body["scopes"]), raw=_frozen(bundle),
    )


def _shaped(data: Any) -> Mapping[str, Any]:
    """``data`` once the bundle format passes it as a module's manifest."""
    try:
        bundle = validate_bundle(data)
    except BundleError as error:
        raise ManifestRefused("shape", error.message) from error
    if bundle["type"] != MODULE_TYPE:
        raise ManifestRefused("shape", NOT_A_MODULE.format(value=shown(bundle["type"])))
    return bundle


def _listed_once(values: Sequence[str], field: str, code: str, check: Callable[[str, str], None]) -> Tuple[str, ...]:
    """``values`` as a tuple, once ``check(value, where)`` passes each and none is listed twice."""
    for index, value in enumerate(values):
        where = f"{field}[{index}]"
        check(value, where)
        if value in values[:index]:
            raise ManifestRefused(code, LISTED_TWICE.format(field=where, value=shown(value)))
    return tuple(values)


def _checked_needs(needs: Mapping[str, Any], own_id: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """The hard and the optional needs, each a valid id, none the module's own, none twice, none in both."""

    def check(value: str, where: str) -> None:
        parse_module_id(value, field=where)
        if value == own_id:
            raise ManifestRefused("needs", NEEDS_ITSELF.format(field=where, value=shown(value)))

    hard = _listed_once(needs["modules"], f"{WHERE}.needs.modules", "needs", check)
    optional = _listed_once(needs["optional"], f"{WHERE}.needs.optional", "needs", check)
    both = next((value for value in hard if value in optional), None)
    if both is not None:
        raise ManifestRefused("needs", IN_BOTH.format(value=shown(both)))
    return hard, optional


def _checked_permissions(keys: Sequence[str], own_id: str) -> Tuple[str, ...]:
    """The permission keys, each ``<id>:<name>`` of this module's id, none twice."""
    prefix = f"{own_id}{KEY_SEPARATOR}"

    def check(key: str, where: str) -> None:
        if not key.startswith(prefix):
            raise ManifestRefused("permission", OUTSIDE_ID.format(field=where, value=shown(key), prefix=prefix))
        if permission_key_name(own_id, key) is None:
            raise ManifestRefused("permission", NOT_A_KEY_NAME.format(field=where, value=shown(key), prefix=prefix))

    return _listed_once(keys, f"{WHERE}.permissions", "permission", check)


def _checked_scopes(scopes: Sequence[str]) -> Tuple[str, ...]:
    """The scopes, each one core can give a server key (D15), none twice."""

    def check(scope: str, where: str) -> None:
        if scope not in VALID_PERMISSIONS or scope == AUDIT_READ:  # PRD-313: only an admin gives that one, alone
            raise ManifestRefused("scope", NOT_A_SCOPE.format(field=where, value=shown(scope)))

    return _listed_once(scopes, f"{WHERE}.scopes", "scope", check)


# --------------------------------------------------------------------------- parts


def _checked_parts(parts: Sequence[Mapping[str, Any]], optional: Tuple[str, ...]) -> Tuple[Part, ...]:
    """Each part checked (``_checked_part``), then every path across them (``_check_paths``), then every page's id
    and path across them (``check_pages_once``)."""
    checked = tuple(_checked_part(part, f"{WHERE}.parts[{index}]", optional) for index, part in enumerate(parts))
    _check_paths(parts)
    check_pages_once(tuple(part.pages for part in checked), f"{WHERE}.parts")
    return checked


def _checked_part(part: Mapping[str, Any], where: str, optional: Tuple[str, ...]) -> Part:
    """One part: its socket and form, the pair, its files, its chart and images, its pages, and its needs."""
    socket = _known(part["socket"], SOCKETS, f"{where}.socket", NOT_A_SOCKET)
    form = _known(part["form"], FORMS, f"{where}.form", NOT_A_FORM)
    allowed = SOCKET_FORMS.get(socket)
    if allowed is not None and form not in allowed:
        raise ManifestRefused("part", WRONG_FORM.format(
            field=f"{where}.form", value=shown(form), socket=shown(socket), allowed=" or ".join(allowed)))
    files = _checked_files(part, socket, form, where)
    _check_service_keys(part, socket, form, where)
    pages = checked_pages(part.get("pages") or (), where, socket=socket, form=form, kind=_page_kind(socket, form),
                          files=tuple(item.path for item in files))
    needs = tuple(part.get("needs", ()))
    for index, need in enumerate(needs):
        if need not in optional:
            raise ManifestRefused("needs", NOT_OPTIONAL.format(field=f"{where}.needs[{index}]", value=shown(need)))
    images = tuple(part.get("images", ()))
    return Part(socket=socket, form=form, files=files, chart=part.get("chart"), images=images, needs=needs,
                pages=pages)


def _page_kind(socket: str, form: str) -> Optional[str]:
    """The kind of page a part lists: built-in on a built-in screens part, described on a data one, else None."""
    if socket != SCREENS_SOCKET:
        return None
    return SCREENS_PAGE_KINDS.get(form)


def _known(value: str, allowed: Tuple[str, ...], field: str, message: str) -> str:
    """``value`` when it is one of ``allowed``; else ``ManifestRefused`` ('part') naming it."""
    if value not in allowed:
        raise ManifestRefused("part", message.format(field=field, value=shown(value), allowed=", ".join(allowed)))
    return value


def _checked_files(part: Mapping[str, Any], socket: str, form: str, where: str) -> Tuple[PartFile, ...]:
    """A data part's files (1 to 100); any other part lists none."""
    listed = part.get("files") or ()
    if form == FORM_DATA and not listed:
        raise ManifestRefused("part", DATA_NEEDS_FILES.format(field=f"{where}.files", socket=shown(socket)))
    if form != FORM_DATA and listed:
        raise ManifestRefused("part", FILES_ONLY_DATA.format(field=f"{where}.files", value=shown(form)))
    return tuple(PartFile(path=item["path"], sha256=item["sha256"]) for item in listed)


def _check_service_keys(part: Mapping[str, Any], socket: str, form: str, where: str) -> None:
    """A service part names its chart and images; no other part names either."""
    if form == FORM_SERVICE:
        missing = next((key for key in SERVICE_KEYS if key not in part), None)
        if missing is not None:
            raise ManifestRefused("part", SERVICE_NEEDS.format(field=f"{where}.{missing}", socket=shown(socket)))
        return
    named = next((key for key in SERVICE_KEYS if key in part), None)
    if named is not None:
        raise ManifestRefused("part", ONLY_SERVICE.format(field=f"{where}.{named}", value=shown(form)))


def _check_paths(parts: Sequence[Mapping[str, Any]]) -> None:
    """Every listed path is a relative path inside the package, and none appears twice in the manifest."""
    seen = set()
    for part_index, part in enumerate(parts):
        for file_index, item in enumerate(part.get("files") or ()):
            where = f"{WHERE}.parts[{part_index}].files[{file_index}].path"
            path = item["path"]
            if not is_relative_path(path):
                raise ManifestRefused("path", NOT_RELATIVE.format(field=where, value=shown(path)))
            if path in seen:
                raise ManifestRefused("path", LISTED_TWICE.format(field=where, value=shown(path)))
            seen.add(path)


def is_relative_path(path: str) -> bool:
    """Whether ``path`` names a file inside a package: relative, '/'-separated, with no empty, '.' or '..' segment,
    no backslash and no control character."""
    if "\\" in path or _CONTROL.search(path) is not None:
        return False
    return not any(segment in BAD_SEGMENTS for segment in path.split(PATH_SEPARATOR))


# --------------------------------------------------------------------------- the document and its files


def _frozen(value: Any) -> Any:
    """``value`` read-only throughout: each object a read-only mapping, each list a tuple (new objects)."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _frozen(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    """``value`` as plain JSON data again: each mapping a dict, each tuple a list (new objects)."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def manifest_document(manifest: Manifest) -> Dict[str, Any]:
    """The manifest as it was read, as a new plain JSON document (to store or to send)."""
    return _plain(manifest.raw)


def manifest_digest(manifest: Manifest) -> str:
    """The sha256, in lower-case hex, of the manifest's canonical bytes (``marketplace_bundles.canonical``)."""
    return revision_of(manifest_document(manifest))


def _listed_files(manifest: Manifest) -> Dict[str, str]:
    """Each listed path and its sha256."""
    return {item.path: item.sha256 for part in manifest.parts for item in part.files}


def check_files(manifest: Manifest, files: Mapping[str, str]) -> None:
    """Every file given is one the manifest lists, and its UTF-8 text matches the listed sha256; a file the manifest
    does not list is refused. Files the manifest lists and ``files`` leaves out are not checked here
    (``files_complete`` answers that). Raises ``ManifestRefused`` ('files')."""
    if not isinstance(files, Mapping):
        raise ManifestRefused("files", NOT_FILES)
    listed = _listed_files(manifest)
    for path, text in files.items():
        if not isinstance(path, str) or path not in listed:
            raise ManifestRefused("files", FILE_NOT_LISTED.format(value=shown(path)))
        if not isinstance(text, str) or not is_plain_text(text):
            raise ManifestRefused("files", FILE_NOT_TEXT.format(value=shown(path)))
        if hashlib.sha256(text.encode(TEXT_ENCODING)).hexdigest() != listed[path]:
            raise ManifestRefused("files", FILE_WRONG_DIGEST.format(value=shown(path)))


def files_complete(manifest: Manifest, files: Mapping[str, str]) -> bool:
    """True when ``files`` holds every file the manifest lists."""
    return all(path in files for path in manifest.file_paths)


__all__ = [
    "FORMS", "FORM_BUILT_IN", "FORM_DATA", "FORM_SERVICE", "Manifest", "Page", "Part", "PartFile", "ROOMS_SOCKET",
    "SCREENS_SOCKET", "SOCKETS", "SOCKET_FORMS", "TOOLSET_SOCKET", "check_files", "files_complete",
    "is_relative_path", "manifest_digest",
    "manifest_document", "parse_manifest",
]
