"""PRD-288 W1 US-102 (§9.1) — a module's manifest is read: its shape, then its meaning, and its files.

Pure checks, no database. Pinned:

* a good manifest parses into a frozen ``Manifest``: the card, needs, parts, keys and scopes, ``data_only``,
  ``file_paths``; its ``raw`` is read-only and a copy (the caller's later edits never reach it); its digest is the
  sha256 of the manifest's canonical bytes;
* the shape is the bundle format's (code 'shape', the format's own message): a missing or unknown key, a cap, the
  schema, ``needs.core``, a sha256, a chart, another bundle type;
* every meaning rule of §9.1 refuses with its code and a message naming the field and the name that broke it: the
  id grammar, needs (own id, in both, twice, not an id), sockets, forms and their pairs, files on data parts only,
  chart and images on service parts only, a part's needs from ``needs.optional``, paths (relative, no '..' or empty
  segment, once), permission keys (inside the id, the name's form, once) and scopes (ones core can give, once);
* an echoed name is escaped and capped (``services.themes.contract.echo``);
* ``check_files`` refuses a file the manifest does not list, a file whose text does not match its sha256 and a file
  that is not text; ``files_complete`` answers whether every listed file is given;
* ``ids``: the page, the cluster namespace (at most 63 characters) and a permission key's name; a namespace holds
  no hyphen, so two different valid ids never share a cluster namespace (``a-b.c`` and ``a.b-c`` would have); a
  slug holds single hyphens only (``a.b-c-d``, never ``a.b--c``).
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import itertools
import json
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, Tuple

import pytest

ORCH_ROOT = Path(__file__).resolve().parent.parent
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

from core.auth.scopes import TASKS_WRITE  # noqa: E402
from services.marketplace_bundles.canonical import canonical_bytes  # noqa: E402
from services.module_host import ids  # noqa: E402
from services.module_host.errors import MANIFEST_REFUSAL_CODES, ManifestRefused  # noqa: E402
from services.module_host.manifest import (  # noqa: E402
    Manifest, Part, PartFile, check_files, files_complete, manifest_digest, manifest_document, parse_manifest,
)

MODULE_ID = "acme.example"
FIXTURES = ORCH_ROOT / "tests" / "fixtures" / "marketplace_bundles"
RECORDS_TEXT = '{"types": []}'
SCREENS_TEXT = '{"pages": []}'
AGENT_TEXT = '{"name": "Helper"}'
FILES = {"records.json": RECORDS_TEXT, "screens.json": SCREENS_TEXT, "agents/helper.json": AGENT_TEXT}
CHART = "registry.example.test/acme/example-chart:0.1.0"
IMAGE = "registry.example.test/acme/example-worker:0.1.0"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def module_manifest(module_id: str = MODULE_ID) -> Dict[str, Any]:
    """A manifest every check passes: three data parts (one waiting for an optional module) and a service part."""
    return {
        "bundle": 1, "type": "module", "externalId": "0" * 32, "version": "0.1.0", "name": "Example",
        "description": "One sentence a person reads on the Modules screen.", "category": "operations",
        "icon": "box", "tags": [], "publisher": {"name": "Test Publisher"},
        "module": {
            "schema": "automatos-module/v1",
            "id": module_id,
            "needs": {"core": ">=0.14.0", "modules": ["acme.base"], "optional": ["acme.extra"]},
            "parts": [
                {"socket": "records", "form": "data", "files": [{"path": "records.json", "sha256": sha(RECORDS_TEXT)}]},
                {"socket": "screens", "form": "data", "files": [{"path": "screens.json", "sha256": sha(SCREENS_TEXT)}]},
                {"socket": "marketplace-item", "form": "data", "needs": ["acme.extra"],
                 "files": [{"path": "agents/helper.json", "sha256": sha(AGENT_TEXT)}]},
                {"socket": "service", "form": "service", "chart": CHART, "images": [IMAGE]},
            ],
            "permissions": [f"{module_id}:read", f"{module_id}:manage"],
            "scopes": [TASKS_WRITE],
        },
    }


def data_only_manifest(module_id: str = MODULE_ID) -> Dict[str, Any]:
    """``module_manifest`` less its service part."""
    document = module_manifest(module_id)
    document["module"]["parts"] = document["module"]["parts"][:3]
    return document


def _refusal(document: Any) -> ManifestRefused:
    with pytest.raises(ManifestRefused) as refused:
        parse_manifest(document)
    return refused.value


def _place(document: Dict[str, Any], path: Tuple[Any, ...]) -> Tuple[Any, Any]:
    target = document
    for part in path[:-1]:
        target = target[part]
    return target, path[-1]


def _set(path: Tuple[Any, ...], value: Any) -> Callable[[Dict[str, Any]], None]:
    def edit(document: Dict[str, Any]) -> None:
        target, key = _place(document, path)
        target[key] = copy.deepcopy(value)
    return edit


def _unset(path: Tuple[Any, ...]) -> Callable[[Dict[str, Any]], None]:
    def edit(document: Dict[str, Any]) -> None:
        target, key = _place(document, path)
        del target[key]
    return edit


BODY = ("module",)
PARTS = BODY + ("parts",)
GOOD_FILE = {"path": "more.json", "sha256": sha("{}")}

# case name -> (edit, code, the field and the name the message must hold)
MEANING_REFUSALS: Dict[str, Tuple[Callable[[Dict[str, Any]], None], str, Tuple[str, ...]]] = {
    # the id grammar
    "id upper-case": (_set(BODY + ("id",), "Acme.example"), "id", ("bundle.module.id", '"Acme.example"')),
    "id with no dot": (_set(BODY + ("id",), "acmeexample"), "id", ("bundle.module.id", '"acmeexample"')),
    "id with two dots": (_set(BODY + ("id",), "acme.ex.ample"), "id", ('"acme.ex.ample"',)),
    "id starting with a digit": (_set(BODY + ("id",), "1acme.example"), "id", ('"1acme.example"',)),
    "id with an underscore": (_set(BODY + ("id",), "acme.ex_ample"), "id", ('"acme.ex_ample"',)),
    "namespace of 21": (_set(BODY + ("id",), "a" * 21 + ".x"), "id", ('"' + "a" * 21 + '.x"',)),
    "slug of 31": (_set(BODY + ("id",), "acme." + "b" * 31), "id", ('"acme.' + "b" * 31 + '"',)),
    "namespace ending with a hyphen": (_set(BODY + ("id",), "acme-.example"), "id", ('"acme-.example"',)),
    "namespace with a hyphen": (_set(BODY + ("id",), "ac-me.example"), "id", ("bundle.module.id", '"ac-me.example"')),
    "a hard need with a hyphenated namespace": (_set(BODY + ("needs", "modules"), ["a-b.c"]), "id",
                                                ("bundle.module.needs.modules[0]", '"a-b.c"')),
    "slug ending with a hyphen": (_set(BODY + ("id",), "acme.example-"), "id", ('"acme.example-"',)),
    # needs
    "a hard need that is no id": (_set(BODY + ("needs", "modules"), ["Base"]), "id",
                                  ("bundle.module.needs.modules[0]", '"Base"')),
    "an optional need that is no id": (_set(BODY + ("needs", "optional"), ["acme..x"]), "id",
                                       ("bundle.module.needs.optional[0]", '"acme..x"')),
    "the module needs itself": (_set(BODY + ("needs", "modules"), [MODULE_ID]), "needs",
                                ("bundle.module.needs.modules[0]", f'"{MODULE_ID}"')),
    "the module optionally needs itself": (_set(BODY + ("needs", "optional"), ["acme.extra", MODULE_ID]), "needs",
                                           ("bundle.module.needs.optional[1]", f'"{MODULE_ID}"')),
    "a need in both lists": (_set(BODY + ("needs", "optional"), ["acme.extra", "acme.base"]), "needs",
                             ('"acme.base"', "needs.modules and needs.optional")),
    "a hard need twice": (_set(BODY + ("needs", "modules"), ["acme.base", "acme.base"]), "needs",
                          ("bundle.module.needs.modules[1]", '"acme.base"')),
    # sockets, forms and their pairs
    "an unknown socket": (_set(PARTS + (0, "socket"), "widget"), "part", ("bundle.module.parts[0].socket", '"widget"')),
    "an unknown form": (_set(PARTS + (0, "form"), "code"), "part", ("bundle.module.parts[0].form", '"code"')),
    "records as a service": (_set(PARTS + (0, "form"), "service"), "part", ('"service"', '"records"')),
    "records built in": (_set(PARTS + (0, "form"), "built-in"), "part", ('"built-in"', '"records"')),
    "screens as a service": (_set(PARTS + (1, "form"), "service"), "part", ('"service"', '"screens"')),
    "a service socket as data": (_set(PARTS + (3, "form"), "data"), "part", ('"data"', '"service"')),
    # files, chart and images
    "a data part without files": (_unset(PARTS + (0, "files")), "part",
                                  ("bundle.module.parts[0].files", '"records"')),
    "a data part with no file": (_set(PARTS + (0, "files"), []), "part", ("bundle.module.parts[0].files", '"records"')),
    "a service part with files": (_set(PARTS + (3, "files"), [GOOD_FILE]), "part",
                                  ("bundle.module.parts[3].files", '"service"')),
    "a built-in part with files": (_set(PARTS + (1,), {"socket": "screens", "form": "built-in", "files": [GOOD_FILE]}),
                                   "part", ("bundle.module.parts[1].files", '"built-in"')),
    "a service part with no chart": (_unset(PARTS + (3, "chart")), "part",
                                     ("bundle.module.parts[3].chart", '"service"')),
    "a service part with no images": (_unset(PARTS + (3, "images")), "part",
                                      ("bundle.module.parts[3].images", '"service"')),
    "a data part with a chart": (_set(PARTS + (0, "chart"), CHART), "part", ("bundle.module.parts[0].chart", '"data"')),
    "a data part with images": (_set(PARTS + (0, "images"), [IMAGE]), "part",
                                ("bundle.module.parts[0].images", '"data"')),
    # a part's needs
    "a part waiting for a hard need": (_set(PARTS + (2, "needs"), ["acme.base"]), "needs",
                                       ("bundle.module.parts[2].needs[0]", '"acme.base"')),
    "a part waiting for a module not needed": (_set(PARTS + (2, "needs"), ["acme.extra", "acme.other"]), "needs",
                                               ("bundle.module.parts[2].needs[1]", '"acme.other"')),
    # paths
    "an absolute path": (_set(PARTS + (0, "files", 0, "path"), "/records.json"), "path",
                         ("bundle.module.parts[0].files[0].path", '"/records.json"')),
    "a path that climbs": (_set(PARTS + (0, "files", 0, "path"), "../records.json"), "path", ('"../records.json"',)),
    "a path that climbs inside": (_set(PARTS + (0, "files", 0, "path"), "data/../../x.json"), "path",
                                  ('"data/../../x.json"',)),
    "an empty segment": (_set(PARTS + (0, "files", 0, "path"), "data//records.json"), "path",
                         ('"data//records.json"',)),
    "a dot segment": (_set(PARTS + (0, "files", 0, "path"), "./records.json"), "path", ('"./records.json"',)),
    "a trailing slash": (_set(PARTS + (0, "files", 0, "path"), "data/"), "path", ('"data/"',)),
    "a backslash": (_set(PARTS + (0, "files", 0, "path"), "data\\records.json"), "path", ("records.json",)),
    "a path twice": (_set(PARTS + (1, "files", 0, "path"), "records.json"), "path",
                     ("bundle.module.parts[1].files[0].path", '"records.json"', "second time")),
    "a path twice in one part": (_set(PARTS + (0, "files"), [GOOD_FILE, GOOD_FILE]), "path",
                                 ("bundle.module.parts[0].files[1].path", '"more.json"')),
    # permission keys
    "a key of another id": (_set(BODY + ("permissions",), ["other.example:read"]), "permission",
                            ("bundle.module.permissions[0]", '"other.example:read"')),
    "a key of no id": (_set(BODY + ("permissions",), ["read"]), "permission", ('"read"',)),
    "a key of a longer id": (_set(BODY + ("permissions",), [f"{MODULE_ID}x:read"]), "permission",
                             (f'"{MODULE_ID}x:read"',)),
    "a key name upper-case": (_set(BODY + ("permissions",), [f"{MODULE_ID}:Read"]), "permission",
                              (f'"{MODULE_ID}:Read"',)),
    "a key with no name": (_set(BODY + ("permissions",), [f"{MODULE_ID}:"]), "permission", (f'"{MODULE_ID}:"',)),
    "a key name of 33": (_set(BODY + ("permissions",), [f"{MODULE_ID}:{'r' * 33}"]), "permission",
                         ("bundle.module.permissions[0]",)),
    "a key twice": (_set(BODY + ("permissions",), [f"{MODULE_ID}:read", f"{MODULE_ID}:read"]), "permission",
                    ("bundle.module.permissions[1]", f'"{MODULE_ID}:read"')),
    # scopes
    "a scope core cannot give": (_set(BODY + ("scopes",), ["admin:everything"]), "scope",
                                 ("bundle.module.scopes[0]", '"admin:everything"')),
    # The records scopes arrived with their routes in Wave 3 (D44); audit, approvals and notify have not yet.
    "an audit scope before its routes (D15)": (_set(BODY + ("scopes",), ["audit:write"]), "scope",
                                               ('"audit:write"',)),
    "a scope twice": (_set(BODY + ("scopes",), [TASKS_WRITE, TASKS_WRITE]), "scope",
                      ("bundle.module.scopes[1]", f'"{TASKS_WRITE}"')),
}


@pytest.mark.parametrize("case", sorted(MEANING_REFUSALS))
def test_each_meaning_rule_refuses_naming_the_field_and_the_name(case):
    edit, code, named = MEANING_REFUSALS[case]
    document = module_manifest()
    edit(document)
    refused = _refusal(document)
    assert refused.code == code and code in MANIFEST_REFUSAL_CODES
    assert str(refused) == refused.message and refused.message.endswith(".")
    for text in named:
        assert text in refused.message, refused.message


SHAPE_REFUSALS: Dict[str, Tuple[Callable[[Dict[str, Any]], None], str]] = {
    "no parts": (_unset(BODY + ("parts",)), "bundle.module.parts is missing"),
    "an unknown body key": (_set(BODY + ("extra",), 1), "bundle.module has a key"),
    "an unknown part key": (_set(PARTS + (0, "code"), "x"), "bundle.module.parts[0] has a key"),
    "an empty part list": (_set(BODY + ("parts",), []), "bundle.module.parts needs at least 1"),
    "51 parts": (_set(BODY + ("parts",), [{"socket": "screens", "form": "built-in"}] * 51),
                 "bundle.module.parts has more than 50"),
    "21 permissions": (_set(BODY + ("permissions",), [f"{MODULE_ID}:p{n}" for n in range(21)]),
                       "bundle.module.permissions has more than 20"),
    "21 scopes": (_set(BODY + ("scopes",), [TASKS_WRITE] * 21), "bundle.module.scopes has more than 20"),
    "21 hard needs": (_set(BODY + ("needs", "modules"), [f"acme.m{n}" for n in range(21)]),
                      "bundle.module.needs.modules has more than 20"),
    "101 files": (_set(PARTS + (0, "files"), [{"path": f"f{n}.json", "sha256": sha("")} for n in range(101)]),
                  "bundle.module.parts[0].files has more than 100"),
    "an id over its cap": (_set(BODY + ("id",), "a" * 52), "bundle.module.id is longer than 51"),
    "another schema": (_set(BODY + ("schema",), "automatos-module/v2"), "bundle.module.schema is not one of"),
    "a core version with no range": (_set(BODY + ("needs", "core"), "0.14.0"), "bundle.module.needs.core is not in"),
    "a core range other than >=": (_set(BODY + ("needs", "core"), ">0.14.0"), "bundle.module.needs.core is not in"),
    "a core range with two parts": (_set(BODY + ("needs", "core"), ">=0.14"), "bundle.module.needs.core is not in"),
    "a sha256 off its form": (_set(PARTS + (0, "files", 0, "sha256"), "A" * 64),
                              "bundle.module.parts[0].files[0].sha256 is not in"),
    "a chart that is a URL": (_set(PARTS + (3, "chart"), "https://evil.example.test/chart"),
                              "bundle.module.parts[3].chart is not in"),
    "an empty image list": (_set(PARTS + (3, "images"), []), "bundle.module.parts[3].images needs at least 1"),
    "a socket of the wrong type": (_set(PARTS + (0, "socket"), 7), "bundle.module.parts[0].socket has the wrong type"),
    "an externalId that is the module id": (_set(("externalId",), MODULE_ID), "bundle.externalId is not in"),
}


@pytest.mark.parametrize("case", sorted(SHAPE_REFUSALS))
def test_the_shape_is_the_bundle_formats_and_keeps_its_message(case):
    edit, message = SHAPE_REFUSALS[case]
    document = module_manifest()
    edit(document)
    refused = _refusal(document)
    assert refused.code == "shape" and message in refused.message, refused.message


def test_anything_but_a_module_bundle_is_refused_as_its_shape():
    for document in (None, [], "module", {"bundle": 1, "type": "module"}):
        assert _refusal(document).code == "shape"
    agent = json.loads((FIXTURES / "agent.json").read_text(encoding="utf-8"))
    refused = _refusal(agent)  # a valid bundle of another type
    assert refused.code == "shape" and '"agent"' in refused.message


def test_an_echoed_name_is_escaped_and_capped():
    document = module_manifest()
    document["module"]["permissions"] = ["acme.other:\nread‮"]
    message = _refusal(document).message
    assert "\n" not in message and "‮" not in message and '"acme.other:?read?"' in message
    document = module_manifest()
    document["module"]["id"] = "a" * 50  # within the cap, off the grammar
    message = _refusal(document).message
    assert "a" * 41 not in message and '"' + "a" * 40 + '…"' in message


def test_a_good_manifest_parses_into_a_frozen_manifest():
    document = module_manifest()
    manifest = parse_manifest(document)
    assert isinstance(manifest, Manifest)
    assert (manifest.id, manifest.namespace, manifest.slug) == (MODULE_ID, "acme", "example")
    assert (manifest.version, manifest.name, manifest.icon, manifest.publisher) == ("0.1.0", "Example", "box",
                                                                                     "Test Publisher")
    assert manifest.description == document["description"] and manifest.core_range == ">=0.14.0"
    assert manifest.hard_needs == ("acme.base",) and manifest.optional_needs == ("acme.extra",)
    assert manifest.permissions == (f"{MODULE_ID}:read", f"{MODULE_ID}:manage") and manifest.scopes == (TASKS_WRITE,)
    assert manifest.parts[0] == Part("records", "data", (PartFile("records.json", sha(RECORDS_TEXT)),), None, (), ())
    assert manifest.parts[2].needs == ("acme.extra",)
    assert manifest.parts[3] == Part("service", "service", (), CHART, (IMAGE,), ())
    assert manifest.file_paths == ("records.json", "screens.json", "agents/helper.json")
    assert manifest.data_only is False and parse_manifest(data_only_manifest()).data_only is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.id = "acme.other"  # type: ignore[misc]


def test_raw_is_read_only_and_a_copy_and_the_digest_is_its_canonical_sha256():
    document = module_manifest()
    manifest = parse_manifest(document)
    assert isinstance(manifest.raw, MappingProxyType) and isinstance(manifest.raw["module"], MappingProxyType)
    assert isinstance(manifest.raw["module"]["parts"], tuple)
    with pytest.raises(TypeError):
        manifest.raw["module"]["id"] = "acme.other"  # type: ignore[index]
    expected = hashlib.sha256(canonical_bytes(document)).hexdigest()
    document["module"]["id"] = "acme.other"  # the caller's later edit never reaches the manifest
    document["module"]["parts"].clear()
    assert manifest_document(manifest) == module_manifest()
    assert manifest_digest(manifest) == expected and len(expected) == 64
    other = module_manifest()
    other["description"] += "."
    assert manifest_digest(parse_manifest(other)) != expected


def test_files_that_match_pass_and_completeness_is_its_own_answer():
    manifest = parse_manifest(module_manifest())
    assert check_files(manifest, FILES) is None and files_complete(manifest, FILES) is True
    partial = {path: text for path, text in FILES.items() if path != "screens.json"}
    assert check_files(manifest, partial) is None  # a missing file is not a wrong one
    assert files_complete(manifest, partial) is False and files_complete(manifest, {}) is False


FILE_REFUSALS: Dict[str, Tuple[Any, Tuple[str, ...]]] = {
    "a file the manifest does not list": ({**FILES, "extra.json": "{}"}, ('"extra.json"', "does not list")),
    "a file whose text is not its sha256": ({**FILES, "records.json": RECORDS_TEXT + " "}, ('"records.json"', "sha256")),
    "a file that is bytes": ({**FILES, "screens.json": SCREENS_TEXT.encode("utf-8")}, ('"screens.json"', "text")),
    "a file holding a NUL": ({**FILES, "screens.json": "\x00"}, ('"screens.json"', "text")),
    "a path that is no text": ({**FILES, 7: "{}"}, ("int",)),
    "files that are a list": (list(FILES), ("map",)),
}


@pytest.mark.parametrize("case", sorted(FILE_REFUSALS))
def test_check_files_refuses_a_file_that_does_not_match(case):
    files, named = FILE_REFUSALS[case]
    with pytest.raises(ManifestRefused) as refused:
        check_files(parse_manifest(module_manifest()), files)
    assert refused.value.code == "files"
    for text in named:
        assert text in refused.value.message, refused.value.message


def test_ids_name_everything_from_the_module_id():
    assert ids.RESERVED_NAMESPACES == ("automatos",)
    parsed = ids.parse_module_id(MODULE_ID)
    assert parsed == ids.ModuleId("acme", "example") and str(parsed) == MODULE_ID
    assert ids.is_module_id(MODULE_ID) and not ids.is_module_id("Acme.example") and not ids.is_module_id(None)
    assert ids.page_path(MODULE_ID) == "/m/acme/example"
    assert ids.cluster_namespace(MODULE_ID) == "automatos-m-acme-example"
    longest = "a" * 20 + "." + "b" * 30
    assert ids.is_module_id(longest) and len(ids.cluster_namespace(longest)) == ids.CLUSTER_NAMESPACE_MAX == 63
    assert ids.permission_key_name(MODULE_ID, f"{MODULE_ID}:read") == "read"
    assert ids.permission_key_name(MODULE_ID, f"{MODULE_ID}:co-pilot_2") == "co-pilot_2"
    for key in ("other.example:read", f"{MODULE_ID}x:read", f"{MODULE_ID}:Read", f"{MODULE_ID}:", "read", None):
        assert ids.permission_key_name(MODULE_ID, key) is None, key
    for bad in ("acme", "acme.", ".example", "acme.example.x"):
        with pytest.raises(ManifestRefused) as refused:
            ids.page_path(bad)
        assert refused.value.code == "id" and f'"{bad}"' in refused.value.message



def _candidate_ids():
    """Every ``<namespace>.<slug>`` whose parts are 1 to 3 characters of 'a', 'b', '1' and '-', and the pair that
    collided before a namespace lost its hyphen."""
    parts = ["".join(chars) for size in (1, 2, 3) for chars in itertools.product("ab1-", repeat=size)]
    return ["a-b.c", "a.b-c"] + [f"{namespace}.{slug}" for namespace in parts for slug in parts]


def test_a_namespace_holds_no_hyphen_and_the_slug_may():
    assert ids.is_module_id("a.b-c") and ids.is_module_id("acme.ex-ample")
    for text in ("a-b.c", "ac-me.example", "acme-.example", "a-.b"):
        assert not ids.is_module_id(text), text
        with pytest.raises(ManifestRefused) as refused:
            ids.cluster_namespace(text)
        assert refused.value.code == "id" and f'"{text}"' in refused.value.message
    assert ids.cluster_namespace("a.b-c") == "automatos-m-a-b-c"


def test_a_slug_holds_single_hyphens_only():
    assert ids.is_module_id("a.b-c") and ids.is_module_id("a.b-c-d")
    for text in ("a.b--c", "acme.ex--ample", "a.b-c--d"):
        assert not ids.is_module_id(text), text
        with pytest.raises(ManifestRefused) as refused:
            ids.parse_module_id(text)
        assert refused.value.code == "id" and "single hyphens" in refused.value.message
        assert f'"{text}"' in refused.value.message


def test_two_different_valid_ids_never_share_a_cluster_namespace():
    valid = sorted({text for text in _candidate_ids() if ids.is_module_id(text)})
    assert "a.b-c" in valid and "a-b.c" not in valid and len(valid) > 100
    owners: Dict[str, str] = {}
    for module_id in valid:
        namespace = ids.cluster_namespace(module_id)
        assert namespace not in owners, (module_id, owners.get(namespace))
        owners[namespace] = module_id
