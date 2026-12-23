"""Signing a release's modules: what changed since the last signed version, where that version comes from, and the
page the approver reads (``release_changes.py``, ``release_registry.py``, ``release_summary.py``).

The registry is a fake (``helpers_sign_release.FakeRegistry``) or urllib with its opener replaced: nothing touches
the network. Pinned:

* ``compare`` names every kind of change: scopes, permission keys, parts (by socket and form, counted), charts and
  images, needs, publisher, name, files added, removed and changed; each flagged kind (a new scope, permission key,
  part, chart or image, a changed publisher) sets "asks for more than before", and the others do not; with no
  earlier version everything is new;
* an earlier package is trusted only when core's check verifies its signature for the manifest it carries, by a key
  that signs modules, at the module and version the registry names;
* the reader lists the tags, picks the highest plain version below the one asked for, ignores any other tag, and
  treats no lower tag, a malformed or oversized answer, a layer off its type or a body whose hash is not its digest
  as "none"; a redirect off HTTPS is refused and the token is not carried to another host;
* the summary keeps hostile text (backticks, Markdown, HTML, pipes, line breaks) inside its code spans and fences.
"""
from __future__ import annotations

import io
import json
import urllib.request
from typing import Any, Dict, Optional

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tests import helpers_sign_release as h  # first: it sets the environment and the path
from scripts import release_registry, release_summary, sign_release  # noqa: E402
from scripts.release_changes import Changes, Untrusted, compare, module_keys, trusted_earlier  # noqa: E402
from scripts.release_registry import RegistryError, RegistryMiss, earlier_package, highest_below  # noqa: E402
from scripts.release_request import parse_request  # noqa: E402
from scripts.release_summary import Compared, cell, code  # noqa: E402
from scripts.sign_module import prepare  # noqa: E402
from services.module_host.manifest import parse_manifest  # noqa: E402
from tests.test_prd288_w1_manifest import module_manifest  # noqa: E402

OTHER_SCOPE = "agents:read"


def _with(document_changes: Optional[Dict[str, Any]] = None, **module_changes: Any):
    """``module_manifest`` read by core's check, with top-level and ``module`` changes."""
    document = module_manifest(h.FIRST)
    return parse_manifest({**document, **(document_changes or {}),
                           "module": {**document["module"], **module_changes}})


def _manifest(**module_changes: Any):
    return _with(None, **module_changes)


BEFORE = _manifest()
PARTS = module_manifest(h.FIRST)["module"]["parts"]


def _service(**changes: str) -> list:
    return [*PARTS[:3], {**PARTS[3], **changes}]


# --- the comparison ----------------------------------------------------------------------------------------------


def test_the_same_manifest_changes_nothing():
    assert compare(BEFORE, BEFORE) == Changes()
    assert compare(BEFORE, BEFORE).asks_more is False


FLAGGED = {
    "a new scope": (lambda: _manifest(scopes=[*BEFORE.scopes, OTHER_SCOPE]), "scopes_added", (OTHER_SCOPE,)),
    "a new permission key": (lambda: _manifest(permissions=[*BEFORE.permissions, f"{h.FIRST}:export"]),
                             "permissions_added", (f"{h.FIRST}:export",)),
    "a new part": (lambda: _manifest(parts=[*PARTS, {"socket": "toolset", "form": "data", "files": [
        {"path": "tools.json", "sha256": "0" * 64}]}]), "parts_added", ("toolset (data)",)),
    "a changed chart": (lambda: _manifest(parts=_service(chart="registry.example.test/acme/chart:0.2.0")),
                        "charts", ("registry.example.test/acme/chart:0.2.0",)),
    "a new image": (lambda: _manifest(parts=_service(images=[*PARTS[3]["images"], "registry.example.test/x:1"])),
                    "images", ("registry.example.test/x:1",)),
    "a changed publisher": (lambda: _with({"publisher": {"name": "Someone Else"}}), "publisher",
                            ("Test Publisher", "Someone Else")),
}


@pytest.mark.parametrize("case", sorted(FLAGGED))
def test_each_flagged_change_is_named_and_asks_for_more(case):
    after, field, expected = FLAGGED[case]
    changes = compare(BEFORE, after())
    assert getattr(changes, field) == expected
    assert changes.asks_more is True


NOT_FLAGGED = {
    "a scope removed": (lambda: _manifest(scopes=[]), "scopes_removed", tuple(BEFORE.scopes)),
    "a permission key removed": (lambda: _manifest(permissions=list(BEFORE.permissions[:1])),
                                 "permissions_removed", tuple(BEFORE.permissions[1:])),
    "a part removed": (lambda: _manifest(parts=PARTS[:2] + PARTS[3:]), "parts_removed",
                       ("marketplace-item (data)",)),
    "a changed core range": (lambda: _manifest(needs={"core": ">=0.15.0", "modules": ["acme.base"],
                                                      "optional": ["acme.extra"]}),
                             "needs", ("core: >=0.14.0 -> >=0.15.0",)),
    "a hard need added": (lambda: _manifest(needs={"core": ">=0.14.0", "modules": ["acme.base", "acme.more"],
                                                   "optional": ["acme.extra"]}),
                          "needs", ("modules added: acme.more",)),
    "a changed name": (lambda: _with({"name": "Renamed"}), "name", ("Example", "Renamed")),
    "a changed file": (lambda: _manifest(parts=[{**PARTS[0], "files": [{"path": "records.json",
                                                                        "sha256": "1" * 64}]}, *PARTS[1:]]),
                       "files_changed", ("records.json",)),
    "a file added": (lambda: _manifest(parts=[{**PARTS[0], "files": [*PARTS[0]["files"], {
        "path": "more.json", "sha256": "2" * 64}]}, *PARTS[1:]]), "files_added", ("more.json",)),
    "a file removed": (lambda: _manifest(parts=[{**PARTS[0], "files": [{"path": "renamed.json",
                                                                         "sha256": "3" * 64}]}, *PARTS[1:]]),
                       "files_removed", ("records.json",)),
}


@pytest.mark.parametrize("case", sorted(NOT_FLAGGED))
def test_each_other_change_is_named_and_does_not_ask_for_more(case):
    after, field, expected = NOT_FLAGGED[case]
    changes = compare(BEFORE, after())
    assert getattr(changes, field) == expected
    assert changes.asks_more is False


def test_a_second_part_of_the_same_socket_and_form_counts_as_new():
    extra = {"socket": "records", "form": "data", "files": [{"path": "more-records.json", "sha256": "4" * 64}]}
    assert compare(BEFORE, _manifest(parts=[*PARTS, extra])).parts_added == ("records (data)",)


def test_with_nothing_earlier_everything_it_asks_for_is_new():
    changes = compare(None, BEFORE)
    assert changes.scopes_added == BEFORE.scopes and changes.permissions_added == BEFORE.permissions
    assert len(changes.parts_added) == len(BEFORE.parts) and changes.charts and changes.images
    assert changes.publisher == ("", "Test Publisher") and changes.asks_more is True
    assert set(changes.files_added) == set(BEFORE.file_paths)


# --- trusting an earlier package ---------------------------------------------------------------------------------


@pytest.fixture
def signer(tmp_path):
    private = Ed25519PrivateKey.generate()
    return private, module_keys(h.keys_file(tmp_path, private))


def test_an_earlier_package_whose_signature_verifies_is_trusted(signer):
    private, keys = signer
    package = h.signed_package(private, h.manifest_text(h.FIRST, version="0.0.9"))
    trusted = trusted_earlier(package, h.FIRST, "0.0.9", keys)
    assert trusted.manifest.version == "0.0.9" and trusted.key_id == package["signature"]["keyId"]


def _broken(package: Dict[str, Any], **signature: str) -> Dict[str, Any]:
    return {**package, "signature": {**package["signature"], **signature}}


UNTRUSTED = {
    "a signature by another key": lambda p: h.signed_package(Ed25519PrivateKey.generate(),
                                                             h.manifest_text(h.FIRST, version="0.0.9")),
    "a signature over another manifest": lambda p: {**p, "manifest": json.loads(
        h.manifest_text(h.FIRST, version="0.0.9", name="Changed"))},
    "a signature that is no signature": lambda p: _broken(p, signature="AAAA"),
    "another keyId": lambda p: _broken(p, keyId="ed25519:" + "0" * 16),
    "a theme's form": lambda p: _broken(p, form="automatos-theme-signature/v1"),
    "no signature": lambda p: {key: value for key, value in p.items() if key != "signature"},
    "no manifest": lambda p: {key: value for key, value in p.items() if key != "manifest"},
    "a manifest core refuses": lambda p: {**p, "manifest": {"bundle": 1}},
    "not an object": lambda p: [p],
}


@pytest.mark.parametrize("case", sorted(UNTRUSTED))
def test_an_earlier_package_that_does_not_verify_is_not_trusted(signer, case):
    private, keys = signer
    package = h.signed_package(private, h.manifest_text(h.FIRST, version="0.0.9"))
    with pytest.raises(Untrusted):
        trusted_earlier(UNTRUSTED[case](package), h.FIRST, "0.0.9", keys)


@pytest.mark.parametrize("module_id, version", [(h.SECOND, "0.0.9"), (h.FIRST, "0.0.8")],
                         ids=["another module", "another version than its tag"])
def test_an_earlier_package_for_another_module_or_version_is_not_trusted(signer, module_id, version):
    private, keys = signer
    with pytest.raises(Untrusted):
        trusted_earlier(h.signed_package(private, h.manifest_text(h.FIRST, version="0.0.9")), module_id, version,
                        keys)


def test_a_key_that_signs_themes_only_is_not_trusted(tmp_path):
    private = Ed25519PrivateKey.generate()
    keys = module_keys(h.keys_file(tmp_path, private, signs=("themes",)))
    with pytest.raises(Untrusted):
        trusted_earlier(h.signed_package(private, h.manifest_text(h.FIRST, version="0.0.9")), h.FIRST, "0.0.9", keys)


# --- the registry reader -----------------------------------------------------------------------------------------


def _earlier(registry: h.FakeRegistry, version: str = h.VERSION):
    return earlier_package(h.FIRST, version, h.REGISTRY_HOST, h.PACKAGE_PREFIX, registry.fetch)


def test_the_reader_picks_the_highest_plain_version_below_the_one_asked_for(signer):
    private, _ = signer
    packages = {v: h.signed_package(private, h.manifest_text(h.FIRST, version=v)) for v in ("0.0.2", "0.0.10")}
    registry = h.FakeRegistry(packages, tags=["0.0.2", "0.0.10", "0.1.0", "0.2.0", "latest", "0.0.11-rc.1", 7])
    earlier = _earlier(registry)
    assert earlier.version == "0.0.10" and earlier.package == packages["0.0.10"]
    paths = [path for path, _ in registry.calls]
    name = f"/v2/{h.PACKAGE_PREFIX}/{h.FIRST}"
    assert paths[0] == f"/token?scope=repository:{h.PACKAGE_PREFIX}/{h.FIRST}:pull"
    assert paths[1:3] == [f"{name}/tags/list", f"{name}/manifests/0.0.10"]
    assert paths[3].startswith(f"{name}/blobs/sha256:") and len(paths) == 4
    assert all(headers.get("Authorization") == "Bearer anonymous-pull" for _, headers in registry.calls[1:])


@pytest.mark.parametrize("tags, version, expected", [
    (["1.2.3", "1.10.0", "1.9.9"], "1.10.0", "1.9.9"),
    (["2.0.0", "1.0.0"], "1.0.0", None),
    (["v1.0.0", "1.0", "01.0.0", "1.0.0.0", None], "2.0.0", None),
    ([], "1.0.0", None),
])
def test_highest_below(tags, version, expected):
    assert highest_below(tags, version) == expected


def _layer_override(**layer: Any) -> Dict[str, bytes]:
    return {"/manifests/": json.dumps({"layers": [layer]}).encode()}


MISSES = {
    "no tag below": lambda pkg: h.FakeRegistry({"0.1.0": pkg}),
    "tags that are no list": lambda pkg: h.FakeRegistry({"0.0.9": pkg}, overrides={
        "/tags/list": b'{"tags": "0.0.9"}'}),
    "a token answer off its shape": lambda pkg: h.FakeRegistry({"0.0.9": pkg}, overrides={"/token?": b"{}"}),
    "malformed json": lambda pkg: h.FakeRegistry({"0.0.9": pkg}, overrides={"/manifests/": b"{not json"}),
    "two layers": lambda pkg: h.FakeRegistry({"0.0.9": pkg}, overrides={"/manifests/": json.dumps(
        {"layers": [{}, {}]}).encode()}),
    "a layer of another type": lambda pkg: h.FakeRegistry({"0.0.9": pkg}, overrides=_layer_override(
        mediaType="application/octet-stream", digest="sha256:" + "0" * 64, size=10)),
    "a layer over the size cap": lambda pkg: h.FakeRegistry({"0.0.9": pkg}, overrides=_layer_override(
        mediaType=release_registry.PACKAGE_LAYER_TYPE, digest="sha256:" + "0" * 64,
        size=release_registry.PACKAGE_MAX_BYTES + 1)),
    "a body whose hash is not its digest": lambda pkg: h.FakeRegistry({"0.0.9": pkg}, overrides={
        "/blobs/": b'{"manifest": {}}'}),
    "an oversized answer": lambda pkg: h.FakeRegistry({"0.0.9": pkg}, overrides={
        "/tags/list": b" " * (release_registry.TAGS_MAX_BYTES + 1)}),
}


@pytest.mark.parametrize("case", sorted(MISSES))
def test_the_reader_treats_anything_off_its_shape_as_none(signer, case):
    private, _ = signer
    registry = MISSES[case](h.signed_package(private, h.manifest_text(h.FIRST, version="0.0.9")))
    with pytest.raises(RegistryMiss):
        _earlier(registry)


def test_an_unreachable_registry_is_none():
    with pytest.raises(RegistryMiss) as missed:
        earlier_package(h.FIRST, h.VERSION, h.REGISTRY_HOST, h.PACKAGE_PREFIX, h.unreachable)
    assert "could not be read" in str(missed.value)


class _Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_urllib_fetch_caps_the_answer_and_refuses_an_address_off_https(monkeypatch):
    class Opener:
        def open(self, request, timeout):
            assert timeout == release_registry.TIMEOUT_SECONDS
            return _Answer(b"x" * 11)

    monkeypatch.setattr(release_registry, "_OPENER", Opener())
    assert release_registry.urllib_fetch("https://registry.example.test/v2/", {}, 11) == b"x" * 11
    with pytest.raises(RegistryError):
        release_registry.urllib_fetch("https://registry.example.test/v2/", {}, 10)
    with pytest.raises(RegistryError):
        release_registry.urllib_fetch("http://registry.example.test/v2/", {}, 10)


def test_a_redirect_keeps_the_token_on_the_host_drops_it_elsewhere_and_never_leaves_https():
    handler = release_registry._SameHostAuth()
    request = urllib.request.Request("https://registry.example.test/v2/x/blobs/sha256:0",
                                     headers={"Authorization": "Bearer anonymous-pull"})
    same = handler.redirect_request(request, None, 307, "", {}, "https://registry.example.test/other")
    assert same.get_header("Authorization") == "Bearer anonymous-pull"
    elsewhere = handler.redirect_request(request, None, 307, "", {}, "https://storage.example.test/blob?sig=1")
    assert elsewhere.get_header("Authorization") is None
    with pytest.raises(RegistryError):
        handler.redirect_request(request, None, 307, "", {}, "http://storage.example.test/blob")


def test_a_module_compared_with_a_trusted_earlier_version_names_it(tmp_path):
    private = Ed25519PrivateKey.generate()
    keys_path = h.keys_file(tmp_path, private)
    registry = h.FakeRegistry({"0.0.9": h.signed_package(private, h.manifest_text(h.FIRST, version="0.0.9"))})
    compared = sign_release.compared_modules([prepare(h.manifest_text(h.FIRST))], h.REGISTRY_HOST, h.PACKAGE_PREFIX,
                                             registry.fetch, keys_path)
    assert (compared[0].earlier_version, compared[0].changes.asks_more) == ("0.0.9", False)


# --- the summary -------------------------------------------------------------------------------------------------


HOSTILE = "``` </details><script>alert(1)</script> | **bold** [link](https://evil.example.test)\n# Heading"


def test_a_code_span_is_longer_than_any_backtick_run_and_one_line():
    shown = code(HOSTILE)
    assert shown.startswith("```` ") and shown.endswith(" ````") and "\n" not in shown
    assert "\\|" in cell("a | b") and code("") == "` (none) `"


def _summary(changes: Changes, note: Optional[str] = None, earlier: Optional[str] = None) -> str:
    request = parse_request(h.request_bytes(h.request_document([h.manifest_text(h.FIRST)])))
    item = Compared(prepared=prepare(request.manifests[0]), changes=changes, earlier_version=earlier,
                    earlier_key="ed25519:" + "0" * 16 if earlier else None, note=note)
    return release_summary.summary(request, [item], HOSTILE)


def test_the_summary_keeps_hostile_text_inside_its_code_spans():
    changes = Changes(scopes_added=(HOSTILE,), charts=(HOSTILE,), publisher=("", HOSTILE),
                      files_changed=(HOSTILE,), name=("Example", HOSTILE))
    shown = _summary(changes, earlier="0.0.9")
    assert shown.count(code(HOSTILE)) == 5
    without_spans = shown.replace(code(HOSTILE), "").replace(cell(HOSTILE), "")
    assert "<script>" not in without_spans and "# Heading" not in without_spans
    assert f"Started by | {cell(HOSTILE)} |" in shown


def test_the_summary_shows_who_asked_the_table_the_flags_and_the_details():
    shown = _summary(compare(None, BEFORE), note="The registry holds no version of it below 0.1.0.")
    assert shown.index("| Module | Version | Digest | Compared with | Asks for more than before |") < shown.index(
        "### 1. ")
    assert f"[run {h.RUN}](https://github.com/{h.ALLOWED_REPOSITORY}/actions/runs/{h.RUN})" in shown
    assert f"[{h.COMMIT}](https://github.com/{h.ALLOWED_REPOSITORY}/commit/{h.COMMIT})" in shown
    assert release_summary.PROOF_SHOWS in shown and "| **yes** |" in shown
    assert release_summary.CHECK_THE_COMMIT in shown and "/compare/" not in shown
    assert "Nothing earlier was compared: The registry holds no version of it below 0.1.0." in shown
    assert f"- New scope: {code(BEFORE.scopes[0])}" in shown
    assert "<details>" in shown and prepare(h.manifest_text(h.FIRST)).signed_text in shown
    assert "Its whole manifest, every field of which the signature covers:" in shown
    assert '"description": "One sentence a person reads on the Modules screen."' in shown


def test_every_place_the_manifest_differs_is_named_whatever_the_field():
    changes = compare(BEFORE, _with({"description": "Another sentence a person reads."}))
    assert changes.fields == ("description",) and changes.asks_more is False
    assert compare(None, BEFORE).fields == ()
    shown = _summary(changes, earlier="0.0.9")
    assert f"- Every place the manifest differs from the earlier one: {code('description')}" in shown
    assert "Nothing else changed." not in shown


def test_a_long_list_of_differing_places_says_how_many_more():
    fields = tuple(f"module.parts[{index}]" for index in range(release_summary.FIELDS_SHOWN + 3))
    shown = _summary(Changes(fields=fields), earlier="0.0.9")
    assert code(fields[release_summary.FIELDS_SHOWN - 1]) in shown and ", and 3 more" in shown
    assert code(fields[release_summary.FIELDS_SHOWN]) not in shown


def test_a_module_that_asks_for_nothing_new_says_so():
    shown = _summary(Changes(files_changed=("records.json",)), earlier="0.0.9")
    assert "It asks for nothing new." in shown and "| no |" in shown
    assert f"(https://github.com/{h.ALLOWED_REPOSITORY}/compare/module-v0.0.9...{h.TAG})" in shown
    assert f"- File changed: {code('records.json')}" in shown
