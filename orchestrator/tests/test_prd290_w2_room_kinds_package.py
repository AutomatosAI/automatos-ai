"""PRD-290 Wave 2 (US-201, §5.4) — a module's ``rooms`` file, checked when its package is added.

* A manifest may list a ``rooms`` part; its one file, an ``automatos-room-kinds/v1`` document, is read into the
  module's kinds, each named ``<module id>/<name>``; ``agents`` defaults to none and ``auto`` to false.
* A file off the format refuses the package (code ``rooms``), naming the file: a key the format does not have (at any
  depth), text that is no JSON, another format, a name off its grammar, a kind whose full name is longer than a
  room's kind takes, a label that shows nothing, a kind named twice, an agent listed twice, an agent that is not one
  of the module's own agent documents, a rooms part of two files, no kinds or more than ``KINDS_MAX``.
* Through ``add_package``, such a package is refused whole and nothing is stored.
* A stored package's kinds are read again from its stored text when the cache loses a file between looking for it
  and reading it: never read from an empty text.
"""
from __future__ import annotations

import json

import pytest

from config import config
from core.models.module_host import ModulePackage
from core.models.rooms import ROOM_KIND_MAX
from services.module_host import entitlement, room_kinds
from services.module_host.content import check_content
from services.module_host.entitlement import ProviderRegistry
from services.module_host.errors import MANIFEST_REFUSAL_CODES, ManifestRefused
from services.module_host.manifest import parse_manifest
from services.module_host.packages import manifest_of
from services.module_host.room_kinds import KINDS_MAX, check_room_kinds, split_kind, stored_room_kinds
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b
from tests import helpers_prd290_w2_rooms as r


def _kinds(module):
    manifest = parse_manifest(module.manifest)
    check_content(manifest, module.files)
    return check_room_kinds(manifest, module.files, {module.ids.watch, module.ids.mate})


def _refusal(module) -> str:
    with pytest.raises(ManifestRefused) as refused:
        check_content(parse_manifest(module.manifest), module.files)
    assert refused.value.code == "rooms" and "rooms" in MANIFEST_REFUSAL_CODES
    return refused.value.message


def test_a_rooms_part_is_read_into_the_module_s_kinds():
    module = r.crew_with_rooms()

    review, watch = _kinds(module)

    assert (review.kind, review.label, review.agents, review.auto) == (
        f"{module.id}/review", "Review", (module.ids.watch, module.ids.mate), True)
    assert (watch.kind, watch.agents, watch.auto) == (f"{module.id}/watch", (module.ids.watch,), False)
    assert split_kind(review.kind) == (module.id, "review")


def test_agents_and_auto_may_be_left_out():
    module = r.crew_with_rooms(kinds=[{"name": "quiet", "label": "Quiet"}])

    (quiet,) = _kinds(module)

    assert (quiet.agents, quiet.auto) == ((), False)


@pytest.mark.parametrize("kinds", [
    [{"name": "review", "label": "Review", "colour": "red"}],
    [{"name": "review", "label": "Review", "agents": [], "auto": "yes"}],
    [{"name": "Review", "label": "Review"}],
    [{"name": "re view", "label": "Review"}],
    [{"name": "review", "label": ""}],
    [],
    [{"name": f"k{n}", "label": f"Kind {n}"} for n in range(KINDS_MAX + 1)],
], ids=["unknown-key", "auto-not-a-flag", "upper-case", "space", "empty-label", "no-kinds", "too-many"])
def test_a_file_off_the_format_refuses_the_package_naming_the_file(kinds):
    message = _refusal(r.crew_with_rooms(kinds=kinds))

    assert r.ROOMS_PATH in message


@pytest.mark.parametrize("body", [
    "kinds: [review]",
    json.dumps({"format": "automatos-room-kinds/v2", "kinds": [{"name": "review", "label": "Review"}]}),
    json.dumps({"format": "automatos-room-kinds/v1", "kinds": [{"name": "review", "label": "Review"}], "x": 1}),
], ids=["not-json", "another-format", "top-level-key"])
def test_a_document_of_another_shape_refuses_the_package(body):
    message = _refusal(r.with_rooms_text(r.crew_with_rooms(), body))

    assert r.ROOMS_PATH in message


def test_a_kind_whose_full_name_is_too_long_for_a_room_is_refused():
    mid = h.module_id(slug="a" * 30, namespace="n" * 20)
    name = "k" * (ROOM_KIND_MAX - len(mid))  # one past: <id>/<name> is ROOM_KIND_MAX + 1 long
    message = _refusal(r.crew_with_rooms(mid=mid, kinds=[{"name": name, "label": "Long"}]))

    assert "longer than a room's kind takes" in message


def test_a_label_of_control_characters_only_is_refused():
    message = _refusal(r.crew_with_rooms(kinds=[{"name": "review", "label": "\u0007\u0007"}]))

    assert "label" in message


def test_a_kind_named_twice_is_refused():
    kinds = [{"name": "review", "label": "Review"}, {"name": "review", "label": "Review again"}]

    assert "a second time" in _refusal(r.crew_with_rooms(kinds=kinds))


def test_an_agent_listed_twice_in_a_kind_is_refused():
    module = r.crew_with_rooms()
    twice = r.crew_with_rooms(mid=module.id, kinds=[r.kind("review", "Review", ["0" * 32, "0" * 32])])

    assert "twice" in _refusal(twice)


def test_an_agent_that_is_not_one_of_the_module_s_agent_documents_is_refused():
    stranger = b.external_id()
    module = r.crew_with_rooms(kinds=[r.kind("review", "Review", [stranger])])

    message = _refusal(module)

    assert stranger in message and "not one of the module's agent documents" in message


def test_a_kind_naming_an_agent_of_a_module_that_brings_no_agents_is_refused():
    ext = b.external_id()
    rooms_files = {r.ROOMS_PATH: r.rooms_doc([r.kind("review", "Review", [ext])])}
    raw = h.manifest(h.module_id(), parts=[h.data_part("rooms", rooms_files)], scopes=())

    with pytest.raises(ManifestRefused) as refused:
        check_content(parse_manifest(raw), rooms_files)

    assert refused.value.code == "rooms"


def test_a_rooms_part_of_two_files_is_refused():
    module = r.crew_with_rooms()
    second = {"parts/rooms/more.json": r.rooms_doc([r.kind("more", "More", [])])}
    item_files = {path: text for path, text in module.files.items() if path != r.ROOMS_PATH}
    rooms_files = {r.ROOMS_PATH: module.files[r.ROOMS_PATH], **second}
    raw = h.manifest(module.id, parts=[h.data_part("marketplace-item", item_files), h.data_part("rooms", rooms_files)],
                     scopes=())

    with pytest.raises(ManifestRefused) as refused:
        check_content(parse_manifest(raw), {**item_files, **rooms_files})

    assert refused.value.code == "rooms" and "exactly one" in refused.value.message


@pytest.mark.parametrize("kind", ["channel", "acme.crew", "acme.crew/", "acme.crew/Review", "Acme.crew/review",
                                  "acme.crew/review/x", "nope/review"])
def test_a_text_off_the_kind_grammar_is_no_module_kind(kind):
    assert split_kind(kind) is None


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def test_an_off_format_rooms_file_refuses_the_whole_package_and_nothing_is_stored(db):
    ws = h.workspace(db)
    module = r.crew_with_rooms(kinds=[{"name": "review", "label": "Review", "members": []}])

    with pytest.raises(ManifestRefused) as refused:
        b.add(db, ws, module)

    assert refused.value.code == "rooms"
    db.rollback()
    assert db.get(ModulePackage, module.id) is None


def test_a_package_with_its_room_kinds_is_stored(db):
    ws = h.workspace(db)
    module = r.crew_with_rooms()

    package = b.add(db, ws, module)

    assert package.all_files_stored is True


class _LostAfterOneLook:
    """A kinds cache that finds each file once and has lost it on the next look: an eviction by another request
    between ``stored_room_kinds`` looking for the file and reading it."""

    def __init__(self, real) -> None:
        self._real = real
        self._looked: set = set()

    def get(self, key):
        if key in self._looked:
            return None
        self._looked.add(key)
        return self._real.get(key)

    def put(self, key, value) -> None:
        self._real.put(key, value)


def test_a_file_evicted_between_the_look_and_the_read_is_read_again_from_its_stored_text(db, monkeypatch):
    ws = h.workspace(db)
    module = r.crew_with_rooms()
    package = b.add(db, ws, module)
    manifest = manifest_of(package)
    stored_room_kinds(db, package, manifest)  # the file is in the cache now
    monkeypatch.setattr(room_kinds, "kinds_cache", _LostAfterOneLook(room_kinds.kinds_cache))

    kinds = stored_room_kinds(db, package, manifest)

    assert [kind.kind for kind in kinds] == [f"{module.id}/review", f"{module.id}/watch"]
