"""PRD-288 W1 US-102 (§9.1, §4.2) — the Marketplace's bundle registry takes the `module` type, and nothing else
about the Marketplace changes.

* ``validate_bundle`` accepts a module's manifest (``"type": "module"``) on the unchanged envelope, and its
  canonical bytes and revision are the format's own;
* the items feed reads only its own four types (``FEED_TYPES``): a catalogue entry of type ``module`` is no entry,
  is skipped by W1's reader exactly as an unknown type is (neither listed nor refused), and ``parse_item_entry``
  refuses it; the Sync's import order and the local mapping table's types (and so its DB check) stay the four;
* the scopes a manifest may list are the scopes a key can be given: ``VALID_PERMISSIONS`` is defined in
  ``core/auth/scopes.py`` and ``api/api_keys.py`` holds the same object.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ORCH_ROOT = Path(__file__).resolve().parent.parent
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

import core.models  # noqa: E402,F401  (registers every table the foreign keys name)
from config import config  # noqa: E402
from core.auth import scopes  # noqa: E402
from core.models.marketplace_cloud import CLOUD_ITEM_TYPES, ITEM_TYPE_CHECK  # noqa: E402
from services.marketplace_bundles import import_items, items_feed, schema  # noqa: E402
from services.marketplace_bundles.canonical import canonical_bytes, revision_of  # noqa: E402
from services.marketplace_bundles.catalog_paths import bundle_path  # noqa: E402
from services.marketplace_bundles.items_feed import EntryRefused  # noqa: E402
from services.marketplace_bundles.validate import validate_bundle  # noqa: E402
from services.marketplace_cloud import feed  # noqa: E402
from services.module_host.manifest import ManifestRefused, parse_manifest  # noqa: E402
from services.themes import signature_verify  # noqa: E402
from tests.test_prd288_w1_manifest import module_manifest  # noqa: E402

FEED_FOUR = ("agent", "playbook", "package", "plugin")
GENERATED = "2026-12-02T09:00:00+00:00"


def _module_entry(bundle):
    """What a catalogue would list for ``bundle``, were one to list a module (K11's keys)."""
    revision = revision_of(bundle)
    return {
        "type": bundle["type"], "externalId": bundle["externalId"], "version": bundle["version"],
        "revision": revision, "name": bundle["name"], "description": bundle["description"],
        "category": bundle["category"], "icon": bundle["icon"], "tags": list(bundle["tags"]),
        "publisher": {"name": bundle["publisher"]["name"]}, "trust": items_feed.ENTRY_TRUST,
        "bundle": bundle_path(revision),
    }


@pytest.fixture
def catalogue(monkeypatch, tmp_path):
    """W1's reader set up as ``test_prd270w2_items_feed``'s ``cloud`` sets it, with a keys file of no key."""
    keys = tmp_path / "signing-keys.json"
    keys.write_text(json.dumps({"schema": 1, "keys": []}), encoding="utf-8")
    monkeypatch.setattr(signature_verify, "KEYS_PATH", keys)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_CLOUD_FEED_MAX_KB", 1024)


def test_the_bundle_registry_takes_the_module_type_on_the_unchanged_envelope():
    bundle = module_manifest()
    assert "module" in schema.BUNDLE_TYPES and schema.TYPE_SPECS["module"]["fields"]["type"]["values"] == {"module"}
    assert validate_bundle(bundle) is bundle
    envelope = set(schema.TYPE_SPECS["agent"]["fields"]) - {"agent"}
    assert set(schema.TYPE_SPECS["module"]["fields"]) - {"module"} == envelope
    raw = canonical_bytes(bundle)
    assert revision_of(bundle) == hashlib.sha256(raw).hexdigest()
    body = schema.TYPE_SPECS["module"]["fields"]["module"]["fields"]
    assert set(body) == {"schema", "id", "needs", "parts", "permissions", "scopes"}
    part = body["parts"]["items"]
    assert set(part["fields"]) == {"socket", "form", "files", "chart", "images", "needs", "pages"}  # pages: §10.4
    page = part["fields"]["pages"]["items"]
    assert set(page["fields"]) == {"id", "path", "label", "menu", "document"}  # document: §11.5
    assert page["required"] == {"id", "path", "label", "menu"}  # a built-in page names no document
    assert part["required"] == {"socket", "form"}


def test_the_items_feed_reads_only_its_own_four_types():
    assert schema.FEED_TYPES == FEED_FOUR and items_feed.FEED_TYPES == FEED_FOUR
    assert set(schema.FEED_TYPES) < set(schema.BUNDLE_TYPES)
    assert items_feed.ENTRY_SPEC["fields"]["type"]["values"] == frozenset(FEED_FOUR)
    assert import_items.ITEM_TYPES == ("agent", "playbook", "package")
    assert CLOUD_ITEM_TYPES == FEED_FOUR and "module" not in ITEM_TYPE_CHECK


def test_a_module_entry_is_no_feed_entry_and_is_refused_as_one():
    entry = _module_entry(module_manifest())
    assert not items_feed.is_bundle_item(entry)
    assert items_feed.NO_ENTRIES.read(entry) == items_feed.NO_ENTRIES
    with pytest.raises(EntryRefused, match="item types"):
        items_feed.parse_item_entry(entry)


def test_the_catalogue_skips_a_module_entry_as_it_skips_an_unknown_type(catalogue):
    module = _module_entry(module_manifest())
    unknown = {**module, "type": "widget"}
    for item in (module, unknown):
        data = json.dumps({"schema": 1, "generatedAt": GENERATED, "items": [item]}).encode("utf-8")
        parsed = feed.parse_catalog(data, None)
        assert parsed.entries == items_feed.NO_ENTRIES and parsed.items == () and parsed.refused == ()
        assert parsed.skipped == 1, item["type"]


def test_the_scopes_a_manifest_may_list_are_the_scopes_a_key_can_be_given():
    from api import api_keys, admin_products

    assert api_keys.VALID_PERMISSIONS is scopes.VALID_PERMISSIONS
    assert admin_products.VALID_PERMISSIONS is scopes.VALID_PERMISSIONS
    assert {scopes.TASKS_WRITE, scopes.AGENTS_CHAT, scopes.REPORTS_WRITE} <= set(scopes.VALID_PERMISSIONS)
    for scope in scopes.VALID_PERMISSIONS:
        document = module_manifest()
        document["module"]["scopes"] = [scope]
        if scope == scopes.AUDIT_READ:  # PRD-313 US-401: a workspace's admin gives this one, to a key of its own
            with pytest.raises(ManifestRefused):
                parse_manifest(document)
        else:
            assert parse_manifest(document).scopes == (scope,)
