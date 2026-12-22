"""PRD-288 W1 US-102 (§9.1 "Needs", "The core version", D14) — what a module needs of the install.

* The core version: ``>=X.Y.Z`` against ``config.AUTOMATOS_VERSION``. A release too old is refused before anything
  is stored, naming the module, what it needs and what runs; a release new enough (or exactly it) is satisfied; a
  candidate comes before its release; a build that is not ``X.Y.Z[-suffix]`` (``dev``, a commit id) is accepted
  with ``known=False``.
* Hard needs: each one the install does not know is reported, and the refusal names both modules.
* Optional needs: a part waiting for an absent optional module is left out, reported with the module it waits for;
  a part whose optional modules are all present stays.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ORCH_ROOT = Path(__file__).resolve().parent.parent
if str(ORCH_ROOT) not in sys.path:
    sys.path.insert(0, str(ORCH_ROOT))

from config import UNVERSIONED_BUILD  # noqa: E402
from services.module_host.core_version import CoreVersion, check_core_version, core_satisfies  # noqa: E402
from services.module_host.errors import ManifestRefused  # noqa: E402
from services.module_host.manifest import parse_manifest  # noqa: E402
from services.module_host.needs import check_hard_needs, left_out_parts, missing_hard_needs  # noqa: E402
from tests.test_prd288_w1_manifest import MODULE_ID, module_manifest  # noqa: E402


def _manifest(core=">=0.14.0", hard=("acme.base",), optional=("acme.extra",), waits=("acme.extra",)):
    document = module_manifest()
    document["module"]["needs"] = {"core": core, "modules": list(hard), "optional": list(optional)}
    document["module"]["parts"][2]["needs"] = list(waits)
    return parse_manifest(document)


@pytest.mark.parametrize("running", ["0.13.9", "0.13.99", "0.9.0", "0.14.0-rc.1"])
def test_a_core_too_old_is_refused_naming_the_module_and_both_versions(running):
    assert core_satisfies(">=0.14.0", running) == CoreVersion(known=True, satisfied=False)
    with pytest.raises(ManifestRefused) as refused:
        check_core_version(_manifest(), running)
    assert refused.value.code == "core-version"
    for text in (f'"{MODULE_ID}"', '">=0.14.0"', f'"{running}"'):
        assert text in refused.value.message, refused.value.message


@pytest.mark.parametrize("running", ["0.14.0", "0.14.1", "0.15.0", "1.0.0", "0.14.1-rc.1", "10.0.0"])
def test_a_core_new_enough_satisfies(running):
    assert core_satisfies(">=0.14.0", running) == CoreVersion(known=True, satisfied=True)
    assert check_core_version(_manifest(), running) == CoreVersion(known=True, satisfied=True)


@pytest.mark.parametrize("running", [UNVERSIONED_BUILD, "dev", "a" * 40, "0.14", "v0.14.0", "", None, "0.14.0+build"])
def test_a_build_that_is_no_release_cannot_be_compared_and_is_accepted(running):
    assert core_satisfies(">=99.0.0", running) == CoreVersion(known=False, satisfied=True)
    assert check_core_version(_manifest(core=">=99.0.0"), running) == CoreVersion(known=False, satisfied=True)


@pytest.mark.parametrize("range_text", ["0.14.0", ">0.14.0", ">=0.14", "<=1.0.0", ">=0.14.0 <1.0.0", None])
def test_a_range_other_than_at_least_is_refused(range_text):
    with pytest.raises(ManifestRefused) as refused:
        core_satisfies(range_text, "0.14.0")
    assert refused.value.code == "core-version"


def test_a_missing_hard_need_is_reported_and_refused_naming_both_modules():
    manifest = _manifest(hard=("acme.base", "acme.tools"))
    assert missing_hard_needs(manifest, {"acme.base", "acme.tools", "acme.other"}) == ()
    assert check_hard_needs(manifest, ["acme.base", "acme.tools"]) is None
    assert missing_hard_needs(manifest, {"acme.tools"}) == ("acme.base",)
    assert missing_hard_needs(manifest, set()) == ("acme.base", "acme.tools")
    with pytest.raises(ManifestRefused) as refused:
        check_hard_needs(manifest, {"acme.base"})
    assert refused.value.code == "needs"
    assert f'"{MODULE_ID}"' in refused.value.message and '"acme.tools"' in refused.value.message
    assert missing_hard_needs(_manifest(hard=()), set()) == ()


def test_a_part_waiting_for_an_absent_optional_module_is_left_out_and_reported():
    manifest = _manifest(optional=("acme.extra", "acme.more"), waits=("acme.extra", "acme.more"))
    waiting = manifest.parts[2]
    assert left_out_parts(manifest, {"acme.extra", "acme.more"}) == ()
    assert left_out_parts(manifest, {"acme.extra"}) == ((waiting, "acme.more"),)
    assert left_out_parts(manifest, set()) == ((waiting, "acme.extra"),)
    others = [part for part in manifest.parts if part is not waiting]
    assert all(part.needs == () for part in others)  # a part that waits for nothing is never left out
    assert left_out_parts(_manifest(waits=()), set()) == ()
