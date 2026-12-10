"""The request a module release sends to the "Sign a release's modules" workflow, read before anything else.

``.github/workflows/sign-release.yml`` takes three inputs: ``request_id``, ``request`` and ``proof``
(``release_proof.py``). The request is JSON text of exactly this shape, and nothing else::

    {"form": "automatos-module-signing-request/v1",
     "id": "<32 lower-case hex: the run's request_id>",
     "release": {"repository": "<owner>/<name>", "tag": "module-vX.Y.Z", "commit": "<40 lower-case hex>",
                 "run": "<digits>"},
     "modules": [{"manifest": "<the text of one module.json>"}, ...]}

with 1 to ``MODULES_MAX`` modules. ``parse_request`` refuses anything else with one plain sentence: text that is not
UTF-8 or not JSON, a key named twice in one object, a key missing or extra, a value off its form. Each manifest is
only taken as text here; ``sign_release.py`` reads it with core's own check. ``checked_request_id`` refuses a run
whose ``request_id`` is not 32 lower-case hex characters or is not the request's ``id``.

Standard library only: no key, no network, no core service.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

REQUEST_FORM = "automatos-module-signing-request/v1"
REQUEST_KEYS = frozenset({"form", "id", "release", "modules"})
RELEASE_KEYS = frozenset({"repository", "tag", "commit", "run"})
MODULE_KEYS = frozenset({"manifest"})
MODULES_MAX = 20
# GitHub takes at most 65,535 characters of inputs for one dispatch, the proof among them.
REQUEST_MAX_BYTES = 64 * 1024
TEXT_ENCODING = "utf-8"
TAG_PREFIX = "module-v"
TAG_REF_PREFIX = "refs/tags/"

_REQUEST_ID = re.compile(r"[0-9a-f]{32}")
_REPOSITORY = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})/[A-Za-z0-9._-]{1,100}")
_TAG = re.compile(r"module-v((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_RUN = re.compile(r"[0-9]{1,20}")

NOT_TEXT = "The request isn't UTF-8 text of at most 64 KiB, so nothing was signed."
NOT_JSON = "The request isn't JSON (or names a key twice in one object), so nothing was signed."
NOT_A_REQUEST = (
    'The request must be exactly {"form", "id", "release", "modules"} with the form '
    f'"{REQUEST_FORM}", so nothing was signed.'
)
BAD_ID = "The request's id must be 32 lower-case hex characters, so nothing was signed."
BAD_RELEASE = (
    'The request\'s release must be exactly {"repository", "tag", "commit", "run"}, all text, so nothing was signed.'
)
BAD_REPOSITORY = "The request's release repository must be <owner>/<name>, so nothing was signed."
BAD_TAG = "The request's release tag must be module-v<X.Y.Z> (plain numbers), so nothing was signed."
BAD_COMMIT = "The request's release commit must be 40 lower-case hex characters, so nothing was signed."
BAD_RUN = "The request's release run must be the run's id (digits only), so nothing was signed."
BAD_MODULES = (
    f'The request\'s modules must be a list of 1 to {MODULES_MAX} {{"manifest": text}}, so nothing was signed.'
)
BAD_REQUEST_ID = "This run's request_id must be 32 lower-case hex characters, so nothing was signed."
ID_DIFFERS = "This run's request_id is not the request's id, so nothing was signed."


class RequestRefused(ValueError):
    """Why the request was refused: one plain sentence."""


@dataclass(frozen=True)
class Release:
    """The release that asks: its repository, tag, commit and run, and the version its tag names."""

    repository: str
    tag: str
    commit: str
    run: str

    @property
    def version(self) -> str:
        """``X.Y.Z`` of the tag ``module-vX.Y.Z``."""
        return self.tag[len(TAG_PREFIX):]

    @property
    def ref(self) -> str:
        """``refs/tags/<tag>``: the ref the release's workflow ran at."""
        return f"{TAG_REF_PREFIX}{self.tag}"

    @property
    def run_url(self) -> str:
        """The release's run on GitHub."""
        return f"https://github.com/{self.repository}/actions/runs/{self.run}"

    @property
    def commit_url(self) -> str:
        """The release's commit on GitHub: its page names the branches that hold it."""
        return f"https://github.com/{self.repository}/commit/{self.commit}"

    def compare_url(self, earlier_version: str) -> str:
        """What changed in the repository from the release of ``earlier_version`` (a plain ``X.Y.Z``) to this one."""
        return f"https://github.com/{self.repository}/compare/{TAG_PREFIX}{earlier_version}...{self.tag}"


@dataclass(frozen=True)
class Request:
    """A request of the right shape: its id, the release that asks, and each module's manifest text, in order."""

    id: str
    release: Release
    manifests: Tuple[str, ...]


def _unique_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """An object's pairs as a dict; a key named twice is refused (``ValueError``)."""
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("a key named twice")
    return dict(pairs)


def _text(raw: bytes) -> str:
    if len(raw) > REQUEST_MAX_BYTES:
        raise RequestRefused(NOT_TEXT)
    try:
        return raw.decode(TEXT_ENCODING)
    except UnicodeError:
        raise RequestRefused(NOT_TEXT) from None


def _matched(value: Any, pattern: "re.Pattern[str]", refusal: str) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise RequestRefused(refusal)
    return value


def _release(raw: Any) -> Release:
    if not isinstance(raw, dict) or set(raw) != RELEASE_KEYS:
        raise RequestRefused(BAD_RELEASE)
    return Release(
        repository=_matched(raw["repository"], _REPOSITORY, BAD_REPOSITORY),
        tag=_matched(raw["tag"], _TAG, BAD_TAG),
        commit=_matched(raw["commit"], _COMMIT, BAD_COMMIT),
        run=_matched(raw["run"], _RUN, BAD_RUN),
    )


def _manifests(raw: Any) -> Tuple[str, ...]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= MODULES_MAX:
        raise RequestRefused(BAD_MODULES)
    for module in raw:
        if not isinstance(module, dict) or set(module) != MODULE_KEYS or not isinstance(module["manifest"], str):
            raise RequestRefused(BAD_MODULES)
    return tuple(module["manifest"] for module in raw)


def parse_request(raw: bytes) -> Request:
    """The request in ``raw`` (the input's bytes, exactly as received), once its shape holds (module docstring);
    ``RequestRefused`` otherwise."""
    text = _text(raw)
    try:
        document = json.loads(text, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        raise RequestRefused(NOT_JSON) from None
    if not isinstance(document, dict) or set(document) != REQUEST_KEYS or document["form"] != REQUEST_FORM:
        raise RequestRefused(NOT_A_REQUEST)
    return Request(id=_matched(document["id"], _REQUEST_ID, BAD_ID), release=_release(document["release"]),
                   manifests=_manifests(document["modules"]))


def checked_request_id(request_id: Any, request: Request) -> str:
    """The run's ``request_id`` once it is 32 lower-case hex characters and the request's own id."""
    checked = _matched(request_id, _REQUEST_ID, BAD_REQUEST_ID)
    if checked != request.id:
        raise RequestRefused(ID_DIFFERS)
    return checked
