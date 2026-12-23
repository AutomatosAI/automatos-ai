"""The earlier version of a module, read best effort from the public registry its release publishes packages to.

A module release publishes each module's package (the body core's ``PUT /api/modules/{id}/package`` takes:
``{"manifest", "files", "signature"}``) as an OCI artifact, ``<registry>/<prefix>/<module id>:<version>``, with
one layer holding the package file. ``earlier_package`` reads, with the standard library only:

1. an anonymous pull token: ``https://<registry>/token?scope=repository:<name>:pull``;
2. the tags: ``/v2/<name>/tags/list``. Only plain ``X.Y.Z`` tags count; the highest one below the version asked for
   is chosen;
3. that tag's OCI manifest: ``/v2/<name>/manifests/<tag>``, which must list exactly one layer of type
   ``PACKAGE_LAYER_TYPE`` with a sha256 digest and a size under the cap;
4. that layer: ``/v2/<name>/blobs/<digest>``, whose sha256 must be its digest and whose text must be a JSON object.

Every answer has a size cap and every call a timeout (``urllib_fetch``). Anything that fails (no tag below, an
answer off its shape, too big, unreachable) is ``RegistryMiss`` with one plain sentence: the caller says so and
treats everything the module asks for as new. Nothing read here is trusted: ``release_changes.trusted_earlier``
takes the package only once core's own check verifies its signature.

The HTTP call is a parameter (``Fetch``), so tests use a fake and never touch the network. The registry host and
the repository prefix are the workflow's ``env`` values, handed in as arguments.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

PACKAGE_LAYER_TYPE = "application/vnd.automatos.module.package.file.v1+json"
OCI_MANIFEST_TYPE = "application/vnd.oci.image.manifest.v1+json"
TOKEN_MAX_BYTES = 64 * 1024
TAGS_MAX_BYTES = 1024 * 1024
MANIFEST_MAX_BYTES = 64 * 1024
PACKAGE_MAX_BYTES = 8 * 1024 * 1024
TIMEOUT_SECONDS = 15
HTTPS = "https"
_SEMVER = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_LAYER_DIGEST = re.compile(r"sha256:([0-9a-f]{64})")

UNREACHABLE = "The registry could not be read ({reason})."
NO_EARLIER = "The registry holds no version of it below {version}."
OFF_SHAPE = "The registry's answer for {what} was not what a published package looks like."

Fetch = Callable[[str, Mapping[str, str], int], bytes]


class RegistryError(Exception):
    """An HTTP call that failed: unreachable, an error status, a redirect off HTTPS, or an answer over its cap."""


class RegistryMiss(Exception):
    """No earlier package could be read: one plain sentence."""


@dataclass(frozen=True)
class Earlier:
    """An earlier package as the registry holds it: its version (the tag) and the package file's JSON object."""

    version: str
    package: Mapping[str, Any]


def semver(text: Any) -> Optional[Tuple[int, int, int]]:
    """``(X, Y, Z)`` of a plain ``X.Y.Z``; None for anything else."""
    match = _SEMVER.fullmatch(text) if isinstance(text, str) else None
    return tuple(int(part) for part in match.groups()) if match else None  # type: ignore[return-value]


def highest_below(tags: Sequence[Any], version: str) -> Optional[str]:
    """The highest plain ``X.Y.Z`` tag below ``version``; None when there is none. Other tags are ignored."""
    ceiling = semver(version)
    if ceiling is None:
        return None
    parsed = ((semver(tag), tag) for tag in tags)
    lower = [(number, tag) for number, tag in parsed if number is not None and number < ceiling]
    return max(lower)[1] if lower else None


class _SameHostAuth(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to HTTPS, and drop the bearer token when it leaves the registry's host."""

    def redirect_request(self, req: urllib.request.Request, fp: Any, code: int, msg: str, headers: Any,
                         newurl: str) -> Optional[urllib.request.Request]:
        """urllib's redirect, refused off HTTPS, without the token once it leaves the host."""
        target = urllib.parse.urlsplit(newurl)
        if target.scheme != HTTPS:
            raise RegistryError("a redirect off HTTPS")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and target.netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_SameHostAuth)


def urllib_fetch(url: str, headers: Mapping[str, str], max_bytes: int) -> bytes:
    """GET ``url`` over HTTPS with a timeout; the body, or ``RegistryError`` (an error status, over ``max_bytes``)."""
    if urllib.parse.urlsplit(url).scheme != HTTPS:
        raise RegistryError("an address off HTTPS")
    request = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with _OPENER.open(request, timeout=TIMEOUT_SECONDS) as answer:
            body = answer.read(max_bytes + 1)
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as error:
        raise RegistryError(type(error).__name__) from None
    if len(body) > max_bytes:
        raise RegistryError("an answer over its size cap")
    return body


def _json_object(body: bytes, what: str) -> Dict[str, Any]:
    try:
        value = json.loads(body.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        raise RegistryMiss(OFF_SHAPE.format(what=what)) from None
    if not isinstance(value, dict):
        raise RegistryMiss(OFF_SHAPE.format(what=what))
    return value


@dataclass(frozen=True)
class _Repository:
    """One repository of the registry and the anonymous pull token it is read with."""

    fetch: Fetch
    base: str
    name: str
    token: str = ""

    def get(self, path: str, max_bytes: int, accept: Optional[str] = None) -> bytes:
        """The body at ``path``; ``RegistryMiss`` when the call fails."""
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        headers = {**headers, "Accept": accept} if accept else headers
        try:
            return self.fetch(f"{self.base}{path}", headers, max_bytes)
        except RegistryError as error:
            raise RegistryMiss(UNREACHABLE.format(reason=error)) from None

    def tags(self) -> Sequence[Any]:
        """The repository's tags, as listed (none when it lists none)."""
        tags = _json_object(self.get(f"/v2/{self.name}/tags/list", TAGS_MAX_BYTES), "the tags").get("tags")
        if tags is None:
            return ()
        if not isinstance(tags, list):
            raise RegistryMiss(OFF_SHAPE.format(what="the tags"))
        return tags

    def layer_digest(self, tag: str) -> str:
        """The digest of the one package layer ``tag``'s OCI manifest lists."""
        off_shape = RegistryMiss(OFF_SHAPE.format(what=f"version {tag}"))
        body = self.get(f"/v2/{self.name}/manifests/{tag}", MANIFEST_MAX_BYTES, accept=OCI_MANIFEST_TYPE)
        layers = _json_object(body, f"version {tag}").get("layers")
        layer = layers[0] if isinstance(layers, list) and len(layers) == 1 else None
        if not isinstance(layer, dict) or layer.get("mediaType") != PACKAGE_LAYER_TYPE:
            raise off_shape
        size, digest = layer.get("size"), layer.get("digest")
        if not isinstance(size, int) or isinstance(size, bool) or not 0 < size <= PACKAGE_MAX_BYTES:
            raise off_shape
        if not isinstance(digest, str) or _LAYER_DIGEST.fullmatch(digest) is None:
            raise off_shape
        return digest

    def package(self, tag: str, digest: str) -> Dict[str, Any]:
        """The package file the layer ``digest`` holds, once its bytes hash to that digest."""
        body = self.get(f"/v2/{self.name}/blobs/{digest}", PACKAGE_MAX_BYTES)
        if "sha256:" + hashlib.sha256(body).hexdigest() != digest:
            raise RegistryMiss(OFF_SHAPE.format(what=f"version {tag}'s package"))
        return _json_object(body, f"version {tag}'s package")


def _signed_in(fetch: Fetch, host: str, name: str) -> _Repository:
    """The repository ``name`` with an anonymous pull token."""
    anonymous = _Repository(fetch=fetch, base=f"{HTTPS}://{host}", name=name)
    scope = urllib.parse.quote(f"repository:{name}:pull", safe=":/")
    token = _json_object(anonymous.get(f"/token?scope={scope}", TOKEN_MAX_BYTES), "a pull token").get("token")
    if not isinstance(token, str) or not token:
        raise RegistryMiss(OFF_SHAPE.format(what="a pull token"))
    return _Repository(fetch=fetch, base=anonymous.base, name=name, token=token)


def earlier_package(module_id: str, version: str, host: str, prefix: str, fetch: Fetch = urllib_fetch) -> Earlier:
    """The package of the highest plain version of ``module_id`` below ``version`` in the registry (module
    docstring), untrusted; ``RegistryMiss`` with one sentence when none can be read."""
    registry = _signed_in(fetch, host, f"{prefix}/{module_id}")
    tag = highest_below(registry.tags(), version)
    if tag is None:
        raise RegistryMiss(NO_EARLIER.format(version=version))
    return Earlier(version=tag, package=registry.package(tag, registry.layer_digest(tag)))
