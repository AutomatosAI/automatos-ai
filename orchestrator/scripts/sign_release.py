"""The keyless half of the "Sign a release's modules" workflow: read a release's request before it is signed, check
after.

``.github/workflows/sign-release.yml`` runs it in its prepare and verify jobs, never in the job that holds the key
(that job runs ``module_signer.py --batch`` alone; docs/module-host/signing-a-module.md)::

    cd orchestrator
    python -m scripts.release_proof --request request.json --proof proof.txt --claims-out claims.json
    python -m scripts.sign_release prepare --request request.json --request-id HEX --claims claims.json \
        --release-repository OWNER/NAME --release-workflow PATH --registry HOST --package-prefix PREFIX \
        [--actor LOGIN] [--summary FILE] [--outputs FILE]
    python -m scripts.sign_release verify --request request.json --batch batch.json --answers answers.json \
        --out DIR [--summary FILE]

``prepare`` refuses, with one plain sentence and exit 1, unless all of these hold: the request has its shape and
its id is the run's ``request_id`` (``release_request.py``); the claims of the proof, verified by
``release_proof.py`` in the step before, say the asker is the release it claims to be (``release_proof.check_claims``,
against the allowed repository and workflow the workflow file names); every manifest passes core's own check
(``sign_module.prepare``), every module's version is the tag's, and no module id appears twice. Then, for each
module, it reads the last version Automatos signed from the registry (``release_registry.py``), trusts it only when
core's check verifies its signature, and compares (``release_changes.py``). The job summary is
``release_summary.summary``; a page longer than GitHub shows for one step is refused, so the approver is never
asked to approve a run whose page is missing. The step output ``batch`` is canonical JSON: a list of
``{"id", "version", "digest", "signed_text"}`` in the request's order.

``verify`` reads the request again and, for each module in order, holds the signer's answer to core's own check
(``sign_module.verify_signed``) with that module's manifest, digest and signed text. If every module passes, it
writes ``<id>/signature.json`` and ``<id>/signed.json`` under ``--out``, the exact bytes the "Sign a module"
workflow writes for one module (``sign_module.write_signed``); if any fails, it writes nothing.

No key is ever read here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Make orchestrator package imports work when run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.release_changes import Untrusted, compare, module_keys, trusted_earlier  # noqa: E402
from scripts.release_proof import ProofRefused, audience_for, check_claims  # noqa: E402
from scripts.release_registry import Fetch, RegistryMiss, earlier_package, urllib_fetch  # noqa: E402
from scripts.release_request import Request, RequestRefused, checked_request_id, parse_request  # noqa: E402
from scripts.release_summary import Compared, signed_lines, summary  # noqa: E402
from scripts.sign_module import (  # noqa: E402
    TEXT_ENCODING, Prepared, Signed, SigningRefused, _append, prepare, verify_signed, write_signed,
)

EXIT_OK, EXIT_REFUSED = 0, 1
BATCH_KEYS = frozenset({"id", "version", "digest", "signed_text"})
CANONICAL_SEPARATORS = (",", ":")

MODULE_REFUSED = "Module {number} of the request: {reason}"
WRONG_VERSION = (
    "Module {number} of the request is version {version}, not the tag's {tag_version}, so nothing was signed."
)
ID_TWICE = (
    "Module {number} of the request is {module}, which an earlier module of the request is too, so nothing was "
    "signed."
)
CLAIMS_UNREADABLE = "The proof's verified claims can't be read, so nothing was signed."
BATCH_DIFFERS = (
    "The batch or the signer's answers do not match the request module for module, so nothing is published."
)
NAMES_DIFFER = "Module {number}: what was signed is not the module the approver saw, so nothing is published."
# GitHub shows at most 1 MiB of summary for one step, and shows none of a longer one.
SUMMARY_MAX_BYTES = 900 * 1024
SUMMARY_TOO_LONG = (
    "The page the approver reads would be longer than GitHub shows for one step (1 MiB), so nothing was signed."
)


def prepared_modules(request: Request) -> Tuple[Prepared, ...]:
    """Each module of the request read by core's check, at the tag's version, none twice; ``SigningRefused``."""
    prepared: List[Prepared] = []
    for number, text in enumerate(request.manifests, start=1):
        try:
            module = prepare(text)
        except SigningRefused as refused:
            raise SigningRefused(MODULE_REFUSED.format(number=number, reason=refused)) from None
        if module.manifest.version != request.release.version:
            raise SigningRefused(WRONG_VERSION.format(number=number, version=module.manifest.version,
                                                      tag_version=request.release.version))
        if any(earlier.manifest.id == module.manifest.id for earlier in prepared):
            raise SigningRefused(ID_TWICE.format(number=number, module=module.manifest.id))
        prepared.append(module)
    return tuple(prepared)


def prepare_release(request_bytes: bytes, request_id: str, claims: Mapping[str, Any], allowed_repository: str,
                    allowed_workflow: str) -> Tuple[Request, Tuple[Prepared, ...]]:
    """The request and its modules, once every check in the module docstring holds; a refusal otherwise."""
    request = parse_request(request_bytes)
    checked_request_id(request_id, request)
    check_claims(claims, request.release, audience_for(request_bytes), allowed_repository, allowed_workflow)
    return request, prepared_modules(request)


def _compared(prepared: Prepared, host: str, prefix: str, fetch: Fetch, keys: Any) -> Compared:
    """One module compared with its last signed version, or with nothing (and why)."""
    manifest = prepared.manifest
    try:
        earlier = earlier_package(manifest.id, manifest.version, host, prefix, fetch)
        trusted = trusted_earlier(earlier.package, manifest.id, earlier.version, keys)
    except (RegistryMiss, Untrusted) as why:
        return Compared(prepared=prepared, changes=compare(None, manifest), note=str(why))
    return Compared(prepared=prepared, changes=compare(trusted.manifest, manifest), earlier_version=earlier.version,
                    earlier_key=trusted.key_id)


def compared_modules(prepared: Sequence[Prepared], host: str, prefix: str, fetch: Fetch,
                     keys_path: Optional[Path] = None) -> Tuple[Compared, ...]:
    """Every module compared with its last signed version, best effort: nothing here refuses the run."""
    try:
        keys = module_keys(keys_path)
    except Untrusted as unreadable:
        return tuple(Compared(prepared=item, changes=compare(None, item.manifest), note=str(unreadable))
                     for item in prepared)
    return tuple(_compared(item, host, prefix, fetch, keys) for item in prepared)


def batch_text(prepared: Sequence[Prepared]) -> str:
    """The step output ``batch``: canonical JSON of ``[{id, version, digest, signed_text}, ...]``, in order."""
    entries = [{**item.names(), "signed_text": item.signed_text} for item in prepared]
    return json.dumps(entries, sort_keys=True, separators=CANONICAL_SEPARATORS, ensure_ascii=True)


def _json_list(text: str, length: int) -> List[Any]:
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        raise SigningRefused(BATCH_DIFFERS) from None
    if not isinstance(value, list) or len(value) != length:
        raise SigningRefused(BATCH_DIFFERS)
    return value


def verify_release(request_bytes: bytes, batch: str, answers: str,
                   keys_path: Optional[Path] = None) -> Tuple[Signed, ...]:
    """Every module's envelope, once core's check takes each answer (module docstring); a refusal otherwise."""
    request = parse_request(request_bytes)
    entries = _json_list(batch, len(request.manifests))
    replies = _json_list(answers, len(request.manifests))
    signed: List[Signed] = []
    for number, (text, entry, reply) in enumerate(zip(request.manifests, entries, replies), start=1):
        if not isinstance(entry, dict) or set(entry) != BATCH_KEYS:
            raise SigningRefused(BATCH_DIFFERS)
        try:
            module = verify_signed(text, entry["digest"], entry["signed_text"], json.dumps(reply), keys_path)
        except SigningRefused as refused:
            raise SigningRefused(MODULE_REFUSED.format(number=number, reason=refused)) from None
        if module.names != {key: entry[key] for key in ("id", "version", "digest")}:
            raise SigningRefused(NAMES_DIFFER.format(number=number))
        signed.append(module)
    return tuple(signed)


def write_release(signed: Sequence[Signed], out: Path) -> None:
    """``<id>/signature.json`` and ``<id>/signed.json`` under ``out`` for every module."""
    for module in signed:
        write_signed(module, out / module.names["id"])


# --------------------------------------------------------------------------- the commands


def _claims(path: str) -> Dict[str, Any]:
    try:
        claims = json.loads(Path(path).read_text(encoding=TEXT_ENCODING))
    except (OSError, UnicodeError, ValueError):
        raise SigningRefused(CLAIMS_UNREADABLE) from None
    if not isinstance(claims, dict):
        raise SigningRefused(CLAIMS_UNREADABLE)
    return claims


def _run_prepare(args: argparse.Namespace) -> None:
    request_bytes = Path(args.request).read_bytes()
    request, prepared = prepare_release(request_bytes, args.request_id, _claims(args.claims),
                                        args.release_repository, args.release_workflow)
    compared = compared_modules(prepared, args.registry, args.package_prefix, urllib_fetch)
    page = summary(request, compared, args.actor)
    if len(page.encode(TEXT_ENCODING)) > SUMMARY_MAX_BYTES:
        raise SigningRefused(SUMMARY_TOO_LONG)
    sys.stdout.write("".join(f"{item.manifest.id} {item.manifest.version} {item.digest}\n" for item in prepared))
    _append(args.summary, page)
    _append(args.outputs, f"batch={batch_text(prepared)}\n")


def _run_verify(args: argparse.Namespace) -> None:
    signed = verify_release(Path(args.request).read_bytes(), Path(args.batch).read_text(encoding=TEXT_ENCODING),
                            Path(args.answers).read_text(encoding=TEXT_ENCODING))
    write_release(signed, Path(args.out))
    ids = [module.names["id"] for module in signed]
    keys = [module.envelope["keyId"] for module in signed]
    sys.stdout.write("".join(f"Signed: {module_id} by {key_id}\n" for module_id, key_id in zip(ids, keys)))
    _append(args.summary, signed_lines(ids, keys))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m scripts.sign_release", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="check a release's request and show what would be signed")
    prep.add_argument("--request", required=True, help="the request file, exactly as received")
    prep.add_argument("--request-id", required=True, help="the run's request_id input")
    prep.add_argument("--claims", required=True, help="the proof's claims, as release_proof verified them")
    prep.add_argument("--release-repository", required=True, help="the one repository allowed to ask")
    prep.add_argument("--release-workflow", required=True, help="the one workflow path allowed to ask")
    prep.add_argument("--registry", required=True, help="the registry host packages are published to")
    prep.add_argument("--package-prefix", required=True, help="the repository prefix of the packages")
    prep.add_argument("--actor", help="who started the run, for the summary")
    prep.add_argument("--summary", help="a Markdown file to append the summary to (the job summary)")
    prep.add_argument("--outputs", help="a file to append the batch= line to (the step outputs)")
    prep.set_defaults(run=_run_prepare)
    ver = commands.add_parser("verify", help="check the signer's answers with core and write the envelopes")
    ver.add_argument("--request", required=True, help="the request file, exactly as received")
    ver.add_argument("--batch", required=True, help="prepare's batch output, as a file")
    ver.add_argument("--answers", required=True, help="the signer's list of {keyId, signature}")
    ver.add_argument("--out", required=True, help="the folder to write <id>/signature.json and <id>/signed.json to")
    ver.add_argument("--summary", help="a Markdown file to append the summary to (the job summary)")
    ver.set_defaults(run=_run_verify)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run a subcommand: exit 0 when done, 1 with one plain sentence on stderr when refused, 2 for usage."""
    args = _parser().parse_args(argv)
    try:
        args.run(args)
    except (SigningRefused, RequestRefused, ProofRefused) as refused:
        sys.stderr.write(f"{refused}\n")
        return EXIT_REFUSED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
