"""The page the approver of a release's signatures reads: the prepare job's summary, in Markdown.

It starts with who asked (the release's repository, tag, commit and run, who started this run, the request's id),
what the proof shows and does not show, and what the approver checks on the commit's own page; then one table over
all modules (id, version, digest, the earlier version compared with, and whether it asks for more than before);
then, for each module, the list "Asks for more than before" (new scopes, permission keys, parts, charts and images,
a changed publisher) or the sentence that it asks for nothing new, the rest of what changed (ending with every
place the manifest's document differs from the earlier one, whatever the field), and, collapsed, the "what it asks
for" JSON (``sign_module.asks``), the whole manifest and the exact text the signature signs.

Everything that comes from the request or the registry is untrusted text: it reaches the page only inside a code
span (``code``) or a code fence (``sign_module._fenced``), each longer than any run of backticks inside it, so no
Markdown or HTML in it is rendered. The only links are the release's run and commit and, for a module compared with
an earlier version, what changed in the repository between the two releases' tags. Each is built from values
checked against their grammar first: the request's repository, run, commit and tag (``release_request.py``) and a
plain ``X.Y.Z`` version (``release_registry.semver``).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

from scripts.release_changes import Changes
from scripts.release_request import Release, Request
from scripts.sign_module import BACKTICK, Prepared, _fenced, asks
from services.module_host.manifest import manifest_document

_BACKTICK_RUN = re.compile(r"`+")
_LINE_BREAK = re.compile(r"[\r\n]+")
EMPTY = "(none)"
FIELDS_SHOWN = 100
YES, NO = "**yes**", "no"
PROOF_SHOWS = (
    "The proof shows this request came from that repository's release workflow at that tag and commit, in that "
    "run. It does not show the commit is on that repository's main branch, and it does not show what the "
    "release's checks did."
)
CHECK_THE_COMMIT = (
    "Before you approve, open the commit above and check that GitHub shows it on that repository's main branch. "
    "The release's own checks run from the workflow file at that commit, so a commit that is not on main may have "
    "run other checks, or none."
)


@dataclass(frozen=True)
class Compared:
    """One module of the request: what is signed, what changed, and what it was compared with (or why nothing)."""

    prepared: Prepared
    changes: Changes
    earlier_version: Optional[str] = None
    earlier_key: Optional[str] = None
    note: Optional[str] = None


def code(text: str) -> str:
    """``text`` as one inline code span: on one line, its fence longer than any backtick run inside, padded."""
    flat = _LINE_BREAK.sub(" ", text) or EMPTY
    longest = max((len(run) for run in _BACKTICK_RUN.findall(flat)), default=0)
    fence = BACKTICK * (longest + 1)
    return f"{fence} {flat} {fence}"


def cell(text: str) -> str:
    """``text`` as a code span a table cell holds: a ``|`` inside is escaped, so it can't open a new column."""
    return code(text.replace("|", "\\|"))


def _who_asked(request: Request, actor: Optional[str]) -> str:
    release = request.release
    rows = [("Repository", cell(release.repository)), ("Tag", cell(release.tag)),
            ("Commit", f"[{release.commit}]({release.commit_url})"),
            ("Release run", f"[run {release.run}]({release.run_url})"), ("Request", cell(request.id))]
    if actor:
        rows.append(("Started by", cell(actor)))
    table = "| | |\n|---|---|\n" + "".join(f"| {name} | {value} |\n" for name, value in rows)
    return f"## A release asks for its modules' signatures\n\n{table}\n{PROOF_SHOWS}\n\n{CHECK_THE_COMMIT}\n\n"


def _overview(compared: Sequence[Compared]) -> str:
    lines = ["| Module | Version | Digest | Compared with | Asks for more than before |",
             "|---|---|---|---|---|"]
    for item in compared:
        names = item.prepared.names()
        earlier = cell(item.earlier_version) if item.earlier_version else "nothing earlier"
        more = YES if item.changes.asks_more else NO
        lines.append(f"| {cell(names['id'])} | {cell(names['version'])} | {cell(names['digest'])} | {earlier} "
                     f"| {more} |")
    return "\n".join(lines) + "\n\n"


def _items(label: str, values: Sequence[str]) -> List[str]:
    return [f"- {label}: {code(value)}" for value in values]


def _publisher_line(publisher: Optional[tuple]) -> List[str]:
    if publisher is None:
        return []
    before, after = publisher
    if not before:
        return [f"- Publisher (nothing earlier to compare with): {code(after)}"]
    return [f"- Publisher changed: {code(before)} to {code(after)}"]


def asks_more_lines(changes: Changes) -> List[str]:
    """The flagged changes, one list line each: what the module asks for that it did not before."""
    return (_items("New scope", changes.scopes_added) + _items("New permission key", changes.permissions_added)
            + _items("New part", changes.parts_added) + _items("New or changed chart", changes.charts)
            + _items("New or changed image", changes.images) + _publisher_line(changes.publisher))


def _fields_line(fields: Sequence[str]) -> List[str]:
    """One line naming every place the manifest's document differs from the earlier one: the signature covers the
    whole document, so no field changes unseen. Past ``FIELDS_SHOWN`` it says how many more (the details block
    holds the whole manifest)."""
    if not fields:
        return []
    named = ", ".join(code(path) for path in fields[:FIELDS_SHOWN])
    more = f", and {len(fields) - FIELDS_SHOWN} more" if len(fields) > FIELDS_SHOWN else ""
    return [f"- Every place the manifest differs from the earlier one: {named}{more}"]


def other_lines(changes: Changes) -> List[str]:
    """Every other change, one list line each."""
    name = [f"- Name changed: {code(changes.name[0] or EMPTY)} to {code(changes.name[1])}"] if changes.name else []
    return (_items("Scope removed", changes.scopes_removed)
            + _items("Permission key removed", changes.permissions_removed)
            + _items("Part removed", changes.parts_removed) + _items("Needs", changes.needs) + name
            + _items("File added", changes.files_added) + _items("File removed", changes.files_removed)
            + _items("File changed", changes.files_changed) + _fields_line(changes.fields))


def _compared_with(item: Compared, release: Release) -> str:
    if item.earlier_version:
        return (f"Compared with version {code(item.earlier_version)}: the highest version below this one that the "
                f"registry lists, and its signature verifies with core's check (key "
                f"{code(item.earlier_key or EMPTY)}). A file that changed is named below, not shown: "
                f"[what changed in the repository between the two releases]"
                f"({release.compare_url(item.earlier_version)}).\n\n")
    return f"Nothing earlier was compared: {item.note} Everything it asks for is shown as new.\n\n"


def _details(prepared: Prepared) -> str:
    asked = json.dumps(asks(prepared.manifest), indent=2, ensure_ascii=True)
    whole = json.dumps(manifest_document(prepared.manifest), indent=2, ensure_ascii=True, sort_keys=True)
    return ("<details>\n<summary>What it asks for, its whole manifest, and the exact text the signature signs"
            "</summary>\n\nWhat it asks for (from its manifest):\n\n" + _fenced(asked, "json")
            + "\nIts whole manifest, every field of which the signature covers:\n\n" + _fenced(whole, "json")
            + "\nThe signature signs exactly this text:\n\n" + _fenced(prepared.signed_text) + "\n</details>\n\n")


def _module_section(number: int, item: Compared, release: Release) -> str:
    names = item.prepared.names()
    more, other = asks_more_lines(item.changes), other_lines(item.changes)
    asked = "\n".join(more) if more else "It asks for nothing new."
    rest = "\n".join(other) if other else "Nothing else changed."
    return (f"### {number}. {code(names['id'])} {code(names['version'])}\n\n" + _compared_with(item, release)
            + f"**Asks for more than before**\n\n{asked}\n\n**Other changes**\n\n{rest}\n\n"
            + _details(item.prepared))


def summary(request: Request, compared: Sequence[Compared], actor: Optional[str]) -> str:
    """The whole page the approver reads before approving the ``module-signing`` deployment."""
    sections = "".join(_module_section(number, item, request.release)
                       for number, item in enumerate(compared, start=1))
    return (_who_asked(request, actor) + "## Modules to sign\n\n" + _overview(compared) + sections)


def signed_lines(signed_ids: Sequence[str], key_ids: Sequence[str]) -> str:
    """The verify job's summary: one line per module with the key that signed it."""
    lines = [f"- {code(module_id)} signed by key {code(key_id)}" for module_id, key_id in zip(signed_ids, key_ids)]
    return "## Signed\n\n" + "\n".join(lines) + "\n"
