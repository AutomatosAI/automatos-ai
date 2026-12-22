"""PRD-266 §4.3 (K11) — mint the first pairing code from the server console.

With ``LOCAL_REMOTE_ACCESS=paired`` a request with no credential is refused, so the
operator's first browser (or phone) cannot ask Studio for a code. This mints one for the
local operator (``LOCAL_OPERATOR_EMAIL``'s ``users`` row) in ``DEFAULT_WORKSPACE_ID`` (or
the workspace named by ``--workspace-id`` / ``--workspace-slug``), through
``services.mobile.pairing``::

    docker compose exec backend python -m scripts.mint_pairing_code [--workspace-id UUID | --workspace-slug SLUG] [--name NAME] [--review --ttl-hours N]

It prints the target workspace, the code, when it expires (ten minutes) and its pair link,
the universal link ``{FRONTEND_URL}/go/pair?api=…&code=…`` (never a custom scheme). The link
names ``https://<PUBLIC_API_HOST>`` once the operator has set it, else ``BACKEND_URL``: there
is no request here to read a base URL from (K15). ``--name`` labels the device until it pairs
with a name of its own. Once a browser is paired, it mints codes from Settings → Phones &
devices.

``--workspace-id UUID`` and ``--workspace-slug SLUG`` (mutually exclusive) pair the device to
another workspace on the same install instead of ``DEFAULT_WORKSPACE_ID``. Every target, the
default included, must exist and not be deleted: the device lane's own rule
(``core.auth.hybrid._workspace_exists``), reused so a code is never minted for a workspace the
lane would refuse, nor refused for one it would take. A paused workspace is not refused: the
lane lets an admin into one, and the operator is an admin.

The flag chooses the device's working workspace, not a narrower access level. A console-minted
device is the local operator, ``super_admin`` (``core.auth.device``): a request naming another
workspace is 403, but install-wide routes answer it as they answer the operator anywhere.

``--review --ttl-hours N`` (D13) mints App Review's code: one code, single-use like every
other, that lasts N hours (1 to ``REVIEW_CODE_MAX_HOURS``, two weeks) so the reviewer can pair
a phone with the public demo install without asking for a fresh one. It writes one
``audit_logs`` row in the same commit (the operator, the expiry, the device name; never the
code or its hash). ``--ttl-hours`` without ``--review`` is refused: every other code lasts
ten minutes, and nothing but this script can make one last longer.

Refuses (exit 2) on the saas edition, where phones sign in with Clerk, on an enterprise
install, which has no operator (each person pairs their own phone from Settings), without
``DEFAULT_WORKSPACE_ID`` (unless an explicit workspace flag is passed), on invalid CLI flags,
and on a local install that is not in paired mode, saying how to turn it on:
``POST /api/v1/mobile/pair`` answers only in paired mode, so a code minted there could never
be used. Exit 1 when the requested workspace is missing, deleted or (by slug) ambiguous,
the operator's row is missing, or the database fails. A database error is printed by its type
only, because its text carries the statement's bound parameters (the code's hash among them);
the code itself is printed once, to this console, and never logged.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import sys
from typing import Optional, Sequence, TextIO, Tuple
from urllib.parse import urlsplit
from uuid import UUID

# Make orchestrator package imports work when run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from config import config  # noqa: E402
from core import editions  # noqa: E402
from core.auth.dependencies import RequestContext, UserContext  # noqa: E402
from core.auth.pairing import PAIRING_CODE_TTL_SECONDS  # noqa: E402
from core.auth.principal import resolve_user_pk  # noqa: E402
from core.database.database import SessionLocal  # noqa: E402
from core.models.mobile_devices import NAME_LENGTH  # noqa: E402
from core.workspaces.audit import AuditService  # noqa: E402
from services.mobile import pairing  # noqa: E402
from services.mobile.remote_access import MODE_PAIRED, is_loopback  # noqa: E402
from services.mobile.urls import MobileUrlError, api_url  # noqa: E402

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 2
OPERATOR_ROLE = "super_admin"
SECONDS_PER_HOUR = 3600
# D13: the reviewer pairs days after the build is submitted; a review code lasts two weeks at most.
REVIEW_CODE_MAX_HOURS = 336
REVIEW_CODE_ACTION = "mobile:review_pairing_code_issued"
REVIEW_CODE_RESOURCE = "pairing_code"
REVIEW_CODE_SOURCE = "console"
WORKSPACE_SLUG_MAX_LENGTH = 255

_WORKSPACE_NAME_BY_ID = text("SELECT name FROM workspaces WHERE id = :id LIMIT 1")
_WORKSPACES_BY_SLUG = text(
    "SELECT id, deleted_at FROM workspaces WHERE slug = :slug ORDER BY created_at ASC"
)

SAAS_REFUSAL = (
    "This console mints pairing codes for the local edition's operator (AUTH_EDITION=local). On the "
    "hosted edition phones sign in with their Automatos account; on an enterprise install each person "
    "pairs their own phone from Settings, Phones & devices, signed in as themselves."
)
NO_WORKSPACE_REFUSAL = "DEFAULT_WORKSPACE_ID is unset or not a UUID: there is no local workspace to pair with."
NOT_PAIRED_REFUSAL = (
    "This install runs LOCAL_REMOTE_ACCESS={mode}, and POST /api/v1/mobile/pair answers only "
    "in paired mode, so a code minted now could not be used. To turn pairing on, set "
    "LOCAL_REMOTE_ACCESS=paired in .env, restart the backend (docker compose up -d backend), "
    "then run this again."
)
NO_OPERATOR = (
    "The local operator's users row (LOCAL_OPERATOR_EMAIL) is missing: the first-run seed "
    "has not run. Start the stack once (make up), then run this again."
)
DATABASE_FAILED = "Could not mint a pairing code: the database refused it ({kind}). Nothing was written."
AUDIT_FAILED = "Could not mint a review code: its audit row could not be written. Nothing was written."
TTL_HOURS_RANGE = f"--ttl-hours must be a whole number of hours from 1 to {REVIEW_CODE_MAX_HOURS}"
REVIEW_NEEDS_TTL = "--review needs --ttl-hours N: how many hours the review code lasts"
TTL_NEEDS_REVIEW = "--ttl-hours is only for --review: every other code lasts {minutes} minutes"
INVALID_WORKSPACE_ID = "--workspace-id must be a valid UUID"
INVALID_WORKSPACE_SLUG = f"--workspace-slug must be 1 to {WORKSPACE_SLUG_MAX_LENGTH} characters"
WORKSPACE_NOT_FOUND = "Workspace not found: {target}. Nothing was written."
WORKSPACE_DELETED = "Workspace {target} is deleted and cannot be paired. Nothing was written."
WORKSPACE_SLUG_AMBIGUOUS = (
    "Workspaces {ids} all have slug '{slug}'; pass --workspace-id with one of them. Nothing was written."
)
WORKSPACE_LINE = "Workspace:    {workspace}\n"
REPORT = (
    "Pairing code: {code}\n"
    "Expires at:   {expires_at} (in {lifetime}; it works once)\n"
    "Pair link:    {link}\n"
    "\n"
    "Type the code into \"Pair this browser\" on the web app, or open the link on your phone."
)
REVIEW_NOTE = (
    "\nThis is App Review's code: put the code and the pair link in the review notes. It "
    "pairs one phone, once, and minting it is in the audit log."
)
LOOPBACK_LINK_HINT = (
    "\nThe link's API address ({api}) is this machine only, so a phone cannot open it: set "
    "PUBLIC_API_HOST to the https host phones reach this API on, restart the backend, and "
    "mint again. The code itself still pairs a browser on this machine."
)


@dataclass(frozen=True)
class TargetWorkspace:
    """The workspace a minted pairing code targets."""

    id: UUID
    name: Optional[str] = None


class OperatorMissing(RuntimeError):
    """``LOCAL_OPERATOR_EMAIL`` has no ``users`` row to mint the code for."""


class WorkspaceUnavailable(RuntimeError):
    """The requested workspace is missing, deleted, inactive, paused, or ambiguous."""


class ReviewAuditFailed(RuntimeError):
    """A review code's audit row could not be written, so the code was rolled back with it."""


def _device_name(value: str) -> str:
    name = value.strip()
    if not name or len(name) > NAME_LENGTH:
        raise argparse.ArgumentTypeError(f"--name must be 1 to {NAME_LENGTH} characters")
    return name


def _ttl_hours(value: str) -> int:
    try:
        hours = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(TTL_HOURS_RANGE) from None
    if not 1 <= hours <= REVIEW_CODE_MAX_HOURS:
        raise argparse.ArgumentTypeError(TTL_HOURS_RANGE)
    return hours


def _parsed_workspace_id(value: str) -> UUID:
    try:
        return UUID(value.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(INVALID_WORKSPACE_ID) from None


def _workspace_slug(value: str) -> str:
    slug = value.strip()
    if not slug or len(slug) > WORKSPACE_SLUG_MAX_LENGTH:
        raise argparse.ArgumentTypeError(INVALID_WORKSPACE_SLUG)
    return slug


def _args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mint a one-time code that pairs a browser or phone")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--workspace-id", type=_parsed_workspace_id, default=None, metavar="UUID",
                        help="Target workspace UUID (defaults to DEFAULT_WORKSPACE_ID)")
    target.add_argument("--workspace-slug", type=_workspace_slug, default=None, metavar="SLUG",
                        help="Target workspace slug (mutually exclusive with --workspace-id)")
    parser.add_argument("--name", type=_device_name, default=None,
                        help="A label for the device, until it pairs with a name of its own")
    parser.add_argument("--review", action="store_true",
                        help="Mint App Review's long-lived code (needs --ttl-hours)")
    parser.add_argument("--ttl-hours", type=_ttl_hours, default=None, metavar="N",
                        help=f"How many hours the review code lasts, 1 to {REVIEW_CODE_MAX_HOURS}")
    args = parser.parse_args(argv)
    if args.review and args.ttl_hours is None:
        parser.error(REVIEW_NEEDS_TTL)
    if args.ttl_hours is not None and not args.review:
        parser.error(TTL_NEEDS_REVIEW.format(minutes=PAIRING_CODE_TTL_SECONDS // 60))
    return args


def _workspace_id() -> Optional[UUID]:
    try:
        return UUID(str(config.DEFAULT_WORKSPACE_ID or "").strip())
    except ValueError:
        return None


def refusal(has_explicit_workspace: bool = False) -> Optional[str]:
    """Why this install may not mint a code now, or ``None`` when it may.

    Only where devices pair AND there is an operator to mint for (local): in enterprise a code is
    made by a signed-in person, for themselves (PRD-277 US-601), never from this console.
    """
    capabilities = editions.current()
    if not (capabilities.device_pairing and capabilities.anonymous_operator):
        return SAAS_REFUSAL
    if not has_explicit_workspace and _workspace_id() is None:
        return NO_WORKSPACE_REFUSAL
    if config.LOCAL_REMOTE_ACCESS != MODE_PAIRED:
        return NOT_PAIRED_REFUSAL.format(mode=config.LOCAL_REMOTE_ACCESS)
    return None


def _resolve_workspace_by_id(db: Session, workspace_id: UUID) -> TargetWorkspace:
    """``workspace_id`` as the target, refused when missing or deleted (the device lane's rule)."""
    from core.auth import hybrid  # at call time, as core.auth.device imports it

    row = db.execute(_WORKSPACE_NAME_BY_ID, {"id": str(workspace_id)}).fetchone()
    if row is None:
        raise WorkspaceUnavailable(WORKSPACE_NOT_FOUND.format(target=workspace_id))
    name = row[0]
    if not hybrid._workspace_exists(db, workspace_id):
        label = f"'{name}' ({workspace_id})" if name else str(workspace_id)
        raise WorkspaceUnavailable(WORKSPACE_DELETED.format(target=label))
    return TargetWorkspace(id=workspace_id, name=name)


def _resolve_workspace_by_slug(db: Session, slug: str) -> TargetWorkspace:
    """The one live workspace with ``slug``; a deleted twin is passed over, two live ones refused."""
    rows = db.execute(_WORKSPACES_BY_SLUG, {"slug": slug}).mappings().all()
    if not rows:
        raise WorkspaceUnavailable(WORKSPACE_NOT_FOUND.format(target=f"slug '{slug}'"))
    live = [UUID(str(row["id"])) for row in rows if row["deleted_at"] is None]
    if not live:
        raise WorkspaceUnavailable(WORKSPACE_DELETED.format(target=f"slug '{slug}'"))
    if len(live) > 1:
        ids = ", ".join(str(ws_id) for ws_id in live)
        raise WorkspaceUnavailable(WORKSPACE_SLUG_AMBIGUOUS.format(ids=ids, slug=slug))
    return _resolve_workspace_by_id(db, live[0])


def _resolve_target_workspace(
    db: Session,
    workspace_id: Optional[UUID] = None,
    workspace_slug: Optional[str] = None,
) -> TargetWorkspace:
    """The flags' workspace, else ``DEFAULT_WORKSPACE_ID``, each held to the same rule."""
    if workspace_slug is not None:
        return _resolve_workspace_by_slug(db, workspace_slug)
    return _resolve_workspace_by_id(db, workspace_id if workspace_id is not None else _workspace_id())


def _operator_pk(db: Session, workspace_id: UUID) -> int:
    """The local operator's ``users.id``, through the one resolver (``resolve_user_pk``)."""
    operator = RequestContext(
        workspace_id=workspace_id,
        user=UserContext(email=config.LOCAL_OPERATOR_EMAIL, system_role=OPERATOR_ROLE),
    )
    user_pk = resolve_user_pk(db, operator)
    if user_pk is None:
        raise OperatorMissing(NO_OPERATOR)
    return user_pk


def _audit_review_code(db: Session, workspace_id: UUID, operator_pk: int, issued: pairing.PairingCode,
                       name: Optional[str], ttl_hours: int) -> None:
    """Write a review code's one ``audit_logs`` row: the operator, its expiry, the device name.

    Never the code or its hash. ``AuditService.save`` commits the code's row with it; when it
    cannot, it has rolled both back and answers ``None``, and this raises ``ReviewAuditFailed``.
    """
    entry = AuditService(db).save(
        workspace_id=str(workspace_id),
        user_id=operator_pk,
        action=REVIEW_CODE_ACTION,
        resource_type=REVIEW_CODE_RESOURCE,
        resource_name=name,
        details={
            "expires_at": issued.expires_at.isoformat(),
            "ttl_hours": ttl_hours,
            "device_name": name,
            "source": REVIEW_CODE_SOURCE,
        },
    )
    if entry is None:
        raise ReviewAuditFailed(AUDIT_FAILED)


def _mint_code(
    db: Session,
    workspace_id: UUID,
    name: Optional[str] = None,
    ttl_hours: Optional[int] = None,
) -> pairing.PairingCode:
    operator_pk = _operator_pk(db, workspace_id)
    issued = pairing.create_pairing_code(
        db, workspace_id, operator_pk, request_base_url=config.BACKEND_URL, name=name,
        ttl_seconds=None if ttl_hours is None else ttl_hours * SECONDS_PER_HOUR,
    )
    if ttl_hours is not None:
        _audit_review_code(db, workspace_id, operator_pk, issued, name, ttl_hours)
    db.commit()
    return issued


def mint(
    db: Session,
    name: Optional[str] = None,
    ttl_hours: Optional[int] = None,
    workspace_id: Optional[UUID] = None,
    workspace_slug: Optional[str] = None,
) -> Tuple[TargetWorkspace, pairing.PairingCode]:
    """Resolve the target workspace, then mint and commit a code for the local operator in it.

    The target is ``workspace_id`` or ``workspace_slug`` when given, else ``DEFAULT_WORKSPACE_ID``.
    ``ttl_hours`` (``--review``) makes it App Review's code: it lasts that many hours, and its
    audit row is committed with it. Without it the code lasts ``PAIRING_CODE_TTL_SECONDS``.
    A database error rolls back and is re-raised for ``main`` to report by its type.
    """
    try:
        target = _resolve_target_workspace(db, workspace_id, workspace_slug)
        return target, _mint_code(db, target.id, name=name, ttl_hours=ttl_hours)
    except SQLAlchemyError:
        db.rollback()
        raise


def _lifetime(ttl_hours: Optional[int]) -> str:
    """How long the code lasts, in words: ten minutes, or a review code's hours."""
    if ttl_hours is None:
        return f"{PAIRING_CODE_TTL_SECONDS // 60} minutes"
    return f"{ttl_hours} hour" if ttl_hours == 1 else f"{ttl_hours} hours"


def _workspace_label(workspace: TargetWorkspace) -> str:
    if workspace.name:
        return f"{workspace.name} ({workspace.id})"
    return str(workspace.id)


def report(
    issued: pairing.PairingCode,
    ttl_hours: Optional[int] = None,
    workspace: Optional[TargetWorkspace] = None,
) -> str:
    """The console's lines for a minted code: target workspace, the code, its expiry and its pair link.

    A review code (``ttl_hours``) says so. A link whose API address is loopback
    (``BACKEND_URL``'s default, while ``PUBLIC_API_HOST`` is unset) gets a line saying a phone
    cannot use it, and how to fix that.
    """
    prefix = WORKSPACE_LINE.format(workspace=_workspace_label(workspace)) if workspace is not None else ""
    lines = prefix + REPORT.format(
        code=issued.code,
        expires_at=issued.expires_at.isoformat(timespec="seconds"),
        lifetime=_lifetime(ttl_hours),
        link=issued.qr_payload,
    )
    if ttl_hours is not None:
        lines += REVIEW_NOTE
    api = api_url(config.BACKEND_URL)
    if is_loopback(urlsplit(api).hostname):
        return lines + LOOPBACK_LINK_HINT.format(api=api)
    return lines


def main(argv: Optional[Sequence[str]] = None, out: TextIO = sys.stdout, err: TextIO = sys.stderr) -> int:
    """Mint one code and print it; the exit code says whether it was refused or failed."""
    args = _args(argv)
    explicit_workspace = args.workspace_id is not None or args.workspace_slug is not None
    refused = refusal(has_explicit_workspace=explicit_workspace)
    if refused:
        print(refused, file=err)
        return EXIT_REFUSED
    db = SessionLocal()
    try:
        target, issued = mint(db, args.name, args.ttl_hours, args.workspace_id, args.workspace_slug)
    except (WorkspaceUnavailable, OperatorMissing, MobileUrlError, ReviewAuditFailed) as failure:
        print(str(failure), file=err)
        return EXIT_FAILED
    except SQLAlchemyError as failure:
        print(DATABASE_FAILED.format(kind=type(failure).__name__), file=err)
        return EXIT_FAILED
    finally:
        db.close()
    print(report(issued, args.ttl_hours, workspace=target), file=out)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
