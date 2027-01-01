"""The parts of an app where a mistake costs somebody money, lets a stranger in, or shows what is private (PRD-321 §4.3).

Found from the names of the files that a change touches, and from nothing else: no model, no reading of the code. A name can
mislead both ways. So a screen that says nothing was found has to say that it went by names, and a workspace adds its own paths
to these in an app's settings. It can't switch these off."""
from __future__ import annotations

import posixpath
import re
from typing import Dict, FrozenSet, List, NamedTuple, Sequence, Tuple


class Area(NamedTuple):
    """``words``: one of them anywhere in a folder's or a file's name. ``names``: only as the whole of it, because these words are
    in too many other names (an app called "customer-portal" is not all about customers' data). ``pairs``: two words in a row."""

    label: str
    words: FrozenSet[str]
    names: FrozenSet[str] = frozenset()
    pairs: FrozenSet[Tuple[str, str]] = frozenset()


PAYMENTS, SIGN_IN, PERSONAL = "payments", "sign-in", "personal data"

AREAS: Tuple[Area, ...] = (
    Area(
        PAYMENTS,
        words=frozenset((
            "payment", "payments", "billing", "invoice", "invoices", "invoicing", "checkout", "payout", "payouts", "refund", "refunds",
            "pricing", "payroll", "wallet", "wallets", "banking", "iban", "creditcard", "stripe", "paypal", "braintree", "adyen", "klarna")),
        pairs=frozenset((("credit", "card"), ("credit", "cards"), ("card", "number"), ("bank", "account"), ("bank", "accounts"), ("pay", "pal"))),
    ),
    Area(
        SIGN_IN,
        words=frozenset((
            "auth", "authn", "authz", "authentication", "authenticate", "authenticator", "authorization", "authorisation", "authorize",
            "authorise", "oauth", "oidc", "saml", "sso", "login", "logins", "logout", "signin", "signup", "signout", "password", "passwords",
            "passwd", "passkey", "passkeys", "webauthn", "credential", "credentials", "secret", "secrets", "mfa", "totp", "otp", "jwt",
            "session", "sessions", "permission", "permissions", "rbac", "acl")),
        pairs=frozenset((
            ("sign", "in"), ("sign", "up"), ("sign", "out"), ("2", "fa"), ("access", "control"), ("access", "token"), ("access", "tokens"),
            ("refresh", "token"), ("refresh", "tokens"), ("api", "key"), ("api", "keys"))),
    ),
    Area(
        PERSONAL,
        words=frozenset((
            "personal", "pii", "gdpr", "privacy", "profile", "profiles", "address", "addresses", "patient", "patients", "passport", "passports",
            "birthday", "birthdate", "kyc", "ssn")),
        names=frozenset((
            "user", "users", "customer", "customers", "account", "accounts", "member", "members", "employee", "employees", "contact",
            "contacts", "person", "people")),
        pairs=frozenset((("user", "data"), ("customer", "data"), ("phone", "number"), ("phone", "numbers"))),
    ),
)
LABELS: Tuple[str, ...] = tuple(area.label for area in AREAS)

# How a page looks and what it says about itself: nothing in these handles money, a password or anybody's data.
_HARMLESS = frozenset((
    ".md", ".mdx", ".rst", ".txt", ".css", ".scss", ".sass", ".less", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2"))
_CHUNK = re.compile(r"[A-Za-z0-9]+")
_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def _fits(area: Area, segment: str) -> bool:
    chunks = _CHUNK.findall(segment)
    parts = [word.lower() for chunk in chunks for word in _WORD.findall(chunk)]
    found = {*parts, *(chunk.lower().rstrip("0123456789") for chunk in chunks)}
    whole = segment.lstrip(".").split(".", 1)[0].lower()
    return bool(found & area.words) or whole in area.names or any(pair in area.pairs for pair in zip(parts, parts[1:]))


def areas_of(path: str) -> Tuple[str, ...]:
    """Which of the areas a file belongs to, by its own name and the names of its folders."""
    if posixpath.splitext(path.lower())[1] in _HARMLESS:
        return ()
    segments = [one for one in path.split("/") if one]
    return tuple(area.label for area in AREAS if any(_fits(area, segment) for segment in segments))


def reasons_for(paths: Sequence[str]) -> List[str]:
    """One reason for each area that the change touches, with the files."""
    hits: Dict[str, List[str]] = {label: [] for label in LABELS}
    for path in dict.fromkeys(paths):
        for label in areas_of(path):
            hits[label].append(path)
    return [f"Touches {label} file(s): {', '.join(files)}." for label, files in hits.items() if files]


__all__ = ["AREAS", "LABELS", "PAYMENTS", "PERSONAL", "SIGN_IN", "areas_of", "reasons_for"]
