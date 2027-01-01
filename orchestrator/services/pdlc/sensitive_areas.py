"""The parts of an app where a mistake costs somebody money, lets a stranger in, or shows what is private (PRD-321 §4.3).

Found from the names of the files that a change touches, and from nothing else: no model, no reading of the code. A name can
mislead both ways. So a screen that says nothing was found has to say that it went by names, and a workspace adds its own paths
to these in an app's settings. It can't switch these off."""
from __future__ import annotations

import posixpath
import re
from itertools import product
from typing import Dict, FrozenSet, List, NamedTuple, Sequence, Tuple


class Area(NamedTuple):
    """``words``: one of them anywhere in a folder's or a file's name. ``names``: only as the whole of it, because these words are
    in too many other names (an app called "customer-portal" is not all about customers' data). ``pairs``: two words in a row.
    ``file_pairs``: the same, in the file's own name only, because a whole service may be called "user-service".
    ``inside``: also where it is written together with another word, as in "passwordreset"."""

    label: str
    words: FrozenSet[str]
    names: FrozenSet[str] = frozenset()
    pairs: FrozenSet[Tuple[str, str]] = frozenset()
    file_pairs: FrozenSet[Tuple[str, str]] = frozenset()
    inside: Tuple[str, ...] = ()


PAYMENTS, SIGN_IN, PERSONAL = "payments", "sign-in", "personal data"

# Whose data it is, and what keeps it or hands it out: "users_controller", "CustomerRecord", "create_users".
_PEOPLE = ("user", "users", "customer", "customers", "account", "accounts", "member", "members", "employee", "employees", "contact", "contacts")
_KEEPERS = (
    "controller", "model", "models", "service", "repository", "repo", "record", "records", "dto", "entity", "schema", "store", "dao", "api", "data")
_KEPT = (
    *product((*_PEOPLE, "profile", "profiles", "address", "addresses"), _KEEPERS),
    *product(("create", "update", "delete", "export", "import"), _PEOPLE))
_SIGNED_IN = tuple(product(("session", "sessions"), ("controller", "store", "manager", "cookie", "token", "service", "middleware")))
_WHERE_THEY_LIVE = tuple(product((*_PEOPLE, "email", "home", "postal", "shipping", "billing", "street"), ("address", "addresses")))

AREAS: Tuple[Area, ...] = (
    Area(
        PAYMENTS,
        words=frozenset((
            "payment", "payments", "billing", "invoice", "invoices", "invoicing", "checkout", "payout", "payouts", "refund", "refunds",
            "pricing", "payroll", "wallet", "wallets", "banking", "iban", "creditcard", "stripe", "paypal", "braintree", "adyen", "klarna")),
        pairs=frozenset((("credit", "card"), ("credit", "cards"), ("card", "number"), ("bank", "account"), ("bank", "accounts"), ("pay", "pal"))),
        names=frozenset(("pay", "charge", "charges")),
        inside=("payment", "creditcard"),
    ),
    Area(
        SIGN_IN,
        words=frozenset((
            "auth", "authn", "authz", "authentication", "authenticate", "authenticator", "authorization", "authorisation", "authorize",
            "authorise", "authenticated", "authorized", "authorised", "authorizer", "authoriser", "userauth", "oauth", "oidc", "saml", "sso",
            "login", "logins", "logout", "signin", "signup", "signout", "password", "passwords",
            "passwd", "passkey", "passkeys", "webauthn", "credential", "credentials", "secret", "secrets", "mfa", "totp", "otp", "jwt",
            "permission", "permissions", "rbac", "acl")),
        names=frozenset(("session", "sessions")),
        pairs=frozenset((
            *_SIGNED_IN, ("sign", "in"), ("sign", "up"), ("sign", "out"), ("log", "in"), ("log", "out"), ("log", "on"), ("2", "fa"),
            ("user", "session"), ("user", "sessions"), ("access", "control"), ("access", "token"), ("access", "tokens"),
            ("refresh", "token"), ("refresh", "tokens"), ("api", "key"), ("api", "keys"))),
        inside=("password",),
    ),
    Area(
        PERSONAL,
        words=frozenset((
            "personal", "pii", "gdpr", "privacy", "patient", "patients", "passport", "passports",
            "birthday", "birthdate", "kyc", "ssn")),
        names=frozenset((
            *_PEOPLE, "person", "people", "profile", "profiles", "address", "addresses")),
        file_pairs=frozenset(_KEPT),
        pairs=frozenset((*_WHERE_THEY_LIVE, ("user", "data"), ("customer", "data"), ("user", "profile"), ("user", "profiles"),
                         ("phone", "number"), ("phone", "numbers"))),
    ),
)
LABELS: Tuple[str, ...] = tuple(area.label for area in AREAS)

# How a page looks and what it says about itself: nothing in these handles money, a password or anybody's data.
_HARMLESS = frozenset((
    ".md", ".rst", ".css", ".scss", ".sass", ".less", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2"))
# What the app says, in each language: a translated "Log in" is not how people log in.
_TRANSLATIONS, _TEXT_FILES = frozenset(("locale", "locales", "i18n", "translations")), frozenset((".json", ".yml", ".yaml", ".po", ".strings"))
_CHUNK = re.compile(r"[A-Za-z0-9]+")
_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def _fits(area: Area, segment: str, is_file: bool) -> bool:
    chunks = _CHUNK.findall(segment)
    parts = [word.lower() for chunk in chunks for word in _WORD.findall(chunk)]
    found = {*parts, *(chunk.lower().rstrip("0123456789") for chunk in chunks)}
    whole = segment.lstrip(".").split(".", 1)[0].lower()
    pairs = area.pairs | area.file_pairs if is_file else area.pairs
    return bool(found & area.words) or whole in area.names or any(pair in pairs for pair in zip(parts, parts[1:])) or any(
        one in chunk.lower() for one in area.inside for chunk in chunks)


def areas_of(path: str) -> Tuple[str, ...]:
    """Which of the areas a file belongs to, by its own name and the names of its folders."""
    segments = [one for one in path.split("/") if one]
    kind = posixpath.splitext(path.lower())[1]
    if kind in _HARMLESS or (kind in _TEXT_FILES and any(one.lower() in _TRANSLATIONS for one in segments[:-1])):
        return ()
    return tuple(area.label for area in AREAS if any(_fits(area, segment, at == len(segments)) for at, segment in enumerate(segments, 1)))


def reasons_for(paths: Sequence[str]) -> List[str]:
    """One reason for each area that the change touches, with the files."""
    hits: Dict[str, List[str]] = {label: [] for label in LABELS}
    for path in dict.fromkeys(paths):
        for label in areas_of(path):
            hits[label].append(path)
    return [f"Touches {label} file(s): {', '.join(files)}." for label, files in hits.items() if files]


__all__ = ["AREAS", "LABELS", "PAYMENTS", "PERSONAL", "SIGN_IN", "areas_of", "reasons_for"]
