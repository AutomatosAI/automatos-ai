"""TLS on every connection to the application's own database (PRD-278 §5.3, Wave 3).

Two settings, read through ``config``:

* ``DATABASE_SSLMODE``: libpq's ``sslmode`` (disable, allow, prefer, require, verify-ca,
  verify-full). ``verify-ca`` checks the server's certificate against a CA; ``verify-full``
  also checks that the certificate names the host connected to.
* ``DATABASE_SSLROOTCERT``: the CA file that check uses: a file (a PEM bundle), not a
  directory and not libpq's ``system``. Only with ``verify-ca`` or ``verify-full``, and
  required with either.

``database_tls()`` turns them into what libpq takes:

* **libpq**, which ``psycopg2.connect`` and SQLAlchemy's psycopg2 dialect both use: the
  keywords ``sslmode`` and ``sslrootcert`` (``libpq_params``; SQLAlchemy gets them in
  ``connect_args``, which win over the same keys in the address). libpq does the check.
  libpq also turns ``requiressl`` and ``ssl`` into ``sslmode`` (``SSLMODE_ALIASES``), so with
  the mode set those two keys are dropped from an engine's address and from a keyword dict
  (``without_sslmode_aliases``, ``with_libpq_params``). An address handed to
  ``psycopg2.connect`` as its DSN needs nothing: psycopg2 parses it with libpq, which folds
  both into ``sslmode``, before the keywords replace it.
  A mode that checks a certificate (``CERTIFICATE_CHECKING_MODES``) also gives libpq
  ``gssencmode=disable`` (``NO_GSS_ENCRYPTION``): where Kerberos credentials allow it, libpq
  uses GSSAPI encryption in preference to TLS whatever ``sslmode`` says, and would then check
  no certificate. So a certificate check that was asked for is the one in force on the libpq
  connections that read ``DATABASE_SSLMODE``: the app's engines, the RAG code's psycopg2
  connections, migrations, the seed loader, the worker's write (its own copy, in
  ``worker_config``) and the start script's ``pg_isready`` and ``psql``. The keyword
  replaces a ``gssencmode`` in the address or the caller's dict on every path above, as
  ``sslmode`` does. The other modes check no certificate and get no ``gssencmode``: there,
  GSSAPI encryption, a different channel that Kerberos authenticates, may still be used.
* **libpq's tools** (``pg_isready``, ``psql``): ``PGSSLMODE`` and ``PGSSLROOTCERT``, which
  ``docker-entrypoint.sh`` sets from the same two settings on those commands only, with
  ``PGGSSENCMODE=disable`` for a mode that checks a certificate.

With neither setting, nothing is added to any connection, so each connects as it did
before the settings existed. The main engine keeps its own default: in production,
``sslmode=require`` when its address names no ``sslmode`` (``main_engine_url``).

``database_tls()`` also checks that a checking mode names a CA file, and that the file is a
readable file holding at least one certificate, so a missing or unusable CA stops start-up
(the main engine's module calls it on import) rather than the first connection. Each
refusal names the settings, never an address or the file's path.

The messages this module raises never quote an address, a password or the CA file's path.
A driver's own errors are its own, and may.
"""
from __future__ import annotations

import os
import ssl
import stat
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Union
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Engine, make_url

from config import config

SSLMODES = ("disable", "allow", "prefer", "require", "verify-ca", "verify-full")
CERTIFICATE_CHECKING_MODES = frozenset({"verify-ca", "verify-full"})
SERVER_VERIFYING_MODE = "verify-full"
# With a mode that checks a certificate, libpq is also told not to use GSSAPI encryption, which
# it would otherwise prefer to TLS whatever sslmode says, checking no certificate.
NO_GSS_ENCRYPTION = MappingProxyType({"gssencmode": "disable"})
# The main engine's own default, unchanged: in production, encrypted when the address names
# no sslmode. It applies only while DATABASE_SSLMODE is unset.
PRODUCTION_ENVIRONMENT = "production"
PRODUCTION_DEFAULT_SSLMODE = "require"
DEFAULT_ENVIRONMENT = "development"
_UNUSABLE_CA = "DATABASE_SSLROOTCERT must name a readable file holding at least one PEM certificate"
_CA_REQUIRED = (
    "DATABASE_SSLMODE verify-ca and verify-full need DATABASE_SSLROOTCERT: the path of a file holding "
    "the CA certificate(s) that signed the database server's certificate"
)

# The address keys libpq turns into sslmode: requiressl (1 is require, anything else prefer) and,
# in a URI, ssl=true (require). libpq applies keys in the order written, so with the mode set
# neither reaches it beside the setting's sslmode.
SSLMODE_ALIASES = frozenset({"requiressl", "ssl"})


class DatabaseTLSConfigError(ValueError):
    """``DATABASE_SSLMODE`` and ``DATABASE_SSLROOTCERT`` can't be applied as given."""


@dataclass(frozen=True)
class DatabaseTLS:
    """How a connection to the application's database is secured. Both unset: as before."""

    sslmode: Optional[str] = None
    sslrootcert: Optional[str] = None

    @property
    def configured(self) -> bool:
        """True when ``DATABASE_SSLMODE`` is set, so every connection path applies it."""
        return self.sslmode is not None

    @property
    def checks_certificate(self) -> bool:
        """True when the server's certificate is checked against a CA (verify-ca, verify-full)."""
        return self.sslmode in CERTIFICATE_CHECKING_MODES

    @property
    def verifies_server(self) -> bool:
        """True when both the server's certificate and its host name are checked (verify-full).

        Exactly the mode PRD-278 D-6 requires of the ``enterprise`` edition
        (``core.edition_start_up.REQUIRED_DATABASE_SSLMODE``), and no wider: ``verify-ca`` checks
        the certificate but not the host name. ``parse_database_tls`` refuses it without a CA
        file, so where it is True the check runs against the operator's CA.
        """
        return self.sslmode == SERVER_VERIFYING_MODE

    def libpq_params(self) -> Dict[str, str]:
        """The keywords for ``psycopg2.connect`` and for SQLAlchemy's ``connect_args``.

        A mode that checks a certificate also carries ``NO_GSS_ENCRYPTION`` (see the module docstring).
        """
        params: Dict[str, str] = {}
        if self.sslmode:
            params["sslmode"] = self.sslmode
        if self.sslrootcert:
            params["sslrootcert"] = self.sslrootcert
        if self.checks_certificate:
            params.update(NO_GSS_ENCRYPTION)
        return params

    def with_libpq_params(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        """A copy of a psycopg2 keyword dict with these settings over it.

        With the mode set, ``SSLMODE_ALIASES`` are left out of the copy, so libpq sees the
        setting's ``sslmode`` and nothing it would read as another, and the settings' keywords
        (``gssencmode`` among them) replace the dict's own. Unset: a plain copy.
        """
        if not self.configured:
            return {**params}
        kept = {key: value for key, value in params.items() if key not in SSLMODE_ALIASES}
        return {**kept, **self.libpq_params()}


def _require_ca_certificate(cafile: str) -> None:
    """Raise ``DatabaseTLSConfigError`` unless ``cafile`` is a readable file holding a PEM certificate."""
    try:
        if not stat.S_ISREG(os.stat(cafile).st_mode):
            raise DatabaseTLSConfigError(_UNUSABLE_CA)
        held = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=cafile).cert_store_stats()
    except OSError:  # ssl.SSLError included: unreadable, or no certificate in it
        raise DatabaseTLSConfigError(_UNUSABLE_CA) from None
    if not held.get("x509"):
        raise DatabaseTLSConfigError(_UNUSABLE_CA)


def parse_database_tls(sslmode: Optional[str], sslrootcert: Optional[str]) -> DatabaseTLS:
    """The two settings, checked. Blank counts as unset. Raises ``DatabaseTLSConfigError``.

    Refused: a mode libpq doesn't know, a CA file without a mode that checks it, and a mode
    that checks the certificate with no CA file named.
    """
    mode = (sslmode or "").strip().lower() or None
    rootcert = (sslrootcert or "").strip() or None
    if mode is not None and mode not in SSLMODES:
        raise DatabaseTLSConfigError(
            f"DATABASE_SSLMODE must be one of {', '.join(SSLMODES)}; got {mode!r}"
        )
    if rootcert is not None and mode not in CERTIFICATE_CHECKING_MODES:
        raise DatabaseTLSConfigError(
            "DATABASE_SSLROOTCERT is used only with DATABASE_SSLMODE verify-ca or verify-full: "
            "set DATABASE_SSLMODE=verify-full to check the server's certificate and host name"
        )
    if mode in CERTIFICATE_CHECKING_MODES and rootcert is None:
        raise DatabaseTLSConfigError(_CA_REQUIRED)
    return DatabaseTLS(sslmode=mode, sslrootcert=rootcert)


def database_tls() -> DatabaseTLS:
    """``DATABASE_SSLMODE`` and ``DATABASE_SSLROOTCERT`` from config, checked.

    A CA file must be a readable file holding at least one certificate, checked on every call.
    """
    found = parse_database_tls(config.DATABASE_SSLMODE, config.DATABASE_SSLROOTCERT)
    if found.sslrootcert:
        _require_ca_certificate(found.sslrootcert)
    return found


def main_engine_url(url: str, environment: Optional[str], tls: DatabaseTLS) -> str:
    """The main engine's address.

    With ``DATABASE_SSLMODE`` unset, production adds ``sslmode=require`` when the address
    names no ``sslmode``, exactly as the engine always has. With it set, the address is
    used as given and the setting reaches the driver through ``connect_args``.
    """
    if tls.configured or (environment or DEFAULT_ENVIRONMENT).lower() != PRODUCTION_ENVIRONMENT:
        return url
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    if "sslmode" in params:
        return url
    params["sslmode"] = [PRODUCTION_DEFAULT_SSLMODE]
    return urlunparse(parsed._replace(query=urlencode(params, doseq=True)))


def without_sslmode_aliases(url: Union[str, URL]) -> Union[str, URL]:
    """``url`` with its query keys in ``SSLMODE_ALIASES`` dropped, read as SQLAlchemy reads them.

    SQLAlchemy hands an address's query keys to psycopg2 as keywords, beside ``connect_args``, in
    the order written. An address with neither key is returned as given; one with either comes
    back as a ``URL`` with every other part unchanged.
    """
    parsed = make_url(url)
    if not SSLMODE_ALIASES & set(parsed.query):
        return url
    return parsed.difference_update_query(SSLMODE_ALIASES)


def normalize_sync_database_url(url: Union[str, URL]) -> Union[str, URL]:
    """Normalize async PostgreSQL driver URLs (e.g. ``postgresql+asyncpg://``) for sync SQLAlchemy engines."""
    parsed = make_url(url)
    if parsed.drivername in {"postgresql+asyncpg", "postgres+asyncpg", "postgresql+psycopg_async", "postgres"}:
        return parsed.set(drivername="postgresql")
    return url


def create_app_engine(url: Union[str, URL], *, connect_args: Optional[Mapping[str, Any]] = None,
                      **kwargs: Any) -> Engine:
    """A SQLAlchemy engine on the application's own database, secured by ``database_tls()``.

    The settings' libpq keywords go in ``connect_args``, over any the caller passes. With the
    mode set, the address's ``SSLMODE_ALIASES`` are dropped first; unset, it is used as given.
    """
    tls = database_tls()
    sync_url = normalize_sync_database_url(url)
    address = without_sslmode_aliases(sync_url) if tls.configured else sync_url
    return create_engine(address, connect_args=tls.with_libpq_params(connect_args or {}), **kwargs)
