"""
Credentials - Secure Credential Management
==========================================

Core infrastructure for managing API keys, database credentials,
and other secrets securely.

Uses PEP 562 lazy exports (PRD-322 Wave 1, US-101) so importing stdlib-only
submodules like ``core.credentials.connection_specs`` does not eagerly import
SQLAlchemy, asyncpg, aiohttp, or paramiko.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CredentialStore": ("core.credentials.service", "CredentialStore"),
    "CredentialCreate": ("core.credentials.service", "CredentialCreate"),
    "CredentialUpdate": ("core.credentials.service", "CredentialUpdate"),
    "CredentialResolver": ("core.credentials.resolver", "CredentialResolver"),
    "get_credential_resolver": ("core.credentials.resolver", "get_credential_resolver"),
    "CredentialTester": ("core.credentials.tester", "CredentialTester"),
    "EncryptionService": ("core.credentials.encryption", "EncryptionService"),
    "get_encryption_service": ("core.credentials.encryption", "get_encryption_service"),
    "EncryptionKeyError": ("core.credentials.encryption", "EncryptionKeyError"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
