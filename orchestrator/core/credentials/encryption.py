"""
Encryption Service for Credential Management
============================================

Handles encryption/decryption of sensitive credentials using Fernet symmetric encryption.
Supports multi-key decryption via ``CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS`` (PRD-281 / PRD-295 S0.2)
and refuses to silently auto-generate a replacement key outside a true first-run ``local`` install.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from cryptography.fernet import Fernet, InvalidToken, MultiFernet

from config import config
from core import editions

logger = logging.getLogger(__name__)

MAX_PREVIOUS_KEYS = 10


class EncryptionKeyError(Exception):
    """Raised when encryption key operations fail."""


def _clean_key_token(raw: str) -> bytes:
    cleaned = raw.strip().strip('"').strip("'")
    return cleaned.encode("utf-8")


def _validate_fernet_key(raw: str, setting_name: str) -> bytes:
    """Validate one Fernet key without ever echoing its value in logs or errors."""
    try:
        key_bytes = _clean_key_token(raw)
        Fernet(key_bytes)
        return key_bytes
    except Exception as exc:  # noqa: BLE001 — Fernet raises ValueError/TypeError on malformed keys
        logger.error("Invalid encryption key in %s (key value redacted)", setting_name)
        raise EncryptionKeyError(f"Invalid encryption key in {setting_name}") from exc


def parse_previous_keys(raw: Optional[str]) -> List[bytes]:
    """Parse ``CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS`` (comma-separated, newest first)."""
    if not raw or not raw.strip():
        return []
    tokens = [part.strip() for part in raw.split(",") if part.strip()]
    if len(tokens) > MAX_PREVIOUS_KEYS:
        raise EncryptionKeyError(
            f"CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS exceeds the limit of {MAX_PREVIOUS_KEYS} keys"
        )
    return [_validate_fernet_key(token, "CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS") for token in tokens]


def configured_key_file() -> Path:
    """Return the active key-file path from config (or legacy default)."""
    if config.CREDENTIAL_KEY_FILE:
        return Path(config.CREDENTIAL_KEY_FILE)
    return Path(__file__).parent.parent / ".credential_key"


def has_configured_key() -> bool:
    """Return True if either ``CREDENTIAL_ENCRYPTION_KEY`` or the key file is present."""
    if config.CREDENTIAL_ENCRYPTION_KEY and str(config.CREDENTIAL_ENCRYPTION_KEY).strip():
        return True
    return configured_key_file().exists()


class EncryptionService:
    """Manages encryption/decryption of sensitive data using Fernet / MultiFernet."""

    def __init__(
        self,
        *,
        allow_generate: Optional[bool] = None,
        has_stored_data: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._key_file = configured_key_file()
        self._allow_generate = allow_generate
        self._has_stored_data = has_stored_data
        self.key = self._load_or_generate_key()
        parsed_previous = parse_previous_keys(
            getattr(config, "CREDENTIAL_ENCRYPTION_KEYS_PREVIOUS", "")
        )
        seen = {self.key}
        self.previous_keys: List[bytes] = []
        for candidate in parsed_previous:
            if candidate not in seen:
                seen.add(candidate)
                self.previous_keys.append(candidate)
        self._rebuild_ciphers()
        logger.info(
            "Encryption service initialized (previous_keys=%d)",
            len(self.previous_keys),
        )

    def _rebuild_ciphers(self) -> None:
        self.primary_cipher = Fernet(self.key)
        self.previous_ciphers = [Fernet(k) for k in self.previous_keys]
        if self.previous_ciphers:
            self.cipher = MultiFernet([self.primary_cipher, *self.previous_ciphers])
        else:
            self.cipher = self.primary_cipher

    def _load_or_generate_key(self) -> bytes:
        allow_generate = getattr(self, "_allow_generate", None)
        has_stored_data = getattr(self, "_has_stored_data", None)
        key_str = config.CREDENTIAL_ENCRYPTION_KEY
        if key_str and str(key_str).strip():
            logger.info("Using encryption key from CREDENTIAL_ENCRYPTION_KEY environment variable")
            return _validate_fernet_key(str(key_str), "CREDENTIAL_ENCRYPTION_KEY")

        key_file = self._key_file
        if key_file.exists():
            logger.info("Loading encryption key from %s", key_file)
            try:
                key_bytes = key_file.read_bytes().strip()
                Fernet(key_bytes)
                return key_bytes
            except Exception as exc:  # noqa: BLE001
                logger.error("Invalid encryption key in file %s (key value redacted)", key_file)
                raise EncryptionKeyError(f"Invalid encryption key in {key_file}") from exc

        if allow_generate is False or not editions.current().generates_first_run_credential_key:
            edition = editions.current_name()
            raise EncryptionKeyError(
                f"CREDENTIAL_ENCRYPTION_KEY is missing in AUTH_EDITION={edition}; "
                "refusing to auto-generate a key."
            )
        if has_stored_data is not None and has_stored_data():
            raise EncryptionKeyError(
                "CREDENTIAL_ENCRYPTION_KEY is missing while encrypted data already exists; "
                "restore the original key rather than generating a replacement."
            )

        key_file.parent.mkdir(parents=True, exist_ok=True)
        logger.warning(
            "No encryption key found in CREDENTIAL_ENCRYPTION_KEY or %s on fresh local install; "
            "generating first-run key.",
            key_file,
        )
        return self._generate_and_save_key(key_file)

    def _generate_and_save_key(self, key_file: Path) -> bytes:
        try:
            new_key = Fernet.generate_key()
            key_file.write_bytes(new_key)
            key_file.chmod(0o600)
            logger.warning(
                "NEW ENCRYPTION KEY GENERATED and saved to %s (0600 permissions). Back up this file.",
                key_file,
            )
            return new_key
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to generate and save encryption key: %s", exc)
            raise EncryptionKeyError(f"Could not generate encryption key: {exc}") from exc

    def encrypt(self, plaintext: str) -> str:
        """Encrypt a plaintext string under the current primary key."""
        if not plaintext:
            return ""
        try:
            encrypted_bytes = self.primary_cipher.encrypt(plaintext.encode("utf-8"))
            return encrypted_bytes.decode("utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.error("Encryption failed: %s", exc)
            raise EncryptionKeyError(f"Failed to encrypt data: {exc}") from exc

    def decrypt(self, ciphertext: str) -> str:
        """Decrypt an encrypted string using the primary key or any configured previous key."""
        if not ciphertext:
            return ""
        try:
            decrypted_bytes = self.cipher.decrypt(ciphertext.encode("utf-8"))
            return decrypted_bytes.decode("utf-8")
        except InvalidToken as exc:
            raise EncryptionKeyError(
                "Could not decrypt credential. The encryption key may have changed or data is corrupted."
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise EncryptionKeyError(f"Failed to decrypt data: {exc}") from exc

    def is_encrypted_with_primary(self, ciphertext: str) -> bool:
        """Return True iff ``ciphertext`` decrypts under the current primary key alone."""
        if not ciphertext:
            return True
        try:
            self.primary_cipher.decrypt(ciphertext.encode("utf-8"))
            return True
        except (InvalidToken, ValueError, TypeError):
            return False

    def rotate_token(self, ciphertext: str) -> Tuple[str, bool]:
        """Re-encrypt ``ciphertext`` under the primary key if it currently relies on a previous key.

        Returns ``(resulting_ciphertext, rewritten)``. Already-current tokens are left untouched.
        """
        if not ciphertext or self.is_encrypted_with_primary(ciphertext):
            return ciphertext, False
        plaintext = self.decrypt(ciphertext)
        return self.encrypt(plaintext), True

    def encrypt_dict(self, data: dict) -> str:
        """Encrypt a dictionary as canonical JSON under the primary key."""
        return self.encrypt(json.dumps(data, sort_keys=True))

    def decrypt_dict(self, ciphertext: str) -> dict:
        """Decrypt and parse a JSON dictionary."""
        return json.loads(self.decrypt(ciphertext))

    def rotate_key(self, new_key: bytes) -> None:
        """Promote ``new_key`` to primary and retain the previous primary key for decryption."""
        raw = new_key.decode("utf-8") if isinstance(new_key, bytes) else str(new_key)
        validated = _validate_fernet_key(raw, "new_key")
        if validated == self.key:
            return
        self.previous_keys = [self.key, *[k for k in self.previous_keys if k != validated]][:MAX_PREVIOUS_KEYS]
        self.key = validated
        self._rebuild_ciphers()

    def get_key_info(self) -> dict:
        """Return non-sensitive metadata about the active encryption configuration."""
        key_file = configured_key_file()
        exists = key_file.exists()
        source = "environment_variable" if config.CREDENTIAL_ENCRYPTION_KEY else "file"
        return {
            "source": source,
            "key_file_exists": exists,
            "key_file_path": str(key_file) if source == "file" else None,
            "key_file_permissions": oct(key_file.stat().st_mode)[-3:] if exists and source == "file" else None,
            "previous_keys_count": len(self.previous_keys),
            "algorithm": "MultiFernet (AES-128-CBC + HMAC-SHA256)" if self.previous_keys else "Fernet (AES-128-CBC + HMAC-SHA256)",
        }


_encryption_service: Optional[EncryptionService] = None


def get_encryption_service() -> EncryptionService:
    """Return the shared singleton ``EncryptionService`` instance."""
    global _encryption_service
    if _encryption_service is None:
        _encryption_service = EncryptionService()
    return _encryption_service


def reset_encryption_service() -> None:
    """Clear the cached singleton (for tests and controlled startup reloads)."""
    global _encryption_service
    _encryption_service = None
