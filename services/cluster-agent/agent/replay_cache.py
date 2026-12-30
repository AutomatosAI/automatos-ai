"""Thread-safe seen-nonce replay cache covering the full job envelope TTL."""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional

MIN_REPLAY_RETENTION_SECONDS = 300


class ReplayDetectedError(ValueError):
    """Raised when an envelope nonce has already been observed within TTL."""


class NonceReplayCache:
    """Retains seen envelope nonces for at least the full job TTL (>= 300s)."""

    def __init__(
        self,
        ttl_seconds: int = 360,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds < MIN_REPLAY_RETENTION_SECONDS:
            raise ValueError(
                f"Replay cache TTL must be >= {MIN_REPLAY_RETENTION_SECONDS}s"
            )
        self._ttl_seconds = float(ttl_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, float] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [nonce for nonce, exp in self._entries.items() if exp <= now]
        for nonce in expired:
            del self._entries[nonce]

    def check_and_record(
        self,
        nonce: str,
        *,
        ttl_seconds: Optional[float] = None,
    ) -> bool:
        """Return True if nonce is fresh and record it; False if already seen."""
        cleaned = nonce.strip()
        if not cleaned:
            raise ValueError("Envelope nonce must not be empty")
        retention = max(
            self._ttl_seconds,
            float(ttl_seconds) if ttl_seconds is not None else self._ttl_seconds,
            float(MIN_REPLAY_RETENTION_SECONDS),
        )
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            if cleaned in self._entries:
                return False
            self._entries[cleaned] = now + retention
            return True

    def require_fresh(
        self,
        nonce: str,
        *,
        ttl_seconds: Optional[float] = None,
    ) -> None:
        """Record nonce or raise ReplayDetectedError if seen before."""
        if not self.check_and_record(nonce, ttl_seconds=ttl_seconds):
            raise ReplayDetectedError(f"Replayed job envelope nonce: {nonce!r}")

    def size(self) -> int:
        """Return count of currently retained non-expired nonces."""
        with self._lock:
            self._prune_locked(self._clock())
            return len(self._entries)
