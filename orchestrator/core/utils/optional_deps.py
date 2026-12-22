"""Optional-dependency guard for slim image profiles (PRD-305).

The Personal :lite API image omits optional heavy packages (scipy,
graspologic-native, Pillow, WeasyPrint, Tesseract, tree-sitter grammars, etc.).
Call sites that rely on those packages use :func:`require_optional_module` so
missing packages raise :class:`OptionalCapabilityUnavailable` (mapped to HTTP
501 by the FastAPI app) with a clear capability name and upgrade hint instead
of an unhandled ``ModuleNotFoundError``.
"""
from __future__ import annotations

import importlib
from types import ModuleType

UPGRADE_HINT = (
    "Switch from docker-compose.lite.yml to the full stack (docker-compose.yml) "
    "to enable this optional capability."
)


class OptionalCapabilityUnavailable(ImportError):
    """Raised when an optional capability's package is absent (e.g. on :lite)."""

    status_code: int = 501

    def __init__(
        self,
        capability: str,
        *,
        package: str = "",
        upgrade_hint: str = UPGRADE_HINT,
    ) -> None:
        self.capability = capability
        self.package = package
        self.upgrade_hint = upgrade_hint
        pkg_note = f" (missing optional package '{package}')" if package else ""
        super().__init__(
            f"{capability} is not available in this image profile{pkg_note}. {upgrade_hint}"
        )

    def to_payload(self) -> dict:
        return {
            "detail": str(self),
            "capability": self.capability,
            "upgrade_hint": self.upgrade_hint,
        }


def require_optional_module(
    module_name: str,
    *,
    capability: str,
    package: str | None = None,
) -> ModuleType:
    """Import ``module_name`` or raise :class:`OptionalCapabilityUnavailable`."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise OptionalCapabilityUnavailable(
            capability,
            package=package or module_name.split(".", 1)[0],
        ) from exc
