"""PDLC app detection and `.automatos/app.yaml` configuration helpers (PRD-321)."""

from __future__ import annotations

from services.pdlc.app_yaml import AppYamlConfig, AppYamlError, parse_app_yaml
from services.pdlc.detect import DetectedApp, detect_app_from_files, detect_app_from_github

__all__ = [
    "AppYamlConfig",
    "AppYamlError",
    "DetectedApp",
    "detect_app_from_files",
    "detect_app_from_github",
    "parse_app_yaml",
]
