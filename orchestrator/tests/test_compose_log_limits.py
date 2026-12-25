"""Every container the compose files start has a bounded log.

Docker's default driver keeps a container's log for ever, so on a long-running install
the logs fill the disk, and a full disk stops Postgres.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
STACKS = ("docker-compose.yml", "docker-compose.lite.yml")
OVERRIDES = ("docker-compose.core.yml", "docker-compose.dev.yml")


def _services(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))["services"]


@pytest.mark.parametrize("name", STACKS)
def test_every_service_has_a_log_limit(name):
    for service, body in _services(name).items():
        logging = body.get("logging") or {}
        assert logging.get("driver") == "json-file", service
        # Docker takes both as strings and refuses a number.
        assert logging["options"] == {"max-size": "20m", "max-file": "5"}, service


@pytest.mark.parametrize("name", OVERRIDES)
def test_an_override_adds_no_service_and_sets_no_log_of_its_own(name):
    services = _services(name)
    assert set(services) <= set(_services("docker-compose.yml"))
    assert not [service for service, body in services.items() if "logging" in body]
