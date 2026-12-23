"""Startup driver registration for configured coding sandboxes (PRD-296 S2.2, S3.2 & Wave 4)."""

from __future__ import annotations

import logging
from typing import List

from config import config
from core import editions
from services.sandbox.drivers.agentcore import AgentCoreSandboxDriver
from services.sandbox.drivers.docker_local import DockerLocalSandboxDriver
from services.sandbox.drivers.k8s_runner_client import K8sSandboxRunnerClient
from services.sandbox.manager import register_sandbox_driver

logger = logging.getLogger(__name__)


def register_configured_sandbox_drivers() -> List[str]:
    """Register edition-permitted coding sandbox drivers whose runner endpoint & auth are configured."""
    caps = editions.current()
    if not caps.allows_coding_sandboxes:
        return []
    registered: List[str] = []
    if (
        "docker_local" in caps.allowed_sandbox_drivers
        and getattr(config, "SANDBOX_LOCAL_RUNNER_URL", "")
        and getattr(config, "SANDBOX_RUNNER_TOKEN", "")
    ):
        register_sandbox_driver(DockerLocalSandboxDriver())
        registered.append("docker_local")
        logger.info("Registered coding sandbox driver: docker_local")
    if (
        "k8s_sandbox_runner" in caps.allowed_sandbox_drivers
        and getattr(config, "SANDBOX_K8S_RUNNER_URL", "")
        and getattr(config, "SANDBOX_RUNNER_TOKEN", "")
    ):
        register_sandbox_driver(K8sSandboxRunnerClient())
        registered.append("k8s_sandbox_runner")
        logger.info("Registered coding sandbox driver: k8s_sandbox_runner")
    if (
        "agentcore" in caps.allowed_sandbox_drivers
        and getattr(config, "SANDBOX_AGENTCORE_RUNTIME_ARN", "")
    ):
        register_sandbox_driver(AgentCoreSandboxDriver())
        registered.append("agentcore")
        logger.info("Registered coding sandbox driver: agentcore")
    return registered
