"""Entrypoint for the outbound-only Automatos Cluster Agent container."""
from __future__ import annotations

import logging
import signal
import threading
from types import FrameType
from typing import Optional

from agent.config import load_config
from agent.k8s_client import InClusterK8sClient
from agent.poller import ClusterAgentRunner, ControlPlaneClient

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def main() -> int:
    """Start the outbound-only Cluster Agent polling loop (zero inbound listeners)."""
    _configure_logging()
    config = load_config()
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: Optional[FrameType]) -> None:
        logger.info("Received signal %s; shutting down Cluster Agent cleanly", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    k8s_client = InClusterK8sClient(timeout_seconds=config.http_timeout_seconds)
    control_plane = ControlPlaneClient(config)
    runner = ClusterAgentRunner(config, control_plane, k8s_client)
    try:
        runner.bootstrap_or_load_identity()
        runner.run_forever(stop_event)
    finally:
        control_plane.close()
        k8s_client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
