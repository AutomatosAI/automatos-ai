"""Entrypoint for the standalone zero-secret Automatos Sandbox Runner (PRD-296)."""

from __future__ import annotations

import os
import ssl
import sys

import uvicorn

from app import create_runner_app
from docker_backend import DockerRunnerBackend
from k8s_backend import K8sRunnerBackend


def main() -> None:
    backend_kind = (os.getenv("SANDBOX_RUNNER_BACKEND") or "docker_local").strip().lower()
    if backend_kind == "k8s_sandbox_runner":
        backend = K8sRunnerBackend()
    elif backend_kind == "docker_local":
        backend = DockerRunnerBackend()
    else:
        sys.exit(f"Unsupported SANDBOX_RUNNER_BACKEND: {backend_kind!r}")

    app = create_runner_app(backend)
    kwargs: dict = {
        "host": os.getenv("HOST", "0.0.0.0"),
        "port": int(os.getenv("PORT", "8090")),
    }
    certfile = (os.getenv("SANDBOX_RUNNER_SSL_CERTFILE") or "").strip()
    keyfile = (os.getenv("SANDBOX_RUNNER_SSL_KEYFILE") or "").strip()
    ca_certs = (os.getenv("SANDBOX_RUNNER_SSL_CA_CERTS") or "").strip()
    if certfile and keyfile:
        kwargs["ssl_certfile"] = certfile
        kwargs["ssl_keyfile"] = keyfile
        if ca_certs:
            kwargs["ssl_ca_certs"] = ca_certs
            kwargs["ssl_cert_reqs"] = ssl.CERT_REQUIRED
    uvicorn.run(app, **kwargs)


if __name__ == "__main__":
    main()
