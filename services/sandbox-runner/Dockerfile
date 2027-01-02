# Hardened non-root image for the zero-secret Automatos Sandbox Runner (PRD-296 S3.2).
# Holds zero Automatos DB credentials, zero CREDENTIAL_ENCRYPTION_KEY, and zero orchestrator code.

# The docker_local backend drives the host's Docker Engine through the docker CLI (the socket is
# mounted only by the opt-in `sandbox` compose profile; PRD-296 decision D3). The CLI is a static
# binary copied from Docker's official CLI image, pinned by digest; the k8s backend never calls it.
FROM docker:27.5.1-cli@sha256:851f91d241214e7c6db86513b270d58776379aacc5eb9c4a87e5b47115e3065c AS docker-cli

FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SANDBOX_RUNNER_BACKEND=docker_local \
    PORT=8090

RUN groupadd --gid 10001 runner \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin runner \
    && pip install --no-cache-dir fastapi==0.115.6 uvicorn==0.32.1 httpx==0.28.1 pydantic==2.10.3 kubernetes==31.0.0

COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

WORKDIR /app
COPY __init__.py app.py docker_backend.py journal.py k8s_backend.py k8s_exec_bridge.py main.py session_limits.py workspace_masks.py /app/

USER 10001:10001
EXPOSE 8090

CMD ["python", "/app/main.py"]
