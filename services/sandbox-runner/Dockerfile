# Hardened non-root image for the zero-secret Automatos Sandbox Runner (PRD-296 S3.2).
# Holds zero Automatos DB credentials, zero CREDENTIAL_ENCRYPTION_KEY, and zero orchestrator code.
FROM python:3.11-slim@sha256:673719e071ecf27434fd2635bbd8d00f49f4fdd81f243143438a42ced8bedf60

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SANDBOX_RUNNER_BACKEND=docker_local \
    PORT=8090

RUN groupadd --gid 10001 runner \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin runner \
    && pip install --no-cache-dir fastapi==0.115.6 uvicorn==0.32.1 httpx==0.28.1 pydantic==2.10.3

WORKDIR /app
COPY __init__.py app.py docker_backend.py k8s_backend.py main.py /app/

USER 10001:10001
EXPOSE 8090

CMD ["python", "/app/main.py"]
