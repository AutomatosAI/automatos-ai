# Hardened non-root image for the zero-secret Automatos Sandbox Runner (PRD-296 S3.2).
# Holds zero Automatos DB credentials, zero CREDENTIAL_ENCRYPTION_KEY, and zero orchestrator code.
FROM python:3.11-slim@sha256:673719e071ecf27434fd2635bbd8d00f49f4fdd81f243143438a42ced8bedf60

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SANDBOX_RUNNER_BACKEND=k8s_sandbox_runner \
    PORT=8090

RUN groupadd --gid 10001 runner \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin runner \
    && pip install --no-cache-dir fastapi==0.115.6 uvicorn==0.32.1 httpx==0.28.1 pydantic==2.10.3

WORKDIR /app
COPY __init__.py app.py docker_backend.py k8s_backend.py /app/

USER 10001:10001
EXPOSE 8090

CMD ["python", "-c", "import os, uvicorn; from app import create_runner_app; from docker_backend import DockerRunnerBackend; from k8s_backend import K8sRunnerBackend; backend = K8sRunnerBackend() if os.getenv('SANDBOX_RUNNER_BACKEND') == 'k8s_sandbox_runner' else DockerRunnerBackend(); uvicorn.run(create_runner_app(backend), host='0.0.0.0', port=int(os.getenv('PORT', '8090')))"]
