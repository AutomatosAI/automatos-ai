# Hardened ARM64 non-root PDLC sandbox image for AWS Bedrock AgentCore Runtime (PRD-296 Wave 4).
# Execution role MUST hold ECR pull (this image repo only) + CloudWatch logs only — zero data/LLM/Git secrets.
FROM python:3.11-slim@sha256:673719e071ecf27434fd2635bbd8d00f49f4fdd81f243143438a42ced8bedf60

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SANDBOX_WORKSPACE=/workspace

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir pytest==8.3.4 uv==0.6.14

RUN groupadd --gid 10001 sandbox \
    && useradd --uid 10001 --gid 10001 -m -d /home/sandbox --shell /bin/sh sandbox \
    && mkdir -p /workspace /app \
    && chown -R sandbox:sandbox /workspace /app

COPY server.py /app/server.py
RUN chmod 0555 /app/server.py

USER 10001:10001
WORKDIR /workspace
EXPOSE 8080

CMD ["python3", "-u", "/app/server.py"]
