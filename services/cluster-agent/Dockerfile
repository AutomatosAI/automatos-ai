# Hardened non-root, outbound-only Automatos Cluster Agent (PRD-326 Wave 2B / US-205).
# Opens ZERO inbound listening ports and contains ZERO EXPOSE directives.

FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY pyproject.toml /build/pyproject.toml
COPY agent /build/agent

RUN pip wheel --wheel-dir /wheels .

FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/tmp

RUN groupadd --gid 10001 agent \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin agent

COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels automatos-cluster-agent \
    && rm -rf /wheels

WORKDIR /app
USER 10001:10001

ENTRYPOINT ["python", "-m", "agent.main"]
