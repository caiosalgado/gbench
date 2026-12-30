# Agent's Last Exam (ALE v1.1) orchestrator image for gbench, built LOCALLY.
#
# Runs rdi-berkeley/agents-last-exam @ 2e91edd3cd26baa35a38127c90c8e5241dfbe62f in a
# Docker-out-of-Docker (DooD) container using `python -m ale_run run <experiment.yaml>` and
# its bundled `terminus_2` agent wired to gbench's host-side EndpointRelay
# (placeholder OPENAI_API_KEY=EMPTY).
#
# Build (context = gbench/docker):
#   docker build -t gbench-agents-last-exam:2e91edd3 -f gbench/docker/agents_last_exam.Dockerfile gbench/docker
FROM ubuntu:24.04@sha256:33ceb71981b602c1a7443a53469e4dba065f7503eab3078a2d7a57a2ab987517

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

ARG UBUNTU_SNAPSHOT=20260925T120000Z
ARG DOCKER_CLI_VERSION=5:29.8.1-1~ubuntu.24.04~noble
ARG UV_VERSION=0.12.19
ARG ALE_COMMIT=2e91edd3cd26baa35a38127c90c8e5241dfbe62f

# Install pinned Docker CLI and upstream env/host-deps.json system dependencies required by
# ale_run/orchestration/host_preflight.py (ffmpeg, jq, libgl1, libglib2.0-0, r-base-core, util-linux).
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && sed -i -E "s#^URIs: http://((archive|security)\.ubuntu\.com/ubuntu|ports\.ubuntu\.com/ubuntu-ports)/?\$#URIs: https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/#" /etc/apt/sources.list.d/ubuntu.sources \
    && test "$(grep -c "snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/" /etc/apt/sources.list.d/ubuntu.sources)" = 2 \
    && apt-get update && apt-get install -y --no-install-recommends --allow-downgrades \
        ca-certificates curl ffmpeg git gnupg jq libgl1 libglib2.0-0 python3 python3-venv \
        r-base-core util-linux \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc \
    && chmod a+r /etc/apt/keyrings/docker.asc \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" > /etc/apt/sources.list.d/docker.list \
    && apt-get update && apt-get install -y --no-install-recommends "docker-ce-cli=${DOCKER_CLI_VERSION}" \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/gbench /opt/ale \
    && dpkg-query -W -f '${Package}=${Version}\n' > /opt/gbench/dpkg-versions.txt \
    && grep -qx "docker-ce-cli=${DOCKER_CLI_VERSION}" /opt/gbench/dpkg-versions.txt

# Install uv at a pinned release for locked workspace installation (`uv sync --all-packages --locked`).
RUN curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | env UV_INSTALL_DIR=/usr/local/bin sh \
    && /usr/local/bin/uv --version | grep -q "^uv ${UV_VERSION} "
ENV PATH="/usr/local/bin:${PATH}"

RUN git clone https://github.com/rdi-berkeley/agents-last-exam.git /opt/ale/agents-last-exam \
    && git -C /opt/ale/agents-last-exam checkout --detach "${ALE_COMMIT}" \
    && cd /opt/ale/agents-last-exam \
    && UV_PYTHON=/usr/bin/python3 uv sync --all-packages --locked --no-dev \
    && uv pip freeze --python /opt/ale/agents-last-exam/.venv/bin/python | LC_ALL=C sort > /opt/ale/pip-freeze.txt \
    && bash env/verify_host_env.sh --task-list selected_tasks/docker_support.txt

COPY agents_last_exam_run.py /opt/gbench/agents_last_exam_run.py
# Disable Cua SDK PostHog (CUA_TELEMETRY_ENABLED) and OpenTelemetry
# (CUA_TELEMETRY_DISABLED / OTEL_SDK_DISABLED) plus common analytics opt-outs
# so neither the build-time probe nor runtime runs emit host metadata.
ENV HOME=/ale-home \
    MPLBACKEND=Agg \
    CUA_TELEMETRY=false \
    CUA_TELEMETRY_ENABLED=false \
    CUA_TELEMETRY_DISABLED=1 \
    OTEL_SDK_DISABLED=true \
    DO_NOT_TRACK=1 \
    POSTHOG_DISABLED=true \
    ANONYMIZED_TELEMETRY=false

RUN mkdir -p /ale-home/.cache /ale-home/.config /ale-home/.cua \
    && printf '[telemetry]\nenabled = "off"\n' > /ale-home/.cua/config.toml \
    && chmod 1777 /ale-home /ale-home/.cache /ale-home/.config /ale-home/.cua \
    && chmod 0644 /ale-home/.cua/config.toml \
    && chmod -R a+rX,go-w /opt/ale /opt/gbench \
    && su -s /bin/sh nobody -c "HOME=/ale-home MPLBACKEND=Agg CUA_TELEMETRY=false CUA_TELEMETRY_ENABLED=false CUA_TELEMETRY_DISABLED=1 OTEL_SDK_DISABLED=true DO_NOT_TRACK=1 POSTHOG_DISABLED=true ANONYMIZED_TELEMETRY=false /opt/ale/agents-last-exam/.venv/bin/python -m ale_run --help > /dev/null"

LABEL org.gbench.ale_commit="${ALE_COMMIT}" \
      org.gbench.ale_harness="3" \
      org.gbench.docker_cli="${DOCKER_CLI_VERSION}" \
      org.gbench.ubuntu_snapshot="${UBUNTU_SNAPSHOT}" \
      org.gbench.uv="${UV_VERSION}"
