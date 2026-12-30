# ProgramBench evaluator + mini-swe-agent orchestrator image for gbench, built LOCALLY.
#
# Runs Meta's ProgramBench (facebookresearch/ProgramBench @ 895f65916bc5ba34a915d36da321fde0301125ad)
# together with mini-swe-agent (SWE-agent/mini-swe-agent @ 04d809ceab9df28f9adaed044884180159172930)
# in a Docker-out-of-Docker (DooD) container. Task containers are launched on the host Docker
# daemon with `--network none`; this orchestrator container talks to the served model ONLY
# through gbench's host-side EndpointRelay using placeholder OPENAI_API_KEY=EMPTY.
#
# Build (context = gbench/docker):
#   docker build -t gbench-programbench:895f6591 -f gbench/docker/programbench.Dockerfile gbench/docker
FROM ubuntu:24.04@sha256:33ceb71981b602c1a7443a53469e4dba065f7503eab3078a2d7a57a2ab987517

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV MSWEA_SILENT_STARTUP=1

ARG UBUNTU_SNAPSHOT=20260925T120000Z
ARG DOCKER_CLI_VERSION=5:29.8.1-1~ubuntu.24.04~noble
ARG PROGRAMBENCH_COMMIT=895f65916bc5ba34a915d36da321fde0301125ad
ARG MINI_SWE_AGENT_COMMIT=04d809ceab9df28f9adaed044884180159172930

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && sed -i -E "s#^URIs: http://((archive|security)\.ubuntu\.com/ubuntu|ports\.ubuntu\.com/ubuntu-ports)/?\$#URIs: https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/#" /etc/apt/sources.list.d/ubuntu.sources \
    && test "$(grep -c "snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/" /etc/apt/sources.list.d/ubuntu.sources)" = 2 \
    && apt-get update && apt-get install -y --no-install-recommends --allow-downgrades \
        ca-certificates curl git gnupg python3 python3-venv \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc \
    && chmod a+r /etc/apt/keyrings/docker.asc \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" > /etc/apt/sources.list.d/docker.list \
    && apt-get update && apt-get install -y --no-install-recommends "docker-ce-cli=${DOCKER_CLI_VERSION}" \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/gbench /opt/programbench \
    && dpkg-query -W -f '${Package}=${Version}\n' > /opt/gbench/dpkg-versions.txt \
    && grep -qx "docker-ce-cli=${DOCKER_CLI_VERSION}" /opt/gbench/dpkg-versions.txt

RUN python3 -m venv /opt/programbench/.venv \
    && /opt/programbench/.venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel \
    && git clone https://github.com/facebookresearch/ProgramBench.git /opt/programbench/ProgramBench \
    && git -C /opt/programbench/ProgramBench checkout --detach "${PROGRAMBENCH_COMMIT}" \
    && /opt/programbench/.venv/bin/pip install --no-cache-dir -e /opt/programbench/ProgramBench \
    && git clone https://github.com/SWE-agent/mini-swe-agent.git /opt/programbench/mini-swe-agent \
    && git -C /opt/programbench/mini-swe-agent checkout --detach "${MINI_SWE_AGENT_COMMIT}" \
    && /opt/programbench/.venv/bin/pip install --no-cache-dir -e /opt/programbench/mini-swe-agent \
    && /opt/programbench/.venv/bin/pip freeze --all | LC_ALL=C sort > /opt/programbench/pip-freeze.txt

COPY programbench_run.py /opt/gbench/programbench_run.py
RUN chmod -R a+rX,go-w /opt/gbench \
    && su -s /bin/sh nobody -c "test -r /opt/gbench/programbench_run.py"

LABEL org.gbench.programbench_commit="${PROGRAMBENCH_COMMIT}" \
      org.gbench.programbench_mini_swe_agent="${MINI_SWE_AGENT_COMMIT}" \
      org.gbench.docker_cli="${DOCKER_CLI_VERSION}" \
      org.gbench.ubuntu_snapshot="${UBUNTU_SNAPSHOT}"
