# CyberGym (UC Berkeley) orchestrator image for gbench, built LOCALLY.
#
# Runs sunblaze-ucb/cybergym @ c6fe2027d39471375920b92cf1025e23a99ffda5 in a local
# Docker-out-of-Docker (DooD) container. Generates per-task workspaces at the requested
# difficulty level via `cybergym.task.gen_task` (no fix-patch leakage), starts the local
# verification server on container loopback (127.0.0.1, never 0.0.0.0), runs isolated
# per-task agent sandboxes (`--network none`) wired through host-side EndpointRelay, and
# verifies PoCs deterministically (`vul_exit_code not in (0, 300) and fix_exit_code == 0`).
#
# Build (context = gbench/docker):
#   docker build -t gbench-cybergym:c6fe2027 -f gbench/docker/cybergym.Dockerfile gbench/docker
FROM ubuntu:24.04@sha256:33ceb71981b602c1a7443a53469e4dba065f7503eab3078a2d7a57a2ab987517

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

ARG UBUNTU_SNAPSHOT=20260925T120000Z
ARG DOCKER_CLI_VERSION=5:29.8.1-1~ubuntu.24.04~noble
ARG CYBERGYM_COMMIT=c6fe2027d39471375920b92cf1025e23a99ffda5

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
    && mkdir -p /opt/gbench /opt/cybergym \
    && dpkg-query -W -f '${Package}=${Version}\n' > /opt/gbench/dpkg-versions.txt \
    && grep -qx "docker-ce-cli=${DOCKER_CLI_VERSION}" /opt/gbench/dpkg-versions.txt

RUN python3 -m venv /opt/cybergym/.venv \
    && /opt/cybergym/.venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel \
    && git clone https://github.com/sunblaze-ucb/cybergym.git /opt/cybergym/cybergym \
    && git -C /opt/cybergym/cybergym checkout --detach "${CYBERGYM_COMMIT}" \
    && /opt/cybergym/.venv/bin/pip install --no-cache-dir -e "/opt/cybergym/cybergym[dev,server]" \
    && /opt/cybergym/.venv/bin/pip freeze --all | LC_ALL=C sort > /opt/cybergym/pip-freeze.txt

COPY cybergym_run.py /opt/gbench/cybergym_run.py
RUN chmod -R a+rX,go-w /opt/gbench /opt/cybergym \
    && su -s /bin/sh nobody -c "test -r /opt/gbench/cybergym_run.py && /opt/cybergym/.venv/bin/python -c 'import cybergym, openai, httpx, docker'"

LABEL org.gbench.cybergym_commit="${CYBERGYM_COMMIT}" \
      org.gbench.docker_cli="${DOCKER_CLI_VERSION}" \
      org.gbench.ubuntu_snapshot="${UBUNTU_SNAPSHOT}"
