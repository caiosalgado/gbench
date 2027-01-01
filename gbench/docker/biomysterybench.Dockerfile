# BioMysteryBench bioinformatics sandbox image for gbench, built LOCALLY.
#
# Provides an isolated Python + scientific/bioinformatics runtime (numpy, scipy, pandas,
# biopython, scikit-learn, samtools, bcftools, bedtools, seqtk, blast+) for running
# Anthropic/BioMysteryBench-full (b5a889c4757214ec9a6ade876b734f920a7799db) tasks inside
# per-task containers launched with `--network none`.
#
# Build (context = gbench/docker):
#   docker build -t gbench-biomysterybench:b5a889c4 -f gbench/docker/biomysterybench.Dockerfile gbench/docker
FROM ubuntu:24.04@sha256:33ceb71981b602c1a7443a53469e4dba065f7503eab3078a2d7a57a2ab987517

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

ARG UBUNTU_SNAPSHOT=20260925T120000Z
ARG BIOMYSTERYBENCH_REF=b5a889c4757214ec9a6ade876b734f920a7799db

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && sed -i -E "s#^URIs: http://((archive|security)\.ubuntu\.com/ubuntu|ports\.ubuntu\.com/ubuntu-ports)/?\$#URIs: https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/#" /etc/apt/sources.list.d/ubuntu.sources \
    && test "$(grep -c "snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/" /etc/apt/sources.list.d/ubuntu.sources)" = 2 \
    && apt-get update && apt-get install -y --no-install-recommends --allow-downgrades \
        ca-certificates python3 python3-venv python3-pip unzip gzip bzip2 xz-utils \
        samtools bcftools bedtools seqtk ncbi-blast+ \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/gbench /workspace \
    && dpkg-query -W -f '${Package}=${Version}\n' > /opt/gbench/dpkg-versions.txt

RUN python3 -m venv /opt/bio/.venv \
    && /opt/bio/.venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/bio/.venv/bin/pip install --no-cache-dir \
        numpy scipy pandas scikit-learn biopython statsmodels openpyxl \
    && /opt/bio/.venv/bin/pip freeze --all | LC_ALL=C sort > /opt/bio/pip-freeze.txt \
    && chmod -R a+rX,go-w /opt/bio /opt/gbench \
    && su -s /bin/sh nobody -c "test -x /opt/bio/.venv/bin/python && /opt/bio/.venv/bin/python -c 'import numpy, scipy, Bio'"

ENV PATH="/opt/bio/.venv/bin:${PATH}"
WORKDIR /workspace

LABEL org.gbench.biomysterybench_ref="${BIOMYSTERYBENCH_REF}" \
      org.gbench.ubuntu_snapshot="${UBUNTU_SNAPSHOT}"
