# Canonical SkillsBench orchestrator image for gbench's `skillsbench` suite, built LOCALLY.
#
# SkillsBench (benchflow-ai/skillsbench) is a DETERMINISTIC, execution-based agentic benchmark:
# 87 tasks, each a self-contained per-task Docker environment scored by a pytest verifier that
# writes /logs/verifier/reward.txt (reward in [0,1]) - NO LLM judge anywhere. This orchestrator
# bakes the BenchFlow runner (`bench` CLI, via `uv sync`) + the pinned task set, and drives it
# docker-OUT-of-docker: `bench eval run --backend docker` builds/runs each TASK container as a
# sibling on the host daemon (mount /var/run/docker.sock at run time). The OpenCode agent runs
# INSIDE each task container, pointed at the gbench /v1 endpoint via an injected openai-compatible
# provider; the deterministic verifier produces the reward. No judge, no GEMINI key.
#
# Build (context = gbench/docker):
#   docker build -t gbench-skillsbench:9a1f4dd5-h11 -f gbench/docker/skillsbench.Dockerfile gbench/docker
#
# A graded run needs: a reachable Docker daemon (socket mounted), network egress (the ~28 tasks
# that fetch public toolchains/data at build + the OpenCode agent install), and a served model at
# /v1 reachable FROM the sibling task containers. The model-free `oracle` agent needs only Docker
# + egress. See docs/evals/skillsbench.md.
FROM ubuntu:24.04@sha256:33ceb71981b602c1a7443a53469e4dba065f7503eab3078a2d7a57a2ab987517

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Base: git, curl, python, and the Docker CLI with the compose plugin (clients only - they talk to
# the mounted host daemon; BenchFlow's docker sandbox drives `docker compose` (v2), which the CLI
# alone lacks) at pinned versions, from the Ubuntu archive as of UBUNTU_SNAPSHOT
# (snapshot.ubuntu.com, apt >= 2.7), so a rebuild installs the same package versions instead of
# whatever the archive serves that day. The snapshot service is https-only, so ca-certificates is
# installed first from the base image's archive and then again at the snapshot's version
# (--allow-downgrades). The installed package versions are recorded in
# /opt/gbench/dpkg-versions.txt. The system python3 (3.12) is the interpreter `uv sync` uses.
ARG UBUNTU_SNAPSHOT=20260925T120000Z
ARG DOCKER_CLI_VERSION=5:29.8.1-1~ubuntu.24.04~noble
ARG DOCKER_COMPOSE_VERSION=5.5.1-1~ubuntu.24.04~noble
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && sed -i -E "s#^URIs: http://((archive|security)\.ubuntu\.com/ubuntu|ports\.ubuntu\.com/ubuntu-ports)/?\$#URIs: https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/#" /etc/apt/sources.list.d/ubuntu.sources \
    && test "$(grep -c "snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/" /etc/apt/sources.list.d/ubuntu.sources)" = 2 \
    && apt-get update && apt-get install -y --no-install-recommends --allow-downgrades \
        ca-certificates curl git gnupg python3 python3-venv \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc \
    && chmod a+r /etc/apt/keyrings/docker.asc \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" > /etc/apt/sources.list.d/docker.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        "docker-ce-cli=${DOCKER_CLI_VERSION}" "docker-compose-plugin=${DOCKER_COMPOSE_VERSION}" \
    && rm -rf /var/lib/apt/lists/* \
    && docker --version && docker compose version \
    && mkdir -p /opt/gbench \
    && dpkg-query -W -f '${Package}=${Version}\n' > /opt/gbench/dpkg-versions.txt \
    && grep -qx "docker-ce-cli=${DOCKER_CLI_VERSION}" /opt/gbench/dpkg-versions.txt \
    && grep -qx "docker-compose-plugin=${DOCKER_COMPOSE_VERSION}" /opt/gbench/dpkg-versions.txt

# uv (astral) for `uv sync` / `uv run bench`, at a fixed release.
ARG UV_VERSION=0.12.19
RUN curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | env UV_INSTALL_DIR=/usr/local/bin sh \
    && /usr/local/bin/uv --version | grep -q "^uv ${UV_VERSION} "
ENV PATH="/usr/local/bin:${PATH}"

# Clone SkillsBench at a pinned commit (bakes tasks/) and install BenchFlow 0.10.5 into
# /app/skillsbench/.venv on the system Python against skillsbench.constraints.txt (skillsbench's
# pyproject.toml still pins benchflow<0.7, so we install benchflow==0.10.5 directly and invoke
# `uv run --no-sync bench`). The build fails if anything else is installed; the resolved set is
# recorded in /opt/gbench/pip-freeze.txt.
ARG SKILLSBENCH_REF=9a1f4dd5f7659f75707435da3ce854b6e48321d1
RUN git clone https://github.com/benchflow-ai/skillsbench /app/skillsbench \
    && cd /app/skillsbench && git checkout "${SKILLSBENCH_REF}"
WORKDIR /app/skillsbench
ARG BENCHFLOW_VERSION=0.10.5
COPY skillsbench.constraints.txt /opt/gbench/skillsbench.constraints.txt
RUN uv venv --python /usr/bin/python3 .venv \
    && uv pip install --python .venv/bin/python -c /opt/gbench/skillsbench.constraints.txt \
        "benchflow==${BENCHFLOW_VERSION}" \
    && .venv/bin/python -c "import sys; assert sys.base_prefix == '/usr', sys.base_prefix" \
    && .venv/bin/python -c "import importlib.metadata as m, sys; sys.exit(m.version('benchflow') != '${BENCHFLOW_VERSION}')" \
    && uv pip freeze --python .venv/bin/python | LC_ALL=C sort > /opt/gbench/pip-freeze.txt \
    && grep -v -e '^#' -e '^$' /opt/gbench/skillsbench.constraints.txt | LC_ALL=C sort \
        | diff - /opt/gbench/pip-freeze.txt \
    && uv run --no-sync bench --version
LABEL org.gbench.benchflow="${BENCHFLOW_VERSION}" \
      org.gbench.docker_cli="${DOCKER_CLI_VERSION}" \
      org.gbench.docker_compose="${DOCKER_COMPOSE_VERSION}" \
      org.gbench.ubuntu_snapshot="${UBUNTU_SNAPSHOT}"

# gbench's fix to BenchFlow's deepagents agent (skillsbench_benchflow_transport.patch), applied to
# the environment's site-packages with the file's sha256 checked before and after: the shim gives
# ChatOpenAI the request timeout gbench passes (GBENCH_MODEL_REQUEST_TIMEOUT_S). Upstream BenchFlow
# 0.10.5 hash-pins deepagents and langchain-openai in benchflow/agents/requirements/deepagents.txt;
# the build verifies those pins and records them in labels.
ARG BENCHFLOW_SHIM_UPSTREAM_SHA256=eb024cb8f941965f49022d1798eaa18b837b1ff0154d9a6851d5052d295509d3
ARG BENCHFLOW_SHIM_SHA256=7c0de6aeeed85ab6f855175b89f85c497ed6401223c38ff4c39392229314a2c0
ARG BENCHFLOW_REGISTRY_UPSTREAM_SHA256=54ce5e4d8eff9b8bdca4e073111dc86830387ea36ea79e2ec7fc34d3e2820389
ARG DEEPAGENTS_VERSION=0.7.26
ARG LANGCHAIN_OPENAI_VERSION=1.7.2
COPY skillsbench_benchflow_transport.patch /opt/gbench/skillsbench-benchflow-transport.patch
RUN cd /app/skillsbench/.venv/lib/python3.12/site-packages \
    && echo "${BENCHFLOW_SHIM_UPSTREAM_SHA256}  benchflow/agents/deepagents_acp_shim.py" | sha256sum -c - \
    && echo "${BENCHFLOW_REGISTRY_UPSTREAM_SHA256}  benchflow/agents/registry.py" | sha256sum -c - \
    && git -C /app/skillsbench apply --directory=.venv/lib/python3.12/site-packages /opt/gbench/skillsbench-benchflow-transport.patch \
    && echo "${BENCHFLOW_SHIM_SHA256}  benchflow/agents/deepagents_acp_shim.py" | sha256sum -c - \
    && grep -q "^deepagents==${DEEPAGENTS_VERSION} " benchflow/agents/requirements/deepagents.txt \
    && grep -q "^langchain-openai==${LANGCHAIN_OPENAI_VERSION} " benchflow/agents/requirements/deepagents.txt \
    && /app/skillsbench/.venv/bin/python -c "import benchflow.agents.registry as r; c = r.AGENTS['deepagents'].install_cmd; assert '--require-hashes' in c and 'GBENCH_MODEL_REQUEST_TIMEOUT_S' in r._DEEPAGENTS_SHIM, c"
LABEL org.gbench.deepagents="${DEEPAGENTS_VERSION}" \
      org.gbench.langchain_openai="${LANGCHAIN_OPENAI_VERSION}" \
      org.gbench.benchflow_shim_sha256="${BENCHFLOW_SHIM_SHA256}"

# gbench's fix to BenchFlow's docker sandbox (skillsbench_benchflow_build_retry.patch), applied the
# same way with the file's sha256 checked before and after: BenchFlow re-runs a task environment's
# `docker compose build` after the transient failures it lists (twice, 2 s and 5 s later); the
# patch adds the Docker daemon's containerd layer-commit failure ("failed to export layer ...
# failed to commit: rename .../ingest/... .../blobs/...: no such file or directory") to that list.
# On 2026-10-13 it failed lab-unit-harmonization's build before the agent started, and the task
# wrote no reward. The build runs before the agent starts; any other build failure is unchanged.
ARG BENCHFLOW_DOCKER_SANDBOX_UPSTREAM_SHA256=806eb947233cf0bf0f752ba843b03722ee9929d5fd0b629b40c4d5b5b088ef5e
ARG BENCHFLOW_DOCKER_SANDBOX_SHA256=56f356417851f201a96b967436bef339c8cf34c1484e6a2200aae4eff26ed11f
COPY skillsbench_benchflow_build_retry.patch /opt/gbench/skillsbench-benchflow-build-retry.patch
RUN cd /app/skillsbench/.venv/lib/python3.12/site-packages \
    && echo "${BENCHFLOW_DOCKER_SANDBOX_UPSTREAM_SHA256}  benchflow/sandbox/docker.py" | sha256sum -c - \
    && git -C /app/skillsbench apply --directory=.venv/lib/python3.12/site-packages /opt/gbench/skillsbench-benchflow-build-retry.patch \
    && echo "${BENCHFLOW_DOCKER_SANDBOX_SHA256}  benchflow/sandbox/docker.py" | sha256sum -c - \
    && /app/skillsbench/.venv/bin/python -c "from benchflow.sandbox.docker import _is_retryable_docker_build_error as r; assert r('failed to export layer: CreateDiff: x: failed to commit: rename /var/lib/containerd/io.containerd.content.v1.content/ingest/1/data /var/lib/containerd/io.containerd.content.v1.content/blobs/sha256/2: no such file or directory') and not r('returned a non-zero code: 1')"
LABEL org.gbench.benchflow_docker_sandbox_sha256="${BENCHFLOW_DOCKER_SANDBOX_SHA256}"

# gbench's fix to BenchFlow's /opt/runtime creation under host dockerd umask 0000
# (skillsbench_benchflow_runtime_umask.patch): prepends `umask 022 && ` before `mkdir -p` in
# benchflow/agents/install.py and benchflow/agents/registry.py (_NODE_INSTALL) so newly created
# /opt/runtime directories get mode 0755 instead of 0777, while leaving pre-existing tampered
# directories untouched so root_only_tree_check still rejects them.
ARG BENCHFLOW_INSTALL_UPSTREAM_SHA256=b24b8c41c27cdac65b4fab7acbf9dd3cc462c9392c31ad4d8dd677ba6a1f6269
ARG BENCHFLOW_INSTALL_SHA256=38ab8a11d9bdb06321adddc78a8a9c031e9140649ef923cd2ab1473ac02ae01f
ARG BENCHFLOW_REGISTRY_PATCHED_SHA256=7595d5f5f7d9d08b45c575ff7334d6d78efa2d2645e51b8b8982d81c865221b6
COPY skillsbench_benchflow_runtime_umask.patch /opt/gbench/skillsbench-benchflow-runtime-umask.patch
RUN cd /app/skillsbench/.venv/lib/python3.12/site-packages \
    && echo "${BENCHFLOW_INSTALL_UPSTREAM_SHA256}  benchflow/agents/install.py" | sha256sum -c - \
    && echo "${BENCHFLOW_REGISTRY_UPSTREAM_SHA256}  benchflow/agents/registry.py" | sha256sum -c - \
    && git -C /app/skillsbench apply --directory=.venv/lib/python3.12/site-packages /opt/gbench/skillsbench-benchflow-runtime-umask.patch \
    && echo "${BENCHFLOW_INSTALL_SHA256}  benchflow/agents/install.py" | sha256sum -c - \
    && echo "${BENCHFLOW_REGISTRY_PATCHED_SHA256}  benchflow/agents/registry.py" | sha256sum -c - \
    && /app/skillsbench/.venv/bin/python -c "import inspect, benchflow.agents.install as i, benchflow.agents.registry as r; assert 'umask 022 && mkdir -p' in inspect.getsource(i); assert 'umask 022 && mkdir -p /opt/runtime && ' in r._NODE_INSTALL"
LABEL org.gbench.benchflow_install_sha256="${BENCHFLOW_INSTALL_SHA256}" \
      org.gbench.benchflow_registry_sha256="${BENCHFLOW_REGISTRY_PATCHED_SHA256}"

# gbench adapter: the launcher (delegates to the upstream runner with a gbench model target +
# parses rewards) and the entrypoint.
RUN mkdir -p /app/adapter
COPY skillsbench_run.py /app/adapter/skillsbench_run.py
COPY skillsbench_entrypoint.sh /app/adapter/skillsbench_entrypoint.sh
RUN chmod +x /app/adapter/skillsbench_entrypoint.sh

# The adapter version: the launcher applies GBENCH_SHARD (a malformed value stops it), draws an
# --eval-limit subset with a seeded draw balanced across the task categories (reported in the
# summary's selection), records the task lists it ran (n_tasks_full, tasks_selected) and runs the
# with-skills arm with `--skill-mode with-skill`; since 5 it deals --eval-limit over the conditions
# of a two-condition run (SKILLSBENCH_CONDITION_LIMITS, nested draws); since 6 it passes
# SKILLSBENCH_AGENT_IDLE_TIMEOUT_S as --agent-idle-timeout and GBENCH_MODEL_REQUEST_TIMEOUT_S to
# the agent (with the BenchFlow patch above); since 7 it records the environment builds BenchFlow
# re-ran (sandbox_build_retries; with the build-retry patch above); since 8 it runs BenchFlow
# 0.10.5 (`uv run --no-sync bench`, upstream hash-pinned deepagents 0.7.26 / langchain-openai 1.7.2);
# since 9 it defaults BENCHFLOW_BFX_DELIVERY=volume (for Docker-out-of-Docker bfx delivery) and
# chmods rollout files readable by the host process; since 10 it applies
# skillsbench_benchflow_runtime_umask.patch so /opt/runtime creation uses umask 022 under host
# dockerd umask 0000 while keeping root_only_tree_check intact; since 11 that patch also
# includes prepared.return_code and stderr/stdout in install.py's RuntimeError so non-permission
# exec failures (such as signal termination) are not masked.
# The gbench runner refuses an image without this label at this value (skillsbench.HARNESS_VERSION),
# so a stale image is rebuilt instead of silently ignoring a shard or taking the head of the task list.
LABEL org.gbench.skillsbench-harness="11"

ENV SKILLSBENCH_DIR=/app/skillsbench
ENV ADAPTER_DIR=/app/adapter
ENTRYPOINT ["/app/adapter/skillsbench_entrypoint.sh"]
