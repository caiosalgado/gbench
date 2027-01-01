# Image of gBench's `webarena_verified` suite, built locally: webarena-verified (ServiceNow's
# tasks and scorer), BrowserGym, AgentLab's GenericAgent and Chromium.
#
# Build (context = gbench/docker):
#   docker build -t gbench-webarena-verified:1.2.3 -f gbench/docker/webarena_verified.Dockerfile gbench/docker
#
# The websites are separate upstream images (docs/evals/webarena_verified.md). A run has no
# internet access, so everything it reads is installed here.
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore

# AgentLab depends on torch; this suite never uses a GPU in the container.
COPY webarena_verified.constraints.txt /opt/gbench/webarena_verified.constraints.txt
RUN PIP_CONSTRAINT=/opt/gbench/webarena_verified.constraints.txt \
        pip install --extra-index-url https://download.pytorch.org/whl/cpu \
            torch==2.9.1+cpu agentlab==0.4.2 browsergym-webarena-verified==0.14.3 \
            webarena-verified==1.2.3 \
    && python -m pip freeze --all | LC_ALL=C sort > /opt/gbench/pip-freeze.txt \
    && grep -v -e '^#' -e '^$' /opt/gbench/webarena_verified.constraints.txt | LC_ALL=C sort \
        | diff - /opt/gbench/pip-freeze.txt

ENV PLAYWRIGHT_BROWSERS_PATH=/opt/gbench/browsers
RUN playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/* \
    && dpkg-query -W -f '${Package}=${Version}\n' > /opt/gbench/dpkg-versions.txt

# BrowserGym downloads NLTK's tokenizer when it is imported. AgentLab counts the prompt's tokens
# with GPT-4's encoding when it has no tokenizer for a model.
ENV NLTK_DATA=/opt/gbench/nltk \
    TIKTOKEN_CACHE_DIR=/opt/gbench/tiktoken
RUN python -m nltk.downloader -d /opt/gbench/nltk punkt_tab \
    && python -c "import tiktoken; tiktoken.encoding_for_model('gpt-4')"

ENV HF_HUB_OFFLINE=1 \
    AGENTLAB_EXP_ROOT=/tmp/agentlab \
    PYTHONPATH=/opt/gbench
COPY webarena_verified_run.py /opt/gbench/webarena_verified_run.py
# The build fails if the launcher cannot list the tasks or the browser does not start.
RUN python -m webarena_verified_run --tasks | python -c \
        "import json, sys; assert len(json.load(sys.stdin)['tasks']) == 812" \
    && python -c "from playwright.sync_api import sync_playwright as p; \
c = p().start(); b = c.chromium.launch(); print('chromium', b.version); b.close(); c.stop()"
