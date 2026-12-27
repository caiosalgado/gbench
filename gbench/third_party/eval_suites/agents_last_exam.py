# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Agent's Last Exam (ALE v1.1, Berkeley RDI) evaluation suite via local DooD orchestrator.

Agent's Last Exam (`rdi-berkeley/agents-last-exam` @
`2e91edd3cd26baa35a38127c90c8e5241dfbe62f`, v1.1; data from
`agents-last-exam/agents-last-exam`, `agents-last-exam-data`, `ale-images-qcow2`) comprises
122 active multi-domain agentic tasks (119 CPU + 3 GPU tasks listed in
`selected_tasks/gpu.txt`) with per-task deterministic/verifiable graders executed via
`ale_run`.

Architecture:

* Runs inside the local image `gbench-agents-last-exam:2e91edd3` (built from
  `gbench/docker/agents_last_exam.Dockerfile`, Docker-out-of-Docker via
  `/var/run/docker.sock`) driving `ale_run` with its bundled `terminus_2` agent.
* Reaches the served model ONLY through gbench's host-side `EndpointRelay` on Docker's
  default bridge gateway (`OPENAI_API_KEY=EMPTY`; no real credential enters any container).
* Registered in `NAMED_ONLY_SUITES` (omitted from `--evals all`; run explicitly via
  `--evals agents_last_exam`). Fails closed (`infra_required`) when Docker, the socket,
  the pinned local image, or `GBENCH_ALE_DATA_DIR` is missing.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_AGENTS_LAST_EXAM_TEMPERATURE`), with `--max-output-tokens`
applied via gbench's relay. No LLM judge (per-task deterministic/verifiable graders; any judge
temperature is pinned to 0.0).
"""

import json
import logging
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .base import (
    OfficialSampling,
    endpoint_api_key,
    get_run_knob,
    resolve_official_sampling,
    resolve_token_budget,
)
from . import gemini_relay
from .limit_plan import eval_limit_plan
from .sampling import parse_shard, shard_select, stratified_sample
from . import swebench_common
from .swebench_common import (
    EndpointRelay, docker_socket_exists, docker_socket_group, infra_required,
)

logger = logging.getLogger(__name__)

DOCS_URL = "docs/evals/agents_last_exam.md"
HARNESS_REPO = "rdi-berkeley/agents-last-exam"
HARNESS_COMMIT = "2e91edd3cd26baa35a38127c90c8e5241dfbe62f"
DATA_REPOS = (
    "agents-last-exam/agents-last-exam",
    "agents-last-exam/agents-last-exam-data",
    "agents-last-exam/ale-images-qcow2",
)
FULL_TASK_COUNT = 122
CPU_TASK_COUNT = 119
DOCKER_TASK_COUNT = 78
GPU_TASK_COUNT = 3

_IMAGE_DEFAULT = "gbench-agents-last-exam:2e91edd3"
_DOCKER_SOCKET = "/var/run/docker.sock"
_PYTHON = "/opt/ale/agents-last-exam/.venv/bin/python"
_RUNNER_SCRIPT = "/opt/gbench/agents_last_exam_run.py"
_ALE_WORKDIR = "/opt/ale/agents-last-exam"
HARNESS_LABEL = "org.gbench.ale_harness"
HARNESS_VERSION = "3"

#: Opt-out variables disabling Cua SDK PostHog, Cua OpenTelemetry, and
#: third-party analytics inside the orchestrator container. The pinned
#: cua-core release checks CUA_TELEMETRY_ENABLED (PostHog) and
#: CUA_TELEMETRY_DISABLED (OTLP to otel.cua.ai) independently.
TELEMETRY_DISABLE_ENV: Tuple[Tuple[str, str], ...] = (
    ("CUA_TELEMETRY", "false"),
    ("CUA_TELEMETRY_ENABLED", "false"),
    ("CUA_TELEMETRY_DISABLED", "1"),
    ("OTEL_SDK_DISABLED", "true"),
    ("DO_NOT_TRACK", "1"),
    ("POSTHOG_DISABLED", "true"),
    ("ANONYMIZED_TELEMETRY", "false"),
)

IMAGE_ENV = "GBENCH_ALE_IMAGE"
DATA_DIR_ENV = "GBENCH_ALE_DATA_DIR"
TASK_SET_ENV = "GBENCH_ALE_TASK_SET"
SANDBOX_IMAGE_ENV = "GBENCH_ALE_SANDBOX_IMAGE"
SANDBOX_IMAGE_DEFAULT = (
    "agentslastexam/ale-ubuntu22-docker:v1.1"
    "@sha256:0b223c5042bedfa78f37f17881f6b410aa3d745310b667e5dff62637363c5085"
)
VALID_TASK_SETS = ("v1.1", "cpu", "docker")
_TASK_SET_FILES = {
    "v1.1": ("full.txt", "v1.1.txt"),
    "cpu": ("cpu.txt",),
    "docker": ("docker_support.txt", "docker.txt"),
}

ALE_SAMPLING = OfficialSampling(
    reference=(f"{HARNESS_REPO}@{HARNESS_COMMIT} (python -m ale_run run with terminus_2, "
               "temperature=0.7 default, no max_tokens)"),
    temperature=0.7,
    send_max_tokens=False,
)


def image() -> str:
    return (os.environ.get(IMAGE_ENV) or "").strip() or _IMAGE_DEFAULT


def data_dir() -> Optional[str]:
    raw = (os.environ.get(DATA_DIR_ENV) or "").strip()
    return os.path.abspath(raw) if raw else None


def task_set() -> str:
    val = (os.environ.get(TASK_SET_ENV) or "v1.1").strip().lower()
    if val not in VALID_TASK_SETS:
        raise ValueError(f"{TASK_SET_ENV}={val!r} must be one of {VALID_TASK_SETS}")
    return val


def _build_hint() -> str:
    return (f"Build it LOCALLY (gbench never pulls it):\n"
            f"  docker build -t {image()} -f gbench/docker/agents_last_exam.Dockerfile gbench/docker\n"
            f"See {DOCS_URL}")


def _image_labels(img: str) -> Tuple[bool, Dict[str, Any]]:
    r = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{json .Config.Labels}}", img],
        capture_output=True, text=True, timeout=20,
    )
    if r.returncode != 0:
        return False, {}
    try:
        return True, json.loads(r.stdout or "null") or {}
    except ValueError:
        return True, {}


def sandbox_image() -> str:
    return (os.environ.get(SANDBOX_IMAGE_ENV) or "").strip() or SANDBOX_IMAGE_DEFAULT


def _image_task_list(selected_set: str) -> Optional[List[str]]:
    """Read upstream `selected_tasks/{full,cpu,docker_support}.txt` from the local orchestrator image."""
    filenames = _TASK_SET_FILES.get(selected_set, ())
    if not filenames:
        return None
    target = f"{_ALE_WORKDIR}/selected_tasks/{filenames[0]}"
    try:
        r = subprocess.run(
            ["docker", "run", "--rm", "--pull", "never", "--network", "none",
             "--entrypoint", "cat", image(), target],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    ids = [
        ln.strip() for ln in (r.stdout or "").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    return ids or None


def _is_task_leaf_dir(path: Path) -> bool:
    """True when `path` is a real ALE task leaf (contains `<variant>/input/`, `main.py`, or `task_card.json`)."""
    if (path / "main.py").is_file() or (path / "task_card.json").is_file() or (path / "input").is_dir():
        return True
    try:
        for child in path.iterdir():
            if child.is_dir() and not child.name.startswith(".") and (child / "input").is_dir():
                return True
    except OSError:
        return False
    return False


def discover_tasks(
    root_dir: str,
    selected_set: str = "v1.1",
    *,
    allowlist: Optional[Sequence[str]] = None,
) -> List[str]:
    """Discover ALE 2-level `<domain>/<task>` IDs under `root_dir`, filtered by `selected_set`."""
    root = Path(root_dir)
    gpu_file = root / "selected_tasks" / "gpu.txt"
    gpu_ids = set()
    if gpu_file.is_file():
        gpu_ids = {ln.strip() for ln in gpu_file.read_text(encoding="utf-8").splitlines()
                   if ln.strip() and not ln.strip().startswith("#")}

    set_ids: Optional[List[str]] = None
    for fname in _TASK_SET_FILES.get(selected_set, (f"{selected_set}.txt",)):
        set_file = root / "selected_tasks" / fname
        if set_file.is_file():
            set_ids = [ln.strip() for ln in set_file.read_text(encoding="utf-8").splitlines()
                       if ln.strip() and not ln.strip().startswith("#")]
            break

    tasks_root = root / "tasks" if (root / "tasks").is_dir() else root
    two_level: List[str] = []
    if tasks_root.is_dir():
        for dom in sorted(tasks_root.iterdir()):
            if not dom.is_dir() or dom.name.startswith(".") or dom.name == "selected_tasks":
                continue
            for task_dir in sorted(dom.iterdir()):
                if not task_dir.is_dir() or task_dir.name.startswith("."):
                    continue
                if _is_task_leaf_dir(task_dir):
                    two_level.append(f"{dom.name}/{task_dir.name}")

    if two_level:
        ids = two_level
        effective_allow = list(allowlist) if allowlist is not None else set_ids
        if effective_allow is None and selected_set in ("v1.1", "cpu", "docker"):
            effective_allow = _image_task_list(selected_set)
        if effective_allow is not None:
            allowed = set(effective_allow)
            ids = [tid for tid in ids if tid in allowed]
        elif selected_set == "cpu":
            ids = [tid for tid in ids if tid not in gpu_ids]
        elif selected_set == "docker":
            ids = [tid for tid in ids if tid not in gpu_ids and not (tasks_root / tid / "vm.qcow2").exists()]
        return ids

    if set_ids is not None:
        return set_ids

    # Fallback for flat synthetic directories in unit tests.
    ids = sorted(
        p.name for p in tasks_root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name != "selected_tasks"
    )
    if selected_set == "cpu":
        ids = [tid for tid in ids if tid not in gpu_ids]
    elif selected_set == "docker":
        ids = [tid for tid in ids if tid not in gpu_ids and not (tasks_root / tid / "vm.qcow2").exists()]
    return ids


#: Tasks in rdi-berkeley/agents-last-exam@2e91edd3 whose evaluator imports
#: shared LLM-judge helpers (discovered by upstream
#: ale_run/orchestration/judge_preflight.py:judge_requirements).
JUDGE_REQUIRED_TASKS = frozenset({
    "business_finance/digital_marketing_ab_test_analysis_1",
    "business_finance/saas_onepager_brand_refresh_instance_1",
    "engineering/2d_drawings_to_3d_building_model",
    "engineering/humanoid_wbc_policy_evaluation",
    "engineering/robotics_blender_tabletop_reconstruction",
    "health_medicine/ltmle_targeted_bootstrap_simulation_study",
    "life_sciences/spatial_transcriptomics_spatial_domain_identification",
    "other/mota_exploration",
    "visual_media/chroma_key_from_reference",
    "visual_media/music_transcription",
    "visual_media/project_migration",
    "visual_media/skeletal_animation_reproduction",
    "visual_media/uv_reproduction",
    "visual_media/video_storyboard_001",
})
_JUDGE_ENV_VARS = ("JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL")
_STOP_POLL_S = 0.5


def _has_reference_data(local_dir: str, tasks: Sequence[str]) -> bool:
    """Return True if at least one task carries a non-empty reference/ dir.

    Upstream's local task-data backend stages
    ``<root>/<domain>/<task>/<variant>/reference`` (from the gated
    ``agents-last-exam/agents-last-exam-data-archive``). The public
    ``agents-last-exam-data`` repo omits ``reference/``.
    """
    root = Path(local_dir)
    tasks_root = root / "tasks" if (root / "tasks").is_dir() else root
    for tid in tasks:
        tdir = tasks_root / tid
        if not tdir.is_dir():
            continue
        direct = tdir / "reference"
        if direct.is_dir() and any(direct.iterdir()):
            return True
        for child in tdir.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            ref = child / "reference"
            if ref.is_dir() and any(ref.iterdir()):
                return True
    return False


def _judge_prereq_error(tasks: Sequence[str]) -> Optional[str]:
    """Return an error string if ``tasks`` need an unconfigured LLM judge."""
    judged = [t for t in tasks if t in JUDGE_REQUIRED_TASKS]
    if not judged:
        return None
    missing = [
        v for v in _JUDGE_ENV_VARS if not (os.environ.get(v) or "").strip()
    ]
    if not missing:
        return None
    return (
        f"{len(judged)} selected ALE task(s) require an external LLM judge "
        f"(upstream judge_preflight.py; e.g. {judged[0]}), and "
        f"{', '.join(missing)} unset. gbench does not forward raw host judge "
        "API keys into the orchestrator container; restrict "
        f"{DATA_DIR_ENV} to deterministic-grader tasks (see {DOCS_URL})."
    )


def _list_ale_sandbox_containers() -> set[str]:
    """Return names of currently present ``ale-*`` Docker containers."""
    try:
        out = subprocess.run(
            [
                "docker", "ps", "-a",
                "--filter", "name=^ale-",
                "--format", "{{.Names}}",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if out.returncode != 0:
        return set()
    return {ln.strip() for ln in (out.stdout or "").splitlines() if ln.strip()}


def _ale_sandbox_prefixes(tasks: Sequence[str]) -> Tuple[str, ...]:
    """Container-name prefixes matching upstream _generate_container_name."""
    import re

    prefixes = []
    for tid in tasks:
        body = re.sub(r"[^a-z0-9]", "-", tid.lower()).strip("-")[:40]
        if body:
            prefixes.append(f"ale-{body}-")
    return tuple(dict.fromkeys(prefixes))


def _stop_ale_containers(
    container_name: str,
    proc: Optional[subprocess.Popen],
    before_sandboxes: set[str],
    sandbox_prefixes: Tuple[str, ...],
) -> None:
    """Stop the ALE orchestrator and any sibling sandboxes it spawned."""
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except (OSError, subprocess.SubprocessError):
            try:
                proc.kill()
            except OSError:
                pass
    targets = [container_name]
    if sandbox_prefixes:
        for name in sorted(_list_ale_sandbox_containers() - before_sandboxes):
            if name.startswith(sandbox_prefixes):
                targets.append(name)
    try:
        subprocess.run(
            ["docker", "rm", "-f", *targets],
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def check_agents_last_exam_prerequisites(
    *, check_judge: bool = True
) -> Tuple[bool, str]:
    """Docker, socket, pinned local orchestrator + sandbox images, and provisioned GBENCH_ALE_DATA_DIR."""
    if not shutil.which("docker"):
        return False, f"Docker CLI is not found on PATH (see {DOCS_URL})."
    try:
        if subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode != 0:
            return False, f"Docker daemon is not reachable (see {DOCS_URL})."
    except Exception as e:
        return False, f"Cannot connect to Docker daemon: {e} (see {DOCS_URL})."
    if not docker_socket_exists(_DOCKER_SOCKET):
        return False, f"{_DOCKER_SOCKET} does not exist (see {DOCS_URL})."
    img = image()
    found, labels = _image_labels(img)
    if not found:
        return False, f"ALE image {img!r} is not built. {_build_hint()}"
    if labels.get("org.gbench.ale_commit") != HARNESS_COMMIT:
        return False, (f"Image {img!r} carries {HARNESS_REPO} {labels.get('org.gbench.ale_commit')!r}, "
                       f"not {HARNESS_COMMIT}; rebuild it. {_build_hint()}")
    if str(labels.get(HARNESS_LABEL) or "") != HARNESS_VERSION:
        return False, (f"Image {img!r} carries {HARNESS_LABEL}={labels.get(HARNESS_LABEL)!r}, "
                       f"not {HARNESS_VERSION!r}; rebuild it. {_build_hint()}")
    local_dir = data_dir()
    if not local_dir:
        return False, (f"{DATA_DIR_ENV} is not set. Provision ALE tasks/data locally and set "
                       f"{DATA_DIR_ENV} (see {DOCS_URL}).")
    if not os.path.isdir(local_dir):
        return False, f"{DATA_DIR_ENV}={local_dir!r} does not exist or is not a directory (see {DOCS_URL})."
    try:
        tset = task_set()
    except ValueError as e:
        return False, str(e)
    tasks = discover_tasks(local_dir, tset)
    if not tasks:
        return False, f"{DATA_DIR_ENV}={local_dir!r} contains no ALE tasks for task set {tset!r} (see {DOCS_URL})."
    if not _has_reference_data(local_dir, tasks):
        return False, (
            f"{DATA_DIR_ENV}={local_dir!r} contains no reference/ data for "
            f"the {len(tasks)} discovered task(s); download the gated "
            "agents-last-exam/agents-last-exam-data-archive (see "
            f"{DOCS_URL})."
        )
    if check_judge:
        judge_err = _judge_prereq_error(tasks)
        if judge_err:
            return False, judge_err
    simg = sandbox_image()
    if not _image_labels(simg)[0]:
        return False, (
            f"ALE task sandbox image {simg!r} is not present locally. Pull it before running: "
            f"`docker pull {simg}` (see {DOCS_URL})."
        )
    return True, ""


def parse_ale_record(task_id: str, raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize one ALE `run.json` + `eval_result.json` (or legacy dict) into a scored/error record."""
    default_domain = task_id.split("/", 1)[0] if "/" in task_id else "general"
    if not isinstance(raw, dict):
        return {"task_id": task_id, "score": 0.0, "passed": False, "harness_error": "missing_result"}
    if raw.get("harness_error") or raw.get("infra_error"):
        return {
            "task_id": task_id,
            "score": 0.0,
            "passed": False,
            "harness_error": str(raw.get("harness_error") or raw.get("infra_error")),
        }
    status = str(raw.get("status") or "").strip().lower()
    eval_status = str(raw.get("eval_status") or "").strip().lower()
    if status in ("error", "failed", "cancelled"):
        term = raw.get("termination") if isinstance(raw.get("termination"), dict) else {}
        reason = term.get("category") or term.get("reason") or raw.get("error") or f"ale_{status}"
        return {"task_id": task_id, "score": 0.0, "passed": False, "harness_error": str(reason)}
    if eval_status and eval_status != "success":
        eval_err = raw.get("eval_error")
        if isinstance(eval_err, dict):
            err_detail = eval_err.get("message") or eval_err.get("type") or eval_status
        else:
            err_detail = eval_err or f"eval_{eval_status}"
        return {"task_id": task_id, "score": 0.0, "passed": False, "harness_error": str(err_detail)}

    raw_score = raw.get("score")
    if raw_score is None and raw.get("eval_score") is not None:
        raw_score = raw.get("eval_score")
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        score = max(0.0, min(1.0, float(raw_score)))
        passed = bool(raw.get("passed", score >= 1.0))
    elif eval_status == "success":
        return {"task_id": task_id, "score": 0.0, "passed": False, "harness_error": "missing_score"}
    else:
        passed = bool(raw.get("passed") or raw.get("success") or raw.get("resolved"))
        score = 1.0 if passed else 0.0
    return {
        "task_id": task_id,
        "score": score,
        "passed": passed,
        "domain": str(raw.get("domain") or default_domain),
        "harness_error": None,
    }


def aggregate_records(
    task_ids: Sequence[str],
    records_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-task ALE results into gbench metrics."""
    traces: List[Dict[str, Any]] = []
    harness_errors: Dict[str, int] = {}
    by_domain: Dict[str, List[float]] = {}
    scored = 0
    passed_count = 0
    score_sum = 0.0

    for idx, tid in enumerate(task_ids):
        parsed = parse_ale_record(tid, records_by_id.get(tid))
        err = parsed.get("harness_error")
        if err:
            harness_errors[err] = harness_errors.get(err, 0) + 1
            traces.append({
                "sample_idx": idx,
                "source_sample_idx": idx,
                "task_id": tid,
                "correct": False,
                "health": "harness_error",
                "error": err,
            })
            continue
        scored += 1
        sc = float(parsed["score"])
        score_sum += sc
        if parsed["passed"]:
            passed_count += 1
        dom = parsed.get("domain") or "general"
        by_domain.setdefault(dom, []).append(sc)
        traces.append({
            "sample_idx": idx,
            "source_sample_idx": idx,
            "task_id": tid,
            "domain": dom,
            "correct": bool(parsed["passed"]),
            "score": sc,
            "health": "ok",
        })

    accuracy = round(score_sum / scored * 100.0, 2) if scored else None
    pass_rate = round(passed_count / scored * 100.0, 2) if scored else None
    status = "success" if (scored > 0 and not harness_errors) else ("error" if scored == 0 else "completed_with_errors")

    cat_acc = {
        dom: {
            "correct": sum(1 for v in vals if v >= 1.0),
            "total": len(vals),
            "accuracy": round(sum(vals) / len(vals) * 100.0, 2),
        }
        for dom, vals in sorted(by_domain.items())
    }
    out: Dict[str, Any] = {
        "total_questions": len(task_ids),
        "scored_tasks": scored,
        "effective_n": scored,
        "correct_answers": passed_count,
        "accuracy": accuracy,
        "headline_metrics": {
            "mean_score": accuracy,
            "pass_rate": pass_rate,
        },
        "headline_metrics_note": "mean_score (%) and pass_rate (%) over scored ALE v1.1 tasks",
        "category_accuracy": cat_acc,
        "sample_traces": traces,
        "status": status,
    }
    if harness_errors:
        out["harness_errors"] = dict(sorted(harness_errors.items()))
    if accuracy is None:
        out["error"] = "no Agent's Last Exam task produced a verdict"
        out["accuracy_withheld_reason"] = out["error"]
    return out


def build_docker_command(
    spec_path: str,
    workdir: str,
    local_data_dir: str,
    img: Optional[str] = None,
    container_name: Optional[str] = None,
) -> List[str]:
    """Build hardened `--network host` DooD command for ALE orchestrator (sibling sandboxes stay on bridge)."""
    cname = container_name or f"gbench-ale-{uuid.uuid4().hex[:8]}"
    cmd = [
        "docker", "run", "--rm", "--init",
        "--name", cname,
        "--network", "host",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
    ]
    if hasattr(os, "getuid"):
        cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        cmd += docker_socket_group(img or image(), _DOCKER_SOCKET)
    # Upstream ale_run's Docker provider publishes each sibling sandbox's Cua
    # server on 127.0.0.1:0 and connects to http://127.0.0.1:<port>, so the
    # orchestrator must remain on --network host; telemetry is disabled via
    # TELEMETRY_DISABLE_ENV below and in the image itself.
    cmd.extend([
        "-v", f"{_DOCKER_SOCKET}:{_DOCKER_SOCKET}",
        "-v", f"{workdir}:{workdir}:rw",
        "-v", f"{local_data_dir}:{local_data_dir}:ro",
        "-w", _ALE_WORKDIR,
        "-e", "HOME=/ale-home",
        "-e", "MPLBACKEND=Agg",
    ])
    for key, val in TELEMETRY_DISABLE_ENV:
        cmd.extend(["-e", f"{key}={val}"])
    cmd.extend([
        img or image(),
        _PYTHON, _RUNNER_SCRIPT, "--spec", spec_path,
    ])
    return cmd


def run_agents_last_exam(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run Agent's Last Exam (ALE v1.1) via local DooD orchestrator + terminus_2."""
    ok, reason = check_agents_last_exam_prerequisites()
    if not ok:
        raise infra_required("agents_last_exam", reason, DOCS_URL)

    swebench_common.require_task_network_blocked(
        "agents_last_exam", [image()], docs_url=DOCS_URL, hint=_build_hint())

    start = time.time()
    local_dir = data_dir()
    assert local_dir is not None
    tset = task_set()
    all_tasks = discover_tasks(local_dir, tset)
    limit = kwargs.get("limit")
    shard = parse_shard(kwargs.get("shard") or get_run_knob("shard"))
    selected = list(all_tasks)
    if shard:
        selected = shard_select(selected, shard[0], shard[1])
    if limit and limit < len(selected):
        selected = stratified_sample(selected, limit, seed="agents_last_exam")

    temperature, temperature_source = resolve_official_sampling(
        "agents_last_exam", ALE_SAMPLING, thinking=enable_thinking)
    budget = resolve_token_budget(
        "agents_last_exam", ALE_SAMPLING, thinking=enable_thinking,
        max_output_tokens=kwargs.get("max_output_tokens"))

    from . import swe_agentic
    max_tokens = swe_agentic.agent_max_tokens_from_run(kwargs.get("max_output_tokens"))
    body: Dict[str, Any] = {
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        "temperature": temperature,
    }
    body = swe_agentic.with_run_max_tokens(body, max_tokens)

    bind_host = gemini_relay.network_gateway("agents_last_exam", "bridge", docs_url=DOCS_URL)
    key = endpoint_api_key()
    timeouts = swe_agentic.agent_request_timeouts(max_tokens)
    workdir = swe_agentic.agent_output_dir("agents_last_exam")
    os.makedirs(workdir, exist_ok=True)

    try:
        relay = EndpointRelay(
            base_url, bind_host,
            key=key,
            body_fields=body,
            timeout_s=timeouts.relay_s,
            client_timeout_suspect_s=timeouts.suspect_s(),
            name="agents-last-exam-relay",
        ).start()
    except OSError as e:
        raise infra_required(
            "agents_last_exam",
            f"gbench's relay could not listen on {bind_host} ({type(e).__name__}: {e}).",
            DOCS_URL,
        ) from e

    spec_path = os.path.join(workdir, "spec.json")
    Path(spec_path).write_text(json.dumps({
        "task_ids": selected,
        "model_name": model_name,
        "relay_url": relay.url,
        "data_dir": local_dir,
        "output_dir": workdir,
        "workers": max(1, int(concurrency or 1)),
        "agent": "terminus_2",
        "temperature": temperature,
        "sandbox_image": sandbox_image(),
    }, indent=2), encoding="utf-8")

    import atexit

    from ...utils import process_groups as _pg

    container_name = f"gbench-ale-{uuid.uuid4().hex[:8]}"
    cmd = build_docker_command(
        spec_path, workdir, local_dir, container_name=container_name
    )
    before_sandboxes = _list_ale_sandbox_containers()
    sandbox_prefixes = _ale_sandbox_prefixes(selected)
    orch_log = os.path.join(workdir, "orchestrator.log")
    proc: Optional[subprocess.Popen] = None
    proc_rc: Optional[int] = None

    def _atexit_stop() -> None:
        _stop_ale_containers(
            container_name, proc, before_sandboxes, sandbox_prefixes
        )

    atexit.register(_atexit_stop)
    try:
        with open(orch_log, "w", encoding="utf-8") as log_fh:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            while True:
                if _pg.stop_requested() is not None:
                    _stop_ale_containers(
                        container_name,
                        proc,
                        before_sandboxes,
                        sandbox_prefixes,
                    )
                    raise RuntimeError(
                        "agents_last_exam stopped after stop request / "
                        "--suite-timeout"
                    )
                try:
                    proc_rc = proc.wait(timeout=_STOP_POLL_S)
                    break
                except subprocess.TimeoutExpired:
                    continue
    finally:
        atexit.unregister(_atexit_stop)
        _stop_ale_containers(
            container_name, proc, before_sandboxes, sandbox_prefixes
        )
        relay.stop()

    summary_path = Path(workdir) / "summary.json"
    records_by_id: Dict[str, Dict[str, Any]] = {}
    if summary_path.exists():
        try:
            records_by_id = dict(json.loads(summary_path.read_text(encoding="utf-8")).get("records") or {})
        except ValueError:
            pass

    # Upstream ALE graders log "missing evaluator reference paths:" (or "Missing reference files
    # during evaluation:") and still write eval_status="success", score=0.0 when run against the
    # public input-only dataset (without the gated agents-last-exam-data-archive reference/).
    # Never report a missing-reference task as a scored 0.0.
    ale_log_path = Path(workdir) / "ale_run.log"
    ale_log_text = ""
    if ale_log_path.is_file():
        try:
            ale_log_text = ale_log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            ale_log_text = ""
    if ale_log_text:
        for line in ale_log_text.splitlines():
            low = line.lower()
            if "missing evaluator reference paths" in low or "missing reference files during evaluation" in low:
                for tid in selected:
                    slug = tid.replace("/", "_")
                    if tid in line or slug in line or len(selected) == 1:
                        rec = dict(records_by_id.get(tid) or {})
                        rec["harness_error"] = (
                            "missing_reference_data: hidden reference/ files absent "
                            "(requires gated agents-last-exam/agents-last-exam-data-archive)"
                        )
                        records_by_id[tid] = rec

    agg = aggregate_records(selected, records_by_id)
    if agg.get("status") != "success" and agg.get("error") and ale_log_text:
        from .base import redact_text
        tail_lines = [ln.strip() for ln in ale_log_text.splitlines() if ln.strip()][-3:]
        if tail_lines:
            agg["error"] = f"{agg['error']} (ale_run.log tail: {redact_text(' | '.join(tail_lines))[:400]})"
    plan = eval_limit_plan("agents_last_exam", limit, len(selected), attempts=1, unit="tasks")

    noncanon: List[str] = []
    if tset != "v1.1":
        noncanon.append(f"{TASK_SET_ENV}={tset} (full v1.1 has {FULL_TASK_COUNT} tasks)")
    if len(all_tasks) < FULL_TASK_COUNT:
        noncanon.append(f"{len(all_tasks)} tasks found in {DATA_DIR_ENV} (full v1.1 has {FULL_TASK_COUNT})")
    if limit:
        noncanon.append(f"subset run (--eval-limit {limit})")
    if shard:
        noncanon.append(f"shard {shard[0]}/{shard[1]}")
    if agg["status"] != "success":
        noncanon.append(f"status={agg['status']}")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "agents_last_exam",
        "model_name": model_name,
        "thinking": enable_thinking,
        "mode": "agentic",
        "scoring_mode": "execution",
        "temperature": temperature,
        "temperature_source": temperature_source,
        "official_sampling": {
            **ALE_SAMPLING.record(temperature, temperature_source),
            **budget.record(),
        },
        "max_output_tokens_per_turn": max_tokens,
        "max_output_tokens_note": budget.note,
        "dataset": f"{HARNESS_REPO}@{HARNESS_COMMIT} ({tset})",
        "harness": {
            "repo": f"{HARNESS_REPO}@{HARNESS_COMMIT}",
            "image": image(),
            "agent": "terminus_2",
            "task_set": tset,
            "data_dir": local_dir,
            "returncode": proc_rc,
        },
        "relay": relay.record(),
        "agent_output_dir": workdir,
        "eval_limit_plan": plan,
        "leaderboard_comparable": not noncanon,
        "duration_s": round(time.time() - start, 2),
        **agg,
    }
    if shard:
        result["shard"] = f"{shard[0]}/{shard[1]}"
    if noncanon:
        result["leaderboard_comparable_reason"] = "; ".join(noncanon)
    return result


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge sharded `agents_last_exam` runs (`gbench --merge`)."""
    if not results:
        return {}
    base_res = dict(results[0])
    seen_ids: List[str] = []
    records_by_id: Dict[str, Dict[str, Any]] = {}
    for res in results:
        for tr in res.get("sample_traces") or []:
            tid = str(tr.get("task_id") or tr.get("sample_idx"))
            if tid in records_by_id:
                continue
            seen_ids.append(tid)
            if tr.get("health") == "harness_error":
                records_by_id[tid] = {"harness_error": tr.get("error") or "harness_error"}
            else:
                records_by_id[tid] = {
                    "score": tr.get("score", 1.0 if tr.get("correct") else 0.0),
                    "passed": bool(tr.get("correct")),
                    "domain": tr.get("domain", "general"),
                }
    merged = aggregate_records(seen_ids, records_by_id)
    base_res.update(merged)
    base_res.pop("shard", None)
    base_res["merged_shards"] = len(results)
    base_res["leaderboard_comparable"] = (
        len(seen_ids) >= FULL_TASK_COUNT and merged.get("status") == "success"
    )
    if not base_res["leaderboard_comparable"]:
        base_res["leaderboard_comparable_reason"] = (
            f"merged {len(seen_ids)} of {FULL_TASK_COUNT} tasks (status={merged.get('status')})"
        )
    return base_res
