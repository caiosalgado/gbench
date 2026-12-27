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

"""ProgramBench (Meta) evaluation suite via local DooD orchestrator + mini-swe-agent.

ProgramBench (`facebookresearch/ProgramBench` @ `895f65916bc5ba34a915d36da321fde0301125ad`,
v1.2.5; tests dataset `programbench/ProgramBench-Tests` @
`5954a1957b5e0d770ec2c5523506abd212806315`, 200 instances; agent `SWE-agent/mini-swe-agent` @
`04d809ceab9df28f9adaed044884180159172930`) evaluates end-to-end agentic programming on
cleanroom `linux/amd64` Docker images (`task_cleanroom_v6` + `task_v6`) with deterministic
unit-test verification via `programbench eval` (resolved rate + mean test-pass rate; no LLM
judge).

Architecture:

* Runs inside the local image `gbench-programbench:895f6591` (built from
  `gbench/docker/programbench.Dockerfile`, Docker-out-of-Docker via `/var/run/docker.sock`).
* Task containers run with `--network none`; the orchestrator reaches the served model ONLY
  through gbench's host-side `swebench_common.EndpointRelay` on Docker's default bridge gateway
  using placeholder `OPENAI_API_KEY=EMPTY` (no real credential ever enters a container).
* Registered in `NAMED_ONLY_SUITES` (omitted from `--evals all`; run explicitly via
  `--evals programbench`). Fails closed (`infra_required`) when Docker, the socket, or the
  pinned local image is missing.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_PROGRAMBENCH_TEMPERATURE`), with `--max-output-tokens`
applied via `mini-swe-agent`'s `model_kwargs`. No LLM judge (100% deterministic unit tests).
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
from .swebench_common import EndpointRelay, docker_socket_exists, infra_required

logger = logging.getLogger(__name__)

DOCS_URL = "docs/evals/programbench.md"
HARNESS_REPO = "facebookresearch/ProgramBench"
HARNESS_COMMIT = "895f65916bc5ba34a915d36da321fde0301125ad"
TESTS_DATASET = "programbench/ProgramBench-Tests"
TESTS_DATASET_REF = "5954a1957b5e0d770ec2c5523506abd212806315"
MINI_SWE_AGENT_REPO = "SWE-agent/mini-swe-agent"
MINI_SWE_AGENT_COMMIT = "04d809ceab9df28f9adaed044884180159172930"

FULL_TASK_COUNT = 200
_IMAGE_DEFAULT = "gbench-programbench:895f6591"
_DOCKER_SOCKET = "/var/run/docker.sock"
_PYTHON = "/opt/programbench/.venv/bin/python"
_RUNNER_SCRIPT = "/opt/gbench/programbench_run.py"

IMAGE_ENV = "GBENCH_PROGRAMBENCH_IMAGE"
STEP_LIMIT_ENV = "GBENCH_PROGRAMBENCH_STEP_LIMIT"
EVAL_TIMEOUT_ENV = "GBENCH_PROGRAMBENCH_EVAL_TIMEOUT"

DEFAULT_STEP_LIMIT = 250
DEFAULT_EVAL_TIMEOUT = 1800

PROGRAMBENCH_SAMPLING = OfficialSampling(
    reference=(f"{HARNESS_REPO}@{HARNESS_COMMIT} + {MINI_SWE_AGENT_REPO}@{MINI_SWE_AGENT_COMMIT} "
               "(mini-extra programbench, temperature=0.0 default, no max_tokens)"),
    temperature=0.0,
    send_max_tokens=False,
)


def image() -> str:
    """Local Docker image name for ProgramBench."""
    return (os.environ.get(IMAGE_ENV) or "").strip() or _IMAGE_DEFAULT


def _build_hint() -> str:
    return (f"Build it LOCALLY (gbench never pulls it):\n"
            f"  docker build -t {image()} -f gbench/docker/programbench.Dockerfile gbench/docker\n"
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


def check_programbench_prerequisites() -> Tuple[bool, str]:
    """Docker CLI, reachable daemon, socket, and pinned local gbench-programbench image."""
    if not shutil.which("docker"):
        return False, f"Docker CLI is not found on PATH (see {DOCS_URL})."
    try:
        if subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode != 0:
            return False, f"Docker daemon is not reachable (see {DOCS_URL})."
    except Exception as e:
        return False, f"Cannot connect to Docker daemon: {e} (see {DOCS_URL})."
    if not docker_socket_exists(_DOCKER_SOCKET):
        return False, (f"{_DOCKER_SOCKET} does not exist; ProgramBench starts per-task "
                       f"Docker containers through it (see {DOCS_URL}).")
    img = image()
    found, labels = _image_labels(img)
    if not found:
        return False, f"ProgramBench image {img!r} is not built. {_build_hint()}"
    if labels.get("org.gbench.programbench_commit") != HARNESS_COMMIT:
        return False, (f"Image {img!r} carries {HARNESS_REPO} "
                       f"{labels.get('org.gbench.programbench_commit')!r}, not {HARNESS_COMMIT}; "
                       f"rebuild it. {_build_hint()}")
    if labels.get("org.gbench.programbench_mini_swe_agent") != MINI_SWE_AGENT_COMMIT:
        return False, (f"Image {img!r} carries {MINI_SWE_AGENT_REPO} "
                       f"{labels.get('org.gbench.programbench_mini_swe_agent')!r}, not "
                       f"{MINI_SWE_AGENT_COMMIT}; rebuild it. {_build_hint()}")
    return True, ""


#: Model-attributable error_code values from upstream `programbench.eval.eval` (scored 0%, not harness error).
_MODEL_ERROR_CODES = frozenset({"compile_failed", "copy_executable_failed"})
#: Clean / model-attributable mini-swe-agent exit statuses (anything else is an agent/endpoint harness error).
_CLEAN_AGENT_EXIT_STATUSES = frozenset({
    "Submitted",
    "LimitsExceeded",
    "TimeExceeded",
    "RepeatedFormatError",
    "ContextWindowExceededError",
})


def load_instance_ids() -> List[str]:
    """Load the 200 pinned ProgramBench instance IDs from `programbench/ProgramBench-Tests`.

    `programbench/ProgramBench-Tests` stores per-instance `<instance_id>/tests/*.tar.gz` archives
    rather than Parquet/WebDataset shards, so enumerate task directories via `HfApi.list_repo_files`.
    """
    try:
        from huggingface_hub import HfApi
        files = HfApi().list_repo_files(
            TESTS_DATASET, repo_type="dataset", revision=TESTS_DATASET_REF
        )
    except Exception as e:
        raise infra_required(
            "programbench",
            f"Could not list {TESTS_DATASET}@{TESTS_DATASET_REF} from HuggingFace "
            f"({type(e).__name__}: {e}).",
            DOCS_URL,
        ) from e
    ids = sorted({f.split("/", 1)[0] for f in files if "/tests/" in f})
    if not ids:
        raise infra_required(
            "programbench",
            f"{TESTS_DATASET}@{TESTS_DATASET_REF} returned no ProgramBench task directories.",
            DOCS_URL,
        )
    return ids


def parse_eval_record(instance_id: str, raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Parse one ProgramBench evaluation record (InstanceEvalSummary, raw EvaluationResult, or synthetic)."""
    def _err(code: str) -> Dict[str, Any]:
        return {
            "instance_id": instance_id,
            "resolved": False,
            "tests_passed": 0,
            "tests_total": 0,
            "test_pass_rate": None,
            "harness_error": code,
        }

    if not isinstance(raw, dict):
        return _err("missing_eval_report")
    if raw.get("harness_error") or raw.get("infra_error"):
        return _err(str(raw.get("harness_error") or raw.get("infra_error")))

    agent_exit = raw.get("agent_exit_status")
    if agent_exit and str(agent_exit) not in _CLEAN_AGENT_EXIT_STATUSES:
        return _err(f"agent_error:{agent_exit}")

    error_code = raw.get("error_code")
    if error_code:
        code_str = str(error_code)
        if code_str in _MODEL_ERROR_CODES:
            total_i = int(raw.get("n_tests") or raw.get("tests_total") or 0)
            return {
                "instance_id": instance_id,
                "resolved": False,
                "tests_passed": 0,
                "tests_total": total_i,
                "test_pass_rate": 0.0,
                "harness_error": None,
            }
        return _err(code_str)

    branch_errors = raw.get("test_branch_errors")
    if isinstance(branch_errors, dict) and any(branch_errors.values()):
        return _err("test_branch_errors")
    if int(raw.get("n_system_errors") or 0) > 0:
        return _err("system_error")

    # Schema 1: Upstream filtered InstanceEvalSummary (`n_resolved`, `n_tests`, `score`).
    if "n_resolved" in raw or "n_tests" in raw:
        passed_i = int(raw.get("n_resolved") or 0)
        total_i = int(raw.get("n_tests") or 0)
        if total_i <= 0:
            return _err("empty_test_suite")
        resolved = passed_i == total_i
        raw_score = raw.get("score")
        rate = (
            round(float(raw_score) * 100.0, 2)
            if isinstance(raw_score, (int, float))
            else round(passed_i / total_i * 100.0, 2)
        )
        return {
            "instance_id": instance_id,
            "resolved": resolved,
            "tests_passed": passed_i,
            "tests_total": total_i,
            "test_pass_rate": rate,
            "harness_error": None,
        }

    # Schema 2: Raw upstream EvaluationResult (`test_results`: list[{name, branch, status, extra}]).
    if isinstance(raw.get("test_results"), list):
        test_results = raw["test_results"]
        if any(isinstance(tr, dict) and tr.get("status") == "system_error" for tr in test_results):
            return _err("system_error")
        total_i = len(test_results)
        if total_i <= 0:
            return _err("empty_test_suite")
        passed_i = sum(
            1 for tr in test_results if isinstance(tr, dict) and tr.get("status") == "passed"
        )
        resolved = passed_i == total_i
        rate = round(passed_i / total_i * 100.0, 2)
        return {
            "instance_id": instance_id,
            "resolved": resolved,
            "tests_passed": passed_i,
            "tests_total": total_i,
            "test_pass_rate": rate,
            "harness_error": None,
        }

    # Schema 3: Legacy synthetic dicts (`tests_passed`/`tests_total` or `passed_tests`/`failed_tests`).
    passed = raw.get("tests_passed")
    total = raw.get("tests_total")
    if passed is None and isinstance(raw.get("passed_tests"), list):
        passed = len(raw["passed_tests"])
    if total is None and isinstance(raw.get("passed_tests"), list) and isinstance(raw.get("failed_tests"), list):
        total = len(raw["passed_tests"]) + len(raw["failed_tests"])
    passed_i = int(passed or 0)
    total_i = int(total or 0)
    if "resolved" in raw:
        resolved = bool(raw["resolved"])
    else:
        resolved = total_i > 0 and passed_i == total_i
    rate = round(passed_i / total_i * 100.0, 2) if total_i > 0 else (100.0 if resolved else 0.0)
    return {
        "instance_id": instance_id,
        "resolved": resolved,
        "tests_passed": passed_i,
        "tests_total": total_i,
        "test_pass_rate": rate,
        "harness_error": None,
    }


def aggregate_records(
    instance_ids: Sequence[str],
    records_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-instance ProgramBench records into gbench result metrics."""
    traces: List[Dict[str, Any]] = []
    harness_errors: Dict[str, int] = {}
    scored = 0
    resolved_count = 0
    rates: List[float] = []

    for idx, inst_id in enumerate(instance_ids):
        parsed = parse_eval_record(inst_id, records_by_id.get(inst_id))
        err = parsed.get("harness_error")
        if err:
            harness_errors[err] = harness_errors.get(err, 0) + 1
            traces.append({
                "sample_idx": idx,
                "source_sample_idx": idx,
                "instance_id": inst_id,
                "correct": False,
                "health": "harness_error",
                "error": err,
                "test_pass_rate": None,
            })
            continue
        scored += 1
        ok = bool(parsed["resolved"])
        if ok:
            resolved_count += 1
        if isinstance(parsed.get("test_pass_rate"), (int, float)):
            rates.append(float(parsed["test_pass_rate"]))
        traces.append({
            "sample_idx": idx,
            "source_sample_idx": idx,
            "instance_id": inst_id,
            "correct": ok,
            "health": "ok",
            "tests_passed": parsed["tests_passed"],
            "tests_total": parsed["tests_total"],
            "test_pass_rate": parsed["test_pass_rate"],
        })

    accuracy = round(resolved_count / scored * 100.0, 2) if scored else None
    mean_test_pass = round(sum(rates) / len(rates), 2) if rates else None
    status = "success"
    if scored == 0:
        status = "error"
    elif harness_errors:
        status = "completed_with_errors"

    out: Dict[str, Any] = {
        "total_questions": len(instance_ids),
        "scored_tasks": scored,
        "effective_n": scored,
        "correct_answers": resolved_count,
        "accuracy": accuracy,
        "metric": "resolved_rate",
        "mean_test_pass_rate": mean_test_pass,
        "headline_metrics": {
            "resolved_rate": accuracy,
            "mean_test_pass_rate": mean_test_pass,
        },
        "headline_metrics_note": (
            "resolved_rate (%) = instances passing all unit tests / scored instances; "
            "mean_test_pass_rate (%) = mean per-instance unit-test pass fraction"
        ),
        "category_accuracy": {
            "programbench": {
                "correct": resolved_count,
                "total": scored,
                "accuracy": accuracy,
            }
        },
        "sample_traces": traces,
        "status": status,
    }
    if harness_errors:
        out["harness_errors"] = dict(sorted(harness_errors.items()))
    if accuracy is None:
        out["error"] = "no ProgramBench instance produced an evaluation verdict"
        out["accuracy_withheld_reason"] = out["error"]
    return out


def build_docker_command(
    spec_path: str,
    workdir: str,
    img: Optional[str] = None,
    container_name: Optional[str] = None,
) -> List[str]:
    """Construct the `docker run` command for the ProgramBench DooD orchestrator."""
    cname = container_name or f"gbench-programbench-{uuid.uuid4().hex[:8]}"
    return [
        "docker", "run", "--rm",
        "--name", cname,
        "--network", "bridge",
        "-v", f"{_DOCKER_SOCKET}:{_DOCKER_SOCKET}",
        "-v", f"{workdir}:{workdir}",
        "-w", workdir,
        img or image(),
        _PYTHON, _RUNNER_SCRIPT, "--spec", spec_path,
    ]


def run_programbench(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run Meta ProgramBench (200 tasks) via local DooD orchestrator + mini-swe-agent."""
    ok, reason = check_programbench_prerequisites()
    if not ok:
        raise infra_required("programbench", reason, DOCS_URL)

    swebench_common.require_task_network_blocked(
        "programbench", [image()], docs_url=DOCS_URL, hint=_build_hint())

    start = time.time()
    all_ids = load_instance_ids()
    limit = kwargs.get("limit")
    shard = parse_shard(kwargs.get("shard") or get_run_knob("shard"))
    selected_ids = list(all_ids)
    if shard:
        selected_ids = shard_select(selected_ids, shard[0], shard[1])
    if limit and limit < len(selected_ids):
        selected_ids = stratified_sample(selected_ids, limit, seed="programbench")

    temperature, temperature_source = resolve_official_sampling(
        "programbench", PROGRAMBENCH_SAMPLING, thinking=enable_thinking)
    budget = resolve_token_budget(
        "programbench", PROGRAMBENCH_SAMPLING, thinking=enable_thinking,
        max_output_tokens=kwargs.get("max_output_tokens"))

    from . import swe_agentic
    max_tokens = swe_agentic.agent_max_tokens_from_run(kwargs.get("max_output_tokens"))
    body: Dict[str, Any] = {
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        "temperature": temperature,
    }
    body = swe_agentic.with_run_max_tokens(body, max_tokens)

    bind_host = gemini_relay.network_gateway("programbench", "bridge", docs_url=DOCS_URL)
    key = endpoint_api_key()
    timeouts = swe_agentic.agent_request_timeouts(max_tokens)
    workdir = swe_agentic.agent_output_dir("programbench")
    os.makedirs(workdir, exist_ok=True)

    step_limit = int(os.environ.get(STEP_LIMIT_ENV) or DEFAULT_STEP_LIMIT)
    eval_timeout = int(os.environ.get(EVAL_TIMEOUT_ENV) or DEFAULT_EVAL_TIMEOUT)

    try:
        relay = EndpointRelay(
            base_url, bind_host,
            key=key,
            body_fields=body,
            timeout_s=timeouts.relay_s,
            client_timeout_suspect_s=timeouts.suspect_s(),
            name="programbench-relay",
        ).start()
    except OSError as e:
        raise infra_required(
            "programbench",
            f"gbench's relay could not listen on {bind_host} ({type(e).__name__}: {e}).",
            DOCS_URL,
        ) from e

    spec_path = os.path.join(workdir, "spec.json")
    spec_payload = {
        "instance_ids": selected_ids,
        "model_name": model_name,
        "relay_url": relay.url,
        "output_dir": workdir,
        "workers": max(1, int(concurrency or 1)),
        "step_limit": step_limit,
        "cost_limit": 0.0,
        "temperature": temperature,
        "enable_thinking": bool(enable_thinking),
        "max_output_tokens": max_tokens,
        "client_kwargs": swe_agentic.litellm_client_kwargs(timeouts),
        "tests_dataset": TESTS_DATASET,
        "tests_ref": TESTS_DATASET_REF,
        "eval_timeout": eval_timeout,
        "task_network": "none",
    }
    Path(spec_path).write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

    cmd = build_docker_command(spec_path, workdir)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        relay.stop()

    summary_path = Path(workdir) / "summary.json"
    records_by_id: Dict[str, Dict[str, Any]] = {}
    if summary_path.exists():
        try:
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            records_by_id = dict(summary_data.get("records") or {})
        except ValueError:
            pass

    agg = aggregate_records(selected_ids, records_by_id)
    plan = eval_limit_plan("programbench", limit, len(selected_ids), attempts=1, unit="instances")

    noncanon: List[str] = []
    if limit:
        noncanon.append(f"subset run (--eval-limit {limit}: {len(selected_ids)} of {len(all_ids)})")
    if shard:
        noncanon.append(f"shard {shard[0]}/{shard[1]} of the task set")
    if temperature != PROGRAMBENCH_SAMPLING.temperature:
        noncanon.append(f"temperature={temperature} (official default is {PROGRAMBENCH_SAMPLING.temperature})")
    if step_limit != DEFAULT_STEP_LIMIT:
        noncanon.append(f"{STEP_LIMIT_ENV}={step_limit} (default {DEFAULT_STEP_LIMIT})")
    if agg["status"] != "success":
        noncanon.append(f"status={agg['status']}")

    result: Dict[str, Any] = {
        "benchmark_type": "eval",
        "eval_name": "programbench",
        "model_name": model_name,
        "thinking": enable_thinking,
        "mode": "agentic",
        "scoring_mode": "execution",
        "temperature": temperature,
        "temperature_source": temperature_source,
        "official_sampling": {
            **PROGRAMBENCH_SAMPLING.record(temperature, temperature_source),
            **budget.record(),
        },
        "max_output_tokens_per_turn": max_tokens,
        "max_output_tokens_note": budget.note,
        "dataset": f"{TESTS_DATASET}@{TESTS_DATASET_REF}",
        "harness": {
            "repo": f"{HARNESS_REPO}@{HARNESS_COMMIT}",
            "agent": f"{MINI_SWE_AGENT_REPO}@{MINI_SWE_AGENT_COMMIT}",
            "image": image(),
            "task_network": "none",
            "step_limit": step_limit,
            "eval_timeout": eval_timeout,
            "returncode": proc.returncode,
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
    """Merge sharded `programbench` runs (`gbench --merge`)."""
    if not results:
        return {}
    base_res = dict(results[0])
    seen_ids: List[str] = []
    records_by_id: Dict[str, Dict[str, Any]] = {}
    for res in results:
        for tr in res.get("sample_traces") or []:
            inst_id = str(tr.get("instance_id") or tr.get("sample_idx"))
            if inst_id in records_by_id:
                continue
            seen_ids.append(inst_id)
            if tr.get("health") == "harness_error":
                records_by_id[inst_id] = {"harness_error": tr.get("error") or "harness_error"}
            else:
                records_by_id[inst_id] = {
                    "resolved": bool(tr.get("correct")),
                    "tests_passed": tr.get("tests_passed", 0),
                    "tests_total": tr.get("tests_total", 0),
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
            f"merged {len(seen_ids)} of {FULL_TASK_COUNT} instances (status={merged.get('status')})"
        )
    return base_res
