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

"""Dynamic catalog discovery, CLI argv builder, validation, and dry-run."""

from __future__ import annotations

import asyncio
import getpass
import json
import os
import re
import signal
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import gbench
from gbench.cli import (
    VISION_SOFT_TOKEN_SUITES as _VISION_SOFT_TOKEN_SUITES,
)
from gbench.cli import (
    _expand_selected_suites,
    _flag_range_errors,
    _golden_tasks_send_tools,
    _split_golden_tasks,
    create_parser,
)
from gbench.core import config as gbench_config
from gbench.core.config import (
    CAMPAIGN_SLOS,
    DEFAULT_GEMMACLAW_COMMIT,
    parallel_layout,
)
from gbench.runners.eval_suites import (
    SANDBOXED_SUITES,
    SUITES,
    resolve_suite_name,
    suite_requires_image,
    suite_requires_tool_calling,
)
from gbench.runners.eval_suites.base import (
    DEFAULT_MIN_OUTPUT_TOKENS,
    GEMINI_CASCADE,
    THINKING_MIN_OUTPUT_TOKENS,
)
from gbench.runners.eval_suites.canonical_sync import canonical_sync_for
from gbench.runners.eval_suites.licenses import suite_license_info
from gbench.runners.eval_suites.sampling import parse_shard
from gbench.runners.evals import (
    BUILTIN_PILLARS,
    EVAL_META_TARGETS,
    NAMED_ONLY_SUITES,
    builtin_all_suites,
    builtin_audio_suites,
    builtin_pt_suites,
    builtin_safety_suites,
    eval_category_names,
)
from gbench.utils import calibrate as gbench_calibrate
from gbench.utils.calibrate import PER_TASK_NETWORK_SUITES
from gbench.web.schemas import JobSpec
from gbench.web.security import redact_log_line

_N_SHOT_SUITES = frozenset({
    "mmlu", "mmlu_pro", "gsm8k", "gsm8k_base", "hellaswag", "arc_challenge",
    "arc_easy", "winogrande", "piqa", "boolq", "triviaqa", "nq_open", "bbh",
    "all", "pt",
})


def _golden_tasks_catalog() -> List[Dict[str, Any]]:
    """Discover Golden Set tasks dynamically from gbench/golden_dataset."""
    dataset_dir = Path(gbench.__file__).parent / "golden_dataset"
    tasks: List[Dict[str, Any]] = []
    if not dataset_dir.is_dir():
        return tasks
    for fp in sorted(dataset_dir.glob("*.json")):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        conv = (
            data.get("conversation")
            if isinstance(data.get("conversation"), dict)
            else {}
        )
        messages = (
            conv.get("messages")
            if isinstance(conv.get("messages"), list)
            else []
        )
        tools = (
            data.get("tools") if isinstance(data.get("tools"), list) else []
        )
        sends_tools = '"tools"' in json.dumps(data)
        tasks.append(
            {
                "id": str(data.get("id", fp.stem)),
                "title": str(data.get("title", data.get("name", fp.stem))),
                "track": str(data.get("track", "capability")),
                "category": str(data.get("category", "uncategorized")),
                "description": str(
                    meta.get(
                        "description",
                        data.get("description", data.get("title", "")),
                    )
                ),
                "version": (
                    str(meta["version"])
                    if meta.get("version") is not None
                    else None
                ),
                "messages": messages,
                "tools": tools,
                "sends_tools": sends_tools,
            }
        )
    return tasks


def discover_catalog() -> Dict[str, Any]:
    """Build complete dynamic catalog from gbench internals."""
    categories_map = eval_category_names()
    pillars: List[Dict[str, Any]] = []
    suites: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for idx, (title, suite_names) in enumerate(BUILTIN_PILLARS, start=1):
        clean_title = re.sub(r"^\d+\.\s*", "", title).strip()
        pillars.append(
            {
                "id": f"pillar_{idx}",
                "title": title,
                "label": clean_title,
                "suites": list(suite_names),
            }
        )
        for name in suite_names:
            if name in seen:
                continue
            seen.add(name)
            cs = canonical_sync_for(name)
            lic = suite_license_info(name)
            suites.append(
                {
                    "name": name,
                    "pillar": clean_title,
                    "pillar_title": title,
                    "named_only": name in NAMED_ONLY_SUITES,
                    "tool_calling": suite_requires_tool_calling(name),
                    "requires_image": suite_requires_image(name),
                    "sandboxed": name in SANDBOXED_SUITES,
                    "per_task_network": name in PER_TASK_NETWORK_SUITES,
                    "categories": sorted(categories_map.get(name, set())),
                    "canonical_sync": cs,
                    "license_id": lic.license_id,
                    "license_tier": lic.license_tier,
                    "gated": lic.gated,
                }
            )

    all_builtin = builtin_all_suites()
    audio_builtin = builtin_audio_suites()
    pt_builtin = builtin_pt_suites()
    safety_builtin = builtin_safety_suites()
    return {
        "pillars": pillars,
        "suites": suites,
        "builtin_all_count": len(all_builtin),
        "audio_suites": audio_builtin,
        "pt_suites": pt_builtin,
        "safety_suites": safety_builtin,
        "total_suites_count": len(suites),
        "named_only_suites": list(NAMED_ONLY_SUITES),
        "campaigns": CAMPAIGN_SLOS,
        "eval_categories": {
            k: sorted(v) for k, v in categories_map.items()
        },
        "golden_tasks": _golden_tasks_catalog(),
        "default_gemmaclaw_commit": DEFAULT_GEMMACLAW_COMMIT,
        "default_max_output_tokens": {
            "no_thinking": DEFAULT_MIN_OUTPUT_TOKENS,
            "thinking": THINKING_MIN_OUTPUT_TOKENS,
        },
        "judge_cascade": list(GEMINI_CASCADE),
        "presets": ["quick", "default"],
        "datasets": ["random", "custom", "hf"],
        "stress_certify_modes": ["auto", "always", "off"],
    }


def _detect_gpu_names() -> List[str]:
    """Query GPU product names via nvidia-smi, or return [] if unavailable."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _safe_username() -> str:
    try:
        user = getpass.getuser()
        if user:
            return user
    except Exception:  # noqa: BLE001
        pass
    return os.environ.get("USER") or "unknown"


def _safe_hostname() -> str:
    try:
        host = socket.gethostname()
        if host:
            return host
    except OSError:
        pass
    return "unknown"


def hardware_snapshot(
    models: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Inspect local hardware and GPU inventory via gbench.utils.calibrate."""
    hw = gbench_calibrate.detect_hardware()
    inv = gbench_config.gpu_inventory()
    rec = gbench_calibrate.recommend(hw, models=models)
    gpu_names = _detect_gpu_names() if inv is not None else []
    gpu_model = gpu_names[0] if gpu_names else None
    gpus_list: List[Dict[str, Any]] = []
    if inv is not None:
        for gpu in inv:
            gpu_name = (
                gpu_names[gpu.index]
                if 0 <= gpu.index < len(gpu_names)
                else None
            )
            gpus_list.append(
                {
                    "index": gpu.index,
                    "uuid": gpu.uuid,
                    "gpu_name": gpu_name,
                    "total_gb": round(gpu.total_gb, 2),
                    "free_gb": round(gpu.free_gb, 2),
                    "pids": list(gpu.pids),
                    "idle": gpu.idle,
                }
            )
    return {
        **hw,
        "username": _safe_username(),
        "hostname": _safe_hostname(),
        "gpu_model": gpu_model,
        "gpu_inventory": gpus_list,
        "nvidia_smi_available": inv is not None,
        "recommended": rec,
    }


def build_argv(
    spec: JobSpec, results_dir_override: Optional[str] = None
) -> List[str]:
    """Convert a validated JobSpec into an argument vector for gbench.cli."""
    argv: List[str] = []

    if spec.tokenizer_trust_remote_code:
        raise ValueError(
            "--tokenizer-trust-remote-code is disallowed in the Web UI"
        )

    if spec.models:
        argv.extend(["--models", *spec.models])

    if spec.remote_endpoint:
        argv.append(f"--remote-endpoint={spec.remote_endpoint}")
        if spec.tokenizer:
            argv.append(f"--tokenizer={spec.tokenizer}")
        if spec.served_model_id:
            argv.append(f"--served-model-id={spec.served_model_id}")
    else:
        if spec.num_gpus is not None:
            argv.append(f"--num-gpus={spec.num_gpus}")
        if spec.tensor_parallel is not None:
            argv.append(f"--tensor-parallel={spec.tensor_parallel}")
        if spec.gpus:
            argv.append(f"--gpus={','.join(spec.gpus)}")
        if spec.max_model_len is not None:
            argv.append(f"--max-model-len={spec.max_model_len}")
        if spec.gpu_memory_utilization is not None:
            argv.append(
                f"--gpu-memory-utilization={spec.gpu_memory_utilization}"
            )
        if spec.tool_call_parser:
            argv.append(f"--tool-call-parser={spec.tool_call_parser}")
        if spec.reasoning_parser:
            argv.append(f"--reasoning-parser={spec.reasoning_parser}")
        if spec.vllm_serve_args:
            argv.append(f"--vllm-serve-args={spec.vllm_serve_args}")
        if spec.min_free_gb is not None:
            argv.append(f"--min-free-gb={spec.min_free_gb}")

    if spec.mm_probe_timeout is not None:
        argv.append(f"--mm-probe-timeout={spec.mm_probe_timeout}")
    if spec.timeout is not None:
        argv.append(f"--timeout={spec.timeout}")

    if results_dir_override:
        argv.append(f"--results-dir={results_dir_override}")
    if spec.tags:
        argv.extend(["--tags", *spec.tags])
    if spec.skip_existing:
        argv.append("--skip-existing")

    if spec.mode == "performance":
        argv.append(f"--preset={spec.preset}")
        if spec.campaigns:
            argv.extend(["--campaign", *spec.campaigns])
        if spec.personal:
            argv.append("--personal")
        if spec.text_only:
            argv.append("--text-only")
        if spec.multimodal_only:
            argv.append("--multimodal-only")
        if spec.serving_only:
            argv.append("--serving-only")
        if spec.throughput_only:
            argv.append("--throughput-only")
        if spec.eval_thinking:
            argv.append("--eval-thinking")
        if spec.batch_sizes:
            argv.extend(["--batch-sizes", *(str(x) for x in spec.batch_sizes)])
        if spec.input_lengths:
            argv.extend(
                ["--input-lengths", *(str(x) for x in spec.input_lengths)]
            )
        if spec.output_lengths:
            argv.extend(
                ["--output-lengths", *(str(x) for x in spec.output_lengths)]
            )
        if spec.num_iterations is not None:
            argv.append(f"--num-iterations={spec.num_iterations}")
        if spec.warmup_iterations is not None:
            argv.append(f"--warmup-iterations={spec.warmup_iterations}")
        if spec.max_cv_percent is not None:
            argv.append(f"--max-cv-percent={spec.max_cv_percent}")
        if spec.dataset:
            argv.append(f"--dataset={spec.dataset}")
        if spec.dataset_path:
            argv.append(f"--dataset-path={spec.dataset_path}")
        if spec.stress_test:
            argv.append("--stress-test")
        if spec.no_stress_test:
            argv.append("--no-stress-test")
        if spec.stress_threshold is not None:
            argv.append(f"--stress-threshold={spec.stress_threshold}")
        if spec.itl_slo_ms is not None:
            argv.append(f"--itl-slo-ms={spec.itl_slo_ms}")
        if spec.stress_reps is not None:
            argv.append(f"--stress-reps={spec.stress_reps}")
        if spec.stress_client_procs is not None:
            argv.append(f"--stress-client-procs={spec.stress_client_procs}")
        if spec.stress_max_qps is not None:
            argv.append(f"--stress-max-qps={spec.stress_max_qps}")
        if spec.stress_max_prompts is not None:
            argv.append(f"--stress-max-prompts={spec.stress_max_prompts}")
        if spec.stress_min_samples is not None:
            argv.append(f"--stress-min-samples={spec.stress_min_samples}")
        if spec.stress_certify:
            argv.append(f"--stress-certify={spec.stress_certify}")
        if spec.stress_certify_budget is not None:
            argv.append(
                f"--stress-certify-budget={spec.stress_certify_budget}"
            )

    elif spec.mode == "evals":
        if spec.evals:
            argv.extend(["--evals", *spec.evals])
        if spec.evals_only or not (
            spec.campaigns or spec.input_lengths or spec.output_lengths
        ):
            argv.append("--evals-only")
        if spec.max_output_tokens is not None:
            argv.append(f"--max-output-tokens={spec.max_output_tokens}")
        if spec.eval_limit is not None:
            argv.append(f"--eval-limit={spec.eval_limit}")
        if spec.eval_concurrency is not None:
            argv.append(f"--eval-concurrency={spec.eval_concurrency}")
        if spec.sandboxes is not None:
            argv.append(f"--sandboxes={spec.sandboxes}")
        if spec.parallel_suites is not None:
            argv.append(f"--parallel-suites={spec.parallel_suites}")
        if spec.eval_thinking:
            argv.append("--eval-thinking")
        if spec.temperature is not None:
            argv.append(f"--temperature={spec.temperature}")
        if spec.eval_n_shot is not None:
            argv.append(f"--eval-n-shot={spec.eval_n_shot}")
        if spec.eval_categories:
            argv.append(f"--eval-categories={spec.eval_categories}")
        if spec.attempt_count is not None:
            argv.append(f"--attempt-count={spec.attempt_count}")
        if spec.suite_timeout is not None:
            argv.append(f"--suite-timeout={spec.suite_timeout}")
        if spec.eval_max_soft_tokens is not None:
            argv.append(f"--eval-max-soft-tokens={spec.eval_max_soft_tokens}")
        if spec.shard:
            argv.append(f"--shard={spec.shard}")
        if spec.preflight:
            argv.append("--preflight")
        if spec.smoke:
            argv.append("--smoke")
        if spec.exclude_nc:
            argv.append("--exclude-nc")
        if spec.exclude_gated:
            argv.append("--exclude-gated")
        if spec.exclude_undeclared:
            argv.append("--exclude-undeclared")

    elif spec.mode == "golden":
        argv.append("--golden-only")
        if spec.golden_track and spec.golden_track != "all":
            argv.append(f"--golden-track={spec.golden_track}")
        if spec.golden_tasks:
            argv.extend(["--golden-tasks", *spec.golden_tasks])

    elif spec.mode == "quality":
        argv.append("--quality-only")
        if spec.eval_thinking:
            argv.append("--eval-thinking")
        if spec.scenarios:
            argv.extend(["--scenarios", *spec.scenarios])
        if spec.gemmaclaw_commit:
            argv.append(f"--gemmaclaw-commit={spec.gemmaclaw_commit}")

    elif spec.mode == "specdec":
        argv.append("--specdec-only")
        if spec.specdec_algorithm:
            argv.append(f"--specdec-algorithm={spec.specdec_algorithm}")
        if spec.draft_model:
            argv.append(f"--draft-model={spec.draft_model}")
        is_spec = bool(spec.specdec_algorithm or spec.draft_model)
        if is_spec and spec.draft_length is not None:
            dls = (
                spec.draft_length
                if isinstance(spec.draft_length, list)
                else [spec.draft_length]
            )
            if dls:
                argv.extend(["--draft-length", *[str(x) for x in dls]])
        if spec.specdec_dataset:
            argv.append(f"--specdec-dataset={spec.specdec_dataset}")
        if spec.specdec_dataset_path:
            argv.append(f"--specdec-dataset-path={spec.specdec_dataset_path}")
        if spec.specdec_dataset == "speed" and spec.specdec_speed_split:
            argv.append(f"--specdec-speed-split={spec.specdec_speed_split}")
        if (
            spec.specdec_dataset == "random"
            and spec.specdec_random_isl is not None
        ):
            argv.append(f"--specdec-random-isl={spec.specdec_random_isl}")
        if spec.specdec_concurrency is not None:
            cs = (
                spec.specdec_concurrency
                if isinstance(spec.specdec_concurrency, list)
                else [spec.specdec_concurrency]
            )
            argv.extend(["--specdec-concurrency", *[str(x) for x in cs]])
        if spec.specdec_max_output_tokens is not None:
            argv.append(
                f"--specdec-max-output-tokens={spec.specdec_max_output_tokens}"
            )
        if spec.specdec_limit is not None:
            argv.append(f"--specdec-limit={spec.specdec_limit}")
        if spec.specdec_warmup is not None:
            argv.append(f"--specdec-warmup={spec.specdec_warmup}")
        if spec.specdec_verify_golden:
            argv.append("--specdec-verify-golden")
        if spec.specdec_no_baseline:
            argv.append("--specdec-no-baseline")
        if spec.tp_size is not None:
            argv.append(f"--tp-size={spec.tp_size}")
        if spec.ep_size is not None:
            argv.append(f"--ep-size={spec.ep_size}")
        if spec.eval_thinking:
            argv.append("--eval-thinking")
        if spec.temperature is not None:
            argv.append(f"--temperature={spec.temperature}")

    return argv


class _CapturedArgParserError(Exception):
    """Internal helper to capture argparse error exit messages."""


def _parse_with_capture(argv: List[str]):
    parser = create_parser()
    messages: List[str] = []

    def _error(msg: str) -> None:
        messages.append(msg)
        raise _CapturedArgParserError(msg)

    parser.error = _error  # type: ignore[method-assign]
    args = parser.parse_args(argv)
    return args, messages


def _validate_eval_options(args: Any, errors: List[str]) -> List[str]:
    """Validate eval suite names, categories, parsers, and pool/smoke."""
    raw_evals = getattr(args, "evals", None) or []
    flat_evals: List[str] = []
    for item in raw_evals:
        for sub in str(item).split(","):
            clean = sub.strip().lower()
            if clean:
                flat_evals.append(clean)
    try:
        flat_evals = list(
            dict.fromkeys(resolve_suite_name(e) for e in flat_evals)
        )
    except ValueError as exc:
        errors.append(str(exc))
        return []

    evals_selected = set(flat_evals)
    for name in evals_selected:
        if name == "plugins":
            errors.append(
                "--evals plugins is disabled in the Web UI "
                "(custom plugin directories are disallowed)"
            )
        elif name not in EVAL_META_TARGETS and name not in SUITES:
            errors.append(f"Unknown eval suite '{name}'.")

    if getattr(args, "eval_categories", None):
        by_suite = eval_category_names()
        if not evals_selected or any(
            e not in {"all", *by_suite} for e in evals_selected
        ):
            errors.append(
                "--eval-categories is only supported for 'bfcl', "
                "'bfcl_v4_agentic', and/or 'swe_bench_live' (or 'all')."
            )
        else:
            targets = [
                e
                for e in by_suite
                if "all" in evals_selected or e in evals_selected
            ]
            known = set().union(*(by_suite[e] for e in targets))
            names = [
                c.strip()
                for c in args.eval_categories.split(",")
                if c.strip()
            ]
            unknown = [c for c in names if c not in known]
            if unknown or not names:
                bad_list = unknown or [args.eval_categories]
                errors.append(
                    f"Unknown --eval-categories {bad_list} "
                    f"for {', '.join(targets)}."
                )

    if getattr(args, "eval_max_soft_tokens", None) is not None:
        if not evals_selected or any(
            e not in _VISION_SOFT_TOKEN_SUITES for e in evals_selected
        ):
            errors.append(
                "--eval-max-soft-tokens is only supported by vision evals."
            )

    if getattr(args, "eval_n_shot", None) is not None:
        if not evals_selected or any(
            e not in _N_SHOT_SUITES for e in evals_selected
        ):
            errors.append(
                "--eval-n-shot is only supported by 'mmlu', 'mmlu_pro', "
                "'gsm8k', 'gsm8k_base', 'hellaswag', 'arc_challenge', "
                "'arc_easy', 'winogrande', 'piqa', 'boolq', 'triviaqa', "
                "'nq_open', 'bbh', 'all', or 'pt'."
            )

    default_evals = ["all"] if getattr(args, "evals_only", False) else []
    unfiltered_suites = _expand_selected_suites(flat_evals or default_evals)
    exclude_nc = bool(getattr(args, "exclude_nc", False))
    exclude_gated = bool(getattr(args, "exclude_gated", False))
    exclude_undeclared = bool(getattr(args, "exclude_undeclared", False))
    planned_suites = _expand_selected_suites(
        flat_evals or default_evals,
        exclude_nc=exclude_nc,
        exclude_gated=exclude_gated,
        exclude_undeclared=exclude_undeclared,
    )
    if unfiltered_suites and not planned_suites:
        active_guards = [
            flag for flag, on in (
                ("--exclude-nc", exclude_nc),
                ("--exclude-gated", exclude_gated),
                ("--exclude-undeclared", exclude_undeclared),
            ) if on
        ]
        errors.append(
            f"All {len(unfiltered_suites)} selected suite(s) were excluded by "
            f"{', '.join(active_guards)}."
        )
    return planned_suites


def validate_job_spec(
    spec: JobSpec, *, preflight: bool = False
) -> List[str]:
    """Validate `spec` against gbench.cli parser and post-parse rules."""
    errors: List[str] = []
    argv = build_argv(spec)
    try:
        args, _ = _parse_with_capture(argv)
    except _CapturedArgParserError as exc:
        return [str(exc)]
    except SystemExit as exc:
        return [f"CLI parser exited with {exc.code}"]

    errors.extend(_flag_range_errors(args))
    if getattr(args, "shard", None):
        try:
            parse_shard(args.shard)
        except ValueError as exc:
            errors.append(str(exc))

    remote = getattr(args, "remote_endpoint", None)
    if not remote and getattr(args, "num_gpus", None) is not None:
        try:
            parallel_layout(
                args.num_gpus, getattr(args, "tensor_parallel", None)
            )
        except ValueError as exc:
            errors.append(str(exc))

    planned_suites = _validate_eval_options(args, errors)

    if getattr(args, "specdec", False) or getattr(args, "specdec_only", False):
        from gbench.runners.specdec import build_vllm_speculative_config

        try:
            dls_raw = getattr(args, "draft_length", [3]) or [3]
            dls = dls_raw if isinstance(dls_raw, list) else [dls_raw]
            for dl in dls:
                build_vllm_speculative_config(
                    algorithm=getattr(args, "specdec_algorithm", None),
                    draft_model=getattr(args, "draft_model", None),
                    draft_length=int(dl),
                )
        except ValueError as exc:
            errors.append(str(exc))

    is_preflight = preflight or bool(getattr(args, "preflight", False))
    if (
        not remote
        and not is_preflight
        and not getattr(args, "tool_call_parser", None)
    ):
        needs = [s for s in planned_suites if suite_requires_tool_calling(s)]
        if getattr(args, "quality", False) or getattr(
            args, "quality_only", False
        ):
            needs.append("quality (GemmaClaw)")
        if (
            getattr(args, "golden", False)
            or getattr(args, "golden_only", False)
            or getattr(args, "specdec_verify_golden", False)
        ) and _golden_tasks_send_tools(
            _split_golden_tasks(getattr(args, "golden_tasks", None)),
            track=getattr(args, "golden_track", "all"),
        ):
            needs.append("Golden Set tool cases")
        if needs:
            errors.append(
                f"--tool-call-parser is required for local runs of: "
                f"{', '.join(needs)}"
            )

    if (
        not remote
        and not is_preflight
        and getattr(args, "eval_thinking", False)
        and not getattr(args, "reasoning_parser", None)
        and (
            planned_suites
            or getattr(args, "quality", False)
            or getattr(args, "quality_only", False)
        )
    ):
        errors.append(
            "--reasoning-parser is required on local --eval-thinking runs "
            "(pass 'none' if the model has no reasoning parser)."
        )

    parallel = getattr(args, "parallel_suites", None)
    smoke = bool(getattr(args, "smoke", False))
    preflight = bool(getattr(args, "preflight", False))
    if smoke or preflight or (parallel or 1) > 1:
        if not planned_suites:
            errors.append(
                "--preflight, --smoke, and --parallel-suites require "
                "selected eval suites."
            )
        if (smoke or (parallel or 1) > 1) and not remote:
            errors.append(
                "--smoke and --parallel-suites require --remote-endpoint."
            )
        if smoke and getattr(args, "skip_existing", False):
            errors.append(
                "--skip-existing cannot be combined with --smoke."
            )

    return errors


def planned_per_task_network_suites(spec: JobSpec) -> List[str]:
    """Return selected suites that create one Docker network per task."""
    if spec.mode != "evals" and not spec.evals:
        return []
    raw = [
        sub.strip().lower()
        for item in spec.evals
        for sub in item.split(",")
        if sub.strip()
    ]
    if not raw and (spec.mode == "evals" or spec.evals_only):
        raw = ["all"]
    normalized: List[str] = []
    for name in raw:
        if name in EVAL_META_TARGETS:
            normalized.append(name)
            continue
        try:
            normalized.append(resolve_suite_name(name))
        except ValueError:
            normalized.append(name)
    deduped = list(dict.fromkeys(normalized))
    expanded = _expand_selected_suites(deduped)
    return sorted(s for s in expanded if s in PER_TASK_NETWORK_SUITES)


def build_subprocess_env(
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Return a subprocess environment with the active venv properly loaded.

    Mirrors ``source <venv>/bin/activate`` (sets ``VIRTUAL_ENV``, prepends
    ``<venv>/bin`` to ``PATH``, unsets ``PYTHONHOME``) whenever ``gbench-web``
    is running inside a virtual environment, so child processes (e.g. vLLM's
    ``ninja`` JIT compiler) work even if the server binary was invoked by
    absolute path without sourcing ``activate`` first.
    """
    env = dict(os.environ if base_env is None else base_env)
    env.pop("GBENCH_WEB_AUTH_TOKEN", None)
    env.pop("GBENCH_WEB_TOKEN", None)
    bin_dirs: List[str] = []
    if sys.prefix != sys.base_prefix:
        env["VIRTUAL_ENV"] = sys.prefix
        env.pop("PYTHONHOME", None)
        venv_bin = Path(sys.prefix) / "bin"
        if venv_bin.is_dir():
            bin_dirs.append(str(venv_bin))
    exe_bin = Path(sys.executable).parent
    if exe_bin.is_dir() and str(exe_bin) not in bin_dirs:
        bin_dirs.append(str(exe_bin))
    if bin_dirs:
        cur_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
        prefix = [d for d in bin_dirs if d not in cur_parts]
        if prefix:
            env["PATH"] = os.pathsep.join([*prefix, *cur_parts])
    return env


async def _run_cli_probe(
    argv: List[str], extra_flag: str, timeout_s: int = 60
) -> Dict[str, Any]:
    """Execute `python -m gbench.cli` with a probe flag (never shell=True)."""
    cmd_argv = list(argv)
    if extra_flag not in cmd_argv:
        cmd_argv.append(extra_flag)
    cmd = [sys.executable, "-m", "gbench.cli", *cmd_argv]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=build_subprocess_env(),
        start_new_session=True,
    )
    try:
        stdout_bytes, _ = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_s
        )
        timed_out = False
    except asyncio.TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.wait()
        stdout_bytes = b""
        timed_out = True
    raw_out = stdout_bytes.decode("utf-8", errors="replace")
    redacted = redact_log_line(raw_out)
    return {
        "ok": proc.returncode == 0 and not timed_out,
        "exit_code": -1 if timed_out else proc.returncode,
        "timed_out": timed_out,
        "argv": cmd_argv,
        "output": redacted,
    }


async def run_dry_run(
    spec: JobSpec,
    timeout_s: int = 45,
    results_dir_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Run `gbench --dry-run` for `spec` and return redacted output."""
    errors = validate_job_spec(spec)
    argv = build_argv(spec, results_dir_override=results_dir_override)
    if errors:
        return {
            "ok": False,
            "exit_code": 2,
            "errors": errors,
            "argv": argv,
            "output": "\n".join(errors),
        }
    return await _run_cli_probe(argv, "--dry-run", timeout_s)


def _default_preflight_timeout_s() -> int:
    """Resolve preflight timeout from GBENCH_PREFLIGHT_TIMEOUT_S (300 s)."""
    raw = (os.environ.get("GBENCH_PREFLIGHT_TIMEOUT_S") or "").strip()
    if raw:
        try:
            val = int(float(raw))
            if val > 0:
                return val
        except ValueError:
            pass
    return 300


async def run_preflight(
    spec: JobSpec,
    timeout_s: Optional[int] = None,
    results_dir_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Run `gbench --preflight` for `spec` and return redacted output."""
    effective_timeout = (
        _default_preflight_timeout_s() if timeout_s is None else timeout_s
    )
    errors = validate_job_spec(spec, preflight=True)
    argv = build_argv(spec, results_dir_override=results_dir_override)
    if errors:
        return {
            "ok": False,
            "exit_code": 2,
            "errors": errors,
            "argv": argv,
            "output": "\n".join(errors),
        }
    return await _run_cli_probe(argv, "--preflight", effective_timeout)
