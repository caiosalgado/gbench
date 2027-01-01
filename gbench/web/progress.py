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

"""Strictly data-driven N / M job progress telemetry for gbench-web."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from gbench.runners.eval_suites import resolve_suite_name
from gbench.runners.eval_suites.licenses import filter_suites_by_license
from gbench.runners.evals import (
    builtin_all_suites,
    builtin_audio_suites,
    builtin_pt_suites,
    builtin_safety_suites,
)
from gbench.web.schemas import JobProgress, JobSpec

_UNIT_BY_MODE: Dict[str, str] = {
    "performance": "configs",
    "perf": "configs",
    "evals": "suites",
    "golden": "tasks",
    "quality": "scenarios",
    "specdec": "models",
}

_CAMPAIGN_LENGTHS: Dict[str, Tuple[List[int], List[int]]] = {
    "agentic": ([8000], [400]),
    "prefill-heavy": ([8192], [128]),
    "decode-heavy": ([128], [2048]),
    "mixed": ([4096], [1024]),
    "long-decode": ([8192], [8192]),
}

# Performance & stress log patterns
_REMOTE_MM_SUPPORTED_RE = re.compile(
    r"Remote model (.+?) (?:\([^)]+\)\s+)?supports multimodal"
)
_REMOTE_MM_INCONCLUSIVE_RE = re.compile(
    r"Remote model (.+?): the multimodal probe was inconclusive"
)
_MM_UNSUPPORTED_RE = re.compile(
    r"(.+?)\s+does not support multimodal,\s*skipping multimodal"
)
_PERF_PILLAR_RE = re.compile(
    r"Running (serving|throughput) benchmarks \((text|multimodal)\)"
    r"(?: - campaign: ([A-Za-z0-9_-]+))?"
)
_STRESS_CAMPAIGN_RE = re.compile(
    r"Running stress test .*?campaign:\s*([A-Za-z0-9_-]+)"
)
_STRESS_PLAIN_RE = re.compile(r"Running stress test\b")
_STRESS_MODALITY_RE = re.compile(r"Running (text|multimodal) stress test\b")
_SERVING_ITER_RE = re.compile(
    r"(MM )?Benchmark \[[^\]]*\] (\d+)/(\d+) starting"
)
_TP_ITER_RE = re.compile(r"(?:MM )?[Ii]teration (\d+)/(\d+)")
_TP_RESULT_RE = re.compile(r"Results:\s+[\d.]+ req/s,")
_STRESS_REP_RE = re.compile(r"Sweep rep (\d+)/(\d+)")
_STRESS_CERTIFY_RE = re.compile(r"Certifying the median")
_SERVER_START_RE = re.compile(r"Starting (?:the local )?vLLM server")
_SERVER_WAIT_RE = re.compile(r"Waiting for server to be ready")

# Evals log patterns
_EVAL_RUNNING_RE = re.compile(r"Running eval:\s+([A-Z0-9_]+)")
_EVAL_BAR_RE = re.compile(
    r"Eval \[([A-Z0-9_]+)\]:\s*\d+%\|[^|\r\n]*\|\s*(\d+)/(\d+)"
)
_EVAL_LOG_RE = re.compile(
    r"\[([a-zA-Z0-9_]+)\] progress: (\d+)/(\d+) \(\d+\.\d+%\)"
)
_POOL_STARTED_RE = re.compile(r"\[pool\] ([a-z0-9_]+) started")
_POOL_FINISHED_RE = re.compile(r"\[pool\] ([a-z0-9_]+) finished:")

# Golden Set log patterns
_GOLDEN_START_RE = re.compile(
    r"Running Golden Set evaluation .+ \((\d+) tasks\)"
)
_GOLDEN_DONE_RE = re.compile(r"Golden Set (PASS|FAIL|ERRORED)\b")

# Quality log patterns
_QUALITY_DONE_RE = re.compile(
    r"Quality benchmark complete: .* \((\d+)/(\d+) scenarios passed\)"
)
_QUALITY_PHASE_MATCHERS: Tuple[Tuple[str, str], ...] = (
    ("Performing quality runner preflight", "preflight"),
    ("Setting up gemmaclaw", "setting up gemmaclaw"),
    ("Building the quality image", "building quality image"),
    ("Running gemmaclaw suite", "running gemmaclaw suite"),
    ("QA suite summary:", "summarizing QA suite"),
)


# SpecDec / MTP log patterns
_SPECDEC_START_RE = re.compile(
    r"Running Speculative Decoding / MTP benchmark"
)
_SPECDEC_BASELINE_RE = re.compile(
    r"Running paired autoregressive baseline"
)
_SPECDEC_LAUNCH_RE = re.compile(
    r"Launching managed vLLM server for specdec"
)
_SPECDEC_AUTODETECT_RE = re.compile(
    r"Auto-detected speculative decoding algorithm '([^']+)'"
)
_SPECDEC_SAVED_RE = re.compile(r"Saved specdec results to\s+")


def _resolve_eval_suites(spec: JobSpec) -> List[str]:
    """Expand and deduplicate selected eval suite names."""
    raw = [
        sub.strip().lower()
        for item in spec.evals
        for sub in str(item).split(",")
        if sub.strip()
    ]
    if not raw:
        raw = ["all"]
    out: List[str] = []
    for token in raw:
        if token == "all":
            expanded = builtin_all_suites()
        elif token == "pt":
            expanded = builtin_pt_suites()
        elif token == "safety":
            expanded = builtin_safety_suites()
        elif token == "audio":
            expanded = builtin_audio_suites()
        else:
            try:
                expanded = [resolve_suite_name(token)]
            except ValueError:
                expanded = [token]
        for suite in expanded:
            if suite not in out:
                out.append(suite)
    if spec.exclude_nc or spec.exclude_gated or spec.exclude_undeclared:
        out, _ = filter_suites_by_license(
            out,
            exclude_nc=bool(spec.exclude_nc),
            exclude_gated=bool(spec.exclude_gated),
            exclude_undeclared=bool(spec.exclude_undeclared),
        )
    return out


def _campaign_lengths(
    campaign: Optional[str], spec: JobSpec
) -> Tuple[List[int], List[int]]:
    """Return (input_lengths, output_lengths) for a throughput campaign."""
    if campaign and campaign in _CAMPAIGN_LENGTHS:
        return _CAMPAIGN_LENGTHS[campaign]
    in_lens = list(spec.input_lengths) if spec.input_lengths else [128]
    out_lens = list(spec.output_lengths) if spec.output_lengths else [512]
    return in_lens, out_lens


def _resolve_golden_task_count(spec: JobSpec) -> int:
    """Count Golden Set tasks matching golden_track and golden_tasks."""
    dataset_dir = Path(__file__).resolve().parent.parent / "golden_dataset"
    track = getattr(spec, "golden_track", "all") or "all"
    wanted_ids = set(spec.golden_tasks) if spec.golden_tasks else None
    if not dataset_dir.is_dir():
        return len(spec.golden_tasks) if spec.golden_tasks else 49
    count = 0
    for fp in sorted(dataset_dir.glob("*.json")):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        task_id = str(data.get("id", fp.stem))
        task_track = str(data.get("track", "capability"))
        if track != "all" and task_track != track:
            continue
        if wanted_ids is not None and task_id not in wanted_ids:
            continue
        count += 1
    if count == 0 and spec.golden_tasks:
        return len(spec.golden_tasks)
    return count


class ProgressTracker:
    """Computes strictly data-driven N / M progress for a gbench job."""

    def __init__(
        self, spec: JobSpec, results_dir: Optional[Path] = None
    ) -> None:
        self.spec = spec
        self._run_dir: Optional[Path] = (
            Path(results_dir) if results_dir is not None else None
        )
        self._mode = "performance" if spec.mode == "perf" else spec.mode
        self._unit = _UNIT_BY_MODE.get(spec.mode, "steps")
        self._k = len(spec.models) or 1
        self._finished_cleanly = False
        self._phase: Optional[str] = None

        # Performance & Stress state
        if spec.text_only:
            self._mm_by_model: List[Optional[bool]] = [False] * self._k
        else:
            self._mm_by_model = [None] * self._k
        self._mm_from_stdout: List[bool] = [False] * self._k
        self._num_iterations: int = (
            spec.num_iterations
            if spec.num_iterations is not None
            else (1 if spec.preset == "quick" else 3)
        )
        self._throughput_done = 0
        self._tp_iter_current = 0
        self._tp_iter_target = self._num_iterations
        self._tp_results_in_cfg = 0
        self._tp_cfg_counted = False
        self._perf_pillar: Optional[str] = None
        self._perf_modality: Optional[str] = None
        self._perf_campaign: Optional[str] = None
        self._perf_detail: Optional[str] = None

        # Evals state
        self._is_pool = bool(
            (spec.parallel_suites or 1) > 1 or spec.smoke
        )
        self._eval_suites = (
            _resolve_eval_suites(spec) if self._mode == "evals" else []
        )
        self._eval_total: Optional[int] = (
            None
            if (self._mode != "evals" or spec.preflight)
            else self._k * len(self._eval_suites)
        )
        self._pool_completed = 0

        # Golden Set state
        self._golden_per_model = (
            _resolve_golden_task_count(spec) if self._mode == "golden" else 0
        )
        self._golden_completed = 0

        # Quality state
        self._quality_total: Optional[int] = (
            self._k * len(spec.scenarios)
            if (self._mode == "quality" and spec.scenarios)
            else None
        )
        self._quality_completed = 0

        # SpecDec state
        self._specdec_completed = 0
        self._specdec_saved: set = set()

        if self._mode == "performance":
            self._sync_metadata_mm()

    def set_run_dir(self, run_dir: Optional[Path]) -> None:
        """Bind the resolved per-run output directory once known."""
        if run_dir is None:
            return
        self._run_dir = Path(run_dir)
        if self._mode == "performance":
            self._sync_metadata_mm()

    def mark_completed(self) -> None:
        """Mark the job cleanly exited with code 0."""
        self._finished_cleanly = True
        self._phase = None
        self._perf_detail = None

    def feed_line(
        self, line: str, run_dir: Optional[Path] = None
    ) -> None:
        """Consume one stdout/stderr log line and optional run_dir."""
        if run_dir is not None:
            self.set_run_dir(run_dir)

        # Guard against multi-megabyte data lines causing regex backtracking.
        if len(line) > 16384:
            return

        if self._mode == "performance":
            self._feed_perf(line)
        elif self._mode == "evals":
            self._feed_evals(line)
        elif self._mode == "golden":
            self._feed_golden(line)
        elif self._mode == "quality":
            self._feed_quality(line)
        elif self._mode == "specdec":
            self._feed_specdec(line)

    def snapshot(self) -> JobProgress:
        """Return a current JobProgress snapshot."""
        total = self._compute_total()
        completed = self._compute_completed()
        if self._finished_cleanly and total is not None:
            completed = total
        if total is not None:
            completed = min(completed, total)

        phase = None if self._finished_cleanly else self._current_phase()
        return JobProgress(
            completed=completed,
            total=total,
            phase=phase,
            unit=self._unit,
        )

    def _current_phase(self) -> Optional[str]:
        if self._mode == "performance":
            parts = [
                p
                for p in (
                    self._perf_pillar,
                    self._perf_campaign,
                    self._perf_modality,
                    self._perf_detail,
                )
                if p
            ]
            return " · ".join(parts) if parts else self._phase
        return self._phase

    def _match_model_index(self, model_label: str) -> Optional[int]:
        clean = model_label.strip()
        if self._k == 1:
            return 0
        for idx, m in enumerate(self.spec.models):
            short = m.rstrip("/").rsplit("/", 1)[-1]
            if clean == m or clean == short or clean.startswith(f"{m} "):
                return idx
        return None

    def _sync_metadata_mm(self) -> None:
        if self.spec.text_only or self._run_dir is None:
            return
        meta_path = self._run_dir / "metadata.json"
        if not meta_path.is_file():
            return
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        records = data.get("model_metadata")
        if not isinstance(records, list):
            return

        if len(records) == self._k:
            for idx, rec in enumerate(records):
                if (
                    isinstance(rec, dict)
                    and not self._mm_from_stdout[idx]
                    and isinstance(rec.get("supports_multimodal"), bool)
                ):
                    self._mm_by_model[idx] = rec["supports_multimodal"]
            return

        for rec in records:
            if not isinstance(rec, dict):
                continue
            mm_val = rec.get("supports_multimodal")
            if not isinstance(mm_val, bool):
                continue
            for idx, m in enumerate(self.spec.models):
                if self._mm_from_stdout[idx]:
                    continue
                short = m.rstrip("/").rsplit("/", 1)[-1]
                if m in (
                    rec.get("id"),
                    rec.get("name"),
                    rec.get("short_name"),
                ) or short == rec.get("short_name"):
                    self._mm_by_model[idx] = mm_val

    def _set_model_mm_stdout(self, label: str, supported: bool) -> None:
        if self.spec.text_only:
            return
        idx = self._match_model_index(label)
        if idx is not None:
            self._mm_by_model[idx] = supported
            self._mm_from_stdout[idx] = True

    def _feed_perf(self, line: str) -> None:
        self._sync_metadata_mm()

        if "multimodal" in line:
            m = _REMOTE_MM_SUPPORTED_RE.search(line)
            if m:
                self._set_model_mm_stdout(m.group(1), True)
                return

            m = _REMOTE_MM_INCONCLUSIVE_RE.search(line)
            if m:
                self._set_model_mm_stdout(m.group(1), True)
                return

            m = _MM_UNSUPPORTED_RE.search(line)
            if m:
                self._set_model_mm_stdout(m.group(1), False)
                return

        m = _PERF_PILLAR_RE.search(line)
        if m:
            self._perf_pillar = m.group(1)
            self._perf_modality = (
                "mm" if m.group(2) == "multimodal" else "text"
            )
            self._perf_campaign = m.group(3)
            self._perf_detail = None
            if self._perf_pillar == "throughput":
                self._tp_iter_current = 0
                self._tp_iter_target = self._num_iterations
                self._tp_results_in_cfg = 0
                self._tp_cfg_counted = False
            return

        m = _STRESS_CAMPAIGN_RE.search(line)
        if m:
            self._perf_pillar = "stress"
            self._perf_campaign = m.group(1)
            self._perf_modality = None
            self._perf_detail = None
            return

        if _STRESS_PLAIN_RE.search(line):
            self._perf_pillar = "stress"
            self._perf_campaign = None
            self._perf_modality = None
            self._perf_detail = None
            return

        m = _STRESS_MODALITY_RE.search(line)
        if m:
            self._perf_pillar = "stress"
            self._perf_modality = (
                "mm" if m.group(1) == "multimodal" else "text"
            )
            self._perf_detail = None
            return

        m = _SERVING_ITER_RE.search(line)
        if m:
            if m.group(1):
                self._perf_pillar = self._perf_pillar or "serving"
                self._perf_modality = "mm"
            else:
                self._perf_pillar = self._perf_pillar or "serving"
            self._perf_detail = f"iter {m.group(2)}/{m.group(3)}"
            return

        if self._perf_pillar == "throughput":
            m = _TP_ITER_RE.search(line)
            if m:
                self._tp_iter_current = int(m.group(1))
                self._tp_iter_target = int(m.group(2))
                self._tp_cfg_counted = False
                self._perf_detail = f"iter {m.group(1)}/{m.group(2)}"
                return

        if _TP_RESULT_RE.search(line):
            self._tp_results_in_cfg += 1
            if (
                self._tp_iter_target <= 1
                or self._tp_iter_current >= self._tp_iter_target
                or self._tp_results_in_cfg >= self._tp_iter_target
            ):
                self._throughput_done += 1
                self._tp_results_in_cfg = 0
                self._tp_iter_current = 0
                self._tp_cfg_counted = True
            return

        if (
            self._perf_pillar == "throughput"
            and self._perf_modality == "mm"
            and "output_tokens_per_second:" in line
            and not self._tp_cfg_counted
        ):
            self._throughput_done += 1
            self._tp_cfg_counted = True
            self._tp_results_in_cfg = 0
            self._tp_iter_current = 0
            return

        m = _STRESS_REP_RE.search(line)
        if m:
            self._perf_pillar = "stress"
            self._perf_detail = f"rep {m.group(1)}/{m.group(2)}"
            return

        if _STRESS_CERTIFY_RE.search(line):
            self._perf_pillar = "stress"
            self._perf_detail = "certifying median"
            return

        if _SERVER_START_RE.search(line):
            self._perf_detail = "starting vLLM server"
            return

        if _SERVER_WAIT_RE.search(line):
            self._perf_detail = "waiting for server"

    def _feed_evals(self, line: str) -> None:
        if self._is_pool:
            m = _POOL_STARTED_RE.search(line)
            if m:
                self._phase = f"pool · {m.group(1)}"
                return
            m = _POOL_FINISHED_RE.search(line)
            if m:
                self._pool_completed += 1
            return

        m = _EVAL_RUNNING_RE.search(line)
        if m:
            self._phase = m.group(1)
            return

        # A worker can emit both tqdm and newline progress on a single line.
        matches = [*_EVAL_BAR_RE.finditer(line), *_EVAL_LOG_RE.finditer(line)]
        if matches:
            last = max(matches, key=lambda m: m.start())
            name = last.group(1).upper()
            self._phase = f"{name} \u00b7 {last.group(2)}/{last.group(3)}"

    def _feed_golden(self, line: str) -> None:
        m = _GOLDEN_START_RE.search(line)
        if m:
            self._golden_per_model = int(m.group(1))
            self._phase = f"golden · {self._golden_per_model} tasks"
            return

        m = _GOLDEN_DONE_RE.search(line)
        if m:
            total = self._k * self._golden_per_model
            self._golden_completed = min(
                total, self._golden_completed + self._golden_per_model
            )
            self._phase = f"golden · {m.group(1).lower()}"

    def _feed_quality(self, line: str) -> None:
        for needle, label in _QUALITY_PHASE_MATCHERS:
            if needle in line:
                self._phase = label
                return

        m = _QUALITY_DONE_RE.search(line)
        if m:
            if self._quality_total is not None:
                if self._k == 1:
                    self._quality_completed = self._quality_total
                else:
                    self._quality_completed = min(
                        self._quality_total,
                        self._quality_completed + len(self.spec.scenarios),
                    )
            else:
                self._quality_completed += int(m.group(2))
            self._phase = f"complete · {m.group(1)}/{m.group(2)} passed"

    def _feed_specdec(self, line: str) -> None:
        if m := _SPECDEC_SAVED_RE.search(line):
            saved_to = line[m.end():].strip()
            if saved_to not in self._specdec_saved:
                self._specdec_saved.add(saved_to)
                self._specdec_completed += 1
            self._phase = "saved results"
        elif _SPECDEC_BASELINE_RE.search(line):
            self._phase = "paired baseline"
        elif _SPECDEC_LAUNCH_RE.search(line):
            self._phase = "starting vLLM server"
        elif m := _SPECDEC_AUTODETECT_RE.search(line):
            self._phase = f"detected {m.group(1)}"
        elif _GOLDEN_START_RE.search(line):
            self._phase = "verifying Golden Set"
        elif _SPECDEC_START_RE.search(line):
            self._phase = "running specdec"

    def _compute_total(self) -> Optional[int]:
        if self._mode == "performance":
            return self._perf_total()
        if self._mode == "evals":
            return self._eval_total
        if self._mode == "golden":
            return self._k * self._golden_per_model
        if self._mode == "quality":
            return self._quality_total
        if self._mode == "specdec":
            return self._k
        return None

    def _perf_total(self) -> Optional[int]:
        self._sync_metadata_mm()
        if any(mm is None for mm in self._mm_by_model):
            return None

        campaigns = self.spec.campaigns or [None]
        b = 1 if self.spec.personal else len(self.spec.batch_sizes or [1])
        eff_serving_only = self.spec.serving_only or self.spec.personal
        do_serving = (
            not self.spec.throughput_only and not self.spec.stress_test
        )
        do_throughput = (
            not eff_serving_only
            and not self.spec.stress_test
            and not self.spec.remote_endpoint
        )
        do_stress = (
            (self.spec.stress_test or not self.spec.no_stress_test)
            and not eff_serving_only
            and not self.spec.throughput_only
        )
        do_text = not self.spec.multimodal_only

        total = 0
        for mm_val in self._mm_by_model:
            mm = bool(mm_val)
            for camp in campaigns:
                if do_serving:
                    total += (b if do_text else 0) + (b if mm else 0)
                if do_throughput:
                    in_lens, out_lens = _campaign_lengths(camp, self.spec)
                    if do_text:
                        total += len(
                            {(i, o) for i in in_lens for o in out_lens}
                        )
                    if mm:
                        total += len(set(out_lens))
                if do_stress:
                    total += (1 if do_text else 0) + (1 if mm else 0)
        return total

    def _is_specdec_artifact(self, path: Path) -> bool:
        """True for a readable specdec result of a model."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False
        return (
            isinstance(data, dict) and data.get("benchmark_type") == "specdec"
        )

    def _is_finalized_throughput_artifact(self, path: Path) -> bool:
        """True only once run_all() has stamped the aggregate run_fingerprint.

        Text throughput's run() writes an interim throughput_*.json on iter 1
        without ``run_fingerprint``; run_all() overwrites it with the full
        aggregate (including ``run_fingerprint``) only after all iterations
        complete.
        """
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False
        return isinstance(data, dict) and isinstance(
            data.get("run_fingerprint"), dict
        )

    def _compute_completed(self) -> int:
        if self._mode == "performance":
            tp_done = self._throughput_done
            other_done = 0
            if self._run_dir is not None:
                perf_dir = self._run_dir / "performance"
                if perf_dir.is_dir():
                    other_done += sum(
                        1
                        for p in perf_dir.glob("serve_*.json")
                        if p.is_file()
                    )
                    other_done += sum(
                        1
                        for p in perf_dir.glob("stress_*.json")
                        if p.is_file()
                    )
                    disk_tp = sum(
                        1
                        for p in perf_dir.glob("throughput_*.json")
                        if p.is_file()
                        and self._is_finalized_throughput_artifact(p)
                    )
                    tp_done = max(tp_done, disk_tp)
            return tp_done + other_done
        if self._mode == "evals":
            if self._is_pool:
                return self._pool_completed
            if self._run_dir is not None and self._run_dir.is_dir():
                return sum(
                    1
                    for p in self._run_dir.glob("eval_*.json")
                    if p.is_file()
                )
            return 0
        if self._mode == "golden":
            return self._golden_completed
        if self._mode == "quality":
            return self._quality_completed
        if self._mode == "specdec":
            disk_done = 0
            if self._run_dir is not None and self._run_dir.is_dir():
                disk_done = sum(
                    1
                    for p in self._run_dir.glob("specdec_*.json")
                    if p.is_file() and self._is_specdec_artifact(p)
                )
            return max(self._specdec_completed, disk_done)
        return 0
