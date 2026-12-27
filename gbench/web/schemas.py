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

"""Strict Pydantic v2 schemas for gbench-web requests and responses."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from gbench.core.config import parallel_layout, parse_vllm_serve_args
from gbench.web.security import validate_remote_endpoint

BenchmarkMode = Literal["performance", "evals", "golden", "quality", "specdec"]
GoldenTrack = Literal["all", "capability", "api_contract"]
SpecDecAlgorithm = Literal[
    "mtp", "eagle", "eagle3", "dflash", "dspark", "ngram", "draft_model"
]
SpecDecDataset = Literal["mtbench", "speed", "random"]
SpecDecSpeedSplit = Literal[
    "qualitative",
    "throughput_1k",
    "throughput_2k",
    "throughput_8k",
    "throughput_16k",
    "throughput_32k",
]
CampaignName = Literal[
    "chat-like",
    "agentic",
    "prefill-heavy",
    "decode-heavy",
    "mixed",
    "long-decode",
]
PresetName = Literal["quick", "default"]
DatasetName = Literal["random", "custom", "hf"]
StressCertifyMode = Literal["auto", "always", "off"]

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_TAG_RE = re.compile(r"^[A-Za-z0-9_.-]+:[A-Za-z0-9_./-]+$")
_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]$")
_IDEMPOTENCY_KEY_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_DISALLOWED_SERVE_FLAGS = ("--trust-remote-code", "--no-trust-remote-code")


def _clean_non_dash_token(val: str, field_name: str) -> str:
    """Reject empty, control-char, or dash-prefixed tokens."""
    text = val.strip()
    if not text:
        raise ValueError(f"{field_name} entries must not be empty")
    if _CONTROL_CHAR_RE.search(text):
        raise ValueError(f"{field_name} contains control characters")
    if text.startswith("-"):
        raise ValueError(
            f"{field_name} value {text!r} must not start with '-'"
        )
    return text


def _serve_flag_normalized(token: str) -> str:
    name = token.split("=", 1)[0]
    if name.startswith("--"):
        return "--" + name[2:].replace("_", "-")
    return name


class JobSpec(BaseModel):
    """Typed specification for a gbench benchmark run."""

    model_config = ConfigDict(extra="forbid")

    mode: BenchmarkMode = "performance"

    # Target & model selection
    models: List[str] = Field(default_factory=list)
    remote_endpoint: Optional[str] = None
    tokenizer: Optional[str] = None
    served_model_id: Optional[str] = None
    tokenizer_trust_remote_code: bool = False

    # Local vLLM server / GPU controls
    num_gpus: Optional[int] = Field(default=None, ge=1, le=64)
    num_servers: Optional[int] = Field(default=None, ge=1, le=64)
    tensor_parallel: Optional[int] = Field(default=None, ge=1, le=16)
    gpus: Optional[List[str]] = None
    max_model_len: Optional[int] = None
    gpu_memory_utilization: Optional[float] = Field(
        default=None, gt=0.0, le=1.0
    )
    tool_call_parser: Optional[str] = None
    reasoning_parser: Optional[str] = None
    vllm_serve_args: Optional[str] = None
    min_free_gb: Optional[float] = Field(default=None, ge=0.0)
    mm_probe_timeout: Optional[int] = Field(default=None, ge=1)
    timeout: Optional[int] = Field(default=None, ge=1)

    # Performance & Stress options
    preset: PresetName = "default"
    campaigns: List[CampaignName] = Field(default_factory=list)
    text_only: bool = False
    multimodal_only: bool = False
    serving_only: bool = False
    throughput_only: bool = False
    personal: bool = False
    eval_thinking: bool = False
    batch_sizes: Optional[List[int]] = None
    input_lengths: Optional[List[int]] = None
    output_lengths: Optional[List[int]] = None
    num_iterations: Optional[int] = Field(default=None, ge=1, le=100)
    warmup_iterations: Optional[int] = Field(default=None, ge=0, le=50)
    max_cv_percent: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    dataset: Optional[DatasetName] = None
    dataset_path: Optional[str] = None
    stress_test: bool = False
    no_stress_test: bool = False
    stress_threshold: Optional[int] = Field(default=None, ge=1)
    itl_slo_ms: Optional[int] = Field(default=None, ge=1)
    stress_reps: Optional[int] = Field(default=None, ge=1, le=20)
    stress_client_procs: Optional[int] = Field(default=None, ge=1, le=256)
    stress_max_qps: Optional[float] = Field(default=None, gt=0.0)
    stress_max_prompts: Optional[int] = Field(default=None, ge=1)
    stress_min_samples: Optional[int] = Field(default=None, ge=1)
    stress_certify: Optional[StressCertifyMode] = None
    stress_certify_budget: Optional[float] = Field(default=None, ge=0.0)

    # Public Evals options
    evals: List[str] = Field(default_factory=list)
    evals_only: bool = False
    max_output_tokens: Optional[int] = Field(default=None, ge=1)
    eval_limit: Optional[int] = Field(default=None, ge=1)
    eval_concurrency: Optional[int] = Field(default=None, ge=1)
    sandboxes: Optional[int] = Field(default=None, ge=1)
    parallel_suites: Optional[int] = Field(default=None, ge=1)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    eval_n_shot: Optional[int] = Field(default=None, ge=0, le=25)
    eval_categories: Optional[str] = None
    attempt_count: Optional[int] = Field(default=None, ge=1, le=64)
    suite_timeout: Optional[int] = Field(default=None, ge=1)
    eval_max_soft_tokens: Optional[int] = Field(default=None, ge=1)
    shard: Optional[str] = None
    preflight: bool = False
    smoke: bool = False
    exclude_nc: bool = False
    exclude_gated: bool = False
    exclude_undeclared: bool = False

    # Golden Set options
    golden: bool = False
    golden_only: bool = False
    golden_track: GoldenTrack = "all"
    golden_tasks: List[str] = Field(default_factory=list)

    # Quality (GemmaClaw) options
    quality: bool = False
    quality_only: bool = False
    scenarios: List[str] = Field(default_factory=list)
    gemmaclaw_commit: Optional[str] = None

    # Speculative Decoding / MTP options
    specdec_algorithm: Optional[SpecDecAlgorithm] = None
    draft_model: Optional[str] = None
    draft_length: Optional[Union[int, List[int]]] = Field(default=None)
    specdec_dataset: Optional[SpecDecDataset] = None
    specdec_dataset_path: Optional[str] = None
    specdec_speed_split: Optional[SpecDecSpeedSplit] = None
    specdec_random_isl: Optional[int] = Field(default=None, ge=16)
    specdec_concurrency: Optional[Union[int, List[int]]] = Field(default=None)
    specdec_max_output_tokens: Optional[int] = Field(default=None, ge=1)
    specdec_limit: Optional[int] = Field(default=None, ge=1)
    specdec_warmup: Optional[int] = Field(default=None, ge=0, le=50)
    specdec_verify_golden: bool = False
    specdec_no_baseline: bool = False
    tp_size: Optional[int] = Field(default=None, ge=1, le=64)
    ep_size: Optional[int] = Field(default=None, ge=1, le=64)

    # Output & GCS options
    tags: List[str] = Field(default_factory=list)
    skip_existing: bool = False
    gcs_sync: bool = False
    gcs_bucket: Optional[str] = None
    gcs_prefix: Optional[str] = None
    compute_profile: Optional[str] = None

    @field_validator("models")
    @classmethod
    def _validate_models(cls, value: List[str]) -> List[str]:
        return [_clean_non_dash_token(m, "models") for m in value]

    @field_validator("evals", "golden_tasks", "scenarios", "gpus")
    @classmethod
    def _validate_token_lists(
        cls, value: Optional[List[str]], info: Any
    ) -> Optional[List[str]]:
        if value is None:
            return None
        return [_clean_non_dash_token(item, info.field_name) for item in value]

    @field_validator("tags")
    @classmethod
    def _validate_tags(cls, value: List[str]) -> List[str]:
        out = []
        for item in value:
            clean = _clean_non_dash_token(item, "tags")
            if not _TAG_RE.fullmatch(clean):
                raise ValueError(
                    f"tag {clean!r} must match key:value (alnum, _, ., -)"
                )
            out.append(clean)
        return out

    @field_validator("batch_sizes", "input_lengths", "output_lengths")
    @classmethod
    def _validate_positive_ints(
        cls, value: Optional[List[int]], info: Any
    ) -> Optional[List[int]]:
        if value is None:
            return None
        if any(v < 1 for v in value):
            raise ValueError(f"{info.field_name} values must be >= 1")
        return value

    @field_validator("max_model_len")
    @classmethod
    def _validate_max_model_len(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and value <= 0 and value != -1:
            raise ValueError(
                "max_model_len must be > 0, or -1 to auto-fit GPU memory"
            )
        return value

    @field_validator(
        "tokenizer",
        "served_model_id",
        "tool_call_parser",
        "reasoning_parser",
        "dataset_path",
        "eval_categories",
        "shard",
        "gemmaclaw_commit",
        "gcs_prefix",
        "draft_model",
        "specdec_dataset_path",
    )
    @classmethod
    def _validate_single_strings(
        cls, value: Optional[str], info: Any
    ) -> Optional[str]:
        if value is None:
            return None
        clean = value.strip()
        if not clean:
            return None
        if _CONTROL_CHAR_RE.search(clean):
            raise ValueError(f"{info.field_name} contains control chars")
        if clean.startswith("-"):
            raise ValueError(
                f"{info.field_name} value {clean!r} must not start with '-'"
            )
        return clean

    @field_validator("gcs_bucket")
    @classmethod
    def _validate_gcs_bucket(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        clean = value.strip().removeprefix("gs://").strip("/")
        if not _BUCKET_RE.fullmatch(clean):
            raise ValueError(f"invalid GCS bucket name {value!r}")
        return clean

    @field_validator("compute_profile")
    @classmethod
    def _validate_compute_profile(
        cls, value: Optional[str]
    ) -> Optional[str]:
        if value is None or not value.strip():
            return None
        clean = _clean_non_dash_token(value, "compute_profile")
        if len(clean) > 64:
            raise ValueError(
                "compute_profile must be at most 64 characters"
            )
        return clean

    @field_validator("remote_endpoint")
    @classmethod
    def _validate_endpoint(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        return validate_remote_endpoint(value.strip())

    @field_validator("tokenizer_trust_remote_code")
    @classmethod
    def _validate_tokenizer_trust_remote_code(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "--tokenizer-trust-remote-code is disallowed in the Web UI"
            )
        return False

    @field_validator("vllm_serve_args")
    @classmethod
    def _validate_serve_args(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        if _CONTROL_CHAR_RE.search(value):
            raise ValueError("vllm_serve_args contains control characters")
        tokens = parse_vllm_serve_args(value)
        for tok in tokens:
            if not tok.startswith("-") or tok in ("-", "--"):
                continue
            norm = _serve_flag_normalized(tok)
            if norm in _DISALLOWED_SERVE_FLAGS or (
                norm.startswith("--")
                and len(norm) > 3
                and any(f.startswith(norm) for f in _DISALLOWED_SERVE_FLAGS)
            ):
                raise ValueError(
                    "--trust-remote-code is disallowed in the Web UI"
                )
        return value.strip()

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "JobSpec":
        is_remote = bool(self.remote_endpoint)
        if is_remote:
            if not self.tokenizer:
                raise ValueError(
                    "tokenizer is required when remote_endpoint is set"
                )
            local_only = [
                name
                for name, val in (
                    ("tool_call_parser", self.tool_call_parser),
                    ("reasoning_parser", self.reasoning_parser),
                    ("vllm_serve_args", self.vllm_serve_args),
                    ("gpus", self.gpus),
                )
                if val
            ]
            if local_only:
                raise ValueError(
                    f"{', '.join(local_only)} cannot be used with "
                    "remote_endpoint"
                )
            if self.throughput_only:
                raise ValueError(
                    "throughput_only cannot be used with remote_endpoint"
                )
            if self.eval_max_soft_tokens is not None:
                raise ValueError(
                    "eval_max_soft_tokens cannot be used with remote_endpoint"
                )
        else:
            if not self.models:
                raise ValueError("models is required for local runs")
            if self.num_gpus is None:
                if not self.preflight:
                    raise ValueError("num_gpus is required for local runs")
            else:
                parallel_layout(self.num_gpus, self.tensor_parallel)
            if self.gpus:
                if len(set(self.gpus)) != len(self.gpus):
                    raise ValueError("gpus must not contain duplicate entries")
                if (
                    self.num_gpus is not None
                    and len(self.gpus) != self.num_gpus
                ):
                    raise ValueError(
                        f"gpus count ({len(self.gpus)}) must equal "
                        f"num_gpus ({self.num_gpus})"
                    )
            if self.served_model_id and self.served_model_id not in set(
                self.models
            ):
                raise ValueError(
                    "served_model_id applies only to remote_endpoint"
                )

        if self.text_only and self.multimodal_only:
            raise ValueError(
                "text_only and multimodal_only are mutually exclusive"
            )
        if self.serving_only and self.throughput_only:
            raise ValueError(
                "serving_only and throughput_only are mutually exclusive"
            )
        if self.stress_test and self.no_stress_test:
            raise ValueError(
                "stress_test and no_stress_test are mutually exclusive"
            )
        if self.campaigns and (self.input_lengths or self.output_lengths):
            raise ValueError(
                "campaigns and input_lengths/output_lengths are mutually "
                "exclusive"
            )
        if self.preflight and self.smoke:
            raise ValueError("preflight and smoke are mutually exclusive")
        if self.personal and (
            self.campaigns or self.stress_test or self.throughput_only
        ):
            raise ValueError(
                "personal cannot be combined with campaigns, stress_test, "
                "or throughput_only"
            )
        if self.shard and (self.smoke or (self.parallel_suites or 1) > 1):
            raise ValueError(
                "shard cannot be combined with smoke or parallel_suites > 1"
            )
        if self.evals or self.evals_only or self.mode == "evals":
            # Validate against the effective default without mutating
            # self.max_output_tokens, so omitted values stay omitted in argv
            # (matching cliPreview.ts).
            mot_explicit = self.max_output_tokens is not None
            if mot_explicit:
                effective_max_out = int(self.max_output_tokens or 0)
            else:
                from gbench.runners.eval_suites.base import (
                    default_max_output_tokens,
                )

                effective_max_out = default_max_output_tokens(
                    bool(self.eval_thinking)
                )
            logprob_only_default = False
            if (
                not mot_explicit
                and not is_remote
                and self.max_model_len is not None
                and self.max_model_len > 0
                and self.evals
            ):
                from gbench.smoke import LOGPROB_SUITES

                logprob_all = LOGPROB_SUITES | {
                    "arc_challenge", "arc_easy", "boolq", "hellaswag", "piqa",
                    "winogrande", "wikitext", "paloma", "long_context_ppl",
                    "truthfulqa_mc",
                }
                tokens = [
                    sub.strip().lower()
                    for item in self.evals
                    for sub in str(item).split(",")
                    if sub.strip()
                ]
                logprob_only_default = bool(tokens) and all(
                    t in logprob_all for t in tokens
                )
            if (
                not is_remote
                and not logprob_only_default
                and self.max_model_len is not None
                and self.max_model_len > 0
                and effective_max_out > self.max_model_len - 256
            ):
                raise ValueError(
                    "max_output_tokens must leave at least 256 tokens "
                    "within max_model_len"
                )
        return self


class AuthSessionRequest(BaseModel):
    """Bootstrap token exchange payload."""

    model_config = ConfigDict(extra="forbid")

    token: Optional[str] = None


class AuthSessionResponse(BaseModel):
    """Session bootstrap response carrying CSRF token."""

    authenticated: bool
    csrf_token: str


class JobCreateRequest(BaseModel):
    """Create job API payload."""

    model_config = ConfigDict(extra="forbid")

    spec: JobSpec
    priority: int = Field(default=0, ge=-100, le=100)
    idempotency_key: Optional[str] = None
    force_rerun: bool = False

    @field_validator("idempotency_key")
    @classmethod
    def _validate_idempotency_key(
        cls, value: Optional[str]
    ) -> Optional[str]:
        if value is None or not value.strip():
            return None
        clean = value.strip()
        if not _IDEMPOTENCY_KEY_RE.fullmatch(clean):
            raise ValueError(
                "idempotency_key must match ^[A-Za-z0-9._-]{1,128}$"
            )
        return clean


class JobReorderRequest(BaseModel):
    """Reorder queued jobs payload."""

    model_config = ConfigDict(extra="forbid")

    job_ids: List[str] = Field(min_length=1, max_length=500)


class JobCloneRequest(BaseModel):
    """Optional clone parameters."""

    model_config = ConfigDict(extra="forbid")

    enqueue: bool = True


class JobProgress(BaseModel):
    """Data-driven job progress telemetry."""

    completed: int = 0
    total: Optional[int] = None
    phase: Optional[str] = None
    unit: str = "steps"


class JobSummary(BaseModel):
    """Serialized job record returned by API."""

    id: str
    status: str
    priority: int
    position: int
    mode: str
    spec: Dict[str, Any]
    argv: List[str]
    results_dir: str
    run_id: Optional[str] = None
    pid: Optional[int] = None
    pgid: Optional[int] = None
    exit_code: Optional[int] = None
    error: Optional[str] = None
    gcs_status: Optional[str] = None
    gcs_uri: Optional[str] = None
    gcs_error: Optional[str] = None
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    lease: Optional[Dict[str, Any]] = None
    progress: Optional[JobProgress] = None
    owner: Optional[str] = None
