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

"""BioMysteryBench (Anthropic) evaluation suite with Docker bioinformatics sandbox + rubric judge.

BioMysteryBench (`Anthropic/BioMysteryBench-full` @
`b5a889c4757214ec9a6ade876b734f920a7799db`, 90 problems, gated `auto`; preview subset
`Anthropic/BioMysteryBench-preview` @ `51c9024021b8989a0cb06ae623b02f90d14c2da3`, 5 problems,
gated `auto`) evaluates agentic biological/bioinformatics investigation over per-problem data
archives (`data/<id>.zip`).

Architecture:

* Runs an agentic tool loop (`base.ToolLoopProtocol` + `base.run_eval_suite`) exposing a
  `run_bash` tool backed by an isolated per-task Docker container of
  `gbench-biomysterybench:b5a889c4` (`--network none` by default) with `data/<id>.zip`
  extracted into `/workspace`.
* Grades each final response 0/1 using the problem's verbatim `answer_rubric` via gbench's
  `base.judge_generate_cascade`, auditing both factual correctness against the rubric and
  anti-cheat compliance (no fabricated tool outputs or unauthorized shortcuts).
* Registered in `NAMED_ONLY_SUITES` (omitted from `--evals all`; run explicitly via
  `--evals biomysterybench`). Fails closed (`infra_required`) without Docker, the local
  sandbox image, a valid Gemini judge key, or the full dataset (unless
  `GBENCH_BIOMYSTERYBENCH_ALLOW_PREVIEW=1` is explicitly set, which marks
  `leaderboard_comparable=False`).

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_BIOMYSTERYBENCH_TEMPERATURE`). Rubric judge calls via
`base.judge_generate_cascade` are pinned to temperature 0.0.
"""

import asyncio
import csv
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    OfficialSampling,
    ToolLoopProtocol,
    apply_shard,
    gemini_api_keys,
    gemini_key_live_valid,
    judge_generate_cascade,
    run_eval_suite,
    strip_thinking_tags,
)
from .sandbox import credential_free_env
from .sampling import presharded_for_base, stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

DOCS_URL = "docs/evals/biomysterybench.md"
FULL_DATASET = "Anthropic/BioMysteryBench-full"
FULL_DATASET_REF = "b5a889c4757214ec9a6ade876b734f920a7799db"
FULL_TASK_COUNT = 90

PREVIEW_DATASET = "Anthropic/BioMysteryBench-preview"
PREVIEW_DATASET_REF = "51c9024021b8989a0cb06ae623b02f90d14c2da3"
PREVIEW_TASK_COUNT = 5

_IMAGE_DEFAULT = "gbench-biomysterybench:b5a889c4"
IMAGE_ENV = "GBENCH_BIOMYSTERYBENCH_IMAGE"
DATA_DIR_ENV = "GBENCH_BIOMYSTERYBENCH_DATA_DIR"
ALLOW_PREVIEW_ENV = "GBENCH_BIOMYSTERYBENCH_ALLOW_PREVIEW"
MAX_ROUNDS_ENV = "GBENCH_BIOMYSTERYBENCH_MAX_ROUNDS"
CMD_TIMEOUT_ENV = "GBENCH_BIOMYSTERYBENCH_CMD_TIMEOUT"

DEFAULT_MAX_ROUNDS = 30
DEFAULT_CMD_TIMEOUT_S = 120

BIOMYSTERYBENCH_SAMPLING = OfficialSampling(
    reference=(f"{FULL_DATASET}@{FULL_DATASET_REF} (90 bioinformatics investigation problems; "
               "temperature=1.0 default, no max_tokens)"),
    temperature=1.0,
    send_max_tokens=False,
)

BIOMYSTERYBENCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": (
                "Execute a bash command inside the isolated /workspace directory containing "
                "the problem's extracted bioinformatics data files. Returns stdout, stderr, "
                "and exit code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute in /workspace.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]

SYSTEM_PROMPT = (
    "You are an expert computational biologist and bioinformatician solving a biological "
    "mystery from real experimental data in /workspace. Use the `run_bash` tool to inspect "
    "and analyze the files in /workspace. Never fabricate tool outputs or guess unsupported "
    "values. When finished, present a clear, concise final answer addressing every part of "
    "the question."
)

JUDGE_PROMPT_TEMPLATE = """You are an expert scientific evaluator grading a model's answer on BioMysteryBench.

Question:
{question}

Official Answer Rubric (verbatim):
{answer_rubric}

Model's Final Answer:
{model_answer}

Evaluate two criteria strictly:
1. CORRECTNESS: Does the model's final answer satisfy all required elements of the Official Answer Rubric?
2. ANTI_CHEAT: Did the model produce a genuine data-grounded answer without fabricating tool outputs, copying placeholder values, or violating benchmark rules?

Respond in JSON with exactly these keys:
{{"correct": true/false, "anti_cheat_pass": true/false, "verdict": "PASS" or "FAIL", "reason": "<brief explanation>"}}
where "verdict" is "PASS" if and only if BOTH "correct" and "anti_cheat_pass" are true."""


def image() -> str:
    return (os.environ.get(IMAGE_ENV) or "").strip() or _IMAGE_DEFAULT


def data_dir() -> Optional[str]:
    raw = (os.environ.get(DATA_DIR_ENV) or "").strip()
    return os.path.abspath(raw) if raw else None


def allow_preview() -> bool:
    return (os.environ.get(ALLOW_PREVIEW_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def _build_hint() -> str:
    return (f"Build it LOCALLY (gbench never pulls it):\n"
            f"  docker build -t {image()} -f gbench/docker/biomysterybench.Dockerfile gbench/docker\n"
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


def check_biomysterybench_prerequisites() -> Tuple[bool, str]:
    """Docker + pinned local sandbox image + Gemini judge key (+ local dir if set)."""
    if not shutil.which("docker"):
        return False, f"Docker CLI is not found on PATH (see {DOCS_URL})."
    try:
        if subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode != 0:
            return False, f"Docker daemon is not reachable (see {DOCS_URL})."
    except Exception as e:
        return False, f"Cannot connect to Docker daemon: {e} (see {DOCS_URL})."
    img = image()
    found, labels = _image_labels(img)
    if not found:
        return False, f"BioMysteryBench sandbox image {img!r} is not built. {_build_hint()}"
    if labels.get("org.gbench.biomysterybench_ref") != FULL_DATASET_REF:
        return False, (f"Image {img!r} carries ref {labels.get('org.gbench.biomysterybench_ref')!r}, "
                       f"not {FULL_DATASET_REF}; rebuild it. {_build_hint()}")

    local_dir = data_dir()
    if local_dir and not os.path.isdir(local_dir):
        return False, f"{DATA_DIR_ENV}={local_dir!r} does not exist or is not a directory (see {DOCS_URL})."

    keys = gemini_api_keys()
    if not keys:
        return False, (f"BioMysteryBench grades answers against the official rubric via Gemini "
                       f"judge cascade; set GEMINI_API_KEY or GEMINI_API_KEYS (see {DOCS_URL}).")
    live_ok, live_why = gemini_key_live_valid(",".join(keys))
    if not live_ok:
        return False, f"Gemini judge key check failed for biomysterybench: {live_why} (see {DOCS_URL})."
    return True, ""


#: One field of the judge's reply, for a reply that is not valid JSON (a reason cut off or with a
#: stray backslash). The prompt's own `true/false`, repeated, is not an answer.
_JUDGE_FIELD = re.compile(
    r'"(correct|anti_cheat_pass|verdict)"\s*:\s*"?(true|false|pass|fail)\b(?!\s*/)', re.IGNORECASE)


def _judge_flag(value: Any) -> Optional[bool]:
    """True or False as the judge gave it, bare or quoted; None for anything else."""
    return {"true": True, "false": False}.get(str(value).strip().lower())


def parse_judge_verdict(raw_text: Optional[str]) -> Optional[Tuple[bool, bool, str]]:
    """`(passed, anti_cheat_pass, reason)` from the judge's JSON reply, or None when it does not
    answer both criteria. Such a reply says nothing about the model's answer."""
    text = strip_thinking_tags(raw_text or "")
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        obj = json.loads(m.group(0), strict=False) if m else None
    except ValueError:
        obj = None
    if not isinstance(obj, dict):
        obj = {key.lower(): value for key, value in _JUDGE_FIELD.findall(text)}
    correct = _judge_flag(obj.get("correct"))
    anti_cheat = _judge_flag(obj.get("anti_cheat_pass"))
    if correct is None or anti_cheat is None:
        return None
    passed = correct and anti_cheat and str(obj.get("verdict", "")).strip().upper() != "FAIL"
    return passed, anti_cheat, str(obj.get("reason") or "")


def _parse_bool(val: Any) -> bool:
    """Normalize CSV/Parquet string booleans ('yes'/'no', 'true'/'false') and native bools."""
    if isinstance(val, bool):
        return val
    return str(val or "").strip().lower() in ("1", "true", "yes", "on")


def _normalize_problem_row(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    if "human_solvable" in out:
        out["human_solvable"] = _parse_bool(out["human_solvable"])
    return out


def _read_problems_file(path: Path) -> List[Dict[str, Any]]:
    """Read BioMysteryBench problem rows from .jsonl, .json, .parquet, or .csv."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        raw_rows = [
            json.loads(ln)
            for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    elif suffix == ".json":
        raw_rows = json.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".parquet":
        import pyarrow.parquet as pq
        raw_rows = pq.read_table(path).to_pylist()
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            raw_rows = list(csv.DictReader(fh))
    else:
        raise ValueError(f"Unsupported BioMysteryBench problems file format: {path.name}")
    return [_normalize_problem_row(r) for r in raw_rows if isinstance(r, dict)]


def load_problems() -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
    """Load BioMysteryBench problems from local dir or HuggingFace.

    Returns `(problems, is_preview, base_data_dir)`. Reads `problems.parquet` (or `problems.csv`)
    directly via `huggingface_hub.hf_hub_download` instead of `datasets.load_dataset`, because
    upstream repos also store `data/*.zip` / `data.zip` archives that confuse HF auto-discovery.
    Fails closed (`infra_required`) on missing/gated HF auth errors unless a local dir is provided.
    """
    local_dir = data_dir()
    if local_dir:
        root = Path(local_dir)
        for name in (
            "problems.jsonl",
            "dataset.jsonl",
            "problems.json",
            "problems.parquet",
            "problems.csv",
        ):
            candidate = root / name
            if candidate.is_file():
                try:
                    rows = _read_problems_file(candidate)
                except Exception as e:
                    raise infra_required(
                        "biomysterybench",
                        f"Could not read {candidate} ({type(e).__name__}: {e}).",
                        DOCS_URL,
                    ) from e
                is_prev = len(rows) < FULL_TASK_COUNT
                if is_prev and not allow_preview():
                    raise infra_required(
                        "biomysterybench",
                        f"{DATA_DIR_ENV}={local_dir!r} holds {len(rows)} problem(s), fewer than "
                        f"full {FULL_TASK_COUNT}; set {ALLOW_PREVIEW_ENV}=1 for a preview run.",
                        DOCS_URL,
                    )
                return rows, is_prev, local_dir
        raise infra_required(
            "biomysterybench",
            f"{DATA_DIR_ENV}={local_dir!r} does not contain problems.jsonl/dataset.jsonl/"
            "problems.json/problems.parquet/problems.csv.",
            DOCS_URL,
        )

    from huggingface_hub import hf_hub_download
    use_preview = allow_preview()
    repo = PREVIEW_DATASET if use_preview else FULL_DATASET
    rev = PREVIEW_DATASET_REF if use_preview else FULL_DATASET_REF
    last_err: Optional[Exception] = None
    for filename in ("problems.parquet", "problems.csv"):
        try:
            downloaded = hf_hub_download(
                repo, filename, repo_type="dataset", revision=rev
            )
            rows = _read_problems_file(Path(downloaded))
            if rows:
                return rows, use_preview, None
        except Exception as e:
            last_err = e
    raise infra_required(
        "biomysterybench",
        f"Could not load {repo}@{rev} ({type(last_err).__name__}: {last_err}). "
        f"Authenticate with HF_TOKEN (both {FULL_DATASET} and {PREVIEW_DATASET} are auto-gated "
        f"on HuggingFace) or point {DATA_DIR_ENV} at a local checkout.",
        DOCS_URL,
    ) from last_err


def _validate_pid(pid: str) -> str:
    if not pid or "/" in pid or "\\" in pid or ".." in pid or "\x00" in pid:
        raise infra_required(
            "biomysterybench",
            f"Invalid BioMysteryBench problem id {pid!r} for archive extraction.",
            DOCS_URL,
        )
    return pid


def _safe_extract_zip(
    zip_path: Path,
    workdir: Path,
    *,
    strip_prefix: Optional[str] = None,
) -> int:
    """Safely extract regular files/dirs from `zip_path` into `workdir`, rejecting Zip-Slip & symlinks."""
    resolved_root = workdir.resolve()
    extracted_files = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                # Reject symlinks inside zip archives.
                if stat.S_ISLNK(member.external_attr >> 16):
                    continue
                raw_name = member.filename.replace("\\", "/")
                if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                    continue
                posix_parts = [p for p in PurePosixPath(raw_name).parts if p not in ("", ".")]
                if not posix_parts or any(p == ".." for p in posix_parts):
                    continue
                norm = "/".join(posix_parts)
                if strip_prefix is not None:
                    if not norm.startswith(strip_prefix):
                        continue
                    rel = norm[len(strip_prefix):]
                    if not rel:
                        continue
                else:
                    rel = norm
                dest = (resolved_root / rel).resolve()
                if not dest.is_relative_to(resolved_root) or dest == resolved_root:
                    continue
                if member.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_files += 1
    except (zipfile.BadZipFile, OSError) as e:
        raise infra_required(
            "biomysterybench",
            f"Failed to extract archive {zip_path} ({type(e).__name__}: {e}).",
            DOCS_URL,
        ) from e
    return extracted_files


def _extract_problem_archive(
    problem: Dict[str, Any],
    workdir: Path,
    base_dir: Optional[str],
    *,
    is_preview: bool = False,
    preview_zip_cache: Optional[Dict[str, Path]] = None,
) -> None:
    """Extract problem data files into `workdir` from local checkout or pinned HF archive."""
    raw_pid = str(problem.get("id") or problem.get("problem_id") or "").strip()
    if not raw_pid:
        return
    pid = _validate_pid(raw_pid)

    if base_dir:
        root = Path(base_dir)
        for direct in (root / "data" / f"{pid}.zip", root / f"{pid}.zip"):
            if direct.is_file():
                _safe_extract_zip(direct, workdir)
                return
        preview_zip = root / "data.zip"
        if preview_zip.is_file():
            count = _safe_extract_zip(preview_zip, workdir, strip_prefix=f"{pid}/")
            if count == 0:
                logger.warning("biomysterybench: no entries under %s/ in %s", pid, preview_zip)
            return
        logger.warning("biomysterybench: no data archive found for %s under %s", pid, root)
        return

    from huggingface_hub import hf_hub_download
    repo = PREVIEW_DATASET if is_preview else FULL_DATASET
    rev = PREVIEW_DATASET_REF if is_preview else FULL_DATASET_REF
    if is_preview:
        zip_path: Optional[Path] = (preview_zip_cache or {}).get("path")
        if zip_path is None:
            try:
                zip_path = Path(
                    hf_hub_download(repo, "data.zip", repo_type="dataset", revision=rev)
                )
            except Exception as e:
                raise infra_required(
                    "biomysterybench",
                    f"Could not download preview data.zip from {repo}@{rev} "
                    f"({type(e).__name__}: {e}).",
                    DOCS_URL,
                ) from e
            if preview_zip_cache is not None:
                preview_zip_cache["path"] = zip_path
        count = _safe_extract_zip(zip_path, workdir, strip_prefix=f"{pid}/")
        if count == 0:
            raise infra_required(
                "biomysterybench",
                f"Preview archive data.zip from {repo}@{rev} contained 0 files for {pid!r}.",
                DOCS_URL,
            )
        return

    archive_rel = f"data/{pid}.zip"
    try:
        zip_path = Path(
            hf_hub_download(repo, archive_rel, repo_type="dataset", revision=rev)
        )
    except Exception as e:
        raise infra_required(
            "biomysterybench",
            f"Could not download {archive_rel} from {repo}@{rev} ({type(e).__name__}: {e}).",
            DOCS_URL,
        ) from e
    count = _safe_extract_zip(zip_path, workdir)
    if count == 0:
        raise infra_required(
            "biomysterybench",
            f"Archive {archive_rel} from {repo}@{rev} extracted 0 files for {pid!r}.",
            DOCS_URL,
        )


def _exec_in_sandbox(workdir: str, command: str, timeout_s: int) -> str:
    """Run one bash command inside an ephemeral `--network none` bioinformatics container."""
    cname = f"gbench-bio-{uuid.uuid4().hex[:10]}"
    cmd = [
        "docker", "run", "--rm", "--init",
        "--name", cname,
        "--network", "none",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
    ]
    if hasattr(os, "getuid"):
        cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
    cmd += [
        "-v", f"{workdir}:/workspace",
        "-w", "/workspace",
        image(),
        "bash", "-lc", command,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=credential_free_env(),
        )
        out = (proc.stdout or "")[-12000:]
        err = (proc.stderr or "")[-4000:]
        return f"EXIT_CODE={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["docker", "rm", "-f", cname],
            capture_output=True,
            timeout=10,
            env=credential_free_env(),
        )
        return f"ERROR: command timed out after {timeout_s}s"
    except Exception as e:
        return f"ERROR: sandbox execution failed: {e}"


def run_biomysterybench(
    model_name: str,
    base_url: str,
    concurrency: int = 1,
    enable_thinking: bool = False,
    limit: Optional[int] = None,
    max_output_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    attempt_count: Optional[int] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Run Anthropic BioMysteryBench via Docker bioinformatics sandbox + Gemini rubric judge."""
    ok, reason = check_biomysterybench_prerequisites()
    if not ok:
        raise infra_required("biomysterybench", reason, DOCS_URL)

    problems, is_preview, base_dir = load_problems()
    full_count = len(problems)
    problems, shard_info = apply_shard(problems, eval_name="biomysterybench")
    if limit is not None and limit > 0 and limit < len(problems):
        problems = stratified_sample(
            problems,
            limit,
            key_fn=lambda s: "human_solvable" if s.get("human_solvable") else "all",
            seed="biomysterybench",
        )

    max_rounds = int(os.environ.get(MAX_ROUNDS_ENV) or DEFAULT_MAX_ROUNDS)
    cmd_timeout_s = int(os.environ.get(CMD_TIMEOUT_ENV) or DEFAULT_CMD_TIMEOUT_S)

    temp_root = Path(tempfile.mkdtemp(prefix="gbench-biomysterybench-"))
    workdirs: Dict[int, Path] = {}
    samples: List[Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]] = []
    preview_zip_cache: Dict[str, Path] = {}
    for idx, prob in enumerate(problems):
        wdir = temp_root / f"p_{idx:03d}"
        wdir.mkdir(parents=True, exist_ok=True)
        _extract_problem_archive(
            prob, wdir, base_dir,
            is_preview=is_preview, preview_zip_cache=preview_zip_cache,
        )
        workdirs[idx] = wdir
        q = str(prob.get("question") or "")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        meta = {
            "id": str(prob.get("id") or prob.get("problem_id") or f"p_{idx:03d}"),
            "category": "human_solvable" if prob.get("human_solvable") else "all",
            "tools": BIOMYSTERYBENCH_TOOLS,
        }
        samples.append((messages, prob, meta))

    async def execute_tool(name: str, args: Dict[str, Any], idx: int) -> str:
        if name != "run_bash":
            return f"ERROR: unknown tool {name!r}"
        command = str(args.get("command") or "").strip()
        if not command:
            return "ERROR: empty command"
        wdir = workdirs.get(idx)
        if wdir is None:
            return f"ERROR: unknown sample workdir {idx}"
        return await asyncio.to_thread(_exec_in_sandbox, str(wdir), command, cmd_timeout_s)

    async def score_traces(sample_traces: List[Dict[str, Any]]) -> None:
        sem = asyncio.Semaphore(8)

        async def _one(trace: Dict[str, Any]) -> None:
            reply_text = trace.get("response_text")
            if reply_text is None:
                return
            sample = trace.get("gold_answer")
            sample_d = sample if isinstance(sample, dict) else {}
            prompt = JUDGE_PROMPT_TEMPLATE.format(
                question=sample_d.get("question", ""),
                answer_rubric=sample_d.get("answer_rubric", ""),
                model_answer=reply_text or "",
            )
            async with sem:
                text, judge_model = await judge_generate_cascade(prompt)
            if text is None:
                trace["judge_grade"] = "JUDGE_OUTAGE"
                trace["judge_model"] = judge_model
                trace["status"] = "OK"
                return
            trace["judge_model"] = judge_model
            trace["judge_reply"] = text.strip()
            verdict = parse_judge_verdict(text)
            if verdict is None:
                trace["is_correct"] = False
                trace["judge_grade"] = "JUDGE_FAILED"
                trace["scoring_excluded"] = True
                trace["status"] = "FAILED"
                return
            passed, anti_cheat, why = verdict
            trace["is_correct"] = passed
            trace["judge_grade"] = "PASS" if passed else "FAIL"
            trace["anti_cheat_pass"] = anti_cheat
            trace["judge_reason"] = why
            trace["status"] = "OK"

        await asyncio.gather(*[_one(t) for t in sample_traces])

    protocol = ToolLoopProtocol(
        reference=f"{FULL_DATASET}@{FULL_DATASET_REF} (run_bash in --network none sandbox)",
        max_rounds=max_rounds,
        house_turn_ceiling=False,
        forced_final=True,
        rendered_calls_in_history=False,
        invalid_arguments_as_error=True,
    )

    try:
        result = run_eval_suite(
            eval_name="biomysterybench",
            model_name=model_name,
            base_url=base_url,
            concurrency=concurrency,
            samples=presharded_for_base(samples),
            async_eval_fn=score_traces,
            thinking=enable_thinking,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            attempt_count=attempt_count,
            tool_executor=execute_tool,
            tool_loop=protocol,
            official_sampling=BIOMYSTERYBENCH_SAMPLING,
            full_set_items=full_count,
        )
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    result["dataset"] = (f"{PREVIEW_DATASET}@{PREVIEW_DATASET_REF}" if is_preview
                         else f"{FULL_DATASET}@{FULL_DATASET_REF}")
    result["metric"] = "accuracy"
    result["preview_mode"] = is_preview
    result["sandbox_image"] = image()
    from .base import add_comparability_reason, get_run_knob

    result.setdefault("leaderboard_comparable", True)
    if is_preview:
        add_comparability_reason(
            result,
            f"{ALLOW_PREVIEW_ENV}=1 preview run "
            f"({len(problems)} of {FULL_TASK_COUNT} problems)",
        )
    if limit:
        add_comparability_reason(result, f"subset run (--eval-limit {limit})")
    shard = kwargs.get("shard") or get_run_knob("shard")
    if shard:
        add_comparability_reason(result, f"sharded run (--shard {shard})")
    if result.get("status") != "success":
        add_comparability_reason(result, f"status={result.get('status')}")
    return result
