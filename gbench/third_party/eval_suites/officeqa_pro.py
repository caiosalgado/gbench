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

"""OfficeQA Pro (Databricks) evaluation suite with grounded read-only tools & deterministic scoring.

OfficeQA Pro (`databricks/officeqa` @ `763a8366abf2a3605c381d53586d844dc60fa756`,
`officeqa_pro.csv` 133 hard questions default; `officeqa_full.csv` 246 questions via
`GBENCH_OFFICEQA_SPLIT=full`; `databricks/officeqa-pro-v2` @
`65a2b315780417bc50d7bfe6e5bdb904e63fda65`, 90 questions via `GBENCH_OFFICEQA_SPLIT=pro_v2`;
scoring logic from `databricks/officeqa` @ `7b9a3c154ef9fb40215bb67934afc43e6799de16`
`reward.py`) evaluates grounded quantitative reasoning over 697 U.S. Treasury Bulletins.

Architecture:

* In-process `base.ToolLoopProtocol` + `base.run_eval_suite` with read-only corpus tools
  (`list_files`, `search_corpus`, `read_file`) strictly path-confined to
  `GBENCH_OFFICEQA_CORPUS_DIR`, plus an AST-validated `python_calc` arithmetic tool.
* 100% deterministic scoring by upstream's own `reward.py`, vendored byte for byte in
  `_officeqa_vendor`, with no LLM judge. The relative tolerance is 0.0, the one the paper reports
  its results at (arXiv:2603.08655, section 2.4 and table 1).
* Registered in `NAMED_ONLY_SUITES` (omitted from `--evals all`; run explicitly via
  `--evals officeqa_pro`). Fails closed (`infra_required`) when the gated dataset or local
  corpus directory is unavailable.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_OFFICEQA_PRO_TEMPERATURE`). No LLM judge (100%
deterministic `reward.py` scoring; any judge temperature is pinned to 0.0).
"""

import ast
import csv
import fnmatch
import logging
import math
import operator
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ._officeqa_vendor import reward
from .base import OfficialSampling, ToolLoopProtocol, apply_shard, run_eval_suite
from .sampling import presharded_for_base, stratified_sample
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

DOCS_URL = "docs/evals/officeqa_pro.md"
SCORING_REPO = "databricks/officeqa"
SCORING_COMMIT = "7b9a3c154ef9fb40215bb67934afc43e6799de16"

DATASET_PRO_FULL = "databricks/officeqa"
DATASET_PRO_FULL_REF = "763a8366abf2a3605c381d53586d844dc60fa756"
DATASET_PRO_V2 = "databricks/officeqa-pro-v2"
DATASET_PRO_V2_REF = "65a2b315780417bc50d7bfe6e5bdb904e63fda65"

SPLIT_ENV = "GBENCH_OFFICEQA_SPLIT"
CORPUS_DIR_ENV = "GBENCH_OFFICEQA_CORPUS_DIR"
DATASET_CSV_ENV = "GBENCH_OFFICEQA_DATASET_CSV"
MAX_ROUNDS_ENV = "GBENCH_OFFICEQA_MAX_ROUNDS"

VALID_SPLITS = ("pro", "full", "pro_v2")
DEFAULT_SPLIT = "pro"
DEFAULT_TOLERANCE = 0.0  # the paper's default (arXiv:2603.08655, section 2.4)
DEFAULT_MAX_ROUNDS = 25

OFFICEQA_SAMPLING = OfficialSampling(
    reference=(f"{SCORING_REPO}@{SCORING_COMMIT} (officeqa_pro.csv, 133 hard questions, "
               "deterministic reward.py tolerance=0.0; temperature=0.0 default, no max_tokens)"),
    temperature=0.0,
    send_max_tokens=False,
)

OFFICEQA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List filenames in the U.S. Treasury Bulletins corpus matching an optional glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern (default '*')."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_corpus",
            "description": "Case-insensitive text search across corpus files; returns matching file paths and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text to find (a plain substring, not a regex)."},
                    "pattern": {"type": "string", "description": "Glob pattern of the files to search (default '*')."},
                    "max_results": {"type": "integer", "description": "Maximum hits to return (default 10)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of lines from a corpus file (relative path inside corpus).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path in the corpus."},
                    "start_line": {"type": "integer", "description": "1-based starting line (default 1)."},
                    "num_lines": {"type": "integer", "description": "Number of lines to read (default 120, max 400)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_calc",
            "description": "Evaluate a deterministic arithmetic expression (supports +, -, *, /, **, %, abs, round, sum, min, max, sqrt, log).",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Arithmetic expression to compute."}
                },
                "required": ["expression"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are an expert financial and economic analyst answering questions grounded strictly "
    "in the U.S. Treasury Bulletins corpus. Use `list_files`, `search_corpus`, `read_file`, "
    "and `python_calc` to locate exact figures and perform accurate calculations. "
    "Conclude your final response with the final answer wrapped in "
    "<FINAL_ANSWER>...</FINAL_ANSWER> tags."
)


# --------------------------------------------------------------------------- #
# Deterministic OfficeQA scoring (upstream's reward.py)
# --------------------------------------------------------------------------- #
def score_answer(ground_truth: str, prediction: str, tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """Upstream `reward.py`'s verdict on a full reply (it reads the last `<FINAL_ANSWER>` tag)."""
    return reward.score_answer(ground_truth, prediction, tolerance) == 1.0


# --------------------------------------------------------------------------- #
# Safe AST arithmetic calculator
# --------------------------------------------------------------------------- #
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
}


def safe_calc(expression: str) -> str:
    """Safely evaluate a deterministic arithmetic expression via Python AST."""
    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            if isinstance(node.op, ast.Pow):
                right = _eval(node.right)
                if abs(right) > 100:
                    raise ValueError("exponent too large")
            return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.Tuple) or isinstance(node, ast.List):
            return [_eval(elt) for elt in node.elts]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in node.args]
            return _SAFE_FUNCS[node.func.id](*args)
        raise ValueError(f"unsupported expression construct: {type(node).__name__}")

    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval(tree))
    except Exception as e:
        return f"ERROR: {e}"


# --------------------------------------------------------------------------- #
# Prerequisites, dataset loading, and runner
# --------------------------------------------------------------------------- #
def selected_split() -> str:
    val = (os.environ.get(SPLIT_ENV) or DEFAULT_SPLIT).strip().lower()
    if val not in VALID_SPLITS:
        raise ValueError(f"{SPLIT_ENV}={val!r} must be one of {VALID_SPLITS}")
    return val


def corpus_dir() -> Optional[str]:
    raw = (os.environ.get(CORPUS_DIR_ENV) or "").strip()
    return os.path.abspath(raw) if raw else None


def check_officeqa_pro_prerequisites() -> Tuple[bool, str]:
    """Verify valid split and provisioned local U.S. Treasury Bulletins corpus directory."""
    try:
        selected_split()
    except ValueError as e:
        return False, str(e)
    cdir = corpus_dir()
    if not cdir:
        return False, (f"{CORPUS_DIR_ENV} is not set. Provision the U.S. Treasury Bulletins "
                       f"corpus locally and set {CORPUS_DIR_ENV} (see {DOCS_URL}).")
    if not os.path.isdir(cdir):
        return False, f"{CORPUS_DIR_ENV}={cdir!r} does not exist or is not a directory (see {DOCS_URL})."
    has_files = any(p.is_file() for p in Path(cdir).rglob("*"))
    if not has_files:
        return False, f"{CORPUS_DIR_ENV}={cdir!r} contains no corpus files (see {DOCS_URL})."
    csv_override = (os.environ.get(DATASET_CSV_ENV) or "").strip()
    if csv_override and not os.path.isfile(csv_override):
        return False, f"{DATASET_CSV_ENV}={csv_override!r} does not exist (see {DOCS_URL})."
    return True, ""


def load_questions(split: str) -> List[Dict[str, Any]]:
    """Load OfficeQA questions from `GBENCH_OFFICEQA_DATASET_CSV` or gated HuggingFace dataset."""
    csv_override = (os.environ.get(DATASET_CSV_ENV) or "").strip()
    if csv_override:
        with open(csv_override, encoding="utf-8", newline="") as fh:
            return [dict(r) for r in csv.DictReader(fh)]

    from datasets import load_dataset
    if split == "pro_v2":
        repo, rev, data_file = DATASET_PRO_V2, DATASET_PRO_V2_REF, None
    elif split == "full":
        repo, rev, data_file = DATASET_PRO_FULL, DATASET_PRO_FULL_REF, "officeqa_full.csv"
    else:
        repo, rev, data_file = DATASET_PRO_FULL, DATASET_PRO_FULL_REF, "officeqa_pro.csv"
    try:
        if data_file:
            ds = load_dataset(repo, data_files=data_file, split="train", revision=rev)
        else:
            ds = load_dataset(repo, split="test", revision=rev)
    except Exception as e:
        raise infra_required(
            "officeqa_pro",
            f"Could not load {repo}@{rev} ({type(e).__name__}: {e}). Authenticate with HF_TOKEN "
            f"for the gated dataset or set {DATASET_CSV_ENV} to a local CSV.",
            DOCS_URL,
        ) from e
    return [dict(row) for row in ds]


def _make_corpus_tool_executor(root_dir: str):
    root = Path(root_dir).resolve()
    files = sorted(
        str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
    )

    def matching_files(pattern: Any) -> List[str]:
        pat = str(pattern or "*")
        return [f for f in files if fnmatch.fnmatch(f, pat) or fnmatch.fnmatch(os.path.basename(f), pat)]

    async def execute_tool(name: str, args: Dict[str, Any], _session: Any = None) -> str:
        if name == "list_files":
            matched = matching_files(args.get("pattern"))
            shown = matched[:200]
            if len(matched) > 200:
                shown.append(f"({len(matched) - 200} more match; use a narrower `pattern`, such as '*1960*')")
            return "\n".join(shown) if shown else "(no matching files)"

        if name == "search_corpus":
            query = str(args.get("query") or "").strip()
            if not query:
                return "ERROR: empty query"
            max_hits = max(1, min(50, int(args.get("max_results") or 10)))
            ql = query.lower()
            hits: List[str] = []
            searched = matching_files(args.get("pattern"))
            if files and not searched:
                return "(no matching files)"
            for rel in searched:
                p = root / rel
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                idx = text.lower().find(ql)
                if idx != -1:
                    if len(hits) >= max_hits:
                        # Counting the rest would read the whole corpus (383 MB) on every common term.
                        hits.append(f"(stopped here, more files match; the next is {rel}. Raise "
                                    "`max_results` (at most 50) or use `pattern` to search other files, "
                                    "such as '*1960*')")
                        break
                    snippet = text[max(0, idx - 120):idx + 240].replace("\n", " ")
                    hits.append(f"{rel}: ...{snippet}...")
            return "\n".join(hits) if hits else "(no matches)"

        if name == "read_file":
            rel = str(args.get("path") or "").strip()
            if not rel:
                return "ERROR: empty path"
            target = (root / rel).resolve()
            if not str(target).startswith(str(root) + os.sep) or not target.is_file():
                return f"ERROR: file not found or outside corpus: {rel!r}"
            start_line = max(1, int(args.get("start_line") or 1))
            num_lines = max(1, min(400, int(args.get("num_lines") or 120)))
            lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
            sliced = lines[start_line - 1:start_line - 1 + num_lines]
            return "\n".join(f"{start_line + i}: {ln}" for i, ln in enumerate(sliced))

        if name == "python_calc":
            return safe_calc(str(args.get("expression") or ""))

        return f"ERROR: unknown tool {name!r}"

    return execute_tool


def run_officeqa_pro(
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
    """Run Databricks OfficeQA Pro with grounded read-only corpus tools and deterministic scoring."""
    ok, reason = check_officeqa_pro_prerequisites()
    if not ok:
        raise infra_required("officeqa_pro", reason, DOCS_URL)

    split = selected_split()
    cdir = corpus_dir()
    assert cdir is not None
    questions = load_questions(split)
    full_count = len(questions)
    questions, shard_info = apply_shard(questions, eval_name="officeqa_pro")
    if limit is not None and limit > 0 and limit < len(questions):
        questions = stratified_sample(
            questions,
            limit,
            key_fn=lambda s: str(s.get("difficulty") or s.get("category") or split),
            seed="officeqa_pro",
        )
    max_rounds = int(os.environ.get(MAX_ROUNDS_ENV) or DEFAULT_MAX_ROUNDS)

    samples: List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]] = []
    for idx, sample in enumerate(questions):
        q = str(sample.get("question") or sample.get("prompt") or "")
        gt = str(sample.get("answer") or sample.get("ground_truth") or "")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ]
        meta = {
            "id": str(sample.get("id") or sample.get("uid") or f"q_{idx:04d}"),
            "category": str(sample.get("difficulty") or sample.get("category") or split),
            "tools": OFFICEQA_TOOLS,
        }
        samples.append((messages, gt, meta))

    def eval_fn(reply_text: str, gt: Any) -> bool:
        return score_answer(str(gt or ""), reply_text or "", tolerance=DEFAULT_TOLERANCE)

    protocol = ToolLoopProtocol(
        reference=f"{SCORING_REPO}@{SCORING_COMMIT} (grounded read-only corpus tools + reward.py)",
        max_rounds=max_rounds,
        house_turn_ceiling=False,
        forced_final=True,
        rendered_calls_in_history=False,
        invalid_arguments_as_error=True,
    )

    result = run_eval_suite(
        eval_name="officeqa_pro",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=presharded_for_base(samples),
        eval_fn=eval_fn,
        declared_scoring_mode="deterministic",
        thinking=enable_thinking,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        attempt_count=attempt_count,
        tool_executor=_make_corpus_tool_executor(cdir),
        tool_loop=protocol,
        official_sampling=OFFICEQA_SAMPLING,
        full_set_items=full_count,
    )
    result["split"] = split
    result["metric"] = "accuracy"
    result["scoring_mode"] = "deterministic"
    result["tolerance"] = DEFAULT_TOLERANCE
    result["dataset"] = (
        f"{DATASET_PRO_V2}@{DATASET_PRO_V2_REF}" if split == "pro_v2"
        else f"{DATASET_PRO_FULL}@{DATASET_PRO_FULL_REF} ({split})"
    )
    from .base import add_comparability_reason, get_run_knob

    result.setdefault("leaderboard_comparable", True)
    if limit:
        add_comparability_reason(result, f"subset run (--eval-limit {limit})")
    shard = kwargs.get("shard") or get_run_knob("shard")
    if shard:
        add_comparability_reason(result, f"sharded run (--shard {shard})")
    if result.get("status") != "success":
        add_comparability_reason(result, f"status={result.get('status')}")
    return result
