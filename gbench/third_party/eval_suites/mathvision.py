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
#
# Evaluation Suite: mathvision
# Description: MATH-Vision (3,040 competition problems with an image)

"""gbench native built-in runner for mathvision (Multimodal & Vision).

MATH-Vision (arXiv:2402.14804, NeurIPS 2024 Datasets & Benchmarks): 3,040
problems with an image from math competitions, half of them multiple choice.

- A request has the image and the authors' step-by-step prompt, as in their
  models/Qwen-VL.py.
- The authors' scorer, vendored in _mathvision_vendor, finds the answer in the
  reply and compares it with the key. It runs in the local image
  gbench-mathvision:96ba5622, because its LaTeX parser needs an older antlr
  runtime than gbench has, and because it runs `eval` on parts of the reply.
- `accuracy` is the share of all problems with a right answer.

Sampling: greedy with at most 4,096 output tokens, as in models/Gemini.py.
With `--thinking`, temperature 1.0 and the run's own token budget. Override
the temperature with --temperature or GBENCH_MATHVISION_TEMPERATURE.
"""

import asyncio
import base64
import json
import logging
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .base import (
    OfficialSampling,
    finalize_shard_fields,
    is_scored,
    run_eval_suite,
    strip_thinking_tags,
)
from .dataset_utils import load_hub_parquet
from .metrics import record_budget_cutoffs
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

PILLAR = "Multimodal & Vision"
DOCS_URL = "docs/evals/mathvision.md"

DATASET_ID = "MathLLMs/MathVision"
DATASET_REVISION = "11fe880400c565c9ce3674c458227973f85452d8"
_FULL_SIZE = 3040

#: max_tokens in models/Gemini.py.
_MAX_TOKENS = 4096

OFFICIAL_SAMPLING = OfficialSampling(
    reference=("models/Gemini.py of github.com/mathllm/MATH-V at commit "
               "96ba5622: temperature 0.0, 4,096 output tokens"),
    temperature=0.0,
    max_tokens=_MAX_TOKENS)

#: geninput() of models/Qwen-VL.py.
INSTRUCTION = (
    'Please solve the problem step by step and put your answer in one '
    '"\\boxed{}". If it is a multiple choice question, only one letter is '
    'allowed in the "\\boxed{}".\n')

IMAGE = "gbench-mathvision:96ba5622"
_BUILD = f"docker build -t {IMAGE} -f docker/mathvision.Dockerfile docker"
_VENDOR = Path(__file__).with_name("_mathvision_vendor")

#: Runs in the image and scores every reply with the authors' evaluate(), in a
#: process of its own, because that runs `eval` on parts of the reply. These
#: processes can't write the driver's output: it is closed there, also through
#: /proc (PR_SET_DUMPABLE, as in lcb.py). Each one ends with its verdict, or
#: after `seconds`: `eval` doesn't come back from an answer like 9^{9^{9^9}}.
_DRIVER = r'''
import ctypes, json, os, select, signal, sys, tempfile, time

output = os.dup(1)
os.dup2(2, 1)
if sys.platform == "linux" and ctypes.CDLL(None).prctl(4, 0, 0, 0, 0):
    raise OSError("prctl(PR_SET_DUMPABLE, 0) failed")
job = json.load(sys.stdin)
os.chdir(tempfile.mkdtemp())
for path, text in job["files"].items():
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
sys.path.insert(0, os.path.abspath("evaluation"))
import evaluate
del sys.path[0]
evaluate.tqdm = lambda lines, desc: lines

def score(number):
    line = {"id": number, "response": job["replies"][number]}
    evaluate.load_jsonl = lambda path: [line]
    evaluate.save_jsonl = lambda path, lines, t_stamp: None
    evaluate.evaluate("", True)
    return line["model_answer"], line["correct"]

def verdict(number):
    source, sink = os.pipe()
    child = os.fork()
    if child == 0:
        try:
            os.setsid()
            signal.alarm(job["seconds"] + 5)  # if the driver is gone by then
            os.close(output)
            os.close(source)
            with os.fdopen(sink, "w") as f:
                json.dump(score(number), f)
        finally:
            os._exit(0)
    os.close(sink)
    end = time.monotonic() + job["seconds"]
    text = b""
    while (len(text) < 2**24 and (left := end - time.monotonic()) > 0
           and select.select([source], [], [], left)[0]):
        part = os.read(source, 65536)
        if not part:
            break
        text += part
    os.close(source)
    for kill in os.killpg, os.kill:
        try:
            kill(child, signal.SIGKILL)
        except OSError:
            pass
    os.waitpid(child, 0)
    try:
        answer, right = json.loads(text)
        return str(answer), bool(right)
    except Exception:
        return None

verdicts = [verdict(number) for number in range(len(job["replies"]))]
with os.fdopen(output, "w") as f:
    f.write("VERDICTS " + json.dumps(verdicts) + "\n")
'''

#: Seconds for one reply. The authors' scorer needs a few milliseconds.
_SECONDS = 30

#: Replies with a known verdict, scored before a run and along with its
#: replies. The second one needs the LaTeX parser.
_KNOWN: List[Tuple[str, Dict[str, Any], bool]] = [
    ("The answer is \\boxed{B}.",
     {"answer": "B", "options": ["1", "2", "3", "4", "5"]}, True),
    ("So the area is $\\boxed{\\frac{1}{2}}$.",
     {"answer": "0.5", "options": []}, True),
    ("\\boxed{7}", {"answer": "8", "options": []}, False),
]


def _command(name: str) -> List[str]:
    return ["docker", "run", "--rm", "-i", "--init", "--pull", "never",
            "--name", name, "--label", "org.gbench.suite=mathvision",
            "--network", "none",
            "--read-only", "--tmpfs", "/tmp:rw,size=256m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--memory", "4g", "--pids-limit", "256", "--user", "65534:65534",
            IMAGE, "python", "-I", "-c", _DRIVER]


def _scorer_files(golds: List[Dict[str, Any]]) -> Dict[str, str]:
    """What the scorer finds in its working directory."""
    files = {f"evaluation/{name}": (_VENDOR / name).read_text(encoding="utf-8")
             for name in ("evaluate.py", "utils.py")}
    files["data/test.jsonl"] = "\n".join(
        json.dumps({"id": number, "answer": gold["answer"],
                    "options": gold["options"]})
        for number, gold in enumerate(golds))
    return files


def score_replies(
    replies: List[Tuple[str, Dict[str, Any]]],
) -> List[Optional[Tuple[str, bool]]]:
    """The answer that the authors' scorer finds in each reply and whether it
    is right, or None if the scorer didn't come to a verdict."""
    known = [(reply, gold) for reply, gold, _ in _KNOWN]
    golds = [gold for _, gold in known + replies]
    job = json.dumps({"files": _scorer_files(golds), "seconds": _SECONDS,
                      "replies": [reply for reply, _ in known + replies]})
    name = f"gbench-mathvision-{uuid.uuid4().hex[:12]}"
    try:
        run = subprocess.run(
            _command(name), input=job.encode(), capture_output=True,
            check=False, timeout=600 + _SECONDS * len(golds))
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True,
                       timeout=60, check=False)
        raise
    for line in run.stdout.decode("utf-8", "replace").splitlines():
        if line.startswith("VERDICTS "):
            verdicts = [v and (v[0], v[1])
                        for v in json.loads(line[len("VERDICTS "):])]
            break
    else:
        raise RuntimeError(
            f"mathvision: the scorer gave no verdicts (exit {run.returncode})"
            f": {run.stderr.decode('utf-8', 'replace')[-800:]}")
    for (reply, gold, right), verdict in zip(_KNOWN, verdicts):
        if verdict is None or verdict[1] != right:
            raise RuntimeError(
                f"mathvision: the scorer's verdict on {reply!r} for the "
                f"answer {gold['answer']!r} is {verdict}, not {right}")
    return verdicts[len(known):]


def check_mathvision_prerequisites() -> Tuple[bool, str]:
    """Whether the scorer runs here, and what is missing if it doesn't."""
    if not shutil.which("docker"):
        return False, "the scorer needs Docker, which is not installed."
    try:
        found = subprocess.run(
            ["docker", "image", "inspect", IMAGE], capture_output=True,
            timeout=60, check=False).returncode == 0
        if not found:
            return False, (f"the scorer's image {IMAGE} is not here. Build it "
                           f"with `{_BUILD}`.")
        score_replies([])
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
        return False, f"the scorer's image {IMAGE} doesn't work: {e}"
    return True, ""


def _prompt(row: Dict[str, Any]) -> str:
    """geninput() of models/Qwen-VL.py."""
    options = ""
    # Options that are only letters are in the image.
    if row["options"] and "".join(row["options"]) != "ABCDE":
        options = "".join(f"({letter}) {option}\n" for letter, option
                          in zip("ABCDE", row["options"], strict=True))
    return f"{INSTRUCTION}{row['question']}\n{options}"


def _load_mathvision_samples() -> List[Tuple[List[Dict[str, Any]], Any,
                                             Dict[str, Any]]]:
    from datasets import Image

    rows = load_hub_parquet(DATASET_ID, "data/test-*.parquet",
                            revision=DATASET_REVISION)
    samples = []
    # The original JPEG bytes, all of a row's images merged into one.
    for row in rows.cast_column("decoded_image", Image(decode=False)):
        image = base64.b64encode(row["decoded_image"]["bytes"]).decode()
        samples.append((
            [{"role": "user", "content": [
                {"type": "image_url", "image_url": {
                    "url": f"data:image/jpeg;base64,{image}"}},
                {"type": "text", "text": _prompt(row)}]}],
            {"answer": row["answer"], "options": row["options"],
             "level": row["level"]},
            {"category": row["subject"], "sample_id": row["id"]}))
    return samples


async def _score(traces: List[Dict[str, Any]]) -> None:
    scored = [t for t in traces if is_scored(t)]
    verdicts = await asyncio.to_thread(score_replies, [
        (strip_thinking_tags(t["response_text"]), t["gold_answer"])
        for t in scored])
    for trace, verdict in zip(scored, verdicts, strict=True):
        trace["model_answer"], trace["is_correct"] = verdict or (None, False)
        if trace["status"] == "PENDING_JUDGE":
            trace["status"] = ("TRUNCATED" if trace["health"] in
                               ("truncated", "looping") else "OK")


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """The suite's result from base's, or from the merged shards' (see
    merge_shards)."""
    result["dataset"] = f"{DATASET_ID}@{DATASET_REVISION}"
    result["metric"] = "accuracy (%) over all problems"
    by_level: Dict[int, List[bool]] = {}
    for trace in result["sample_traces"]:
        if is_scored(trace):
            by_level.setdefault(trace["gold_answer"]["level"], []).append(
                bool(trace["is_correct"]))
    result["level_accuracy"] = {
        str(level): {"correct": sum(v), "total": len(v),
                     "accuracy": round(sum(v) / len(v) * 100.0, 2)}
        for level, v in sorted(by_level.items())}
    result["replies_without_verdict"] = sum(
        is_scored(t) and t.get("model_answer") is None
        for t in result["sample_traces"])

    reasons = []
    plan = result["eval_limit_plan"]
    if plan["limit"] and plan["samples"] < _FULL_SIZE:
        reasons.append(f"--eval-limit subset ({plan['samples']:,} of "
                       f"{_FULL_SIZE:,} problems)")
    if not result["official_sampling"]["temperature_matches_official"]:
        reasons.append(f"temperature {result['temperature']} (the authors' "
                       "runs are greedy)")
    if result.get("decoding_penalties"):
        reasons.append(f"decoding penalties {result['decoding_penalties']}")
    # A request without a reply is not scored, an empty reply is wrong.
    lost = result.get("empty_responses", 0) + sum(
        bool(t.get("harness_error")) for t in result["sample_traces"])
    if lost:
        reasons.append(f"{lost} request(s) failed or came back empty")
    cut_off = record_budget_cutoffs(result)
    if cut_off:
        reasons.append(cut_off)
    if result["status"] != "success":
        reasons.append(f"status={result['status']}")
    result["leaderboard_comparable"] = not reasons
    result["leaderboard_comparable_reason"] = "; ".join(reasons) or None
    return finalize_shard_fields(result)


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """gbench --merge: the scores and the reasons over the union."""
    from ...merge import merge_and_finish
    return merge_and_finish("mathvision", results, _finish)


def run_mathvision(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Execute mathvision native built-in evaluation suite."""
    works, reason = check_mathvision_prerequisites()
    if not works:
        raise infra_required("mathvision", reason, DOCS_URL)
    return _finish(run_eval_suite(
        eval_name="mathvision",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=_load_mathvision_samples(),
        async_eval_fn=_score,
        declared_scoring_mode="deterministic",
        supports_attempts=True,  # each reply is scored on its own
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=kwargs.get("limit"),
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    ))
