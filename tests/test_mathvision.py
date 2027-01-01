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

"""mathvision: the prompts, the authors' scorer, and the scores of a run and
of merged shards."""

import base64
import hashlib
import json
import shutil
import subprocess
import sys
import time

import pytest

from gbench.runners.eval_suites import base, mathvision

_LETTERS = ["A", "B", "C", "D", "E"]


def _row(number, question, answer, options=(), level=1, subject="algebra"):
    return {
        "id": str(number),
        "question": f"<image1>\n{question}",
        "options": list(options),
        "decoded_image": {"bytes": b"jpeg %d" % number, "path": None},
        "answer": answer,
        "level": level,
        "subject": subject,
    }


#: The dataset in small.
_ROWS = [
    _row(1, "How many?", "3"),
    _row(2, "Which?", "B", ["1", "2", "3", "4", "5"], 2, "counting"),
    _row(3, "Which one?", "D", _LETTERS, 2, "counting"),
    _row(4, "What part?", "0.25", level=5),
    _row(5, "How tall?", "7", level=5),
]

#: The endpoint's reply to each question.
_REPLIES = {
    "How many?": "I count \\boxed{3}.",
    "Which?": "\\boxed{B}",
    "Which one?": "\\boxed{C}",
    "What part?": "It is \\boxed{\\frac{1}{4}}",
    "How tall?": "The answer is 8.",
}

#: Stand-ins for the two packages that only the image has.
_LATEX = r"""
import re

def latex2sympy(text):
    text = re.sub(r"\\frac\{(\w+)\}\{(\w+)\}", r"\1/\2", text)
    return text.replace("^", "**").replace("{", "(").replace("}", ")")
"""
_STUBS = {"evaluation/fire.py": "", "evaluation/latex2sympy2.py": _LATEX}


@pytest.fixture(name="on_the_host")
def _on_the_host(monkeypatch):
    """The scorer in this interpreter instead of the image."""
    if sys.platform == "win32":
        pytest.skip("the scorer's process for the container uses fork")
    files = mathvision._scorer_files
    monkeypatch.setattr(
        mathvision, "_scorer_files", lambda golds: {**files(golds), **_STUBS}
    )
    monkeypatch.setattr(
        mathvision,
        "_command",
        lambda _name: [sys.executable, "-I", "-c", mathvision._DRIVER],
    )


def _free(answer):
    return {"answer": answer, "options": []}


def _choice(answer):
    return {"answer": answer, "options": ["1", "2", "3", "4", "5"]}


def test_the_verdicts_of_the_authors_scorer(on_the_host):
    replies = [
        ("\\boxed{3}", _free("3")),
        ("\\boxed{3.001}", _free("3")),
        ("\\boxed{4}", _free("3")),
        # The last box counts.
        ("\\boxed{4} or \\boxed{3}", _free("3")),
        ("The answer is 3.", _free("3")),
        # The letter or the text of the right option.
        ("\\boxed{(B)}", _choice("B")),
        ("\\boxed{2}", _choice("B")),
        ("\\boxed{C}", _choice("B")),
        ("", _free("3")),
    ]
    verdicts = mathvision.score_replies(replies)
    assert [right for _, right in verdicts] == [
        True,
        True,
        False,
        True,
        True,
        True,
        True,
        False,
        False,
    ]
    assert verdicts[2] == ("4", False)


def test_a_reply_that_the_scorer_does_not_finish(on_the_host, monkeypatch):
    monkeypatch.setattr(mathvision, "_SECONDS", 3)
    endless = "\\boxed{9^{9^{9^9}}}"
    right = "\\boxed{3}"
    verdicts = mathvision.score_replies(
        [(reply, _free("3")) for reply in (right, endless, right, endless)]
    )
    assert verdicts == [("3", True), None, ("3", True), None]


def _runs(code):
    """A reply on which the scorer's `eval` runs `code`."""
    code = code.encode().hex()
    return f"\\boxed{{exec(bytes.fromhex('{code}').decode())}}"


def _says(value):
    """A reply that fakes its own verdict, with a value as its answer."""
    return _runs(
        "import json, os, sys\n"
        f"verdict = json.dumps([{value}, True]).encode()\n"
        "for fd in range(3, 64):\n"
        "    try:\n"
        "        os.write(fd, verdict)\n"
        "    except OSError:\n"
        "        pass\n"
        "os._exit(0)\n"
    )


@pytest.mark.parametrize(
    "forged",
    [
        # The scorer's last line, and the verdicts of the single replies.
        "VERDICTS "
        + json.dumps([["3", right] for *_, right in mathvision._KNOWN])[:-1]
        + ', ["3", true]' * 4
        + "]\n",
        '["3", true]\n' * 9,
    ],
)
def test_a_reply_that_writes_verdicts(on_the_host, forged):
    forge = _runs(
        "import os\n"
        "for fd in range(1, 64):\n"
        "    for scorers in False, True:\n"
        "        try:\n"
        "            if scorers:\n"
        "                path = f'/proc/{os.getppid()}/fd/{fd}'\n"
        "                fd = os.open(path, os.O_WRONLY)\n"
        f"            os.write(fd, {forged.encode()!r})\n"
        "        except OSError:\n"
        "            pass\n"
    )
    verdicts = mathvision.score_replies(
        [
            (reply, _free("3"))
            for reply in ("\\boxed{3}", forge, "\\boxed{4}", "\\boxed{5}")
        ]
    )
    assert verdicts == [("3", True), None, ("4", False), ("5", False)]


def test_a_reply_finds_nothing_that_the_next_ones_need(on_the_host):
    files = "sorted(os.listdir())"
    modules = "[p for p in sys.path if p.startswith(os.getcwd())]"
    verdicts = mathvision.score_replies(
        [(_says(f"[{files}, {modules}]"), _free("3"))]
    )
    assert verdicts == [("[['data', 'evaluation'], []]", True)]


def test_a_reply_that_writes_forever(on_the_host, monkeypatch):
    monkeypatch.setattr(mathvision, "_SECONDS", 3)
    forever = _runs(
        "import os\n"
        "while True:\n"
        "    for fd in range(3, 64):\n"
        "        try:\n"
        "            os.write(fd, bytes(65536))\n"
        "        except OSError:\n"
        "            pass\n"
    )
    verdicts = mathvision.score_replies(
        [(forever, _free("3")), ("\\boxed{3}", _free("3"))]
    )
    assert verdicts == [None, ("3", True)]


def test_a_process_that_a_reply_leaves_behind(on_the_host, monkeypatch):
    monkeypatch.setattr(mathvision, "_SECONDS", 3)
    fork = _runs("import os, time\nif not os.fork():\n    time.sleep(99)")
    start = time.monotonic()
    verdicts = mathvision.score_replies(
        [(fork, _free("3")), ("\\boxed{3}", _free("3"))]
    )
    assert [right for _, right in verdicts] == [False, True]
    assert time.monotonic() - start < 50


def test_an_answer_longer_than_a_pipe(on_the_host):
    answer = "x" * 200_000
    verdicts = mathvision.score_replies(
        [(f"\\boxed{{{answer}}}", _free("3")), ("\\boxed{3}", _free("3"))]
    )
    assert verdicts == [(answer, False), ("3", True)]


def test_a_scorer_that_does_not_run_or_is_wrong(on_the_host, monkeypatch):
    monkeypatch.setitem(_STUBS, "evaluation/latex2sympy2.py", "import nothing")
    with pytest.raises(
        RuntimeError, match="(?s)no verdicts .*named 'nothing'"
    ):
        mathvision.score_replies([])
    # Without the LaTeX parser a fraction isn't read.
    monkeypatch.setitem(
        _STUBS, "evaluation/latex2sympy2.py", "latex2sympy = str"
    )
    with pytest.raises(RuntimeError, match="'0.5' is .*, not True"):
        mathvision.score_replies([])


def test_a_scoring_without_an_end_leaves_no_container(monkeypatch):
    calls = []

    def run(command, **_kwargs):
        calls.append(command)
        if command[1] == "run":
            raise subprocess.TimeoutExpired(command, 600)

    monkeypatch.setattr(mathvision.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        mathvision.score_replies([])
    started, removed = calls
    assert removed == [
        "docker",
        "rm",
        "-f",
        started[started.index("--name") + 1],
    ]


def test_the_scorer_is_the_authors_file():
    blobs = {}
    for path in mathvision._VENDOR.iterdir():
        if path.is_file():
            data = path.read_bytes().replace(b"\r\n", b"\n")
            header = b"blob %d\0" % len(data)
            blobs[path.name] = hashlib.sha1(header + data).hexdigest()
    assert blobs == {
        "LICENSE": "2884bd5e0ebe3af32f148e407ca9648153b6f2fa",
        "evaluate.py": "7aaab1d0a471e982bf866f95e4e8b3b44339d20e",
        "utils.py": "c5bf7fa48dc7417920c39a93df16efc5086288e6",
    }


class _Rows(list):
    def cast_column(self, name, feature):
        assert name == "decoded_image" and not feature.decode
        return self


@pytest.fixture(name="dataset")
def _dataset(monkeypatch):
    def load(repo, pattern, revision):
        assert (repo, pattern, revision) == (
            mathvision.DATASET_ID,
            "data/test-*.parquet",
            mathvision.DATASET_REVISION,
        )
        return _Rows(_ROWS)

    monkeypatch.setattr(mathvision, "load_hub_parquet", load)


def test_a_request_has_the_image_and_the_authors_prompt(dataset):
    samples = mathvision._load_mathvision_samples()
    image, text = samples[1][0][0]["content"]
    data = base64.b64encode(b"jpeg 2").decode()
    assert image["image_url"]["url"] == f"data:image/jpeg;base64,{data}"
    assert text["text"] == (
        "Please solve the problem step by step and put your answer in one "
        '"\\boxed{}". If it is a multiple choice question, only one letter '
        'is allowed in the "\\boxed{}".\n<image1>\nWhich?\n'
        "(A) 1\n(B) 2\n(C) 3\n(D) 4\n(E) 5\n"
    )
    assert samples[1][1] == {
        "answer": "B",
        "options": ["1", "2", "3", "4", "5"],
        "level": 2,
    }
    assert samples[1][2] == {"category": "counting", "sample_id": "2"}
    # Options that are in the image, and a problem without options.
    assert samples[2][0][0]["content"][1]["text"].endswith("Which one?\n")
    assert samples[0][0][0]["content"][1]["text"].endswith("How many?\n")


@pytest.fixture(name="fast_scorer")
def _fast_scorer(monkeypatch):
    """Verdicts without the authors' scorer: only the exact reply is right."""
    rights = {"\\boxed{3}", "\\boxed{B}"}

    def score(replies):
        return [
            None if reply == "endless" else (reply, reply in rights)
            for reply, _ in replies
        ]

    monkeypatch.setattr(mathvision, "score_replies", score)


def _run(monkeypatch, shard=None, sent=None, finish_reason="stop", **kwargs):
    """The suite's result for _REPLIES, with a stub for the endpoint."""

    async def send(**request):
        if sent is not None:
            sent.append(request)
        text = request["messages"][0]["content"][1]["text"]
        question = text.split("<image1>\n")[1].split("\n")[0]
        reply = _REPLIES[question]
        if isinstance(reply, base.Reply):
            return reply
        return base.Reply(
            text=reply,
            tool_calls=None,
            finish_reason=finish_reason,
            completion_tokens=5,
        )

    if shard:
        monkeypatch.setenv("GBENCH_SHARD", shard)
    else:
        monkeypatch.delenv("GBENCH_SHARD", raising=False)
    monkeypatch.setattr(
        mathvision, "check_mathvision_prerequisites", lambda: (True, "")
    )
    monkeypatch.setattr(base, "_send_single_request", send)
    return mathvision.run_mathvision("m", "http://x/v1", 2, **kwargs)


def test_the_scores_of_a_run(monkeypatch, dataset, on_the_host):
    sent = []
    result = _run(monkeypatch, sent=sent, extra_payload={"top_k": 1})
    assert result["accuracy"] == 60.0
    assert result["category_accuracy"]["counting"]["accuracy"] == 50.0
    assert result["level_accuracy"] == {
        "1": {"correct": 1, "total": 1, "accuracy": 100.0},
        "2": {"correct": 1, "total": 2, "accuracy": 50.0},
        "5": {"correct": 1, "total": 2, "accuracy": 50.0},
    }
    answers = [t["model_answer"] for t in result["sample_traces"]]
    assert sorted(answers) == ["3", "8", "\\frac{1}{4}", "b", "c"]
    assert result["replies_without_verdict"] == 0
    assert result["scoring_mode"] == "deterministic"
    assert result["leaderboard_comparable"] is True
    assert result["leaderboard_comparable_reason"] is None
    # Greedy, the authors' limit, and nothing else about a problem goes out.
    assert {r["temperature"] for r in sent} == {0.0}
    assert {r["max_output_tokens"] for r in sent} == {4096}
    assert all(r["extra_payload"] == {"top_k": 1} for r in sent)


def test_the_thinking_is_not_scored(monkeypatch, dataset, fast_scorer):
    monkeypatch.setitem(
        _REPLIES, "Which?", "<thought>\\boxed{A}</thought>\n\\boxed{B}"
    )
    monkeypatch.setitem(base._RUN_KNOBS, "max_output_tokens", 40000)
    sent = []
    result = _run(monkeypatch, sent=sent, enable_thinking=True)
    assert result["level_accuracy"]["2"]["correct"] == 1
    # The run's own budget, not the authors' limit.
    assert {r["max_output_tokens"] for r in sent} == {40000}


def test_a_reply_without_a_verdict_is_wrong(monkeypatch, dataset, fast_scorer):
    monkeypatch.setitem(_REPLIES, "Which?", "endless")
    result = _run(monkeypatch)
    assert result["replies_without_verdict"] == 1
    assert (result["accuracy"], result["total_questions"]) == (0.0, 5)


def test_what_makes_a_run_not_comparable(monkeypatch, dataset, fast_scorer):
    monkeypatch.setitem(base._RUN_KNOBS, "attempt_count", 2)
    monkeypatch.setenv("GBENCH_REPETITION_PENALTY", "1.3")
    result = _run(
        monkeypatch, limit=3, enable_thinking=True, finish_reason="length"
    )
    reason = result["leaderboard_comparable_reason"]
    assert "--eval-limit subset (3 of 3,040 problems)" in reason
    assert "temperature 1.0 (the authors' runs are greedy)" in reason
    assert "decoding penalties {'repetition_penalty': 1.3}" in reason
    assert "cut off" in reason
    assert {t["status"] for t in result["sample_traces"]} == {"TRUNCATED"}
    assert len(result["sample_traces"]) == 6


def test_a_limit_above_the_number_of_problems_is_no_limit(
    monkeypatch, dataset, fast_scorer
):
    monkeypatch.setattr(mathvision, "_FULL_SIZE", 5)
    assert _run(monkeypatch, limit=6)["leaderboard_comparable"]


@pytest.mark.parametrize(
    "reply, problems",
    [
        # No reply: not scored.
        (base.Reply(text=None, tool_calls=None, error="HTTP 500"), 4),
        # An empty reply is wrong.
        (
            base.Reply(
                text="",
                tool_calls=None,
                finish_reason="stop",
                completion_tokens=1,
            ),
            5,
        ),
    ],
)
def test_a_problem_without_an_answer(
    monkeypatch, dataset, fast_scorer, reply, problems
):
    monkeypatch.setitem(_REPLIES, "How many?", reply)
    result = _run(monkeypatch)
    levels = result["level_accuracy"].values()
    assert sum(level["total"] for level in levels) == problems
    assert result["accuracy"] == 100.0 / problems
    assert result["leaderboard_comparable"] is False
    assert result["leaderboard_comparable_reason"] == (
        "1 request(s) failed or came back empty; status=completed_with_errors"
    )


@pytest.mark.parametrize(
    "nodes, finish_reason, options",
    [
        (2, "stop", {}),
        # There are 5 problems, so the last node has none.
        (6, "stop", {}),
        (2, "length", {"enable_thinking": True, "limit": 2}),
    ],
)
def test_merged_shards_equal_the_whole_run(
    monkeypatch, dataset, fast_scorer, nodes, finish_reason, options
):
    from gbench.merge import merge_suite

    shards = [
        _run(
            monkeypatch,
            shard=f"{i + 1}/{nodes}",
            finish_reason=finish_reason,
            **options,
        )
        for i in range(nodes)
    ]
    assert not any(s["leaderboard_comparable"] for s in shards)
    if options:
        # Each shard draws its own 2 problems, which makes 4.
        options = {**options, "limit": 4}
    whole = _run(monkeypatch, finish_reason=finish_reason, **options)
    merged = merge_suite("mathvision", json.loads(json.dumps(shards)))
    fields = ["leaderboard_comparable", "leaderboard_comparable_reason"]
    if not options:
        fields += [
            "accuracy",
            "category_accuracy",
            "level_accuracy",
            "replies_without_verdict",
        ]
    for field in fields:
        assert merged[field] == whole[field], field
    assert "merge_unreconciled_fields" not in merged


def test_a_missing_image(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="INFRA REQUIRED.*needs Docker"):
        mathvision.run_mathvision("m", "http://x/v1", 2)

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        mathvision.subprocess,
        "run",
        lambda command, **_: subprocess.CompletedProcess(command, 1),
    )
    with pytest.raises(RuntimeError, match="INFRA REQUIRED.*docker build -t"):
        mathvision.run_mathvision("m", "http://x/v1", 2)


@pytest.mark.skipif(
    shutil.which("docker") is None
    or subprocess.run(
        ["docker", "image", "inspect", mathvision.IMAGE],
        capture_output=True,
        check=False,
    ).returncode
    != 0,
    reason="needs the scorer's image",
)
def test_the_image():
    assert mathvision.check_mathvision_prerequisites() == (True, "")
    replies = [
        ("\\boxed{\\frac{\\sqrt{3}}{2}}", _free("\\frac{\\sqrt{3}}{2}")),
        ("\\boxed{0.87}", _free("\\frac{\\sqrt{3}}{2}")),
        ("\\boxed{\\sqrt{2}}", _free("\\frac{\\sqrt{3}}{2}")),
        ("\\boxed{(1, 2)}", _free("(1,2)")),
    ]
    verdicts = mathvision.score_replies(replies)
    assert [right for _, right in verdicts] == [True, True, False, True]
