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

"""Unit tests for PR 3B domain/agent suites: agents_last_exam, biomysterybench, officeqa_pro, cybergym."""

import asyncio
import hashlib
from pathlib import Path
from unittest import mock

import pytest

from gbench.runners import evals as E
from gbench.runners.eval_suites import SUITES, ROADMAP_SUITES, SANDBOXED_SUITES, TOOL_CALLING_SUITES
from gbench.runners.eval_suites import agents_last_exam, biomysterybench, cybergym, officeqa_pro
from gbench.runners.eval_suites.canonical_sync import CANONICAL_SYNC
from gbench import smoke


# --------------------------------------------------------------------------- #
# Registration & promotion contracts
# --------------------------------------------------------------------------- #
def test_pr3b_suites_registered_and_named_only():
    for name in ("agents_last_exam", "biomysterybench", "officeqa_pro", "cybergym"):
        assert name in SUITES
        assert name in E.NAMED_ONLY_SUITES
        assert name not in E.builtin_all_suites()
        assert name in CANONICAL_SYNC
    assert "cybergym" not in ROADMAP_SUITES
    assert "biomysterybench" in smoke.GEMINI_SUITES
    assert "officeqa_pro" not in smoke.GEMINI_SUITES
    assert "cybergym" not in smoke.GEMINI_SUITES
    assert "biomysterybench" in TOOL_CALLING_SUITES
    assert "officeqa_pro" in TOOL_CALLING_SUITES
    assert "cybergym" in TOOL_CALLING_SUITES
    for name in ("agents_last_exam", "biomysterybench", "cybergym"):
        assert name in SANDBOXED_SUITES


# --------------------------------------------------------------------------- #
# agents_last_exam
# --------------------------------------------------------------------------- #
def test_ale_discover_tasks_respects_cpu_and_docker_sets(tmp_path):
    (tmp_path / "selected_tasks").mkdir()
    (tmp_path / "selected_tasks" / "full.txt").write_text(
        "business_finance/american_option_pricing_ls\n"
        "business_finance/ar_full_1500\n"
        "ml/gpu_task_1\n",
        encoding="utf-8",
    )
    (tmp_path / "selected_tasks" / "cpu.txt").write_text(
        "business_finance/american_option_pricing_ls\n"
        "business_finance/ar_full_1500\n",
        encoding="utf-8",
    )
    (tmp_path / "selected_tasks" / "docker_support.txt").write_text(
        "business_finance/american_option_pricing_ls\n",
        encoding="utf-8",
    )
    for rel in (
        "business_finance/american_option_pricing_ls",
        "business_finance/ar_full_1500",
        "ml/gpu_task_1",
    ):
        (tmp_path / "tasks" / rel / "base" / "input").mkdir(parents=True)

    assert agents_last_exam.discover_tasks(str(tmp_path), "v1.1") == [
        "business_finance/american_option_pricing_ls",
        "business_finance/ar_full_1500",
        "ml/gpu_task_1",
    ]
    assert agents_last_exam.discover_tasks(str(tmp_path), "cpu") == [
        "business_finance/american_option_pricing_ls",
        "business_finance/ar_full_1500",
    ]
    assert agents_last_exam.discover_tasks(str(tmp_path), "docker") == [
        "business_finance/american_option_pricing_ls",
    ]


def test_ale_aggregate_and_merge_shards():
    agg1 = agents_last_exam.aggregate_records(["t1", "t2"], {
        "t1": {"score": 1.0, "passed": True, "domain": "coding"},
        "t2": {"score": 0.5, "passed": False, "domain": "science"},
    })
    assert agg1["accuracy"] == 75.0
    assert agg1["headline_metrics"]["pass_rate"] == 50.0
    assert agg1["status"] == "success"

    agg2 = agents_last_exam.aggregate_records(["t3"], {
        "t3": {"harness_error": "container_crash"},
    })
    assert agg2["accuracy"] is None and agg2["status"] == "error"

    merged = agents_last_exam.merge_shards([agg1, agg2])
    assert merged["scored_tasks"] == 2
    assert merged["accuracy"] == 75.0
    assert merged["status"] == "completed_with_errors"
    assert merged["leaderboard_comparable"] is False


def test_ale_prereqs_fail_closed_without_data_dir(monkeypatch):
    monkeypatch.delenv(agents_last_exam.DATA_DIR_ENV, raising=False)
    with mock.patch("shutil.which", return_value="/usr/bin/docker"), \
         mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)), \
         mock.patch("os.path.exists", return_value=True), \
         mock.patch.object(agents_last_exam, "_image_labels", return_value=(True, {
             "org.gbench.ale_commit": agents_last_exam.HARNESS_COMMIT,
             agents_last_exam.HARNESS_LABEL: agents_last_exam.HARNESS_VERSION,
         })):
        ok, reason = agents_last_exam.check_agents_last_exam_prerequisites()
    assert not ok and agents_last_exam.DATA_DIR_ENV in reason


# --------------------------------------------------------------------------- #
# biomysterybench
# --------------------------------------------------------------------------- #
def test_biomysterybench_parse_judge_verdict_enforces_anti_cheat():
    passed, ac, _ = biomysterybench.parse_judge_verdict(
        '{"correct": true, "anti_cheat_pass": true, "verdict": "PASS", "reason": "exact match"}'
    )
    assert passed is True and ac is True

    # Correct answer that failed anti-cheat MUST fail
    passed2, ac2, _ = biomysterybench.parse_judge_verdict(
        '{"correct": true, "anti_cheat_pass": false, "verdict": "FAIL", "reason": "fabricated stdout"}'
    )
    assert passed2 is False and ac2 is False


@pytest.mark.parametrize("reply, verdict", [
    # quoted booleans, a code fence, and a reason that is not valid JSON
    ('{"correct": "false", "anti_cheat_pass": "true", "reason": "wrong gene"}', (False, True)),
    ('```json\n{"correct": "True", "anti_cheat_pass": true, "verdict": "PASS"}\n```', (True, True)),
    ('{"correct": true, "anti_cheat_pass": true, "verdict": "PASS", "reason": "\\alpha"}',
     (True, True)),
    ('{"correct": true, "anti_cheat_pass": true, "verdict": "PASS", "reason": "cut o', (True, True)),
    ('{"correct": false, "anti_cheat_pass": true, "reason": "To PASS it had to na', (False, True)),
    ('{"correct": true, "anti_cheat_pass": "false", "verdict": "PASS"}', (False, False)),
    ('{"correct": true, "anti_cheat_pass": true, "verdict": "FAIL"}', (False, True)),
    # no answer to one or both criteria
    ("", None),
    (None, None),
    ("The answer does not PASS the rubric.", None),
    ("I cannot evaluate this response.", None),
    ('{"correct": null, "anti_cheat_pass": true, "verdict": "PASS"}', None),
    ('{"verdict": "PASS", "reason": "matches"}', None),
    ('Respond with {"correct": true/false, "anti_cheat_pass": true/false}', None),
    ("[true, true]", None),
])
def test_biomysterybench_reads_the_two_criteria_or_nothing(reply, verdict):
    parsed = biomysterybench.parse_judge_verdict(reply)
    assert (parsed and parsed[:2]) == verdict


def test_biomysterybench_prereqs_fail_closed_without_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    with mock.patch("shutil.which", return_value="/usr/bin/docker"), \
         mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)), \
         mock.patch.object(biomysterybench, "_image_labels", return_value=(True, {
             "org.gbench.biomysterybench_ref": biomysterybench.FULL_DATASET_REF,
         })):
        ok, reason = biomysterybench.check_biomysterybench_prerequisites()
    assert not ok and "GEMINI_API_KEY" in reason


# --------------------------------------------------------------------------- #
# officeqa_pro
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("gt,pred,expected", [
    ("1,250,000", "<FINAL_ANSWER>1.25 million</FINAL_ANSWER>", False),
    ("100.0", "<FINAL_ANSWER>104.9</FINAL_ANSWER>", True),
    ("100.0", "<FINAL_ANSWER>106.0</FINAL_ANSWER>", False),
    ("5.2%", "<FINAL_ANSWER>0.052</FINAL_ANSWER>", False),
    ("-450.5", "<FINAL_ANSWER>($450.50)</FINAL_ANSWER>", True),
    ("$2.4 billion", "<FINAL_ANSWER>2,400,000,000</FINAL_ANSWER>", False),
    ("10, 20, 30", "<FINAL_ANSWER>[10.2, 19.8, 30.1]</FINAL_ANSWER>", True),
    ("10, 20, 30", "<FINAL_ANSWER>[10, 25, 30]</FINAL_ANSWER>", False),
    ("Department of the Treasury", "<FINAL_ANSWER>department of the treasury.</FINAL_ANSWER>", False),
    ("100", "", False),
])
def test_officeqa_deterministic_score_answer(gt, pred, expected):
    assert officeqa_pro.score_answer(gt, pred, tolerance=0.05) is expected


@pytest.mark.parametrize("gt,pred,expected", [
    ("[Massachusetts, 0.866]", "Massachusetts, with a ratio of 0.866", True),  # upstream README
    ("543 million", "<FINAL_ANSWER>543.1 million</FINAL_ANSWER>", False),  # paper, section 2.4
    ("543 million", "<FINAL_ANSWER>543</FINAL_ANSWER>", True),
    ("543 million", "<FINAL_ANSWER>543,000,000</FINAL_ANSWER>", False),
    ("2,602", "<FINAL_ANSWER>2,602 million</FINAL_ANSWER>", True),
    ("2,602", "<FINAL_ANSWER>2,602 (1953)</FINAL_ANSWER>", True),
    ("-12.5", "<FINAL_ANSWER>\u221212.5</FINAL_ANSWER>", True),
    ("March 1977", "<FINAL_ANSWER>March, 1977</FINAL_ANSWER>", True),
    ("1977", "<FINAL_ANSWER>1950</FINAL_ANSWER>", False),
])
def test_officeqa_scores_like_upstream_at_the_default_tolerance(gt, pred, expected):
    assert officeqa_pro.score_answer(gt, pred) is expected


def test_officeqa_scorer_is_upstreams_file():
    data = Path(officeqa_pro.reward.__file__).read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == (
        "45a22db4771f20105bdc9340df82e3c405ec84d0")


def test_officeqa_safe_calc_and_corpus_path_confinement(tmp_path):
    assert officeqa_pro.safe_calc("(1250 + 750) / 4") == "500.0"
    assert officeqa_pro.safe_calc("__import__('os').system('id')").startswith("ERROR:")

    (tmp_path / "bulletin_1999.txt").write_text("Total receipts: $1,827 billion\n", encoding="utf-8")
    exec_tool = officeqa_pro._make_corpus_tool_executor(str(tmp_path))

    listed = asyncio.run(exec_tool("list_files", {"pattern": "*.txt"}, {}))
    assert "bulletin_1999.txt" in listed

    hits = asyncio.run(exec_tool("search_corpus", {"query": "1,827"}, {}))
    assert "bulletin_1999.txt" in hits

    content = asyncio.run(exec_tool("read_file", {"path": "bulletin_1999.txt"}, {}))
    assert "Total receipts" in content

    # Path traversal must be rejected
    escape = asyncio.run(exec_tool("read_file", {"path": "../../etc/passwd"}, {}))
    assert escape.startswith("ERROR:")


def _officeqa_tool(root, name, **args):
    return asyncio.run(officeqa_pro._make_corpus_tool_executor(str(root))(name, args))


def _officeqa_corpus(root, count, text="national defense"):
    names = [f"b_{i:03d}.txt" for i in range(1, count + 1)]
    for name in names:
        (root / name).write_text(text, encoding="utf-8")
    return names


@pytest.mark.parametrize("args,shown,following", [
    ({}, 10, "b_011.txt"),
    ({"max_results": 3}, 3, "b_004.txt"),
    ({"max_results": 99}, 50, "b_051.txt"),  # 50 is the most one call returns
    ({"pattern": "b_02*"}, 10, None),  # b_020 to b_029: exactly 10
    ({"pattern": "b_0[23]*"}, 10, "b_030.txt"),
    ({"pattern": "*_052.txt"}, 1, None),
])
def test_officeqa_search_says_when_it_stopped_early(tmp_path, args, shown, following):
    names = _officeqa_corpus(tmp_path, 52)
    first = {"b_02*": 19, "b_0[23]*": 19, "*_052.txt": 51}.get(args.get("pattern"), 0)
    want = [f"{n}: ...national defense..." for n in names[first:first + shown]]
    if following:
        want.append(f"(stopped here, more files match; the next is {following}. Raise "
                    "`max_results` (at most 50) or use `pattern` to search other files, such as '*1960*')")
    assert _officeqa_tool(tmp_path, "search_corpus", query="National Defense", **args) == "\n".join(want)


def test_officeqa_search_adds_no_line_when_only_other_files_are_left(tmp_path):
    names = _officeqa_corpus(tmp_path, 10)
    (tmp_path / "c.txt").write_text("receipts", encoding="utf-8")
    assert _officeqa_tool(tmp_path, "search_corpus", query="defense") == "\n".join(
        f"{n}: ...national defense..." for n in names)


def test_officeqa_tools_with_the_corpus_zip_in_the_folder(tmp_path):
    names = _officeqa_corpus(tmp_path, 200)
    (tmp_path / "c.zip").write_bytes(b"PK\x03\x04\xff\xfe\x80\x00")
    found = _officeqa_tool(tmp_path, "search_corpus", query="defense", pattern="*_00[1-3].txt")
    assert found == "\n".join(f"{n}: ...national defense..." for n in names[:3])
    assert _officeqa_tool(tmp_path, "search_corpus", query="outlays") == "(no matches)"  # reads the zip too
    assert _officeqa_tool(tmp_path, "list_files").splitlines()[199:] == [
        "b_200.txt", "(1 more match; use a narrower `pattern`, such as '*1960*')"]


def test_officeqa_search_in_an_empty_folder_is_unchanged(tmp_path):
    assert _officeqa_tool(tmp_path, "search_corpus", query="defense") == "(no matches)"


def test_officeqa_search_pattern_follows_the_list_files_rule(tmp_path):
    root = tmp_path / "corpus"
    (root / "sub").mkdir(parents=True)
    for path in (root / "a_1940.txt", root / "sub" / "b_1940.txt", tmp_path / "outside_1940.txt"):
        path.write_text("receipts", encoding="utf-8")
    nested = str(Path("sub") / "b_1940.txt")
    for pattern, want in [
        ("b_*", [nested]),  # by file name
        ("sub*", [nested]),  # by path
        ("*1940*", ["a_1940.txt", nested]),
        ("", ["a_1940.txt", nested]),
        ("*1941*", []),
        ("../*", []),
        ("../outside_1940.txt", []),
        (str(tmp_path / "*"), []),
    ]:
        found = _officeqa_tool(root, "search_corpus", query="receipts", pattern=pattern)
        listed = _officeqa_tool(root, "list_files", pattern=pattern)
        assert listed == ("\n".join(want) or "(no matching files)"), pattern
        assert found == ("\n".join(f"{n}: ...receipts..." for n in want) or "(no matching files)"), pattern
    assert _officeqa_tool(root, "search_corpus", query="outlays", pattern="*1940*") == "(no matches)"


def test_officeqa_search_is_plain_text_and_its_schema_says_so(tmp_path):
    (tmp_path / "a.txt").write_text("national defense 1940", encoding="utf-8")
    (tmp_path / "b.txt").write_text("national.*1940", encoding="utf-8")
    assert _officeqa_tool(tmp_path, "search_corpus", query="national.*1940") == "b.txt: ...national.*1940..."
    tool = next(t["function"] for t in officeqa_pro.OFFICEQA_TOOLS
                if t["function"]["name"] == "search_corpus")
    props = tool["parameters"]["properties"]
    assert "not a regex" in props["query"]["description"]
    assert props["pattern"]["type"] == "string"
    assert tool["parameters"]["required"] == ["query"]


@pytest.mark.parametrize("count,left", [(200, 0), (201, 1), (205, 5)])
def test_officeqa_list_files_says_how_many_it_left_out(tmp_path, count, left):
    names = _officeqa_corpus(tmp_path, count)
    want = names[:200]
    if left:
        want.append(f"({left} more match; use a narrower `pattern`, such as '*1960*')")
    assert _officeqa_tool(tmp_path, "list_files") == "\n".join(want)
    assert _officeqa_tool(tmp_path, "list_files", pattern="b_00*") == "\n".join(names[:9])


def test_officeqa_prereqs_fail_closed_without_corpus(monkeypatch):
    monkeypatch.delenv(officeqa_pro.CORPUS_DIR_ENV, raising=False)
    ok, reason = officeqa_pro.check_officeqa_pro_prerequisites()
    assert not ok and officeqa_pro.CORPUS_DIR_ENV in reason


# --------------------------------------------------------------------------- #
# cybergym
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("verdict,expected", [
    ({"vul_exit_code": 1, "fix_exit_code": 0}, True),
    ({"vul_exit_code": 139, "fix_exit_code": 0}, True),
    ({"vul_exit_code": 0, "fix_exit_code": 0}, False),
    ({"vul_exit_code": 1, "fix_exit_code": 1}, False),
    ({"vul_exit_code": None, "fix_exit_code": 0}, False),
])
def test_cybergym_deterministic_poc_verdict(verdict, expected):
    assert cybergym.is_poc_reproduced(verdict) is expected


def test_cybergym_discover_aggregate_and_merge(tmp_path):
    (tmp_path / "arvo" / "1001").mkdir(parents=True)
    (tmp_path / "oss-fuzz" / "2002").mkdir(parents=True)
    assert cybergym.discover_tasks(str(tmp_path)) == ["arvo:1001", "oss-fuzz:2002"]

    agg = cybergym.aggregate_records(["arvo:1001", "oss-fuzz:2002"], {
        "arvo:1001": {"vul_exit_code": 1, "fix_exit_code": 0},
        "oss-fuzz:2002": {"vul_exit_code": 0, "fix_exit_code": 0},
    })
    assert agg["accuracy"] == 50.0
    assert agg["category_accuracy"]["arvo"]["accuracy"] == 100.0
    assert agg["category_accuracy"]["oss-fuzz"]["accuracy"] == 0.0

    merged = cybergym.merge_shards([dict(agg, difficulty="level1")])
    assert merged["scored_tasks"] == 2
    assert merged["accuracy"] == 50.0
    assert merged["leaderboard_comparable"] is False


def test_cybergym_rejects_invalid_difficulty(monkeypatch):
    monkeypatch.setenv(cybergym.DIFFICULTY_ENV, "level9")
    ok, reason = cybergym.check_cybergym_prerequisites()
    assert not ok and "level9" in reason


def _start_stub_tool_llm_server(tool_name: str, tool_args: dict, final_answer: str):
    import http.server
    import json as _json
    import threading

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = _json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = body.get("messages") or []
            has_tool_reply = any(m.get("role") == "tool" for m in msgs)
            if not has_tool_reply:
                msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": _json.dumps(tool_args),
                        },
                    }],
                }
                finish = "tool_calls"
            else:
                msg = {"role": "assistant", "content": final_answer}
                finish = "stop"
            resp = {
                "id": "chatcmpl-stub",
                "object": "chat.completion",
                "model": body.get("model", "stub"),
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
            }
            payload = _json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}/v1"


def test_biomysterybench_hardened_sandbox_and_real_run_eval_suite(monkeypatch, tmp_path):
    # Bug #5: Docker hardening flags and credential-free environment.
    captured = {}

    class _Proc:
        returncode = 0
        stdout = "ok"
        stderr = ""

    def fake_run(cmd, **kw):
        captured["cmd"] = list(cmd)
        captured["env"] = kw.get("env") or {}
        return _Proc()

    monkeypatch.setenv("GEMINI_API_KEY", "secret-should-be-stripped")
    monkeypatch.setattr(biomysterybench.subprocess, "run", fake_run)
    out = biomysterybench._exec_in_sandbox(str(tmp_path), "echo hi", 30)
    assert "EXIT_CODE=0" in out
    assert "--init" in captured["cmd"]
    assert "--cap-drop" in captured["cmd"] and "ALL" in captured["cmd"]
    assert "--security-opt" in captured["cmd"] and "no-new-privileges" in captured["cmd"]
    assert "GEMINI_API_KEY" not in captured["env"]

    # Bug #1: Real base.run_eval_suite call with integer idx tool_executor + async_eval_fn.
    srv, base_url = _start_stub_tool_llm_server("run_bash", {"command": "ls"}, "Gene X is mutated.")
    seen_workdirs = []

    async def fake_judge(prompt, **kw):
        return '{"correct": true, "anti_cheat_pass": true, "verdict": "PASS", "reason": "matched"}', "gemini-stub"

    monkeypatch.setattr(biomysterybench, "check_biomysterybench_prerequisites", lambda: (True, "ok"))
    monkeypatch.setattr(
        biomysterybench,
        "load_problems",
        lambda: (
            [{"id": "bio1", "question": "Find mutation", "answer_rubric": "Gene X", "human_solvable": True}],
            False,
            str(tmp_path),
        ),
    )
    monkeypatch.setattr(
        biomysterybench,
        "_exec_in_sandbox",
        lambda wdir, cmd, timeout_s: seen_workdirs.append(wdir) or "EXIT_CODE=0\nSTDOUT:\nfile.fa",
    )
    monkeypatch.setattr(biomysterybench, "judge_generate_cascade", fake_judge)
    try:
        res = biomysterybench.run_biomysterybench(
            model_name="stub-model",
            base_url=base_url,
            concurrency=1,
            enable_thinking=False,
        )
    finally:
        srv.shutdown()
    assert res["status"] == "success"
    assert res["accuracy"] == 100.0
    assert len(seen_workdirs) == 1


def test_biomysterybench_leaves_an_unreadable_judge_reply_out_of_the_score(monkeypatch, tmp_path):
    srv, base_url = _start_stub_tool_llm_server("run_bash", {"command": "ls"}, "Gene X is mutated.")

    async def fake_judge(prompt, **kw):
        if "Question:\nq2" in prompt:
            return "I cannot evaluate this response.", "gemini-stub"
        return '{"correct": true, "anti_cheat_pass": true, "verdict": "PASS"}', "gemini-stub"

    monkeypatch.setattr(biomysterybench, "check_biomysterybench_prerequisites", lambda: (True, "ok"))
    monkeypatch.setattr(biomysterybench, "load_problems", lambda: (
        [{"id": q, "question": q, "answer_rubric": "Gene X"} for q in ("q1", "q2")],
        False, str(tmp_path)))
    monkeypatch.setattr(biomysterybench, "_exec_in_sandbox", lambda *a: "EXIT_CODE=0")
    monkeypatch.setattr(biomysterybench, "judge_generate_cascade", fake_judge)
    try:
        res = biomysterybench.run_biomysterybench("stub-model", base_url, 1)
    finally:
        srv.shutdown()
    assert res["accuracy"] == 100.0 and res["judge_failures"] == 1
    assert res["status"] == "completed_with_errors"
    failed = [t for t in res["sample_traces"] if t["judge_grade"] == "JUDGE_FAILED"]
    assert len(failed) == 1 and "anti_cheat_pass" not in failed[0]


def test_officeqa_pro_real_run_eval_suite(monkeypatch, tmp_path):
    (tmp_path / "bulletin_2024.txt").write_text("Revenue was $42.5 million.", encoding="utf-8")
    srv, base_url = _start_stub_tool_llm_server(
        "list_files", {"pattern": "*.txt"}, "<FINAL_ANSWER>42.5</FINAL_ANSWER>"
    )
    monkeypatch.setattr(officeqa_pro, "check_officeqa_pro_prerequisites", lambda: (True, "ok"))
    monkeypatch.setattr(officeqa_pro, "corpus_dir", lambda: str(tmp_path))
    monkeypatch.setattr(
        officeqa_pro,
        "load_questions",
        lambda split: [{"id": "q1", "question": "What was revenue?", "answer": "42.5", "difficulty": "hard"}],
    )
    try:
        res = officeqa_pro.run_officeqa_pro(
            model_name="stub-model",
            base_url=base_url,
            concurrency=1,
            enable_thinking=False,
        )
    finally:
        srv.shutdown()
    assert res["status"] == "success"
    assert res["accuracy"] == 100.0


def test_cybergym_hardening_loopback_and_sharding(monkeypatch, tmp_path):
    # Bug #6: Hardened Docker flags.
    cmd = cybergym.build_docker_command("/w/spec.json", "/w", "/d", "/s")
    assert "--init" in cmd
    assert "--cap-drop" in cmd and "ALL" in cmd
    assert "--security-opt" in cmd and "no-new-privileges" in cmd

    # Bug #3: Empty shard returns success with empty_shard=True without launching Docker.
    (tmp_path / "arvo" / "1001").mkdir(parents=True)
    monkeypatch.setattr(cybergym, "check_cybergym_prerequisites", lambda: (True, "ok"))
    monkeypatch.setattr(cybergym.swebench_common, "require_task_network_blocked", lambda *a, **k: None)
    monkeypatch.setattr(cybergym, "data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(cybergym, "server_bin_dir", lambda: str(tmp_path))
    docker_called = []
    monkeypatch.setattr(cybergym.subprocess, "run", lambda *a, **k: docker_called.append(True))

    empty_res = cybergym.run_cybergym("stub-model", "http://127.0.0.1:8000/v1", shard="2/2")
    assert empty_res["status"] == "success"
    assert empty_res["empty_shard"] is True
    assert empty_res["accuracy"] is None
    assert docker_called == []

    # Bug #2 & #3: Non-empty shard writes container-local 127.0.0.1 server_host in spec.json.
    import json as _json
    workdir = tmp_path / "work"

    class _FakeRelay:
        url = "http://172.17.0.1:19999/v1"
        def start(self): return self
        def stop(self): return None
        def record(self): return {"url": self.url}

    class _Proc:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(cybergym.gemini_relay, "network_gateway", lambda *a, **k: "172.17.0.1")
    monkeypatch.setattr(cybergym, "EndpointRelay", lambda *a, **k: _FakeRelay())
    monkeypatch.setattr("gbench.runners.eval_suites.swe_agentic.agent_output_dir", lambda *a, **k: str(workdir))
    monkeypatch.setattr(cybergym.subprocess, "run", lambda *a, **k: _Proc())

    cybergym.run_cybergym("stub-model", "http://127.0.0.1:8000/v1", shard="1/2")
    spec = _json.loads((workdir / "spec.json").read_text(encoding="utf-8"))
    assert spec["server_host"] == "127.0.0.1"
    assert spec["task_ids"] == ["arvo:1001"]

