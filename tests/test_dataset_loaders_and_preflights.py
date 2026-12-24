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

"""Regression tests for dataset loaders, corpus preflights, and upstream contracts.

Covers:
  1. `biomysterybench`: direct HF `problems.parquet`/`problems.csv` + `data/<id>.zip`/`data.zip`
     loading, Zip-Slip/symlink protection, prefix stripping, and `human_solvable` boolean coercion.
  2. `ruler`: upfront corpus JSON validation (`PaulGrahamEssays.json`, `english_words.json`,
     `squad.json`, `hotpotqa.json`), LFS-pointer detection, task-to-file mapping, and `smoke.py`
     preflight wiring.
  3. `programbench`: `HfApi.list_repo_files` instance discovery, upstream `mini-extra programbench`
     and `programbench eval` commands/config overlays, `InstanceEvalSummary` / raw
     `EvaluationResult` / legacy record parsing, and `base.endpoint_api_key()` wiring.
  4. `nestful`: updated surviving-fork SHA fetch instructions and doc/error alignment.
  5. `dataset_utils.load_hub_parquet`: only the files of one split are downloaded, and a split
     that is not complete is an error.
"""

from __future__ import annotations

import importlib.util
import json
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from gbench.runners.eval_suites import biomysterybench as BIO
from gbench.runners.eval_suites import dataset_utils
from gbench.runners.eval_suites import nestful as NEST
from gbench.runners.eval_suites import programbench as PB
from gbench.runners.eval_suites import ruler as RULER

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_programbench_run():
    script = REPO_ROOT / "gbench" / "docker" / "programbench_run.py"
    spec = importlib.util.spec_from_file_location("programbench_run_mod", script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# BioMysteryBench: HF parquet/csv + archive extraction + human_solvable bool
# ---------------------------------------------------------------------------

def test_biomysterybench_loads_parquet_and_normalizes_human_solvable(tmp_path, monkeypatch):
    pq_path = tmp_path / "problems.parquet"
    table = pa.table({
        "id": ["hb001", "hb002"],
        "question": ["Q1", "Q2"],
        "answer_rubric": ["R1", "R2"],
        "allowed_domains": ["example.org", "example.org"],
        "human_solvable": ["yes", "no"],
    })
    pq.write_table(table, pq_path)

    monkeypatch.setenv(BIO.DATA_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(BIO.ALLOW_PREVIEW_ENV, "1")
    rows, is_preview, base_dir = BIO.load_problems()
    assert is_preview is True
    assert base_dir == str(tmp_path)
    assert len(rows) == 2
    assert rows[0]["human_solvable"] is True
    assert rows[1]["human_solvable"] is False


def test_biomysterybench_loads_csv_locally_and_from_hf(tmp_path, monkeypatch):
    csv_path = tmp_path / "problems.csv"
    csv_path.write_text(
        "id,question,answer_rubric,allowed_domains,human_solvable\r\n"
        "hb020,Which organism?,Homo sapiens,ncbi.nlm.nih.gov,yes\r\n"
        "hb035,Which pathway?,Glycolysis,ncbi.nlm.nih.gov,no\r\n",
        encoding="utf-8",
    )
    monkeypatch.delenv(BIO.DATA_DIR_ENV, raising=False)
    monkeypatch.setenv(BIO.ALLOW_PREVIEW_ENV, "1")

    seen_calls: List[tuple] = []

    def fake_download(repo_id, filename, *, repo_type=None, revision=None):
        seen_calls.append((repo_id, filename, repo_type, revision))
        if filename == "problems.parquet":
            raise RuntimeError("parquet missing")
        return str(csv_path)

    fake_hf = mock.MagicMock()
    fake_hf.hf_hub_download = fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    rows, is_preview, base_dir = BIO.load_problems()
    assert is_preview is True
    assert base_dir is None
    assert [r["id"] for r in rows] == ["hb020", "hb035"]
    assert [r["human_solvable"] for r in rows] == [True, False]
    assert seen_calls == [
        (BIO.PREVIEW_DATASET, "problems.parquet", "dataset", BIO.PREVIEW_DATASET_REF),
        (BIO.PREVIEW_DATASET, "problems.csv", "dataset", BIO.PREVIEW_DATASET_REF),
    ]


def test_biomysterybench_extracts_preview_data_zip_safely_and_strips_prefix(tmp_path, monkeypatch):
    zpath = tmp_path / "data.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("hb002/genome.fasta", ">seq\nACGT\n")
        zf.writestr("hb0020/wrong_prefix.txt", "must not match hb002")
        zf.writestr("hb002/../../escape.txt", "traversal")
        link_info = zipfile.ZipInfo("hb002/evil_link")
        link_info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(link_info, "/etc/passwd")

    workdir = tmp_path / "work"
    workdir.mkdir()
    fake_hf = mock.MagicMock()
    fake_hf.hf_hub_download = mock.MagicMock(return_value=str(zpath))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    cache: Dict[str, Path] = {}
    BIO._extract_problem_archive(
        {"id": "hb002"}, workdir, None, is_preview=True, preview_zip_cache=cache
    )
    assert (workdir / "genome.fasta").read_text(encoding="utf-8") == ">seq\nACGT\n"
    assert not (workdir / "hb002").exists()
    assert not (workdir / "wrong_prefix.txt").exists()
    assert not (workdir / "evil_link").exists()
    assert not (tmp_path / "escape.txt").exists()
    assert cache["path"] == zpath

    # Second call reuses preview_zip_cache without hitting HF again.
    workdir2 = tmp_path / "work2"
    workdir2.mkdir()
    BIO._extract_problem_archive(
        {"id": "hb002"}, workdir2, None, is_preview=True, preview_zip_cache=cache
    )
    assert fake_hf.hf_hub_download.call_count == 1
    assert (workdir2 / "genome.fasta").is_file()


def test_biomysterybench_extracts_full_hf_zip_and_rejects_bad_pid(tmp_path, monkeypatch):
    zpath = tmp_path / "hb001.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("cells.tsv", "cell1\n")

    fake_hf = mock.MagicMock()
    fake_hf.hf_hub_download = mock.MagicMock(return_value=str(zpath))
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    workdir = tmp_path / "work"
    workdir.mkdir()
    BIO._extract_problem_archive({"id": "hb001"}, workdir, None, is_preview=False)
    assert (workdir / "cells.tsv").read_text(encoding="utf-8") == "cell1\n"
    fake_hf.hf_hub_download.assert_called_once_with(
        BIO.FULL_DATASET, "data/hb001.zip", repo_type="dataset", revision=BIO.FULL_DATASET_REF
    )

    with pytest.raises(RuntimeError, match="INFRA REQUIRED"):
        BIO._extract_problem_archive({"id": "../evil"}, workdir, None)


# ---------------------------------------------------------------------------
# RULER: exact task-to-corpus validation, LFS pointer & CWD remediation
# ---------------------------------------------------------------------------

def _populate_ruler_json(root: Path) -> Path:
    jdir = root / "scripts" / "data" / "synthetic" / "json"
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "PaulGrahamEssays.json").write_text(json.dumps({"text": "Essay body."}), encoding="utf-8")
    (jdir / "english_words.json").write_text(json.dumps({"words": ["alpha"]}), encoding="utf-8")
    (jdir / "squad.json").write_text(json.dumps({"data": [{"paragraphs": []}]}), encoding="utf-8")
    (jdir / "hotpotqa.json").write_text(json.dumps([{"context": []}]), encoding="utf-8")
    return jdir


def test_ruler_verify_data_files_passes_valid_and_skips_unused_tasks(tmp_path):
    jdir = _populate_ruler_json(tmp_path)
    RULER._verify_ruler_data_files(str(tmp_path))

    # fwe, vt, niah_single_1, niah_multikey_2, niah_multikey_3 read ZERO JSON files.
    for p in jdir.glob("*.json"):
        p.unlink()
    RULER._verify_ruler_data_files(
        str(tmp_path),
        tasks=["fwe", "vt", "niah_single_1", "niah_multikey_2", "niah_multikey_3"],
    )


def test_ruler_verify_data_files_detects_missing_qa_lfs_pointer_and_empty_essay(tmp_path):
    jdir = _populate_ruler_json(tmp_path)
    (jdir / "squad.json").unlink()
    (jdir / "english_words.json").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 10\n",
        encoding="utf-8",
    )
    (jdir / "PaulGrahamEssays.json").write_text(json.dumps({"text": "   "}), encoding="utf-8")

    with pytest.raises(RuntimeError) as exc:
        RULER._verify_ruler_data_files(str(tmp_path))
    msg = str(exc.value)
    assert "[INFRA REQUIRED]" in msg
    assert "squad.json (missing or empty)" in msg
    assert "english_words.json (unpulled git-lfs pointer)" in msg
    assert "PaulGrahamEssays.json (empty or malformed corpus)" in msg
    assert "git -C" in msg and "lfs pull" in msg
    assert f"cd {jdir}" in msg
    assert "download_paulgraham_essay.py" in msg
    assert "download_qa_dataset.sh" in msg


def test_ruler_smoke_preflight_invokes_verify_checkout(monkeypatch):
    from gbench import smoke
    called: List[str] = []
    monkeypatch.setattr(RULER, "_ruler_dir", lambda: "/fake/ruler")
    monkeypatch.setattr(RULER, "_verify_checkout", lambda d: called.append(d) or RULER._RULER_REVISION)
    checks = smoke._registry()
    ok, _msg = checks["ruler"]("http://127.0.0.1:8000/v1")
    assert ok is True
    assert called == ["/fake/ruler"]


# ---------------------------------------------------------------------------
# ProgramBench: HfApi discovery, upstream runner contract, and 3-schema parser
# ---------------------------------------------------------------------------

def test_programbench_load_instance_ids_lists_hf_repo_files(monkeypatch):
    fake_api = mock.MagicMock()
    fake_api.list_repo_files.return_value = [
        ".gitattributes",
        "README.md",
        "b__proj.222/ATTRIBUTION.md",
        "b__proj.222/tests/t1.tar.gz",
        "a__proj.111/tests/t1.tar.gz",
        "a__proj.111/tests/t2.tar.gz",
        "not_a_task/README.md",
    ]
    fake_hf = mock.MagicMock()
    fake_hf.HfApi.return_value = fake_api
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    ids = PB.load_instance_ids()
    assert ids == ["a__proj.111", "b__proj.222"]
    fake_api.list_repo_files.assert_called_once_with(
        PB.TESTS_DATASET, repo_type="dataset", revision=PB.TESTS_DATASET_REF
    )

    fake_api.list_repo_files.side_effect = RuntimeError("network down")
    with pytest.raises(RuntimeError, match="INFRA REQUIRED"):
        PB.load_instance_ids()


def test_programbench_parse_eval_record_all_three_schemas_and_error_classification():
    # 1. Upstream filtered InstanceEvalSummary (pass + partial)
    r_ok = PB.parse_eval_record("p1", {"n_resolved": 10, "n_tests": 10, "score": 1.0, "error_code": None})
    assert r_ok["resolved"] is True and r_ok["test_pass_rate"] == 100.0 and r_ok["harness_error"] is None

    r_part = PB.parse_eval_record("p2", {"n_resolved": 3, "n_tests": 4, "score": 0.75, "error_code": None})
    assert r_part["resolved"] is False and r_part["test_pass_rate"] == 75.0 and r_part["harness_error"] is None

    # Model-attributable compile_failed / copy_executable_failed -> scored 0%, NOT harness_error.
    for code in ("compile_failed", "copy_executable_failed"):
        r_m = PB.parse_eval_record("p3", {"n_resolved": 0, "n_tests": 50, "score": 0.0, "error_code": code})
        assert r_m["resolved"] is False and r_m["test_pass_rate"] == 0.0 and r_m["harness_error"] is None

    # Infra error_code, test_branch_errors, n_system_errors, non-clean agent_exit_status -> harness_error.
    assert PB.parse_eval_record("p4", {"error_code": "wipe_workspace_failed"})["harness_error"] == "wipe_workspace_failed"
    assert PB.parse_eval_record("p5", {"n_resolved": 5, "n_tests": 5, "test_branch_errors": {"b": ["timeout"]}})["harness_error"] == "test_branch_errors"
    assert PB.parse_eval_record("p6", {"n_resolved": 5, "n_tests": 5, "n_system_errors": 1})["harness_error"] == "system_error"
    assert PB.parse_eval_record("p7", {"agent_exit_status": "APIConnectionError", "n_resolved": 0, "n_tests": 5})["harness_error"] == "agent_error:APIConnectionError"

    # 2. Raw upstream EvaluationResult (`test_results` list)
    raw_eval = {
        "test_results": [
            {"name": "t1", "branch": "b1", "status": "passed", "extra": {}},
            {"name": "t2", "branch": "b1", "status": "failure", "extra": {}},
        ],
        "error_code": None,
        "test_branch_errors": {},
    }
    r_raw = PB.parse_eval_record("p8", raw_eval)
    assert r_raw["resolved"] is False and r_raw["tests_passed"] == 1 and r_raw["tests_total"] == 2 and r_raw["test_pass_rate"] == 50.0

    # 3. Legacy synthetic dict
    r_leg = PB.parse_eval_record("p9", {"tests_passed": 4, "tests_total": 4})
    assert r_leg["resolved"] is True and r_leg["test_pass_rate"] == 100.0


def test_programbench_run_script_builds_exact_upstream_cmds_and_overlay(tmp_path):
    mod = _load_programbench_run()
    spec = {
        "instance_ids": ["abishekvashok__cmatrix.5c082c6"],
        "model_name": "google/gemma-4-E2B-it",
        "relay_url": "http://172.28.0.1:41000/v1",
        "output_dir": str(tmp_path),
        "workers": 2,
        "step_limit": 250,
        "cost_limit": 0.0,
        "temperature": 1.0,
        "enable_thinking": True,
        "max_output_tokens": 16384,
        "client_kwargs": {"timeout": 3600, "max_retries": 0, "api_key": "must-drop"},
        "task_network": "none",
    }
    cfg = mod.build_override_config(spec, host_cpus=8)
    assert cfg["agent"] == {"step_limit": 250, "cost_limit": 0.0}
    assert cfg["model"]["model_name"] == "openai/google/gemma-4-E2B-it"
    assert cfg["model"]["cost_tracking"] == "ignore_errors"
    mkw = cfg["model"]["model_kwargs"]
    assert mkw["api_base"] == "http://172.28.0.1:41000/v1"
    assert mkw["temperature"] == 1.0
    assert mkw["max_tokens"] == 16384
    assert mkw["timeout"] == 3600 and mkw["max_retries"] == 0
    assert mkw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert "api_key" not in mkw and "custom_llm_provider" not in mkw
    assert cfg["environment"]["pull_timeout"] == 3600
    run_args = cfg["environment"]["run_args"]
    assert "--user" in run_args and "agent" in run_args
    assert "--cap-drop" in run_args and "SYS_PTRACE" in run_args
    assert "--network" in run_args and "none" in run_args
    assert run_args[run_args.index("--cpus") + 1] == "8"

    flt = mod.build_filter_regex(["abishekvashok__cmatrix.5c082c6"])
    assert flt == r"^(?:abishekvashok__cmatrix\.5c082c6)$"

    acmd = mod.build_agent_cmd("google/gemma-4-E2B-it", tmp_path / "rollouts", tmp_path / "ov.yaml", 2, flt)
    assert ["-c", "programbench", "-c", str(tmp_path / "ov.yaml")] == acmd[2:6]
    assert "--step-limit" not in acmd and "--cost-limit" not in acmd

    ecmd = mod.build_eval_cmd(tmp_path / "rollouts", tmp_path / "eval", 2, flt, host_cpus=8)
    assert ecmd[:5] == ["/opt/programbench/.venv/bin/programbench", "eval", str(tmp_path / "rollouts"), "--workers", "2"]
    assert "--output" in ecmd and "--docker-cpus" in ecmd
    assert ecmd[ecmd.index("--docker-cpus") + 1] == "8"
    for bad_flag in ("--predictions", "--output-dir", "--dataset", "--timeout", "--revision"):
        assert bad_flag not in ecmd


def test_programbench_run_collects_nested_eval_and_agent_crashes(tmp_path):
    mod = _load_programbench_run()
    rollout_dir = tmp_path / "rollouts"
    eval_dir = tmp_path / "eval"

    # Instance 1: clean submission + nested eval.json
    (rollout_dir / "i1").mkdir(parents=True)
    (rollout_dir / "i1" / "submission.tar.gz").write_bytes(b"tar")
    (rollout_dir / "i1" / "i1.traj.json").write_text(json.dumps({"info": {"exit_status": "Submitted"}}))
    nested = eval_dir / "rollouts" / "i1"
    nested.mkdir(parents=True)
    (nested / "i1.eval.json").write_text(json.dumps({"n_resolved": 5, "n_tests": 5, "score": 1.0}))

    # Instance 2: agent crashed with APIConnectionError even though submission.tar.gz was created
    (rollout_dir / "i2").mkdir(parents=True)
    (rollout_dir / "i2" / "submission.tar.gz").write_bytes(b"tar")
    (rollout_dir / "i2" / "i2.traj.json").write_text(json.dumps({"info": {"exit_status": "APIConnectionError"}}))

    # Instance 3: no submission.tar.gz at all
    (rollout_dir / "i3").mkdir(parents=True)

    recs = mod.collect_records(["i1", "i2", "i3"], rollout_dir, eval_dir)
    assert recs["i1"]["n_resolved"] == 5 and recs["i1"]["agent_exit_status"] == "Submitted"
    assert recs["i2"]["harness_error"] == "agent_error:APIConnectionError"
    assert recs["i3"]["harness_error"] == "no_submission"


# ---------------------------------------------------------------------------
# NESTFUL: surviving fork SHA fetch instructions & docs alignment
# ---------------------------------------------------------------------------

def test_nestful_func_dir_and_docs_use_surviving_fork_sha_fetch(tmp_path, monkeypatch):
    monkeypatch.delenv(NEST._FUNC_DIR_ENV, raising=False)
    monkeypatch.setenv("GBENCH_PREREQS_DIR", str(tmp_path))
    with pytest.raises(NEST.WinRateUnavailable) as exc:
        NEST._func_dir()
    msg = str(exc.value)
    assert "github.com/TathagataChakraborti/NESTFUL" in msg
    assert "fetch --depth 1 origin " + NEST.NESTFUL_COMMIT in msg
    assert "github.com/IBM/NESTFUL" not in msg

    doc = (REPO_ROOT / "docs" / "evals" / "nestful.md").read_text(encoding="utf-8")
    assert doc.isascii()
    assert "https://github.com/TathagataChakraborti/NESTFUL" in doc
    assert f"git -C NESTFUL fetch --depth 1 origin {NEST.NESTFUL_COMMIT}" in doc
    assert "git clone https://github.com/IBM/NESTFUL" not in doc


def _hub_with(names, root, monkeypatch):
    """A Hub of parquet files with two rows each, and the folder of what was downloaded."""
    import datasets
    from huggingface_hub.utils import filter_repo_objects

    def snapshot_download(repo, *, repo_type, revision, allow_patterns):
        assert (repo, repo_type, revision) == ("org/data", "dataset", "abc")
        for name in filter_repo_objects(names, allow_patterns=allow_patterns):
            path = root / "snapshot" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"row": [f"{name} {i}" for i in (1, 2)]}), path)
        return str(root / "snapshot")

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(root / "arrow"))
    return root / "snapshot"


def test_load_hub_parquet_downloads_one_split_and_keeps_its_order(tmp_path, monkeypatch):
    split = [f"data/test-0000{i}-of-00003.parquet" for i in range(3)]
    train, mini, other = (f"{name}-00000-of-00001.parquet"
                          for name in ("data/train", "data/test_mini", "other/test"))
    folder = _hub_with([split[2], train, mini, other, "README.md", *split[:2]],
                       tmp_path, monkeypatch)

    def rows_of(files):
        return dataset_utils.load_hub_parquet("org/data", files, revision="abc")["row"]

    # The splits of earlier runs stay in the same folder.
    for name in (mini, other):
        assert rows_of(name.replace("00000-of-00001", "*")) == [f"{name} 1", f"{name} 2"]
    assert rows_of("data/test-*.parquet") == [f"{name} {i}" for name in split for i in (1, 2)]
    assert {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()} == {
        mini, other, *split}


def test_load_hub_parquet_takes_a_file_without_a_count_in_its_name(tmp_path, monkeypatch):
    _hub_with(["clean/test/0000.parquet", "clean/train.100/0000.parquet"], tmp_path, monkeypatch)
    rows = dataset_utils.load_hub_parquet("org/data", "clean/test/*.parquet", revision="abc")
    assert rows["row"] == ["clean/test/0000.parquet 1", "clean/test/0000.parquet 2"]


@pytest.mark.parametrize("names, error", [
    (["data/test-00001-of-00002.parquet"], r"only 1 file\(s\) of the split data/test-"),
    (["data/train-00000-of-00001.parquet"], "no file matches data/test-"),
    ([], "no file matches data/test-")])
def test_load_hub_parquet_refuses_a_part_of_a_split(names, error, tmp_path, monkeypatch):
    # Offline, `snapshot_download` can return the folder of an earlier run, whatever is in it.
    # The number of files comes from their names, not from a folder above them.
    root = tmp_path / "run-1-of-1"
    _hub_with(names, root, monkeypatch)
    with pytest.raises(FileNotFoundError, match=f"org/data@abc: {error}"):
        dataset_utils.load_hub_parquet("org/data", "data/test-*.parquet", revision="abc")


@pytest.mark.parametrize("suite, loader, args, files", [
    ("librispeech_asr", "_load_librispeech_split_rows", ["clean"], "clean/test/*.parquet"),
    ("fleurs_asr", "_load_fleurs_lang_rows", ["hi_in"], "parquet-data/hi_in/test-*.parquet"),
    ("mmau", "_load_mmau_samples", [], "data/test_mini-*.parquet"),
    ("textvqa", "_load_textvqa_samples", [], "data/validation-*.parquet"),
    ("chartqa", "_load_chartqa_samples", [], "data/test-*.parquet"),
])
def test_suites_download_the_split_they_score(suite, loader, args, files, monkeypatch):
    module = importlib.import_module(f"gbench.runners.eval_suites.{suite}")
    load = mock.Mock(side_effect=RuntimeError("stop"))
    monkeypatch.setattr(module, "load_hub_parquet", load)
    with pytest.raises(RuntimeError, match="stop"):
        getattr(module, loader)(*args)
    assert load.call_args.args[1] == files and len(load.call_args.kwargs["revision"]) == 40
