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

"""Tests for gbench.web.gcs_sync."""

import json
from pathlib import Path

import pytest

from gbench.utils.log_manager import lock_run_dir
from gbench.web.db import JobDatabase
from gbench.web.gcs_sync import GcsSyncManager
from gbench.web.security import PathSecurityError


class _FakeBlob:
    def __init__(self, name: str, store: dict[str, bytes]) -> None:
        self.name = name
        self._store = store

    def upload_from_filename(self, filename: str) -> None:
        self._store[self.name] = Path(filename).read_bytes()

    def download_as_bytes(self) -> bytes:
        return self._store[self.name]

    def download_as_text(self, encoding: str = "utf-8") -> str:
        return self._store[self.name].decode(encoding)


class _FakeBucket:
    def __init__(self, store: dict[str, bytes]) -> None:
        self._store = store

    def blob(self, name: str) -> _FakeBlob:
        return _FakeBlob(name, self._store)


class _FakeClient:
    def __init__(self, store: dict[str, bytes]) -> None:
        self._store = store

    def bucket(self, name: str) -> _FakeBucket:
        return _FakeBucket(self._store)

    def list_blobs(self, bucket_name: str, prefix: str = ""):
        return [
            _FakeBlob(k, self._store)
            for k in sorted(self._store)
            if k.startswith(prefix)
        ]


def _make_run_dir(
    root: Path,
    run_id: str,
    *,
    host: str = "node-1",
    commit: str = "abc1234",
    secret: str = "",
) -> Path:
    run_dir = root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "timestamp": run_id,
                "host": host,
                "models": ["google/gemma-4-E4B-it"],
                "tags": ["env:test"],
                "benchmark_mode": "evals only",
                "gbench": {"commit": commit},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "timestamp": run_id,
                "models": [
                    {
                        "benchmark_type": "eval",
                        "eval_name": "mmlu",
                        "accuracy": 82.5,
                        "total_questions": 10,
                        "correct_answers": 8,
                        "scaffold_id": "scaff-1",
                        "leaderboard_comparable": True,
                        "comparability_reasons": [],
                        "run_shape": {
                            "temperature": 0.0,
                            "thinking": False,
                            "max_output_tokens": 1024,
                        },
                    }
                ],
                "failures": [],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "eval_mmlu_gemma4.json").write_text(
        json.dumps(
            {
                "benchmark_type": "eval",
                "eval_name": "mmlu",
                "accuracy": 82.5,
                "sample_traces": [
                    {"sample_idx": 0, "prompt": f"q0 {secret}", "ok": True},
                    {"sample_idx": 1, "prompt": "q1", "ok": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def test_graceful_degradation_when_unconfigured_or_unavailable(tmp_path):
    mgr = GcsSyncManager(
        results_dir=tmp_path, bucket=None, prefix="gbench-runs"
    )
    st = mgr.status()
    assert st["configured"] is False
    assert isinstance(st["available"], bool)
    run_dir = _make_run_dir(tmp_path, "04-12-100000")
    res = mgr.sync_run(run_dir)
    assert res["status"] == "skipped"
    assert res["uploaded_files"] == 0
    runs = mgr.list_runs()
    assert len(runs) == 1
    assert runs[0]["source"] == "local"


def test_fail_closed_when_redact_tree_has_unwritable_or_raises(
    tmp_path, monkeypatch
):
    store: dict[str, bytes] = {}
    mgr = GcsSyncManager(
        results_dir=tmp_path,
        bucket="private-gbench-bucket",
        prefix="team-runs",
        client_factory=lambda: _FakeClient(store),
    )
    run_dir = _make_run_dir(tmp_path, "04-12-101010")

    monkeypatch.setattr(
        "gbench.utils.redaction.redact_tree",
        lambda root: {
            "redacted": [],
            "unwritable": [str(run_dir / "metadata.json")],
        },
    )
    res1 = mgr.sync_run(run_dir)
    assert res1["status"] == "redaction_failed"
    assert res1["uploaded_files"] == 0
    assert store == {}

    def boom(_root):
        raise RuntimeError("redaction crashed")

    monkeypatch.setattr("gbench.utils.redaction.redact_tree", boom)
    res2 = mgr.sync_run(run_dir)
    assert res2["status"] == "redaction_failed"
    assert res2["uploaded_files"] == 0
    assert store == {}


def test_refuses_sync_when_run_dir_in_use(tmp_path):
    store: dict[str, bytes] = {}
    mgr = GcsSyncManager(
        results_dir=tmp_path,
        bucket="private-gbench-bucket",
        prefix="team-runs",
        client_factory=lambda: _FakeClient(store),
    )
    run_dir = _make_run_dir(tmp_path, "04-12-102020")
    lock, err = lock_run_dir(run_dir)
    assert err == ""
    assert lock is not None
    try:
        res = mgr.sync_run(run_dir)
        assert res["status"] == "in_use"
        assert store == {}
    finally:
        lock.release()


def test_successful_sync_redacts_and_uploads_to_private_bucket(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_token_999")
    store: dict[str, bytes] = {}
    mgr = GcsSyncManager(
        results_dir=tmp_path,
        bucket="private-gbench-bucket",
        prefix="team-runs",
        client_factory=lambda: _FakeClient(store),
    )
    run_dir = _make_run_dir(
        tmp_path,
        "04-12-103030",
        secret="hf_super_secret_token_999",
    )
    res = mgr.sync_run(run_dir)
    assert res["status"] == "synced"
    assert (
        res["gcs_uri"]
        == "gs://private-gbench-bucket/team-runs/04-12-103030/"
    )
    assert res["uploaded_files"] == 3
    uploaded = store["team-runs/04-12-103030/eval_mmlu_gemma4.json"].decode(
        "utf-8"
    )
    assert "hf_super_secret_token_999" not in uploaded
    assert "[REDACTED]" in uploaded


def test_unified_run_index_deduplicates_and_lazy_loads_traces(tmp_path):
    store: dict[str, bytes] = {}
    db = JobDatabase(tmp_path / "index.db")
    mgr = GcsSyncManager(
        results_dir=tmp_path / "results",
        bucket="private-gbench-bucket",
        prefix="team-runs",
        db=db,
        client_factory=lambda: _FakeClient(store),
    )

    # Local + synced run
    local_synced = _make_run_dir(
        tmp_path / "results", "04-12-110000", host="node-1", commit="sha1"
    )
    mgr.sync_run(local_synced)

    # Local-only run
    _make_run_dir(
        tmp_path / "results", "04-12-120000", host="node-1", commit="sha2"
    )

    # GCS-only historical run
    store["team-runs/04-10-090000/metadata.json"] = json.dumps(
        {
            "timestamp": "04-10-090000",
            "host": "node-9",
            "models": ["google/gemma-4-31B-it"],
            "tags": [],
            "benchmark_mode": "evals only",
            "gbench": {"commit": "sha0"},
        }
    ).encode("utf-8")
    store["team-runs/04-10-090000/summary.json"] = json.dumps(
        {"timestamp": "04-10-090000", "models": [], "failures": []}
    ).encode("utf-8")
    store["team-runs/04-10-090000/eval_mmlu_gemma31b.json"] = json.dumps(
        {
            "eval_name": "mmlu",
            "sample_traces": [{"sample_idx": 0, "prompt": "hi"}],
        }
    ).encode("utf-8")

    runs = mgr.list_runs()
    by_id = {r["run_id"]: r for r in runs}
    assert len(runs) == 3
    assert by_id["04-12-110000"]["source"] == "synced"
    assert by_id["04-12-120000"]["source"] == "local"
    assert by_id["04-10-090000"]["source"] == "gcs"

    # Lazy trace loading for both local and GCS-only runs
    t_local = mgr.get_run_traces("04-12-110000", "mmlu", offset=0, limit=1)
    assert t_local["total"] == 2
    assert len(t_local["traces"]) == 1

    t_gcs = mgr.get_run_traces("04-10-090000", "mmlu", offset=0, limit=10)
    assert t_gcs["total"] == 1
    assert t_gcs["traces"][0]["prompt"] == "hi"
    db.close()


def test_hides_sqlite_lock_dotfiles_and_sibling_runs(tmp_path):
    store: dict[str, bytes] = {}
    root = tmp_path / "results"
    root.mkdir()
    # Root itself is a run dir with sqlite db, hidden dir, and sibling run
    (root / "metadata.json").write_text(
        json.dumps({"timestamp": "results", "host": "h1", "models": ["m"]}),
        encoding="utf-8",
    )
    (root / ".gbench_web.sqlite3").write_bytes(b"SQLite format 3\x00secret")
    (root / ".gbench_web.sqlite3-wal").write_bytes(b"wal-secret")
    (root / ".gbench-run.lock").write_text("pid 1", encoding="utf-8")
    (root / ".hidden_dir").mkdir()
    (root / ".hidden_dir" / "leak.txt").write_text("leak", encoding="utf-8")
    sibling = _make_run_dir(root, "04-12-200000", host="h1", commit="c1")
    (sibling / "extra.txt").write_text("sib", encoding="utf-8")

    mgr = GcsSyncManager(
        results_dir=root,
        bucket="private-gbench-bucket",
        prefix="team-runs",
        client_factory=lambda: _FakeClient(store),
    )
    res = mgr.sync_run(root)
    assert res["status"] == "synced"
    assert not any(
        ".gbench_web.sqlite3" in k or ".hidden_dir" in k or "04-12-200000" in k
        for k in store
    )

    detail = mgr.get_run_detail("results")
    assert detail is not None
    assert "metadata.json" in detail["files"]
    assert not any(
        f.startswith(".") or "04-12-200000" in f for f in detail["files"]
    )

    for bad_rel in (
        ".gbench_web.sqlite3",
        ".gbench_web.sqlite3-wal",
        ".gbench-run.lock",
        ".hidden_dir/leak.txt",
        "04-12-200000/extra.txt",
    ):
        with pytest.raises(PathSecurityError):
            mgr.resolve_download_file("results", bad_rel)


def test_list_runs_dedup_respects_host_commit_and_trace_boundaries(tmp_path):
    store: dict[str, bytes] = {}
    res_dir = tmp_path / "results"
    mgr = GcsSyncManager(
        results_dir=res_dir,
        bucket="private-gbench-bucket",
        prefix="team-runs",
        client_factory=lambda: _FakeClient(store),
    )

    # Local run and GCS run share run_id but have conflicting host/commit
    local_dir = _make_run_dir(
        res_dir, "04-12-150000", host="host-local", commit="sha-local"
    )
    (local_dir / "eval_bfcl_live_gemma4_hf.json").write_text(
        json.dumps(
            {
                "eval_name": "bfcl_live",
                "model_name": "google/gemma-4-E4B-it",
                "sample_traces": [{"sample_idx": 0, "suite": "bfcl_live"}],
            }
        ),
        encoding="utf-8",
    )
    (local_dir / "eval_bfcl_modelA_hf.json").write_text(
        json.dumps(
            {
                "eval_name": "bfcl",
                "model_name": "org/modelA",
                "sample_traces": [{"sample_idx": 0, "m": "A"}],
            }
        ),
        encoding="utf-8",
    )
    (local_dir / "eval_bfcl_modelB_hf.json").write_text(
        json.dumps(
            {
                "eval_name": "bfcl",
                "model_name": "org/modelB",
                "sample_traces": [{"sample_idx": 0, "m": "B"}],
            }
        ),
        encoding="utf-8",
    )

    store["team-runs/04-12-150000/metadata.json"] = json.dumps(
        {
            "timestamp": "04-12-150000",
            "host": "host-remote",
            "gbench": {"commit": "sha-remote"},
            "models": ["m"],
        }
    ).encode("utf-8")

    runs = mgr.list_runs()
    # Must NOT collapse conflicting host/commit runs with same run_id
    assert len(runs) == 2
    assert {r["source"] for r in runs} == {"local", "gcs"}

    # Trace lookup for "bfcl" with model filter picks exact suite & model
    t_b = mgr.get_run_traces("04-12-150000", "bfcl", model="org/modelB")
    assert t_b["traces"] == [{"sample_idx": 0, "m": "B"}]

    # Without eval_bfcl_live leaking into "bfcl" when only bfcl_live exists
    only_live = _make_run_dir(res_dir, "04-12-160000")
    (only_live / "eval_bfcl_live_gemma4_hf.json").write_text(
        json.dumps({"eval_name": "bfcl_live", "sample_traces": [{"x": 1}]}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces("04-12-160000", "bfcl")


@pytest.mark.parametrize("source", ["local", "gcs"])
def test_oversized_sibling_does_not_hide_the_requested_traces(tmp_path, source):
    """eval_mmlu_* also matches mmlu_pro and the run's other models. A sibling
    above the size cap is skipped, and is an error only when nothing matches."""

    def _result(suite, model, traces):
        return json.dumps(
            {"eval_name": suite, "model_name": model, "sample_traces": traces}
        )

    big = [{"sample_idx": 0, "prompt": "x" * 2048}]
    files = {
        "metadata.json": json.dumps(
            {"timestamp": "04-12-170000", "host": "h1"}
        ),
        "eval_mmlu_a-big_hf.json": _result("mmlu", "org/a-big", big),
        "eval_mmlu_pro_a_hf.json": _result("mmlu_pro", "org/z", big),
        "eval_mmlu_z_hf.json": _result("mmlu", "org/z", [{"sample_idx": 7}]),
    }
    store: dict[str, bytes] = {}
    if source == "local":
        run_dir = tmp_path / "results" / "04-12-170000"
        run_dir.mkdir(parents=True)
        for name, text in files.items():
            (run_dir / name).write_text(text, encoding="utf-8")
    else:
        for name, text in files.items():
            store[f"team-runs/04-12-170000/{name}"] = text.encode("utf-8")
    mgr = GcsSyncManager(
        results_dir=tmp_path / "results",
        bucket="private-gbench-bucket",
        prefix="team-runs",
        client_factory=lambda: _FakeClient(store),
    )
    out = mgr.get_run_traces(
        "04-12-170000", "mmlu", model="org/z", max_bytes=1024
    )
    assert out["total"] == 1
    assert out["traces"][0]["sample_idx"] == 7
    with pytest.raises(ValueError, match="eval_mmlu_a-big_hf.json exceeds"):
        mgr.get_run_traces(
            "04-12-170000", "mmlu", model="org/a-big", max_bytes=1024
        )
    with pytest.raises(FileNotFoundError):
        mgr.get_run_traces("04-12-170000", "gpqa", max_bytes=1024)


def test_gcs_trace_size_checked_before_download_and_compare_provenance(
    tmp_path,
):
    class _SizedBlob(_FakeBlob):
        def __init__(self, name, store, size):
            super().__init__(name, store)
            self.size = size
            self.downloaded = False

        def download_as_bytes(self):
            self.downloaded = True
            return super().download_as_bytes()

    oversized_blob = _SizedBlob(
        "team-runs/04-11-100000/eval_mmlu_gemma_hf.json",
        {},
        size=1024,
    )

    class _SizedClient(_FakeClient):
        def list_blobs(self, bucket_name, prefix=""):
            if "eval_mmlu_" in prefix:
                return [oversized_blob]
            return super().list_blobs(bucket_name, prefix=prefix)

    store: dict[str, bytes] = {
        "team-runs/04-11-100000/metadata.json": json.dumps(
            {"timestamp": "04-11-100000", "host": "h1"}
        ).encode("utf-8")
    }
    mgr = GcsSyncManager(
        results_dir=tmp_path / "results",
        bucket="private-gbench-bucket",
        prefix="team-runs",
        client_factory=lambda: _SizedClient(store),
    )
    with pytest.raises(ValueError, match="exceeds"):
        mgr.get_run_traces("04-11-100000", "mmlu", max_bytes=512)
    assert oversized_blob.downloaded is False

    # compare_runs requires >=2 runs AND non-empty scaffold_ids, and inspects
    # metadata.conditions for non-eval runs
    res_dir = tmp_path / "results"
    for rid in ("04-12-010000", "04-12-020000"):
        rdir = res_dir / rid
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "metadata.json").write_text(
            json.dumps(
                {
                    "timestamp": rid,
                    "host": "n1",
                    "gbench": {"commit": "c1"},
                    "conditions": [
                        {
                            "pillar": "serving",
                            "scaffold": {"scaffold_id": "sc_perf_1"},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (rdir / "summary.json").write_text(
            json.dumps({"timestamp": rid, "models": []}), encoding="utf-8"
        )
    cmp_ok = mgr.compare_runs(["04-12-010000", "04-12-020000"])
    assert cmp_ok["comparable"] is True
    assert cmp_ok["scaffold_ids"] == ["sc_perf_1"]

    # Single run or empty scaffold_ids is NOT comparable
    assert mgr.compare_runs(["04-12-010000"])["comparable"] is False
    for rid in ("04-12-030000", "04-12-040000"):
        rdir = res_dir / rid
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "metadata.json").write_text(
            json.dumps({"timestamp": rid}), encoding="utf-8"
        )
    assert (
        mgr.compare_runs(["04-12-030000", "04-12-040000"])["comparable"]
        is False
    )


def test_nonfinite_floats_sanitized_to_strict_rfc8259_json(tmp_path):
    store: dict[str, bytes] = {}
    res_dir = tmp_path / "results"
    run_dir = _make_run_dir(res_dir, "04-12-210000")
    perf_dir = run_dir / "performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    # Emit non-standard Infinity / -Infinity / NaN tokens as Python json.dumps
    (perf_dir / "stress_chat_gemma4.json").write_text(
        '{"stress_test": true, "p99_ttft_ms": Infinity, '
        '"p99_itl_ms": -Infinity, "mean_e2e_ms": NaN, '
        '"sweep_points": [{"arrival_qps": 1.0, "p99_ttft_ms": Infinity, '
        '"p99_itl_ms": NaN, "flags": ["client pool failed", "no data"]}]}',
        encoding="utf-8",
    )
    # Also verify GCS-only summary/metadata with NaN/Infinity is sanitized
    store["team-runs/04-12-220000/metadata.json"] = (
        b'{"timestamp": "04-12-220000", "host": "h1", "x": NaN}'
    )
    store["team-runs/04-12-220000/summary.json"] = (
        b'{"timestamp": "04-12-220000", "models": [{"p99_ttft_ms": Infinity}]}'
    )

    mgr = GcsSyncManager(
        results_dir=res_dir,
        bucket="private-gbench-bucket",
        prefix="team-runs",
        client_factory=lambda: _FakeClient(store),
    )
    detail = mgr.get_run_detail("04-12-210000")
    assert detail is not None
    stress_recs = [r for r in detail["results"] if r.get("stress_test")]
    assert len(stress_recs) == 1
    stress = stress_recs[0]
    assert stress["p99_ttft_ms"] is None
    assert stress["p99_itl_ms"] is None
    assert stress["mean_e2e_ms"] is None
    assert stress["sweep_points"][0]["p99_ttft_ms"] is None
    assert stress["sweep_points"][0]["p99_itl_ms"] is None
    # Must serialize strictly under RFC 8259 (allow_nan=False)
    serialized_local = json.dumps(detail, allow_nan=False)
    assert "Infinity" not in serialized_local
    assert "NaN" not in serialized_local

    runs = mgr.list_runs()
    gcs_run = next(r for r in runs if r["run_id"] == "04-12-220000")
    assert gcs_run["metadata"]["x"] is None
    assert gcs_run["summary"]["models"][0]["p99_ttft_ms"] is None
    serialized_runs = json.dumps(runs, allow_nan=False)
    assert "Infinity" not in serialized_runs
    assert "NaN" not in serialized_runs
