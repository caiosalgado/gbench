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

"""API, auth, middleware, and SPA fallback tests for gbench.web.app."""

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from gbench.core.config import GpuInfo
from gbench.web.app import cli_main, create_app
from gbench.web.db import JobDatabase
from gbench.web.gcs_sync import GcsSyncManager
from gbench.web.queue_manager import QueueManager
from gbench.web.schemas import JobSpec
from gbench.web.security import SlidingWindowRateLimiter


def _seed_run(root: Path, run_id: str, acc: float = 80.0) -> Path:
    rdir = root / run_id
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "metadata.json").write_text(
        json.dumps(
            {
                "timestamp": run_id,
                "host": "local-box",
                "models": ["google/gemma-4-E4B-it"],
                "tags": ["suite:smoke"],
                "benchmark_mode": "evals only",
                "gbench": {"commit": "deadbeef"},
            }
        ),
        encoding="utf-8",
    )
    (rdir / "summary.json").write_text(
        json.dumps(
            {
                "timestamp": run_id,
                "models": [
                    {
                        "benchmark_type": "eval",
                        "eval_name": "mmlu",
                        "accuracy": acc,
                        "scaffold_id": "scaff-a",
                        "run_shape": {"temperature": 0.0},
                    }
                ],
                "failures": [],
            }
        ),
        encoding="utf-8",
    )
    (rdir / "eval_mmlu_gemma4.json").write_text(
        json.dumps(
            {
                "eval_name": "mmlu",
                "accuracy": acc,
                "sample_traces": [{"sample_idx": 0, "ok": True}],
            }
        ),
        encoding="utf-8",
    )
    return rdir


def _build_test_client(
    tmp_path: Path,
    *,
    rate_limiter: SlidingWindowRateLimiter | None = None,
    static_dir: Path | None = None,
):
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    db = JobDatabase(tmp_path / "app.db")
    gcs = GcsSyncManager(results_dir=results_dir, db=db)
    qm = QueueManager(
        db=db,
        results_dir=results_dir,
        gpu_provider=lambda: [GpuInfo(0, "GPU-000", 80.0, 79.0, ())],
        port_checker=lambda p: True,
        process_cmd_prefix=[
            sys.executable,
            "-c",
            "import sys; print('job-line', flush=True); sys.exit(0)",
        ],
        gcs_sync=gcs,
    )
    app = create_app(
        results_dir=results_dir,
        db=db,
        queue_manager=qm,
        gcs_sync=gcs,
        auth_token="bootstrap-secret-token-1234567890",
        rate_limiter=rate_limiter,
        static_dir=static_dir,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    return app, client, results_dir


def test_health_host_header_and_security_headers(tmp_path):
    _app, client, _ = _build_test_client(tmp_path)
    with client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}
        assert "results_dir" not in r.json()
        assert r.headers["X-Content-Type-Options"] == "nosniff"
        assert r.headers["X-Frame-Options"] == "DENY"
        assert r.headers["Cache-Control"] == "no-store"
        assert "object-src 'none'" in r.headers["Content-Security-Policy"]

        bad_host = client.get(
            "/api/health", headers={"Host": "evil.com:8765"}
        )
        assert bad_host.status_code == 403

        rebind = client.get(
            "/api/health", headers={"Host": "127.0.0.1.evil.com:8765"}
        )
        assert rebind.status_code == 403


def test_auth_session_cookie_csrf_cors_and_logout(tmp_path):
    _app, client, _ = _build_test_client(tmp_path)
    with client:
        assert client.get("/api/catalog").status_code == 401
        bad = client.post("/api/auth/session", json={"token": "nope"})
        assert bad.status_code == 401

        ok = client.post(
            "/api/auth/session",
            json={"token": "bootstrap-secret-token-1234567890"},
        )
        assert ok.status_code == 200
        set_cookie = ok.headers.get("set-cookie", "")
        assert "HttpOnly" in set_cookie
        assert (
            "SameSite=strict" in set_cookie or "SameSite=Strict" in set_cookie
        )
        csrf = ok.json()["csrf_token"]

        # GET works with HttpOnly cookie
        cat = client.get("/api/catalog")
        assert cat.status_code == 200
        from gbench.runners.evals import NAMED_ONLY_SUITES, builtin_all_suites

        assert cat.json()["total_suites_count"] == len(builtin_all_suites()) + len(NAMED_ONLY_SUITES)

        # POST without CSRF or wrong CSRF -> 403
        no_csrf = client.post("/api/queue/pause")
        assert no_csrf.status_code == 403
        bad_csrf = client.post(
            "/api/queue/pause", headers={"X-GBench-CSRF": "wrong"}
        )
        assert bad_csrf.status_code == 403

        # POST with valid CSRF -> 200
        good_csrf = client.post(
            "/api/queue/pause", headers={"X-GBench-CSRF": csrf}
        )
        assert good_csrf.status_code == 200
        assert good_csrf.json()["paused"] is True

        # Strict CORS blocks evil origin and allows loopback origin
        evil_cors = client.get(
            "/api/catalog", headers={"Origin": "https://evil.com"}
        )
        assert "access-control-allow-origin" not in evil_cors.headers
        ok_cors = client.get(
            "/api/catalog", headers={"Origin": "http://127.0.0.1:8765"}
        )
        assert (
            ok_cors.headers.get("access-control-allow-origin")
            == "http://127.0.0.1:8765"
        )

        # Logout invalidates cookie
        lo = client.post(
            "/api/auth/logout", headers={"X-GBench-CSRF": csrf}
        )
        assert lo.status_code == 200
        assert client.get("/api/catalog").status_code == 401


def test_rate_limiter_returns_429(tmp_path):
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    _app, client, _ = _build_test_client(tmp_path, rate_limiter=limiter)
    headers = {
        "Authorization": "Bearer bootstrap-secret-token-1234567890"
    }
    with client:
        assert client.get("/api/catalog", headers=headers).status_code == 200
        assert client.get("/api/catalog", headers=headers).status_code == 200
        blocked = client.get("/api/catalog", headers=headers)
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers
        # /api/health is exempt so Cloud Run probes never get 429
        assert client.get("/api/health").status_code == 200


def test_jobs_crud_controls_dry_run_and_sse_logs(tmp_path, monkeypatch):
    _app, client, _ = _build_test_client(tmp_path)
    headers = {
        "Authorization": "Bearer bootstrap-secret-token-1234567890"
    }

    async def fake_dry_run(spec, timeout_s=45):
        return {
            "ok": True,
            "exit_code": 0,
            "argv": ["--models", *spec.models, "--dry-run"],
            "output": "DRY RUN OK",
        }

    async def fake_preflight(spec, timeout_s=90):
        return {
            "ok": True,
            "exit_code": 0,
            "argv": ["--models", *spec.models, "--preflight"],
            "output": "PREFLIGHT PASS",
        }

    monkeypatch.setattr("gbench.web.app.run_dry_run", fake_dry_run)
    monkeypatch.setattr("gbench.web.app.run_preflight", fake_preflight)
    monkeypatch.setattr(
        "gbench.web.app.hardware_snapshot",
        lambda: {
            "gpus": 1,
            "gpu_mem_gb": 80.0,
            "cpu_cores": 8,
            "ram_gb": 64.0,
            "username": "tester",
            "hostname": "test-host",
            "gpu_model": "NVIDIA A100-SXM4-80GB",
            "gpu_inventory": [
                {
                    "index": 0,
                    "uuid": "GPU-0",
                    "gpu_name": "NVIDIA A100-SXM4-80GB",
                    "total_gb": 80.0,
                    "free_gb": 79.0,
                    "pids": [],
                    "idle": True,
                }
            ],
            "nvidia_smi_available": True,
            "recommended": {"num_gpus": 1},
        },
    )

    with client:
        hw = client.get("/api/hardware", headers=headers)
        assert hw.status_code == 200
        hw_info = hw.json()["hardware"]
        assert hw_info["gpus"] == 1
        assert isinstance(hw_info["username"], str) and hw_info["username"]
        assert isinstance(hw_info["hostname"], str) and hw_info["hostname"]
        assert "gpu_model" in hw_info

        # Contract failure (bfcl without tool_call_parser) -> 422
        bad_job = client.post(
            "/api/jobs",
            headers=headers,
            json={
                "spec": {
                    "mode": "evals",
                    "models": ["google/gemma-4-E4B-it"],
                    "num_gpus": 1,
                    "evals": ["bfcl"],
                    "max_output_tokens": 1024,
                }
            },
        )
        assert bad_job.status_code == 422

        # Pause queue so created jobs stay queued for reorder/cancel/clone
        pause_resp = client.post("/api/queue/pause", headers=headers)
        assert pause_resp.status_code == 200

        spec_payload = {
            "mode": "performance",
            "models": ["google/gemma-4-E4B-it"],
            "remote_endpoint": "http://127.0.0.1:18000/v1",
            "tokenizer": "google/gemma-4-E4B-it",
        }
        dr = client.post(
            "/api/jobs/dry-run", headers=headers, json={"spec": spec_payload}
        )
        assert dr.status_code == 200
        assert dr.json()["output"] == "DRY RUN OK"

        pf = client.post(
            "/api/jobs/preflight", headers=headers, json={"spec": spec_payload}
        )
        assert pf.status_code == 200
        assert pf.json()["output"] == "PREFLIGHT PASS"

        j1 = client.post(
            "/api/jobs", headers=headers, json={"spec": spec_payload}
        )
        assert j1.status_code == 201
        j1_id = j1.json()["id"]

        j2 = client.post(
            f"/api/jobs/{j1_id}/clone", headers=headers, json={"enqueue": True}
        )
        assert j2.status_code == 201
        j2_id = j2.json()["id"]

        ro = client.post(
            "/api/jobs/reorder",
            headers=headers,
            json={"job_ids": [j2_id, j1_id]},
        )
        assert ro.status_code == 200
        assert [x["id"] for x in ro.json()["queued"]] == [j2_id, j1_id]

        assert (
            client.post(f"/api/jobs/{j2_id}/cancel", headers=headers).json()[
                "status"
            ]
            == "cancelled"
        )
        assert (
            client.post("/api/queue/resume", headers=headers).status_code
            == 200
        )

        # SSE logs endpoint returns plain text event stream
        with client.stream(
            "GET", f"/api/jobs/{j1_id}/logs", headers=headers
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            body = "".join(resp.iter_text())
            assert "job-line" in body

        jobs = client.get("/api/jobs", headers=headers).json()["jobs"]
        assert any(j["id"] == j1_id for j in jobs)


def test_runs_compare_traces_download_containment_and_spa(tmp_path):
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text(
        "<!doctype html><html><body>gBench SPA</body></html>",
        encoding="utf-8",
    )
    _app, client, results_dir = _build_test_client(
        tmp_path, static_dir=static_dir
    )
    _seed_run(results_dir, "04-12-100000", acc=80.0)
    r2 = _seed_run(results_dir, "04-12-110000", acc=85.0)
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (r2 / "escape.txt").symlink_to(outside)

    headers = {
        "Authorization": "Bearer bootstrap-secret-token-1234567890"
    }
    with client:
        runs = client.get("/api/runs", headers=headers)
        assert runs.status_code == 200
        runs_payload = runs.json()
        assert len(runs_payload["runs"]) == 2
        assert runs_payload["results_dir"] == str(results_dir)

        detail = client.get("/api/runs/04-12-100000", headers=headers)
        assert detail.status_code == 200
        assert detail.json()["run_id"] == "04-12-100000"

        cmp_res = client.get(
            "/api/runs/compare?run_ids=04-12-100000,04-12-110000",
            headers=headers,
        )
        assert cmp_res.status_code == 200
        assert cmp_res.json()["comparable"] is True

        traces = client.get(
            "/api/runs/04-12-100000/traces/mmlu", headers=headers
        )
        assert traces.status_code == 200
        assert traces.json()["total"] == 1

        dl = client.get(
            "/api/runs/04-12-100000/download/metadata.json", headers=headers
        )
        assert dl.status_code == 200
        assert "attachment" in dl.headers["content-disposition"]
        assert dl.headers["X-Content-Type-Options"] == "nosniff"

        # Path traversal & symlink escape blocked
        trav = client.get(
            "/api/runs/04-12-100000/download/%2e%2e/secret.txt",
            headers=headers,
        )
        assert trav.status_code in (400, 403)
        sym = client.get(
            "/api/runs/04-12-110000/download/escape.txt", headers=headers
        )
        assert sym.status_code in (400, 403)

        sync_res = client.post(
            "/api/runs/04-12-100000/sync", headers=headers
        )
        assert sync_res.status_code == 200
        assert sync_res.json()["status"] == "skipped"

        # SPA fallback serves index.html, while unknown /api/* returns 404
        spa_root = client.get("/")
        assert spa_root.status_code == 200
        assert "gBench SPA" in spa_root.text
        spa_route = client.get("/runs/04-12-100000")
        assert spa_route.status_code == 200
        assert "gBench SPA" in spa_route.text
        api_404 = client.get("/api/does-not-exist", headers=headers)
        assert api_404.status_code == 404


def test_cli_main_enforces_loopback_bind():
    with pytest.raises(SystemExit):
        cli_main(["--host", "0.0.0.0"])


def test_session_restore_bearer_logout_and_cookie_attrs(tmp_path):
    app, client, _ = _build_test_client(tmp_path)
    with client:
        # GET /api/auth/session without cookie -> 401
        assert client.get("/api/auth/session").status_code == 401

        # Bootstrap session via POST /api/auth/session
        res = client.post(
            "/api/auth/session",
            json={"token": "bootstrap-secret-token-1234567890"},
        )
        assert res.status_code == 200
        csrf = res.json()["csrf_token"]

        # GET /api/auth/session restores CSRF token using HttpOnly cookie
        restored = client.get("/api/auth/session")
        assert restored.status_code == 200
        assert restored.json() == {"authenticated": True, "csrf_token": csrf}

        # Logout delete_cookie carries HttpOnly + SameSite=strict
        lo = client.post(
            "/api/auth/logout", headers={"X-GBench-CSRF": csrf}
        )
        assert lo.status_code == 200
        del_cookie = lo.headers.get("set-cookie", "")
        assert "HttpOnly" in del_cookie
        assert (
            "SameSite=strict" in del_cookie or "SameSite=Strict" in del_cookie
        )
        assert client.get("/api/auth/session").status_code == 401

        # Bearer session token issued directly is also revoked by logout
        sess = app.state.sessions.create_session()
        bearer_hdr = {"Authorization": f"Bearer {sess.session_id}"}
        assert (
            client.get("/api/catalog", headers=bearer_hdr).status_code == 200
        )
        assert (
            client.post("/api/auth/logout", headers=bearer_hdr).status_code
            == 200
        )
        assert (
            client.get("/api/catalog", headers=bearer_hdr).status_code == 401
        )


def test_bootstrap_token_registered_for_redaction_and_results_dir_rejected(
    tmp_path,
):
    from gbench.utils.redaction import redact_text

    app, client, _ = _build_test_client(tmp_path)
    token = app.state.sessions.bootstrap_token
    assert token not in redact_text(f"leaked {token}")
    assert "[REDACTED]" in redact_text(f"leaked {token}")

    headers = {"Authorization": f"Bearer {token}"}
    with client:
        bad = client.post(
            "/api/jobs",
            headers=headers,
            json={
                "spec": {
                    "mode": "performance",
                    "models": ["google/gemma-4-E4B-it"],
                    "num_gpus": 1,
                    "results_dir": "/tmp/attacker_dir",
                }
            },
        )
        assert bad.status_code == 422


def test_traces_model_query_param_and_sse_framing_sanitized(tmp_path):
    _app, client, results_dir = _build_test_client(tmp_path)
    rdir = _seed_run(results_dir, "04-12-120000", acc=90.0)
    (rdir / "eval_mmlu_other_hf.json").write_text(
        json.dumps(
            {
                "eval_name": "mmlu",
                "model_name": "org/other-model",
                "sample_traces": [{"sample_idx": 0, "tag": "other"}],
            }
        ),
        encoding="utf-8",
    )
    headers = {
        "Authorization": "Bearer bootstrap-secret-token-1234567890"
    }
    with client:
        tr = client.get(
            "/api/runs/04-12-120000/traces/mmlu?model=org/other-model",
            headers=headers,
        )
        assert tr.status_code == 200
        assert tr.json()["traces"] == [{"sample_idx": 0, "tag": "other"}]

        # Inject carriage return in job log and verify single SSE data frame
        _app.state.db.create_job(
            spec=JobSpec(
                mode="performance",
                models=["m"],
                remote_endpoint="http://127.0.0.1:18000/v1",
                tokenizer="google/gemma-4-E4B-it",
            ),
            argv=[],
            results_dir=str(results_dir),
        )
        jobs = client.get("/api/jobs", headers=headers).json()["jobs"]
        jid = jobs[0]["id"]
        _app.state.queue_manager._publish_log_line(
            jid, "ok\revent: hacked\ndata: boom"
        )
        _app.state.db.mark_finished(jid, "succeeded", 0)
        with client.stream(
            "GET", f"/api/jobs/{jid}/logs", headers=headers
        ) as resp:
            body = "".join(resp.iter_text())
        assert "\nevent: hacked\n" not in body
        assert "data: ok event: hacked data: boom\n" in body


def test_sse_logs_emits_keepalive_without_cancelling_subscribe_logs(
    tmp_path, monkeypatch
):
    import asyncio

    import gbench.web.app as web_app
    from gbench.web.protocols import LogEvent, ProviderBundle

    class _SlowLogStream:
        def __init__(self) -> None:
            self.cancelled = False
            self.closed = False

        def get_logs(self, job_id: str):
            return []

        async def subscribe_logs(
            self, job_id: str, *, last_event_id=None
        ):
            try:
                await asyncio.sleep(0.09)
                yield LogEvent(cursor="1", line="after-pause")
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            finally:
                self.closed = True

    monkeypatch.setattr(web_app, "_SSE_KEEPALIVE_SECONDS", 0.02)
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    db = JobDatabase(tmp_path / "keepalive.db")
    log_stream = _SlowLogStream()
    app = create_app(
        results_dir=results_dir,
        db=db,
        auth_token="bootstrap-secret-token-1234567890",
        providers=ProviderBundle(log_stream=log_stream),
    )
    job = db.create_job(
        spec=JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
        ),
        argv=[],
        results_dir=str(results_dir),
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    headers = {
        "Authorization": "Bearer bootstrap-secret-token-1234567890"
    }
    with client:
        with client.stream(
            "GET", f"/api/jobs/{job['id']}/logs", headers=headers
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())

    assert ": keepalive\n\n" in body
    assert "id: 1\ndata: after-pause\n\n" in body
    assert "event: end\ndata: eof\n\n" in body
    assert not log_stream.cancelled
    assert log_stream.closed


def test_sse_logs_disconnect_after_task_finishes_retrieves_exception(
    tmp_path, monkeypatch
):
    import asyncio
    import gc
    from types import SimpleNamespace

    import gbench.web.app as web_app
    from gbench.web.protocols import Principal, ProviderBundle

    trigger = asyncio.Event()

    class _FailingAfterPauseStream:
        def __init__(self) -> None:
            self.closed = False

        def get_logs(self, job_id: str):
            return []

        async def subscribe_logs(
            self, job_id: str, *, last_event_id=None
        ):
            try:
                await trigger.wait()
                raise RuntimeError("stream failed after keepalive")
                yield  # pragma: no cover
            finally:
                self.closed = True

    monkeypatch.setattr(web_app, "_SSE_KEEPALIVE_SECONDS", 0.01)
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    db = JobDatabase(tmp_path / "disconnect.db")
    log_stream = _FailingAfterPauseStream()
    app = create_app(
        results_dir=results_dir,
        db=db,
        auth_token="bootstrap-secret-token-1234567890",
        providers=ProviderBundle(log_stream=log_stream),
    )
    job = db.create_job(
        spec=JobSpec(
            mode="performance",
            models=["m"],
            remote_endpoint="http://127.0.0.1:18000/v1",
            tokenizer="google/gemma-4-E4B-it",
        ),
        argv=[],
        results_dir=str(results_dir),
    )
    logs_route = next(
        r
        for r in app.routes
        if getattr(r, "path", None) == "/api/jobs/{job_id}/logs"
    )

    loop_errors = []

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda _l, ctx: loop_errors.append(ctx))
        resp = await logs_route.endpoint(
            job_id=job["id"],
            request=SimpleNamespace(headers={}),
            last_event_id=None,
            _principal=Principal(id="tester"),
        )
        body_iter = resp.body_iterator
        chunk = await body_iter.__anext__()
        assert chunk == ": keepalive\n\n"
        # Complete next_task with RuntimeError while _events() is suspended
        # at yield ": keepalive\n\n", then simulate client disconnect.
        trigger.set()
        await asyncio.sleep(0.02)
        await body_iter.aclose()
        await asyncio.sleep(0)
        gc.collect()

    asyncio.run(_run())
    assert log_stream.closed
    assert loop_errors == []


def test_compare_rejects_duplicate_run_ids(tmp_path):
    _, client, _ = _build_test_client(tmp_path)
    headers = {"Authorization": "Bearer bootstrap-secret-token-1234567890"}
    with client:
        response = client.get(
            "/api/runs/compare?run_ids=r1,r1", headers=headers
        )
        assert response.status_code == 400
        assert "distinct" in response.json()["detail"]
