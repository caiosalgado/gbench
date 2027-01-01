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

"""Async job queue, GPU/port/Docker lease manager, and SSE log broadcaster."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import sys
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Deque, Dict, List, Optional

from gbench.core.config import (
    DEFAULT_SERVER_PORT,
    IDLE_FREE_FRACTION,
    SERVER_PORT_SEARCH_SPAN,
    GpuInfo,
    gpu_inventory,
    port_is_free,
)
from gbench.utils.calibrate import _docker_networks
from gbench.utils.proc_compat import (
    get_process_group,
    new_process_group_kwargs,
    terminate_process_group,
)
from gbench.web.cli_contract import (
    build_argv,
    build_subprocess_env,
    planned_per_task_network_suites,
)
from gbench.web.db import JobDatabase
from gbench.web.progress import ProgressTracker
from gbench.web.protocols import LogEvent
from gbench.web.schemas import JobSpec
from gbench.web.security import (
    PathSecurityError,
    redact_log_line,
    safe_resolve_under,
    validate_run_id,
)

_MAX_LOG_LINES = 5000
_SUBPROCESS_LINE_LIMIT = 4 * 1024 * 1024
_MAX_SUBSCRIBER_QUEUE = 1000
_LOG_DIR_NAME = ".gbench_web_logs"
_LOG_POLL_INTERVAL = 0.05
_LOG_CHUNK_BYTES = 65536
_RESULTS_DIR_RE = re.compile(r"Results directory:\s*(.+?)\s*$")


def _parse_proc_stat(
    pid: int, proc_root: Path = Path("/proc")
) -> Optional[tuple[str, Optional[int]]]:
    """Return (state, start_ticks) from /proc/<pid>/stat or None."""
    stat_path = proc_root / str(pid) / "stat"
    if not stat_path.exists():
        return None
    try:
        stat_text = stat_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = stat_text.rfind(")")
    if rparen == -1:
        return None
    after = stat_text[rparen + 2 :].split()
    if not after:
        return None
    state = after[0]
    start_ticks: Optional[int] = None
    if len(after) > 19:
        try:
            start_ticks = int(after[19])
        except ValueError:
            start_ticks = None
    return state, start_ticks


def read_proc_start_ticks(
    pid: Optional[int], proc_root: Path = Path("/proc")
) -> Optional[int]:
    """Read field 22 (starttime ticks) of /proc/<pid>/stat."""
    if not pid or pid <= 0:
        return None
    parsed = _parse_proc_stat(pid, proc_root=proc_root)
    return parsed[1] if parsed is not None else None


def is_gbench_process_alive(
    pid: Optional[int],
    expected_start_ticks: Optional[int] = None,
    proc_root: Path = Path("/proc"),
) -> bool:
    """Verify PID is alive, non-zombie, same start time, and gbench."""
    if not pid or pid <= 0:
        return False
    parsed = _parse_proc_stat(pid, proc_root=proc_root)
    if parsed is None:
        return False
    state, actual_ticks = parsed
    if state in ("Z", "X", "x"):
        return False
    if expected_start_ticks is not None:
        if actual_ticks is None or actual_ticks != expected_start_ticks:
            return False
    cmd_path = proc_root / str(pid) / "cmdline"
    try:
        cmdline_bytes = cmd_path.read_bytes()
    except OSError:
        return False
    argv = [
        arg.decode("utf-8", errors="replace")
        for arg in cmdline_bytes.split(b"\x00")
        if arg
    ]
    if not argv:
        return False
    if any(
        argv[i] == "-m" and argv[i + 1] == "gbench.cli"
        for i in range(len(argv) - 1)
    ):
        return True
    if Path(argv[0]).name == "gbench":
        return True
    if (
        len(argv) >= 2
        and "python" in Path(argv[0]).name.lower()
        and Path(argv[1]).name == "gbench"
    ):
        return True
    return False


def _sanitize_and_redact_log_line(raw_line: str) -> str:
    sanitized = re.sub(r"[\r\n]+", " ", raw_line.rstrip("\r\n"))
    return re.sub(r"[\r\n]+", " ", redact_log_line(sanitized))


def _drain_complete_lines(
    buf: bytearray,
    max_line_bytes: int = _SUBPROCESS_LINE_LIMIT,
) -> List[str]:
    """Extract complete newline-delimited (or capped) lines from `buf`."""
    lines: List[str] = []
    while True:
        nl = buf.find(b"\n")
        if nl != -1:
            line_bytes = bytes(buf[: nl + 1])
            del buf[: nl + 1]
            lines.append(line_bytes.decode("utf-8", errors="replace"))
        elif len(buf) >= max_line_bytes:
            line_bytes = bytes(buf[:max_line_bytes])
            del buf[:max_line_bytes]
            lines.append(line_bytes.decode("utf-8", errors="replace"))
        else:
            break
    return lines


def _read_log_lines_from_handle(
    rf: Any,
    buf: bytearray,
    *,
    flush_tail: bool = False,
    max_chunks: Optional[int] = None,
    max_line_bytes: int = _SUBPROCESS_LINE_LIMIT,
) -> tuple[List[str], bool]:
    """Read appended bytes from `rf` and return (lines, hit_eof)."""
    out: List[str] = []
    chunks = 0
    hit_eof = False
    while max_chunks is None or chunks < max_chunks:
        chunk = rf.read(_LOG_CHUNK_BYTES)
        if not chunk:
            hit_eof = True
            break
        chunks += 1
        buf.extend(chunk)
        out.extend(_drain_complete_lines(buf, max_line_bytes))
    if flush_tail and hit_eof and buf:
        out.append(bytes(buf).decode("utf-8", errors="replace"))
        buf.clear()
    return out, hit_eof


class QueueManager:
    """Manages queued/running gbench subprocesses and resource leases."""

    def __init__(
        self,
        db: JobDatabase,
        results_dir: Path | str,
        *,
        gpu_provider: Optional[Callable[[], Optional[List[GpuInfo]]]] = None,
        port_checker: Optional[Callable[[int], bool]] = None,
        docker_net_provider: Optional[
            Callable[[], Optional[Dict[str, Any]]]
        ] = None,
        process_cmd_prefix: Optional[List[str]] = None,
        gcs_sync: Any = None,
        cancel_grace_seconds: float = 5.0,
    ) -> None:
        self.db = db
        self.results_dir = Path(results_dir).resolve()
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self._gpu_provider = gpu_provider or gpu_inventory
        self._port_checker = port_checker or port_is_free
        self._docker_net_provider = docker_net_provider or _docker_networks
        self._cmd_prefix = process_cmd_prefix or [
            sys.executable,
            "-m",
            "gbench.cli",
        ]
        self.gcs_sync = gcs_sync
        self._cancel_grace = cancel_grace_seconds

        self.paused = False
        self._started = False
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._scheduler_task: Optional[asyncio.Task[None]] = None
        self._active_tasks: Dict[str, asyncio.Task[None]] = {}
        self._procs: Dict[str, asyncio.subprocess.Process] = {}
        self._cancelled_ids: set[str] = set()
        self._logs: Dict[str, Deque[str]] = {}
        self._log_base_seq: Dict[str, int] = {}
        self._progress: Dict[str, ProgressTracker] = {}
        self._subscribers: Dict[str, List[asyncio.Queue[Optional[str]]]] = {}
        self._event_subscribers: Dict[
            str, List[asyncio.Queue[Optional[tuple[int, str]]]]
        ] = {}
        self._lease_lock = asyncio.Lock()

    def _job_log_path(
        self, job_id: str, *, create_dir: bool = False
    ) -> Path:
        """Return validated path for a job's persistent combined log."""
        clean_id = validate_run_id(job_id)
        log_dir = safe_resolve_under(self.results_dir, _LOG_DIR_NAME)
        if create_dir:
            log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                os.chmod(log_dir, 0o700)
            except OSError:
                pass
        return safe_resolve_under(log_dir, f"{clean_id}.log")

    def _consume_log_line(
        self,
        job_id: str,
        line: str,
        tracker: Optional[ProgressTracker],
        run_dir: Optional[Path],
        reported_dir_raw: Optional[str],
        *,
        publish: bool = True,
    ) -> tuple[Optional[Path], Optional[str]]:
        if publish:
            self._publish_log_line(job_id, line)
        m = _RESULTS_DIR_RE.search(line)
        if m:
            reported_dir_raw = m.group(1).strip()
            resolved_dir = self._resolve_reported_run_dir(reported_dir_raw)
            if resolved_dir is not None:
                run_dir = resolved_dir
                self.db.update_run_id(job_id, resolved_dir.name)
        if tracker is not None:
            tracker.feed_line(line, run_dir=run_dir)
        return run_dir, reported_dir_raw

    def _replay_log_file(
        self,
        job: Dict[str, Any],
        *,
        flush_tail: bool,
    ) -> tuple[int, Optional[Path], Optional[str]]:
        """Replay existing log lines into _logs and ProgressTracker."""
        job_id = job["id"]
        spec = JobSpec.model_validate(job["spec"])
        run_dir = self._resolve_reported_run_dir(job.get("run_id"))
        reported_dir_raw: Optional[str] = None
        tracker = ProgressTracker(spec, results_dir=run_dir)
        self._progress[job_id] = tracker

        try:
            log_path = self._job_log_path(job_id, create_dir=False)
        except PathSecurityError:
            return 0, run_dir, reported_dir_raw
        if log_path.is_symlink() or not log_path.is_file():
            return 0, run_dir, reported_dir_raw

        buf = bytearray()
        ring = self._logs.setdefault(job_id, deque(maxlen=_MAX_LOG_LINES))
        ring.clear()
        self._log_base_seq[job_id] = 0
        offset = 0
        try:
            with open(log_path, "rb") as rf:
                lines, _ = _read_log_lines_from_handle(
                    rf, buf, flush_tail=flush_tail
                )
                offset = rf.tell() - len(buf)
        except OSError:
            return 0, run_dir, reported_dir_raw

        for line in lines:
            if ring.maxlen is not None and len(ring) >= ring.maxlen:
                self._log_base_seq[job_id] = (
                    self._log_base_seq.get(job_id, 0) + 1
                )
            ring.append(_sanitize_and_redact_log_line(line))
            run_dir, reported_dir_raw = self._consume_log_line(
                job_id,
                line,
                tracker,
                run_dir,
                reported_dir_raw,
                publish=False,
            )
        return offset, run_dir, reported_dir_raw

    def _infer_recovered_outcome(
        self, run_dir: Optional[Path]
    ) -> tuple[str, Optional[int], Optional[str]]:
        """Infer exit status of a reparented job from its final summary.json.

        Because Linux disallows ``waitpid()`` on non-child PIDs after a backend
        restart, we only promote away from ``interrupted`` when ``gbench`` has
        written a valid final ``summary.json`` carrying
        ``total_configurations``.
        """
        default_outcome = (
            "interrupted",
            None,
            "recovered process exited after web backend restart",
        )
        if run_dir is None:
            return default_outcome
        summary_path = run_dir / "summary.json"
        if summary_path.is_symlink() or not summary_path.is_file():
            return default_outcome
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return default_outcome
        if not isinstance(data, dict):
            return default_outcome

        failed_configs = data.get("failed_configurations")
        failures = data.get("failures")
        models = data.get("models")
        has_golden_err = isinstance(models, list) and any(
            isinstance(m, dict)
            and m.get("benchmark_type") == "golden"
            and m.get("status") == "error"
            for m in models
        )
        has_golden_fail = isinstance(models, list) and any(
            isinstance(m, dict)
            and m.get("benchmark_type") == "golden"
            and m.get("status") == "failed"
            for m in models
        )
        # Golden Set entries in summary.json sometimes omit benchmark_type
        # when run with --golden-only (distinguished by task_results list).
        if isinstance(models, list):
            for m in models:
                if isinstance(m, dict) and isinstance(
                    m.get("task_results"), list
                ):
                    if m.get("status") == "error":
                        has_golden_err = True
                    elif m.get("status") == "failed":
                        has_golden_fail = True

        if (
            has_golden_err
            or (
                isinstance(failed_configs, int)
                and not isinstance(failed_configs, bool)
                and failed_configs > 0
            )
            or (isinstance(failures, list) and len(failures) > 0)
        ):
            return (
                "harness_error",
                2,
                "recovered run completed with harness errors "
                "(exit code 2 inferred from summary.json)",
            )
        if has_golden_fail:
            return (
                "failed",
                1,
                "recovered model verification failed "
                "(exit code 1 inferred from summary.json)",
            )
        total_cfg = data.get("total_configurations")
        if isinstance(total_cfg, int) and not isinstance(total_cfg, bool):
            return ("succeeded", 0, None)
        return default_outcome

    async def _finalize_gcs_sync(
        self,
        job_id: str,
        status: str,
        spec: JobSpec,
        run_dir: Optional[Path],
        run_id: Optional[str],
    ) -> None:
        """Upload completed/model-failed runs to GCS or mark skipped."""
        if (
            status in ("succeeded", "failed")
            and spec.gcs_sync
            and run_dir is not None
            and self.gcs_sync is not None
        ):
            try:
                res = await asyncio.to_thread(
                    self.gcs_sync.sync_run,
                    run_dir,
                    run_id=run_id,
                    bucket=spec.gcs_bucket,
                    prefix=spec.gcs_prefix,
                )
                gcs_status = str(res.get("status", "skipped"))
                gcs_uri = res.get("gcs_uri")
                raw_gcs_err = res.get("error")
                gcs_err = (
                    redact_log_line(str(raw_gcs_err)) if raw_gcs_err else None
                )
                self.db.update_gcs_status(
                    job_id,
                    gcs_status=gcs_status,
                    gcs_uri=gcs_uri,
                    gcs_error=gcs_err,
                )
                if gcs_err:
                    self._publish_log_line(
                        job_id, f"GCS sync {gcs_status}: {gcs_err}"
                    )
            except Exception as gcs_exc:  # noqa: BLE001
                redacted_err = redact_log_line(str(gcs_exc))
                self.db.update_gcs_status(
                    job_id,
                    gcs_status="error",
                    gcs_uri=None,
                    gcs_error=redacted_err,
                )
                self._publish_log_line(
                    job_id, f"GCS sync error: {redacted_err}"
                )
        else:
            self.db.update_gcs_status(
                job_id, gcs_status="skipped", gcs_uri=None
            )

    def _settle_gcs_status(self, job_id: str) -> None:
        """Mark a finished job's GCS sync skipped if nothing resolved it.

        A job that asked for a sync starts as "pending". One that ends without
        reaching _finalize_gcs_sync (it died with the backend, or its task
        raised) uploads nothing later either.
        """
        job = self.db.get_job(job_id)
        if (
            job is not None
            and job["status"] not in ("queued", "running")
            and job["gcs_status"] == "pending"
        ):
            self.db.update_gcs_status(
                job_id, gcs_status="skipped", gcs_uri=None
            )

    async def _watch_recovered_job(
        self,
        job_id: str,
        pid: int,
        expected_ticks: Optional[int],
        *,
        log_offset: int = 0,
        run_dir: Optional[Path] = None,
        reported_dir_raw: Optional[str] = None,
    ) -> None:
        """Monitor surviving gbench PID across backend restarts until exit."""
        tracker = self._progress.get(job_id)
        try:
            log_path: Optional[Path] = self._job_log_path(
                job_id, create_dir=False
            )
        except PathSecurityError:
            log_path = None
        buf = bytearray()
        rf: Any = None
        try:
            while not self._stop_event.is_set():
                if (
                    rf is None
                    and log_path is not None
                    and not log_path.is_symlink()
                    and log_path.is_file()
                ):
                    try:
                        rf = open(log_path, "rb")
                        if log_offset > 0:
                            rf.seek(log_offset)
                    except OSError:
                        rf = None
                if rf is not None:
                    lines, hit_eof = _read_log_lines_from_handle(
                        rf, buf, flush_tail=False, max_chunks=16
                    )
                    for line in lines:
                        run_dir, reported_dir_raw = self._consume_log_line(
                            job_id,
                            line,
                            tracker,
                            run_dir,
                            reported_dir_raw,
                        )
                    if not hit_eof:
                        await asyncio.sleep(0)
                        continue
                if not is_gbench_process_alive(pid, expected_ticks):
                    break
                await asyncio.sleep(0.1)
            if self._stop_event.is_set() and is_gbench_process_alive(
                pid, expected_ticks
            ):
                return

            if (
                rf is None
                and log_path is not None
                and not log_path.is_symlink()
                and log_path.is_file()
            ):
                try:
                    rf = open(log_path, "rb")
                    if log_offset > 0:
                        rf.seek(log_offset)
                except OSError:
                    rf = None
            if rf is not None:
                lines, _ = _read_log_lines_from_handle(
                    rf, buf, flush_tail=True
                )
                for line in lines:
                    run_dir, reported_dir_raw = self._consume_log_line(
                        job_id,
                        line,
                        tracker,
                        run_dir,
                        reported_dir_raw,
                    )

            current = self.db.get_job(job_id)
            if current is not None and current["status"] == "running":
                if run_dir is None and current.get("run_id"):
                    run_dir = self._resolve_reported_run_dir(current["run_id"])
                run_id = run_dir.name if run_dir is not None else None
                spec = JobSpec.model_validate(current["spec"])
                if job_id in self._cancelled_ids:
                    status = "cancelled"
                    self.db.mark_finished(
                        job_id,
                        status=status,
                        exit_code=None,
                        error="cancelled by user",
                        run_id=run_id,
                    )
                else:
                    status, inferred_rc, inferred_err = (
                        self._infer_recovered_outcome(run_dir)
                    )
                    if status == "succeeded" and tracker is not None:
                        tracker.mark_completed()
                    self.db.mark_finished(
                        job_id,
                        status=status,
                        exit_code=inferred_rc,
                        error=inferred_err,
                        run_id=run_id,
                    )
                await self._finalize_gcs_sync(
                    job_id, status, spec, run_dir, run_id
                )
            self.db.release_lease(job_id)
        finally:
            if rf is not None:
                try:
                    rf.close()
                except OSError:
                    pass
            self._cancelled_ids.discard(job_id)
            self._settle_gcs_status(job_id)
            self._active_tasks.pop(job_id, None)
            self._notify_log_eof(job_id)
            self._wake_event.set()

    async def recover_on_startup(self) -> List[str]:
        """Mark dead/recycled jobs as interrupted; watch surviving PIDs."""
        recovered: List[str] = []
        for job in self.db.list_jobs(status="running"):
            pid = job.get("pid")
            expected_ticks = job.get("proc_start_ticks")
            if not is_gbench_process_alive(pid, expected_ticks):
                self.db.mark_finished(
                    job["id"],
                    status="interrupted",
                    exit_code=None,
                    error="web backend restarted while job was not running",
                )
                self._settle_gcs_status(job["id"])
                self.db.release_lease(job["id"])
                recovered.append(job["id"])
            else:
                job_id = job["id"]
                if job_id not in self._active_tasks:
                    offset, run_dir, reported_dir_raw = (
                        self._replay_log_file(job, flush_tail=False)
                    )
                    task = asyncio.create_task(
                        self._watch_recovered_job(
                            job_id,
                            int(pid),
                            expected_ticks,
                            log_offset=offset,
                            run_dir=run_dir,
                            reported_dir_raw=reported_dir_raw,
                        )
                    )
                    self._active_tasks[job_id] = task
        self.db.release_orphaned_leases()
        return recovered

    async def start(self) -> None:
        if self._started:
            return
        await self.recover_on_startup()
        self._stop_event.clear()
        self._started = True
        self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        self._wake_event.set()

    async def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._scheduler_task is not None:
            await self._scheduler_task
            self._scheduler_task = None
        for job_id in list(self._procs):
            await self.cancel_job(job_id)
        if self._active_tasks:
            await asyncio.gather(
                *self._active_tasks.values(), return_exceptions=True
            )
        self._started = False

    async def pause_queue(self) -> None:
        self.paused = True

    async def resume_queue(self) -> None:
        self.paused = False
        self._wake_event.set()

    async def enqueue(
        self, spec: JobSpec, priority: int = 0
    ) -> Dict[str, Any]:
        job_results_dir = str(self.results_dir)
        argv = build_argv(spec, results_dir_override=job_results_dir)
        job = self.db.create_job(
            spec=spec,
            argv=argv,
            results_dir=job_results_dir,
            priority=priority,
        )
        self._logs.setdefault(job["id"], deque(maxlen=_MAX_LOG_LINES))
        self._progress[job["id"]] = ProgressTracker(spec)
        self._wake_event.set()
        return job

    def job_progress(self, job: Dict[str, Any]) -> Dict[str, Any]:
        """Return serialized JobProgress dict for a job record."""
        job_id = job["id"]
        tracker = self._progress.get(job_id)
        if tracker is None:
            spec = JobSpec.model_validate(job["spec"])
            run_dir = self._resolve_reported_run_dir(job.get("run_id"))
            tracker = ProgressTracker(spec, results_dir=run_dir)
            if job.get("status") == "succeeded":
                tracker.mark_completed()
            elif job.get("status") != "queued":
                try:
                    log_path = self._job_log_path(job_id, create_dir=False)
                except PathSecurityError:
                    log_path = None
                if (
                    log_path is not None
                    and not log_path.is_symlink()
                    and log_path.is_file()
                ):
                    buf = bytearray()
                    try:
                        with open(log_path, "rb") as rf:
                            lines, _ = _read_log_lines_from_handle(
                                rf, buf, flush_tail=True
                            )
                    except OSError:
                        lines = []
                    for line in lines:
                        m = _RESULTS_DIR_RE.search(line)
                        if m:
                            resolved = self._resolve_reported_run_dir(
                                m.group(1).strip()
                            )
                            if resolved is not None:
                                run_dir = resolved
                        tracker.feed_line(line, run_dir=run_dir)
            if job.get("status") != "running":
                self._progress[job_id] = tracker
        elif job.get("status") == "succeeded":
            tracker.mark_completed()
        return tracker.snapshot().model_dump()

    async def clone_job(
        self, job_id: str, enqueue: bool = True
    ) -> Dict[str, Any]:
        existing = self.db.get_job(job_id)
        if existing is None:
            raise KeyError(job_id)
        spec = JobSpec.model_validate(existing["spec"])
        if not enqueue:
            return {"spec": spec.model_dump(), "job": None}
        cloned = await self.enqueue(spec, priority=existing["priority"])
        return cloned

    async def reorder_jobs(self, job_ids: List[str]) -> List[Dict[str, Any]]:
        res = self.db.reorder_queued_jobs(job_ids)
        self._wake_event.set()
        return res

    async def cancel_job(self, job_id: str) -> Dict[str, Any]:
        job = self.db.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["status"] == "queued":
            self.db.mark_finished(
                job_id,
                status="cancelled",
                exit_code=None,
                error="cancelled while queued",
            )
            self._settle_gcs_status(job_id)
            self.db.release_lease(job_id)
            self._notify_log_eof(job_id)
            updated = self.db.get_job(job_id)
            assert updated is not None
            return updated

        if job["status"] != "running":
            return job

        self._cancelled_ids.add(job_id)
        proc = self._procs.get(job_id)
        pid = job.get("pid")
        pgid = job.get("pgid")
        expected_ticks = job.get("proc_start_ticks")
        if proc is not None and proc.returncode is None:
            target_pgid = pgid or proc.pid
            terminate_process_group(target_pgid, force=False, proc=proc)
            try:
                await asyncio.wait_for(
                    proc.wait(), timeout=self._cancel_grace
                )
            except asyncio.TimeoutError:
                terminate_process_group(target_pgid, force=True, proc=proc)
                await proc.wait()
        elif pgid is not None and is_gbench_process_alive(pid, expected_ticks):
            terminate_process_group(int(pgid), force=False)
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self._cancel_grace
            while loop.time() < deadline:
                if not is_gbench_process_alive(pid, expected_ticks):
                    break
                await asyncio.sleep(0.05)
            if is_gbench_process_alive(pid, expected_ticks):
                terminate_process_group(int(pgid), force=True)
                kill_deadline = loop.time() + 1.0
                while loop.time() < kill_deadline:
                    if not is_gbench_process_alive(pid, expected_ticks):
                        break
                    await asyncio.sleep(0.02)

        task = self._active_tasks.get(job_id)
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        updated = self.db.get_job(job_id)
        if updated is not None and updated["status"] == "running":
            self.db.mark_finished(
                job_id,
                status="cancelled",
                exit_code=None,
                error="cancelled by user",
            )
            self._settle_gcs_status(job_id)
            self.db.release_lease(job_id)
            self._cancelled_ids.discard(job_id)
            self._notify_log_eof(job_id)
            self._wake_event.set()
            updated = self.db.get_job(job_id)
        assert updated is not None
        return updated

    def _load_logs_from_disk_if_empty(self, job_id: str) -> None:
        existing = self._logs.get(job_id)
        if existing:
            return
        try:
            log_path = self._job_log_path(job_id, create_dir=False)
        except PathSecurityError:
            return
        if log_path.is_symlink() or not log_path.is_file():
            return
        buf = bytearray()
        ring: Deque[str] = deque(maxlen=_MAX_LOG_LINES)
        base_seq = 0
        try:
            with open(log_path, "rb") as rf:
                lines, _ = _read_log_lines_from_handle(
                    rf, buf, flush_tail=True
                )
        except OSError:
            return
        for raw_line in lines:
            if ring.maxlen is not None and len(ring) >= ring.maxlen:
                base_seq += 1
            ring.append(_sanitize_and_redact_log_line(raw_line))
        if ring:
            self._logs[job_id] = ring
            self._log_base_seq[job_id] = base_seq

    def get_logs(self, job_id: str) -> List[str]:
        self._load_logs_from_disk_if_empty(job_id)
        buf = self._logs.get(job_id)
        return list(buf) if buf is not None else []

    async def subscribe_logs(self, job_id: str) -> AsyncIterator[str]:
        """Yield historical + live redacted log lines for SSE streaming."""
        q: asyncio.Queue[Optional[str]] = asyncio.Queue(
            maxsize=_MAX_SUBSCRIBER_QUEUE
        )
        self._subscribers.setdefault(job_id, []).append(q)
        try:
            # A job that finishes during replay will have queued its tail and EOF.
            job = self.db.get_job(job_id)
            for line in self.get_logs(job_id):
                yield line
            if job is not None and job["status"] not in ("queued", "running"):
                return
            while True:
                item = await q.get()
                if item is None:
                    break
                yield item
        finally:
            subs = self._subscribers.get(job_id, [])
            if q in subs:
                subs.remove(q)

    async def subscribe_log_events(
        self,
        job_id: str,
        *,
        last_event_id: Optional[str] = None,
    ) -> AsyncIterator[LogEvent]:
        """Yield cursor-indexed LogEvent frames supporting Last-Event-ID."""
        last_seq: Optional[int] = None
        if last_event_id is not None and last_event_id.strip():
            try:
                parsed = int(last_event_id.strip())
                if parsed >= 0:
                    last_seq = parsed
            except ValueError:
                last_seq = None

        eq: asyncio.Queue[Optional[tuple[int, str]]] = asyncio.Queue(
            maxsize=_MAX_SUBSCRIBER_QUEUE
        )
        self._event_subscribers.setdefault(job_id, []).append(eq)
        try:
            self._load_logs_from_disk_if_empty(job_id)
            buf = self._logs.get(job_id)
            base = self._log_base_seq.get(job_id, 0)
            snapshot = list(buf) if buf is not None else []
            # Check completion before yielding, as in subscribe_logs.
            job = self.db.get_job(job_id)
            emitted_seq = -1
            for idx, line in enumerate(snapshot):
                seq = base + idx
                if last_seq is None or seq > last_seq:
                    emitted_seq = seq
                    yield LogEvent(cursor=str(seq), line=line)

            if job is not None and job["status"] not in ("queued", "running"):
                return
            while True:
                item = await eq.get()
                if item is None:
                    break
                seq, line = item
                if (
                    last_seq is None or seq > last_seq
                ) and seq > emitted_seq:
                    emitted_seq = seq
                    yield LogEvent(cursor=str(seq), line=line)
        finally:
            subs = self._event_subscribers.get(job_id, [])
            if eq in subs:
                subs.remove(eq)

    @staticmethod
    def _enqueue_subscriber(
        q: asyncio.Queue[Any], item: Any
    ) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def _publish_log_line(self, job_id: str, raw_line: str) -> None:
        clean = _sanitize_and_redact_log_line(raw_line)
        buf = self._logs.setdefault(job_id, deque(maxlen=_MAX_LOG_LINES))
        base = self._log_base_seq.get(job_id, 0)
        if buf.maxlen is not None and len(buf) >= buf.maxlen:
            base += 1
            self._log_base_seq[job_id] = base
        buf.append(clean)
        seq = base + len(buf) - 1
        for q in list(self._subscribers.get(job_id, [])):
            self._enqueue_subscriber(q, clean)
        for eq in list(self._event_subscribers.get(job_id, [])):
            self._enqueue_subscriber(eq, (seq, clean))

    def _notify_log_eof(self, job_id: str) -> None:
        for q in list(self._subscribers.get(job_id, [])):
            self._enqueue_subscriber(q, None)
        for eq in list(self._event_subscribers.get(job_id, [])):
            self._enqueue_subscriber(eq, None)

    def _required_docker_subnets(self, spec: JobSpec) -> int:
        net_suites = planned_per_task_network_suites(spec)
        if not net_suites:
            return 0
        if spec.sandboxes is not None:
            return int(spec.sandboxes)
        if spec.batch_sizes:
            return int(spec.batch_sizes[0])
        return 1

    def _pick_free_port(self, used_ports: set[int]) -> Optional[int]:
        for port in range(
            DEFAULT_SERVER_PORT, DEFAULT_SERVER_PORT + SERVER_PORT_SEARCH_SPAN
        ):
            if port in used_ports:
                continue
            if self._port_checker(port):
                return port
        return None

    async def _try_acquire_resources(
        self, job: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        spec = JobSpec.model_validate(job["spec"])
        leases = self.db.list_leases()
        used_gpus = {u for lease in leases for u in lease["gpu_uuids"]}
        used_ports = {
            int(lease["server_port"])
            for lease in leases
            if lease["server_port"] is not None
        }
        used_subnets = sum(int(lease["docker_subnets"]) for lease in leases)

        req_subnets = self._required_docker_subnets(spec)
        if req_subnets > 0:
            net_info = await asyncio.to_thread(self._docker_net_provider)
            if isinstance(net_info, dict) and "free" in net_info:
                if used_subnets + req_subnets > int(net_info["free"]):
                    return None

        if spec.remote_endpoint:
            # Mirror gbench's endpoint_lock: performance and specdec jobs need
            # exclusive access to a remote endpoint so concurrent jobs do not
            # collide with EndpointBusy (rc=2) or skew latency measurements.
            from gbench.utils.endpoint_lock import endpoint_key

            exclusive_modes = ("performance", "perf", "specdec")
            target_ep = await asyncio.to_thread(
                endpoint_key, spec.remote_endpoint
            )
            target_excl = spec.mode in exclusive_modes
            for lease in leases:
                if lease.get("job_id") == job["id"]:
                    continue
                other = self.db.get_job(lease["job_id"])
                if not other or not isinstance(other.get("spec"), dict):
                    continue
                other_ep = other["spec"].get("remote_endpoint")
                if not other_ep:
                    continue
                other_key = await asyncio.to_thread(
                    endpoint_key, str(other_ep)
                )
                if other_key != target_ep:
                    continue
                other_mode = str(other["spec"].get("mode") or "")
                if target_excl or other_mode in exclusive_modes:
                    return None
            return self.db.acquire_lease(
                job["id"],
                gpu_uuids=[],
                server_port=None,
                docker_subnets=req_subnets,
            )

        if spec.preflight and spec.num_gpus is None:
            return self.db.acquire_lease(
                job["id"],
                gpu_uuids=[],
                server_port=None,
                docker_subnets=req_subnets,
            )

        need_gpus = int(spec.num_gpus or 1)
        inv = await asyncio.to_thread(self._gpu_provider)
        chosen_uuids: List[str] = []
        if inv is not None:
            if spec.gpus:
                picked_set: set[str] = set()
                for req in spec.gpus:
                    match = next(
                        (
                            g
                            for g in inv
                            if (req == str(g.index) or req == g.uuid)
                            and g.uuid not in used_gpus
                            and g.uuid not in picked_set
                            and g.idle
                        ),
                        None,
                    )
                    if match is None:
                        return None
                    picked_set.add(match.uuid)
                    chosen_uuids.append(match.uuid)
                chosen_uuids = list(dict.fromkeys(chosen_uuids))
            else:
                idle_gpus = [
                    g
                    for g in inv
                    if g.uuid not in used_gpus
                    and g.idle
                    and (
                        g.total_gb <= 0
                        or g.free_gb >= IDLE_FREE_FRACTION * g.total_gb
                    )
                ]
                if len(idle_gpus) < need_gpus:
                    return None
                chosen_uuids = [g.uuid for g in idle_gpus[:need_gpus]]
        else:
            # No nvidia-smi available: serialize local runs
            if any(
                lease["gpu_uuids"] or lease["server_port"] for lease in leases
            ):
                return None

        port = await asyncio.to_thread(self._pick_free_port, used_ports)
        if port is None:
            return None

        return self.db.acquire_lease(
            job["id"],
            gpu_uuids=chosen_uuids,
            server_port=port,
            docker_subnets=req_subnets,
        )

    async def _scheduler_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.clear()
            if not self.paused:
                async with self._lease_lock:
                    for job in self.db.list_queued_jobs():
                        if self._stop_event.is_set():
                            break
                        if job["id"] in self._active_tasks:
                            continue
                        lease = await self._try_acquire_resources(job)
                        if lease is None:
                            continue
                        self.db.mark_running(job["id"], pid=None, pgid=None)
                        task = asyncio.create_task(
                            self._run_job(job, lease)
                        )
                        self._active_tasks[job["id"]] = task
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                pass

    def _resolve_reported_run_dir(
        self, raw_path: Optional[str]
    ) -> Optional[Path]:
        if not raw_path:
            return None
        text = raw_path.strip()
        if not text:
            return None
        base = self.results_dir.resolve()
        candidate = Path(text)
        try:
            resolved_cand = (
                candidate.resolve()
                if candidate.is_absolute()
                else (base / candidate).resolve()
            )
            rel = resolved_cand.relative_to(base)
        except ValueError:
            return None
        if not rel.parts:
            return None
        try:
            resolved = safe_resolve_under(base, *rel.parts)
        except PathSecurityError:
            return None
        return resolved if resolved.is_dir() else None

    def _detect_new_run_dir(
        self,
        job_results_dir: Path,
        before_dirs: set[str],
        excluded_names: Optional[set[str]] = None,
    ) -> Optional[Path]:
        if not job_results_dir.is_dir():
            return None
        excluded = set(before_dirs)
        if excluded_names:
            excluded.update(excluded_names)
        candidates = [
            p
            for p in job_results_dir.iterdir()
            if p.is_dir()
            and not p.is_symlink()
            and not p.name.startswith(".")
            and p.name not in excluded
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    async def _run_job(
        self, job: Dict[str, Any], lease: Dict[str, Any]
    ) -> None:
        job_id = job["id"]
        spec = JobSpec.model_validate(job["spec"])
        job_results_dir = Path(job["results_dir"])
        before_dirs = (
            {p.name for p in job_results_dir.iterdir() if p.is_dir()}
            if job_results_dir.is_dir()
            else set()
        )
        env = build_subprocess_env()
        if lease["gpu_uuids"]:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(lease["gpu_uuids"])
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        else:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        if lease["server_port"] is not None:
            env["GBENCH_SERVER_PORT"] = str(lease["server_port"])
        else:
            env.pop("GBENCH_SERVER_PORT", None)

        cmd = [*self._cmd_prefix, *job["argv"]]
        run_id: Optional[str] = None
        run_dir: Optional[Path] = None
        tracker = self._progress.get(job_id)
        if tracker is None:
            tracker = ProgressTracker(spec)
            self._progress[job_id] = tracker
        proc: Optional[asyncio.subprocess.Process] = None
        pgid: Optional[int] = None
        reported_dir_raw: Optional[str] = None
        try:
            if job_id in self._cancelled_ids:
                self.db.mark_finished(
                    job_id,
                    status="cancelled",
                    exit_code=None,
                    error="cancelled by user",
                )
                self.db.update_gcs_status(
                    job_id, gcs_status="skipped", gcs_uri=None
                )
                return

            log_path = self._job_log_path(job_id, create_dir=True)
            log_fh = open(log_path, "ab")
            try:
                try:
                    os.chmod(log_path, 0o600)
                except OSError:
                    pass
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=log_fh,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                    **new_process_group_kwargs(),
                )
            finally:
                log_fh.close()
            self._procs[job_id] = proc
            pgid = get_process_group(proc.pid)
            start_ticks = read_proc_start_ticks(proc.pid)
            self.db.update_pid(
                job_id, proc.pid, pgid, proc_start_ticks=start_ticks
            )

            buf = bytearray()
            wait_task = asyncio.create_task(proc.wait())
            with open(log_path, "rb") as rf:
                try:
                    while proc.returncode is None:
                        lines, hit_eof = _read_log_lines_from_handle(
                            rf, buf, flush_tail=False, max_chunks=16
                        )
                        for line in lines:
                            run_dir, reported_dir_raw = self._consume_log_line(
                                job_id,
                                line,
                                tracker,
                                run_dir,
                                reported_dir_raw,
                            )
                            if run_dir is not None:
                                run_id = run_dir.name
                        if not hit_eof:
                            await asyncio.sleep(0)
                            continue
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(wait_task),
                                timeout=_LOG_POLL_INTERVAL,
                            )
                        except asyncio.TimeoutError:
                            pass
                    rc = await wait_task
                    lines, _ = _read_log_lines_from_handle(
                        rf, buf, flush_tail=True
                    )
                    for line in lines:
                        run_dir, reported_dir_raw = self._consume_log_line(
                            job_id, line, tracker, run_dir, reported_dir_raw
                        )
                        if run_dir is not None:
                            run_id = run_dir.name
                finally:
                    if not wait_task.done():
                        wait_task.cancel()

            new_dir = self._resolve_reported_run_dir(reported_dir_raw)
            if new_dir is None:
                claimed = self.db.claimed_run_ids(exclude_job_id=job_id)
                new_dir = self._detect_new_run_dir(
                    job_results_dir, before_dirs, excluded_names=claimed
                )
            if new_dir is not None:
                run_id = new_dir.name
                tracker.set_run_dir(new_dir)

            if job_id in self._cancelled_ids:
                status = "cancelled"
                err = "cancelled by user"
            elif rc == 0:
                status = "succeeded"
                err = None
                tracker.mark_completed()
            elif rc == 1:
                status = "failed"
                err = "model verification failed (exit code 1)"
            else:
                status = "harness_error"
                err = f"harness or runtime error (exit code {rc})"

            self.db.mark_finished(
                job_id,
                status=status,
                exit_code=rc,
                error=err,
                run_id=run_id,
            )
            await self._finalize_gcs_sync(
                job_id, status, spec, new_dir, run_id
            )
        except asyncio.CancelledError:
            current = self.db.get_job(job_id)
            if current is not None and current["status"] == "running":
                self.db.mark_finished(
                    job_id,
                    status=(
                        "cancelled"
                        if job_id in self._cancelled_ids
                        else "interrupted"
                    ),
                    exit_code=None,
                    error="job task cancelled",
                    run_id=run_id,
                )
            raise
        except Exception as exc:  # noqa: BLE001
            self.db.mark_finished(
                job_id,
                status="harness_error",
                exit_code=2,
                error=redact_log_line(str(exc)),
                run_id=run_id,
            )
        finally:
            if proc is not None and proc.returncode is None:
                target_pgid = pgid or proc.pid
                terminate_process_group(target_pgid, force=True, proc=proc)
                try:
                    await proc.wait()
                except Exception:  # noqa: BLE001
                    pass
            self._procs.pop(job_id, None)
            self._cancelled_ids.discard(job_id)
            self._settle_gcs_status(job_id)
            self.db.release_lease(job_id)
            self._active_tasks.pop(job_id, None)
            self._notify_log_eof(job_id)
            self._wake_event.set()
