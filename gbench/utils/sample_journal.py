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

"""The reply journal of one suite run (--resume-samples): what a later run needs to replay the
replies an interrupted run already received.

Storage only: which reply may be journaled or replayed is decided in eval_suites.base, whose code
fingerprint gates it. A journal is a hidden JSONL file in the run directory: a header per session
(what it was measured under), then one record per reply. It holds no prompt, media, gold answer
or endpoint address, and a record that redaction would change is not written.

A journal belongs to the run that holds the lock on its directory. A later run takes that lock,
which a live owner (a suite abandoned at --suite-timeout included) never gives up, and renames
the journal into its own directory, so exactly one run ever replays it.
"""

import json
import logging
import os
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .log_manager import LogManager, lock_run_dir

logger = logging.getLogger(__name__)

SCHEMA = 1
#: Seconds between fsyncs: what a power loss can cost. A killed process loses no written record.
FSYNC_INTERVAL_S = 1.0

#: The journals this process has open: never claimed by it, whoever holds the directory's lock.
_OPEN: Set[Path] = set()

#: (engine call within the suite, the sample's global_idx, attempt)
Position = Tuple[int, int, int]


class SampleJournal:
    """The journal one suite run writes, with the replies it claimed from an interrupted one.

    `identity` is what the replies were measured under: only a journal with an equal one is
    claimed. `result_file` is the suite's result filename. Raises OSError when the run directory
    is not locked, since no later run could then tell whether this one is still writing.
    """

    def __init__(self, log_manager: LogManager, result_file: str, identity: Dict[str, Any],
                 info: Optional[Dict[str, Any]] = None, *, rescore_only: bool = False):
        if not log_manager.holds_run_lock:
            raise OSError(f"the run directory {log_manager.results_dir} is not locked")
        self._log_manager = log_manager       # keeps the lock while an abandoned worker writes
        self.rescore_only = bool(rescore_only)
        self._prefix = f".journal_{Path(result_file).stem}."
        self.session = uuid.uuid4().hex[:12]
        self.path = log_manager.results_dir / f"{self._prefix}{self.session}.jsonl"
        self._header = {"schema": SCHEMA, "session": self.session, "identity": identity,
                        **(info or {})}
        self._lock = threading.Lock()
        self._file: Any = None
        self._stopped = False
        self._synced = 0.0
        self._calls = 0
        self._saved: Dict[Position, Dict[str, Any]] = {}
        self._earlier_sessions = 0
        self.replayed = 0
        self.requested = 0
        self.fingerprints: Dict[str, Set[Optional[str]]] = {"replayed": set(), "requested": set()}

    # ------------------------------------------------------------- an interrupted run's journal
    def claim(self, roots: Iterable[Any]) -> None:
        """Take over the newest journal under `roots` that this run may replay, if any."""
        found: Dict[Path, float] = {}
        suite = self._header["identity"].get("suite")
        want_shard = ".shard-" in self._prefix
        if self.rescore_only and suite:
            # --rescore-only forces ModelFormat.REMOTE on the CLI, so the source journal may
            # carry another format (e.g. "hf" from a local vLLM run); _claim() still enforces
            # exact suite and model identity, and take() enforces per-request SHA-256 equality.
            if want_shard:
                shard_part = self._prefix[self._prefix.index(".shard-"):]
                pattern = f".journal_eval_{suite}_*{shard_part}*.jsonl"
            else:
                pattern = f".journal_eval_{suite}_*.jsonl"
        else:
            pattern = self._prefix + "*.jsonl"
        for root in roots:
            try:
                for p in Path(root).rglob(pattern):
                    if self.rescore_only and (".shard-" in p.name) != want_shard:
                        continue
                    found[p.resolve()] = p.stat().st_mtime
            except OSError as e:
                logger.warning("--resume-samples: could not search %s (%s)", root, e)
        for path in sorted(found, key=lambda p: (found[p], str(p)), reverse=True):
            why = self._claim(path)
            if not why:
                logger.info("--resume-samples: %d saved replies from %s", len(self._saved), path)
                return
            logger.warning("--resume-samples: not replaying %s: %s", path, why)

    def _claim(self, path: Path) -> str:
        """Why `path` cannot be replayed, or "" once it is this run's journal."""
        if path in _OPEN:
            return "this process is still writing it"
        try:
            with open(path, "rb") as f:
                header = json.loads(f.readline())
            if header.get("schema") != SCHEMA:
                return f"unknown schema {header.get('schema')!r}"
            theirs, mine = header["identity"], self._header["identity"]
            if self.rescore_only:
                # Cross-host/cross-version offline rescoring: match suite and model at claim time;
                # per-record request SHA-256 digests in take() still enforce exact prompt equality.
                diff = sorted(k for k in ("suite", "model") if theirs.get(k) != mine.get(k))
            else:
                diff = sorted(k for k in set(theirs) | set(mine) if theirs.get(k) != mine.get(k))
            if diff:
                return "it was written under another " + ", ".join(diff)
            lock = None
            if path.parent != self.path.parent.resolve():
                lock, why = lock_run_dir(path.parent)
                if lock is None:
                    return why
            try:
                if self.rescore_only:
                    shutil.copy2(path, self.path)
                    # copy2 keeps an archive's read-only mode. _load opens the
                    # local copy for writing to trim a torn final record.
                    self.path.chmod(0o600)
                else:
                    os.replace(path, self.path)
            finally:
                if lock is not None:
                    lock.release()
            self._load()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            return f"{type(e).__name__}: {e}"
        return ""

    def _load(self) -> None:
        """Index the claimed records and cut a torn last line, so appending is safe."""
        end = corrupt = 0
        with open(self.path, "r+b") as f:
            for line in f:
                if not line.endswith(b"\n"):
                    f.truncate(end)
                    break
                end += len(line)
                try:
                    record = json.loads(line)
                    if "schema" in record:
                        self._earlier_sessions += 1
                        continue
                    call, sample, attempt = record["at"]
                    if not isinstance(record["request"], str) or not isinstance(
                            record["reply"], dict):
                        raise ValueError("not a reply record")
                    self._saved[(call, sample, attempt)] = record
                except (ValueError, KeyError, TypeError):
                    corrupt += 1
        if corrupt:
            logger.warning("--resume-samples: skipped %d corrupt record(s) in %s", corrupt,
                           self.path)

    # ------------------------------------------------------------- the engine's side
    def next_call(self) -> int:
        """The number of this run_eval_suite call within the suite."""
        with self._lock:
            self._calls += 1
            return self._calls - 1

    def take(self, at: Position, request: str) -> Optional[Dict[str, Any]]:
        """The saved record of exactly this request at this position, handed out once."""
        with self._lock:
            record = self._saved.get(at)
            if record is None or record["request"] != request:
                return None
            del self._saved[at]
            self.replayed += 1
            self.fingerprints["replayed"].add(record["reply"].get("system_fingerprint"))
            return record

    def append(self, at: Position, request: str, reply: Dict[str, Any],
               refused: Dict[str, str]) -> None:
        """Save one reply (blocking: call it off the event loop). A write error ends the
        journaling of this session, never the evaluation."""
        from .redaction import redact_text
        line = json.dumps({"at": at, "request": request, "reply": reply,
                           **({"refused": refused} if refused else {})})
        if redact_text(line) != line:
            return                            # a replay would score altered text: ask again
        with self._lock:
            if self._stopped:
                return
            try:
                if self._file is None:
                    # unbuffered: a written record survives the process
                    self._file = open(self.path, "ab", buffering=0)
                    _OPEN.add(self.path.resolve())
                    self._write(json.dumps(self._header))
                self._write(line)
                if time.monotonic() - self._synced >= FSYNC_INTERVAL_S:
                    os.fsync(self._file.fileno())
                    self._synced = time.monotonic()
            except OSError as e:
                logger.warning("--resume-samples: cannot write %s (%s); the rest of this suite "
                               "is not journaled", self.path, e)
                self._close()

    def _write(self, line: str) -> None:
        data = line.encode("utf-8") + b"\n"
        if self._file.write(data) != len(data):
            raise OSError("short write")

    # ------------------------------------------------------------- the runner's side
    def _close(self) -> None:
        self._stopped = True
        if self._file is not None:
            try:
                os.fsync(self._file.fileno())
            except OSError:
                pass
            self._file.close()
            self._file = None
            _OPEN.discard(self.path.resolve())

    def close(self) -> None:
        with self._lock:
            self._close()

    def discard(self) -> None:
        """Delete the journal: the suite's result is saved."""
        self.close()
        try:
            self.path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning("--resume-samples: could not delete %s (%s)", self.path, e)

    def report(self) -> Optional[Dict[str, Any]]:
        """The result's `resume` block, or None when nothing was replayed."""
        if not self.replayed:
            return None
        old, new = self.fingerprints["replayed"], self.fingerprints["requested"]
        seen: List[str] = sorted(f for f in old | new if f)
        identity = ("mixed" if len(seen) > 1
                    else "same_system_fingerprint" if seen and old == new
                    else "unverified")
        return {"sessions": self._earlier_sessions + 1, "replies_replayed": self.replayed,
                "samples_requested": self.requested, "model_identity": identity,
                "note": "duration_s covers the last session only; requests in flight at an "
                        "interruption were asked again"}
