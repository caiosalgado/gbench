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

"""The runs under one results directory, read through gbench-web's index."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from gbench.mcp_server.records import record_status, summarize_record
from gbench.web.gcs_sync import GcsSyncManager, _is_failed_record
from gbench.web.security import validate_run_id

_ALIAS_PREFIX = "mcp-id-"
KEY_PATTERN = re.compile(r"(?:\b|(?<=_))sk-[a-z0-9_-]{10,}", re.IGNORECASE)


def _records(entry: Dict[str, Any]) -> List[Tuple[Dict[str, Any], bool]]:
    """Every record of a run's summary.json, with whether it failed."""
    summary = entry.get("summary") or {}
    if not isinstance(summary, dict):
        return []
    out = []
    for field in ("models", "failures"):
        records = summary.get(field) or []
        if not isinstance(records, list):
            continue
        for rec in records:
            if isinstance(rec, dict):
                failed = field == "failures" or _is_failed_record(rec, set())
                out.append((rec, failed))
    return out


def _suites(entry: Dict[str, Any], *, failed: bool) -> List[str]:
    names = {
        str(rec["eval_name"])
        for rec, rec_failed in _records(entry)
        if rec.get("eval_name") and rec_failed is failed
    }
    return sorted(names)


def _summaries(
    entry: Dict[str, Any], benchmark_type: Optional[str], name: Optional[str]
) -> List[Dict[str, Any]]:
    """The run's records in the common shape, those the filters keep."""
    summaries = []
    for rec, failed in _records(entry):
        if benchmark_type not in (None, rec.get("benchmark_type")):
            continue
        if name not in (None, rec.get("eval_name")):
            continue
        try:
            summaries.extend(summarize_record(rec, failed))
        except (AttributeError, TypeError, ValueError):
            # A malformed record should not prevent other runs being read.
            continue
    return summaries


def _side_by_side(
    entries: List[Dict[str, Any]],
    benchmark_type: Optional[str],
    name: Optional[str],
) -> List[Dict[str, Any]]:
    """One row per configuration, with a cell for each result under it."""
    rows: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        for summary in _summaries(entry, benchmark_type, name):
            config = summary.pop("config")
            key = json.dumps(config, sort_keys=True)
            row = rows.setdefault(key, {"config": config, "cells": []})
            row["cells"].append({"run_id": entry["run_id"], **summary})
    return list(rows.values())


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _conditions(meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The run's planned conditions: who was measured under which scaffold.

    Only here do Golden Set and serving results have their ids: gBench stamps
    scaffold_id and subject_id on the records of some pillars, not of all.
    """
    conditions = meta.get("conditions") or []
    if not isinstance(conditions, list):
        return []
    return [
        {
            "pillar": cond.get("pillar"),
            "model": cond.get("model"),
            "format": cond.get("format"),
            "scaffold_id": cond.get("scaffold_id")
            or _as_dict(cond.get("scaffold")).get("scaffold_id"),
            "subject_id": cond.get("subject_id")
            or _as_dict(cond.get("subject")).get("subject_id"),
        }
        for cond in conditions
        if isinstance(cond, dict)
    ]


def _run_header(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "run_id": entry["run_id"],
        "started_at": entry.get("started_at"),
        "models": [str(m) for m in entry.get("models") or []],
        "benchmark_mode": entry.get("benchmark_mode"),
        "tags": entry.get("tags") or [],
        "gbench_commit": entry.get("gbench_commit"),
        # False: the run is still going, or stopped before its summary.
        "has_summary": bool(entry.get("summary")),
    }


class Results:
    """Reads local runs only: no bucket is configured, and nothing written."""

    def __init__(self, results_dir: Path | str) -> None:
        self.results_dir = Path(results_dir).resolve()
        self._index = GcsSyncManager(self.results_dir)

    def _entries(self) -> List[Dict[str, Any]]:
        # Checked on each call: the first run may create the directory later.
        if not self.results_dir.is_dir():
            raise ValueError(
                "the configured results directory does not exist; "
                "start gbench-mcp with --results-dir set to the directory "
                "gbench writes its runs to"
            )
        entries = self._index.list_runs()
        # Reserve the alias prefix so a later run cannot take a saved ID.
        public = []
        for entry in entries:
            name = entry["run_id"]
            if name.startswith(_ALIAS_PREFIX) or KEY_PATTERN.search(name):
                digest = hashlib.sha256(name.encode()).hexdigest()
                alias = _ALIAS_PREFIX + digest
                entry = {**entry, "run_id": alias}
            public.append(entry)
        return public

    def _entry_in(
        self, entries: List[Dict[str, Any]], run_id: str
    ) -> Dict[str, Any]:
        clean = validate_run_id(run_id)
        for entry in entries:
            if entry.get("run_id") == clean:
                return entry
        raise ValueError(f"no run {clean!r}; list_runs gives the run ids")

    def list_runs(
        self,
        model: Optional[str] = None,
        suite: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """The runs, newest first, that match every filter given."""
        rows = []
        for entry in self._entries():
            row = _run_header(entry)
            row["suites"] = _suites(entry, failed=False)
            row["failed_suites"] = _suites(entry, failed=True)
            if model and not any(
                model.lower() in m.lower() for m in row["models"]
            ):
                continue
            if suite and suite not in row["suites"] + row["failed_suites"]:
                continue
            row["statuses"] = dict(
                Counter(
                    record_status(r, failed) for r, failed in _records(entry)
                )
            )
            rows.append(row)
        return {
            "total": len(rows),
            "runs": rows[offset : offset + limit],
        }

    def _entry(self, run_id: str) -> Dict[str, Any]:
        return self._entry_in(self._entries(), run_id)

    def get_run_summary(
        self,
        run_id: str,
        benchmark_type: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """One run's results, failures included, in the common shape."""
        entry = self._entry(run_id)
        meta = _as_dict(entry.get("metadata"))
        gbench = _as_dict(meta.get("gbench"))
        return {
            **_run_header(entry),
            "gbench_dirty": gbench.get("dirty"),
            "preset": meta.get("preset"),
            "eval_limit": meta.get("eval_limit"),
            "conditions": _conditions(meta),
            "records": _summaries(entry, benchmark_type, name),
        }

    def compare_runs(
        self,
        run_ids: List[str],
        benchmark_type: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """gbench-web's comparison of the runs, and their results by row.

        The filters narrow the rows only: comparable and the divergences
        always judge the whole runs.
        """
        clean_ids = [validate_run_id(run_id) for run_id in run_ids]
        if len(clean_ids) < 2 or len(set(clean_ids)) < len(clean_ids):
            raise ValueError("compare_runs needs two or more different runs")
        indexed = self._entries()
        entries = [self._entry_in(indexed, run_id) for run_id in clean_ids]
        verdict = self._index.compare_runs(clean_ids, entries=entries)
        return {
            "run_ids": [entry["run_id"] for entry in entries],
            "comparable": verdict["comparable"],
            "divergences": verdict["divergences"],
            "scaffold_ids": verdict["scaffold_ids"],
            "scaffold_diffs": [
                {
                    "pillar": diff["pillar"],
                    "scaffold_ids": diff["scaffold_ids"],
                    "changed_fields": sorted(diff["fields"]),
                }
                for diff in verdict["scaffold_diffs"]
            ],
            "rows": _side_by_side(entries, benchmark_type, name),
        }
