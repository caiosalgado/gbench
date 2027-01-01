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

"""Private GCS sync with fail-closed redaction and unified run indexing."""

from __future__ import annotations

import json
import math
import os
from itertools import zip_longest
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Tuple

from gbench.core.scaffold import SCAFFOLD_FIELDS
from gbench.utils import log_manager as gbench_log_manager
from gbench.utils import redaction as gbench_redaction
from gbench.web.db import JobDatabase
from gbench.web.security import (
    PathSecurityError,
    safe_resolve_under,
    validate_run_id,
)

_MAX_TRACE_FILE_BYTES = 64 * 1024 * 1024  # 64 MiB safety cap


def _import_gcs_storage():
    try:
        from google.cloud import storage  # type: ignore[import-not-found]

        return storage
    except ImportError:
        return None


def _sanitize_nonfinite(obj: Any) -> Any:
    """Recursively replace non-finite floats (Inf/-Inf/NaN) with None."""
    if isinstance(obj, float):
        return None if (math.isinf(obj) or math.isnan(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nonfinite(v) for v in obj]
    return obj


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        sanitized = _sanitize_nonfinite(data)
        return sanitized if isinstance(sanitized, dict) else None
    except (OSError, ValueError):
        return None


def _extract_commit(
    meta: Optional[Dict[str, Any]], summary: Optional[Dict[str, Any]]
) -> Optional[str]:
    if isinstance(meta, dict):
        gb = meta.get("gbench")
        if isinstance(gb, dict) and gb.get("commit"):
            return str(gb["commit"])
    if isinstance(summary, dict):
        for item in summary.get("models") or []:
            if isinstance(item, dict):
                gb = item.get("gbench")
                if isinstance(gb, dict) and gb.get("commit"):
                    return str(gb["commit"])
    return None


def _dedup_key(
    run_id: str,
    host: Optional[str],
    started_at: Optional[str],
    commit: Optional[str],
) -> str:
    return json.dumps(
        [run_id, host or "", started_at or "", commit or ""],
        separators=(",", ":"),
    )


def _strip_traces(obj: Dict[str, Any]) -> Dict[str, Any]:
    if "sample_traces" not in obj:
        return obj
    traces = obj.get("sample_traces")
    out = {k: v for k, v in obj.items() if k != "sample_traces"}
    out["sample_traces_count"] = (
        len(traces) if isinstance(traces, list) else 0
    )
    return out


def _is_hidden_name(name: str) -> bool:
    return (
        name.startswith(".")
        or name == gbench_log_manager.RUN_LOCK_NAME
        or name.startswith(".gbench_web.sqlite3")
    )


def _is_sibling_run_dir(dpath: Path) -> bool:
    return (
        (dpath / "metadata.json").is_file()
        or (dpath / "summary.json").is_file()
        or (dpath / gbench_log_manager.RUN_LOCK_NAME).is_file()
    )


def _matches_eval_payload(
    data: Dict[str, Any],
    filename: str,
    clean_suite: str,
    model: Optional[str],
) -> bool:
    if "eval_name" in data:
        ev = str(data.get("eval_name") or "").strip().lower()
        if ev != clean_suite:
            return False
    if model:
        target = model.strip().lower()
        target_short = target.split("/")[-1]
        candidates = [
            str(data.get(k) or "").strip().lower()
            for k in ("model_name", "model", "model_short", "served_model_id")
            if data.get(k)
        ]
        if candidates:
            if not any(
                c == target
                or c == target_short
                or c.split("/")[-1] == target_short
                for c in candidates
            ):
                return False
        else:
            fname_low = filename.lower()
            if (
                f"eval_{clean_suite}_{target_short}_" not in fname_low
                and f"eval_{clean_suite}_{target_short}." not in fname_low
            ):
                return False
    return True


_SCAFFOLD_DIFF_FIELDS: Tuple[str, ...] = tuple(
    f.value for f in SCAFFOLD_FIELDS
)
_MISSING = object()
_UNCOMPARED_RUN_SHAPE_KEYS = frozenset({"served_model_id"})
_SUBJECT_META_KEYS = frozenset(
    {
        "model",
        "model_name",
        "model_short",
        "format",
        "serving_format",
        "served_model_id",
        "served_model_id_source",
        "subject",
        "subject_id",
    }
)
_RECORD_CONFIG_KEYS: Tuple[str, ...] = (
    "benchmark_type",
    "eval_name",
    "campaign",
    "multimodal",
    "modality",
    "golden_track",
    "track",
    "scenario",
    "eval_limit",
    "eval_categories",
    "shard",
    "shard_requested",
    "shard_applied",
    "attempt_count",
    "attempts",
    "canonical_sync",
    "smoke",
    "temperature",
    "methodology_version",
    "run_fingerprint",
    "batch_size",
    "output_length",
    "workload_output_length",
    "workload_dataset",
    "workload_mm_images",
    "mm_images",
    "ttft_threshold_ms",
    "tpot_threshold_ms",
    "itl_threshold_ms",
    "keep_up_frac",
)


def _first_str(d: Dict[str, Any], *keys: str) -> str:
    val = next((d[k] for k in keys if d.get(k) is not None), None)
    return "" if val is None else str(val)


def _is_mm(d: Dict[str, Any], kind: str) -> bool:
    mod = str(d.get("modality") or "").strip().lower()
    return bool(
        d.get("multimodal")
        or kind.endswith("_multimodal")
        or mod in ("mm", "multimodal")
    )


def _subject_identity(rec: Dict[str, Any]) -> Tuple[str, str]:
    subj = rec.get("subject")
    subj_d = subj if isinstance(subj, dict) else {}
    return (
        _first_str(rec, "model", "model_short", "model_name")
        or str(subj_d.get("model") or ""),
        str(rec.get("format") or subj_d.get("serving_format") or ""),
    )


def _condition_key(cond: Dict[str, Any]) -> Tuple[Any, ...]:
    scaf = cond.get("scaffold")
    scaf_d = scaf if isinstance(scaf, dict) else {}
    pillar = str(cond.get("pillar") or scaf_d.get("pillar") or "")
    btype = str(cond.get("benchmark_type") or "")
    mod = str(cond.get("modality") or "").strip().lower()
    return (
        pillar,
        "" if btype == pillar else btype,
        str(cond.get("campaign") or ""),
        _is_mm(cond, btype or pillar),
        "" if mod in ("", "mm", "multimodal", "text") else mod,
        _first_str(cond, "golden_track", "track"),
        _first_str(cond, "eval_name", "suite"),
        None if cond.get("thinking") is None else bool(cond["thinking"]),
        _first_str(cond, "batch_size"),
        _first_str(
            cond,
            "workload_input_length_nominal",
            "input_length_nominal",
            "input_length",
        ),
        _first_str(cond, "workload_output_length", "output_length"),
        str(cond.get("shard") or ""),
        str(cond.get("scenario") or ""),
        str(cond.get("workload") or ""),
    )


def _record_key(rec: Dict[str, Any]) -> Tuple[Any, ...]:
    btype = str(rec.get("benchmark_type") or "")
    eval_name = str(rec.get("eval_name") or "")
    if btype == "eval" or eval_name:
        thinking = rec.get("thinking")
        if thinking is None and isinstance(rec.get("run_shape"), dict):
            thinking = rec["run_shape"].get("thinking")
        return ("eval", eval_name, bool(thinking))
    campaign, is_mm = str(rec.get("campaign") or ""), _is_mm(rec, btype)
    is_stress = (
        btype in ("stress_test", "stress_test_multimodal")
        or rec.get("stress_test") is True
    )
    if (
        is_stress
        or btype
        in (
            "throughput",
            "throughput_multimodal",
            "serving",
            "serving_multimodal",
        )
        or rec.get("batch_size") is not None
    ):
        kind = btype or ("stress_test" if is_stress else "serving")
        batch = (
            ""
            if is_stress or kind.startswith("throughput")
            else _first_str(rec, "batch_size")
        )
        in_len = _first_str(
            rec,
            "workload_input_length_nominal",
            "input_length_nominal",
            "workload_input_length",
            "input_length",
        )
        out_len = _first_str(rec, "workload_output_length", "output_length")
        return (kind, campaign, is_mm, batch, in_len, out_len)
    if btype == "golden":
        return ("golden", _first_str(rec, "golden_track", "track"))
    return (btype, campaign, is_mm, str(rec.get("scenario") or ""))


def _scaffold_id(item: Dict[str, Any]) -> Optional[str]:
    nested = item.get("scaffold")
    for source in (item, nested):
        if isinstance(source, dict):
            value = source.get("scaffold_id")
            if isinstance(value, str) and value.strip():
                return value
    return None


def _scaffold_fields(
    cond: Dict[str, Any],
) -> Tuple[Optional[str], Dict[str, Any]]:
    scaf = cond.get("scaffold")
    scaf_d = scaf if isinstance(scaf, dict) else {}
    pinned = scaf_d.get("pinned")
    pinned_d = pinned if isinstance(pinned, dict) else {}
    return _scaffold_id(cond), {
        k: pinned_d[k] if k in pinned_d else scaf_d[k]
        for k in _SCAFFOLD_DIFF_FIELDS
        if k in pinned_d or k in scaf_d
    }


def _strip_subject_meta(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_subject_meta(v)
            for k, v in obj.items()
            if k not in _SUBJECT_META_KEYS
        }
    if isinstance(obj, list):
        return [_strip_subject_meta(v) for v in obj]
    return obj


def _config_sig(item: Dict[str, Any], *, is_cond: bool) -> str:
    if is_cond:
        scaf_id, _ = _scaffold_fields(item)
        payload: Any = (scaf_id, _strip_subject_meta(item))
    else:
        shape = item.get("run_shape")
        norm_shape = (
            {
                k: v
                for k, v in shape.items()
                if k not in _UNCOMPARED_RUN_SHAPE_KEYS
            }
            if isinstance(shape, dict)
            else shape
        )
        scaf_id = _scaffold_id(item)
        thinking = item.get("thinking")
        if thinking is None and isinstance(shape, dict):
            thinking = shape.get("thinking")
        nom_in = _first_str(
            item,
            "workload_input_length_nominal",
            "input_length_nominal",
            "workload_input_length",
            "input_length",
        )
        cfg = {k: item[k] for k in _RECORD_CONFIG_KEYS if k in item}
        payload = (
            scaf_id,
            isinstance(shape, dict),
            norm_shape,
            bool(thinking),
            nom_in,
            cfg,
        )
    return json.dumps(payload, sort_keys=True, default=str)


def _align_group(
    groups: List[List[Dict[str, Any]]],
    missing_tag: str,
    sig_fn: Callable[[Dict[str, Any]], str],
    divergences: set[str],
) -> List[List[Dict[str, Any]]]:
    if all(len(g) == 1 for g in groups):
        return [[g[0] for g in groups]]
    if len({len(g) for g in groups}) > 1:
        divergences.add(missing_tag)
    pools = [list(g) for g in groups]
    paired: List[List[Dict[str, Any]]] = []

    def _pull_sig(sub_pools: List[List[Dict[str, Any]]]) -> None:
        sigs = sorted(
            set.intersection(*({sig_fn(x) for x in p} for p in sub_pools))
        )
        for sig in sigs:
            hits = [
                sorted(
                    (x for x in p if sig_fn(x) == sig),
                    key=_subject_identity,
                )
                for p in sub_pools
            ]
            count = min(len(h) for h in hits)
            for idx in range(count):
                paired.append([h[idx] for h in hits])
            for r, h in enumerate(hits):
                drop = {id(x) for x in h[:count]}
                sub_pools[r] = [x for x in sub_pools[r] if id(x) not in drop]

    shared_subjs = sorted(
        s
        for s in set.intersection(
            *({_subject_identity(x) for x in p} for p in pools)
        )
        if s != ("", "")
    )
    for subj in shared_subjs:
        sub_pools = [
            [x for x in p if _subject_identity(x) == subj] for p in pools
        ]
        for r in range(len(pools)):
            pools[r] = [x for x in pools[r] if _subject_identity(x) != subj]
        if len({len(sp) for sp in sub_pools}) > 1:
            divergences.add(missing_tag)
        _pull_sig(sub_pools)
        if all(len(sp) == 1 for sp in sub_pools):
            paired.append([sp[0] for sp in sub_pools])
        elif any(sub_pools):
            divergences.add(missing_tag)

    if all(pools):
        _pull_sig(pools)
    if any(pools):
        divergences.add(missing_tag)
    return paired


def _is_failed_record(rec: Dict[str, Any], failed_ids: set[int]) -> bool:
    if id(rec) in failed_ids or rec.get("failed") is True:
        return True
    status = str(rec.get("status") or "").lower()
    return status in ("error", "timeout", "skipped")


def _failure_detail(rec: Dict[str, Any]) -> Dict[str, Any]:
    subj = _subject_identity(rec)
    return {
        "model": subj[0] or None,
        "format": subj[1] or None,
        "status": rec.get("status"),
        "failure_kind": rec.get("failure_kind"),
        "error": rec.get("error"),
        "skip_reason": rec.get("skip_reason"),
        "accuracy_withheld_reason": rec.get("accuracy_withheld_reason"),
    }


def _suite_key(rec: Dict[str, Any]) -> Tuple[str, str, str, bool]:
    btype = str(rec.get("benchmark_type") or "")
    return (
        btype,
        str(rec.get("eval_name") or ""),
        str(rec.get("campaign") or ""),
        _is_mm(rec, btype),
    )


def _completed_in_run(
    failed_run: Dict[str, Any],
    detail: Dict[str, Any],
    sample: Dict[str, Any],
    failed_ids: set[int],
) -> bool:
    """Return True if *detail* completed a matching suite for a crash."""
    btype = str(sample.get("benchmark_type") or "")
    if btype == "eval" or sample.get("eval_name"):
        if "thinking" in sample or isinstance(sample.get("run_shape"), dict):
            return False
    elif _first_str(
        sample,
        "batch_size",
        "workload_input_length_nominal",
        "input_length_nominal",
        "workload_input_length",
        "input_length",
        "workload_output_length",
        "output_length",
    ):
        return False

    target = _suite_key(sample)
    subj = _subject_identity(sample)
    models = (detail.get("summary") or {}).get("models") or []
    hits = [
        r
        for r in models
        if isinstance(r, dict)
        and not _is_failed_record(r, failed_ids)
        and _suite_key(r) == target
    ]
    if not hits:
        return False
    if subj != ("", "") and any(_subject_identity(r) == subj for r in hits):
        return True
    # A different model or format is a valid counterpart only in a
    # single-subject comparison. Count failures as well as completions.
    for run in (failed_run, detail):
        summary = run.get("summary") or {}
        subjects = {
            _subject_identity(r)
            for field in ("models", "failures")
            for r in summary.get(field) or []
            if isinstance(r, dict) and _suite_key(r) == target
        }
        if len(subjects) > 1:
            return False
    return True


def _failure_diff_entry(
    sample: Dict[str, Any],
    loaded_ids: List[str],
    recs_by_run: List[Optional[Dict[str, Any]]],
    failed_ids: set[int],
    details: List[Dict[str, Any]],
) -> Dict[str, Any]:
    subj = _subject_identity(sample)
    statuses: Dict[str, str] = {}
    failures: Dict[str, Dict[str, Any]] = {}
    for idx, (rid, rec) in enumerate(zip(loaded_ids, recs_by_run)):
        if rec is None:
            # The first record may be a completion with a full run shape.
            # Only crashes can justify matching a less specific record.
            done = idx < len(details) and any(
                _completed_in_run(origin, details[idx], failure, failed_ids)
                for origin, failure in zip(details, recs_by_run)
                if failure is not None
                and _is_failed_record(failure, failed_ids)
            )
            statuses[rid] = "completed" if done else "missing"
        elif _is_failed_record(rec, failed_ids):
            statuses[rid] = "failed"
            failures[rid] = _failure_detail(rec)
        else:
            statuses[rid] = "completed"
    return {
        "benchmark_type": str(sample.get("benchmark_type") or ""),
        "eval_name": sample.get("eval_name"),
        "model": subj[0] or None,
        "format": subj[1] or None,
        "statuses": statuses,
        "failures": failures,
    }


def _condition_scaffold(
    record: Dict[str, Any], conditions: List[Dict[str, Any]]
) -> Optional[str]:
    """Resolve a missing scaffold within a run before pairing models."""
    kind = _record_key(record)[0]
    pillar = "evals" if kind == "eval" else kind
    if not pillar:
        return None
    model, fmt = _subject_identity(record)
    model = record.get("model_name") or model
    shape = record.get("run_shape")
    if record.get("thinking") is None and isinstance(shape, dict):
        record = {**record, "thinking": shape.get("thinking")}
    workload = _condition_key(record)
    candidates = set()
    for cond in conditions:
        key = _condition_key(cond)
        if (key[0] or key[1]) not in (kind, pillar):
            continue
        if key[1] and key[1] not in (kind, pillar):
            continue
        # A pillar-wide condition can cover several workloads. Respect any
        # narrower selectors (campaign, suite, thinking, lengths, etc.).
        if any(
            want not in ("", None) and want != got
            for want, got in zip(key[2:], workload[2:])
        ):
            continue
        subject, serving_format = _subject_identity(cond)
        if subject and model and subject != model:
            continue
        if serving_format and fmt and serving_format != fmt:
            continue
        scaffold_id, fields = _scaffold_fields(cond)
        snapshot = fields.get("dataset_snapshot")
        if kind == "eval" and isinstance(snapshot, dict):
            suites = snapshot.get("evals")
            if (
                isinstance(suites, list)
                and record.get("eval_name") not in suites
            ):
                continue
        if scaffold_id:
            candidates.add(scaffold_id)
    return next(iter(candidates)) if len(candidates) == 1 else None


def _aligned_pairs(
    details: List[Dict[str, Any]],
    section: str,
    field: str,
    key_fn: Callable[[Dict[str, Any]], Tuple[Any, ...]],
    missing_tag: str,
    scaffolds: set[str],
    divergences: set[str],
    *,
    is_cond: bool,
    failed_ids: Optional[set[int]] = None,
    aligned_conditions: Optional[List[List[Dict[str, Any]]]] = None,
) -> Tuple[
    List[Tuple[Tuple[Any, ...], List[Dict[str, Any]]]],
    List[List[Optional[Dict[str, Any]]]],
]:
    per_run: List[Dict[Tuple[Any, ...], List[Dict[str, Any]]]] = []
    for index, d in enumerate(details):
        groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        sec = d.get(section) or {}
        items: List[Any] = list(sec.get(field) or [])
        if section == "summary" and field == "models":
            for fail_rec in sec.get("failures") or []:
                if isinstance(fail_rec, dict) and failed_ids is not None:
                    failed_ids.add(id(fail_rec))
                items.append(fail_rec)
        for item in items:
            if not isinstance(item, dict):
                continue
            scaf = _scaffold_id(item)
            if (
                scaf is None
                and aligned_conditions is not None
                and failed_ids is not None
                and not _is_failed_record(item, failed_ids)
            ):
                scaf = _condition_scaffold(item, aligned_conditions[index])
                if scaf:
                    # Keep the stored summary intact for side-by-side display.
                    item = {**item, "scaffold_id": scaf}
            groups.setdefault(key_fn(item), []).append(item)
            if scaf:
                scaffolds.add(scaf)
        per_run.append(groups)

    pairs: List[Tuple[Tuple[Any, ...], List[Dict[str, Any]]]] = []
    paired_ids: set[int] = set()
    for key in sorted({k for m in per_run for k in m}, key=repr):
        if not all(key in m for m in per_run):
            divergences.add(missing_tag)
            continue
        if len(details) < 2:
            continue
        aligned = _align_group(
            [m[key] for m in per_run],
            missing_tag,
            lambda x: _config_sig(x, is_cond=is_cond),
            divergences,
        )
        for group in aligned:
            pairs.append((key, group))
            paired_ids.update(id(item) for item in group)

    unpaired_groups: List[List[Optional[Dict[str, Any]]]] = []
    if failed_ids is not None and len(details) >= 2:
        buckets: Dict[Tuple[Any, ...], List[List[Dict[str, Any]]]] = {}
        for run_idx, run_map in enumerate(per_run):
            for key, items in run_map.items():
                for item in items:
                    if id(item) not in paired_ids:
                        slot = (key, _subject_identity(item))
                        per_slot = buckets.setdefault(
                            slot, [[] for _ in details]
                        )
                        per_slot[run_idx].append(item)
        for slot in sorted(buckets, key=repr):
            unpaired_groups.extend(
                list(r) for r in zip_longest(*buckets[slot])
            )
    return pairs, unpaired_groups


class GcsSyncManager:
    """Manages fail-closed GCS uploads and unified local+GCS run indexing."""

    def __init__(
        self,
        results_dir: Path | str,
        *,
        bucket: Optional[str] = None,
        prefix: str = "gbench-runs",
        db: Optional[JobDatabase] = None,
        client_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.results_dir = Path(results_dir).resolve()
        self.bucket = (
            bucket.strip().removeprefix("gs://").strip("/")
            if bucket and bucket.strip()
            else None
        )
        self.prefix = (prefix or "gbench-runs").strip("/") or "gbench-runs"
        self.db = db
        self._client_factory = client_factory

    def _gcs_available(self) -> bool:
        return (
            self._client_factory is not None
            or _import_gcs_storage() is not None
        )

    def _get_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory()
        storage = _import_gcs_storage()
        if storage is None:
            return None
        return storage.Client()

    def status(self) -> Dict[str, Any]:
        return {
            "configured": bool(self.bucket),
            "available": self._gcs_available(),
            "bucket": self.bucket,
            "prefix": self.prefix,
        }

    def sync_run(
        self,
        run_dir: Path | str,
        *,
        run_id: Optional[str] = None,
        bucket: Optional[str] = None,
        prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run lock check -> fail-closed redact_tree() -> upload to GCS."""
        target_dir = Path(run_dir).resolve()
        if not target_dir.is_dir():
            return {
                "status": "error",
                "error": f"run directory not found: {target_dir}",
                "uploaded_files": 0,
            }

        in_use = gbench_log_manager.run_dir_in_use(target_dir)
        if in_use:
            return {
                "status": "in_use",
                "reason": in_use,
                "uploaded_files": 0,
            }

        eff_bucket = (
            bucket.strip().removeprefix("gs://").strip("/")
            if bucket and bucket.strip()
            else self.bucket
        )
        eff_prefix = (
            (prefix or self.prefix).strip("/") or "gbench-runs"
        )
        if not eff_bucket or not self._gcs_available():
            return {
                "status": "skipped",
                "configured": bool(eff_bucket),
                "available": self._gcs_available(),
                "uploaded_files": 0,
            }

        # Fail-closed redaction gate before touching GCS
        try:
            report = gbench_redaction.redact_tree(target_dir)
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "redaction_failed",
                "error": gbench_redaction.redact_text(str(exc)),
                "unwritable": [],
                "uploaded_files": 0,
            }
        unwritable = list((report or {}).get("unwritable") or [])
        if unwritable:
            return {
                "status": "redaction_failed",
                "error": "unwritable files could not be redacted",
                "unwritable": unwritable,
                "uploaded_files": 0,
            }

        eff_run_id = validate_run_id(run_id or target_dir.name)
        base_obj_prefix = f"{eff_prefix}/{eff_run_id}"

        client = self._get_client()
        if client is None:
            return {
                "status": "skipped",
                "configured": True,
                "available": False,
                "uploaded_files": 0,
            }

        bucket_obj = client.bucket(eff_bucket)
        uploaded = 0
        is_root_run = target_dir == self.results_dir
        try:
            for dirpath, dirnames, filenames in os.walk(
                target_dir, followlinks=False
            ):
                cur_dir = Path(dirpath)
                pruned_dirs: List[str] = []
                for dname in sorted(dirnames):
                    if _is_hidden_name(dname):
                        continue
                    dpath = cur_dir / dname
                    if dpath.is_symlink():
                        continue
                    if is_root_run and _is_sibling_run_dir(dpath):
                        continue
                    pruned_dirs.append(dname)
                dirnames[:] = pruned_dirs

                for fname in sorted(filenames):
                    if _is_hidden_name(fname):
                        continue
                    fpath = cur_dir / fname
                    if fpath.is_symlink() or not fpath.is_file():
                        continue
                    rel = fpath.relative_to(target_dir).as_posix()
                    blob_name = f"{base_obj_prefix}/{rel}"
                    bucket_obj.blob(blob_name).upload_from_filename(
                        str(fpath)
                    )
                    uploaded += 1
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "error",
                "error": gbench_redaction.redact_text(str(exc)),
                "uploaded_files": uploaded,
            }

        gcs_uri = f"gs://{eff_bucket}/{base_obj_prefix}/"
        if self.db is not None:
            meta = _read_json_safe(target_dir / "metadata.json")
            summary = _read_json_safe(target_dir / "summary.json")
            host = (meta or {}).get("host")
            started_at = (meta or {}).get("timestamp") or (summary or {}).get(
                "timestamp"
            )
            commit = _extract_commit(meta, summary)
            self.db.upsert_run_index(
                {
                    "run_id": eff_run_id,
                    "dedup_key": _dedup_key(
                        eff_run_id, host, started_at, commit
                    ),
                    "source": "synced",
                    "local_path": str(target_dir),
                    "gcs_prefix": base_obj_prefix,
                    "host": host,
                    "started_at": started_at,
                    "gbench_commit": commit,
                    "models": (meta or {}).get("models") or [],
                    "tags": (meta or {}).get("tags") or [],
                    "benchmark_mode": (meta or {}).get("benchmark_mode"),
                    "summary": summary,
                }
            )
        return {
            "status": "synced",
            "run_id": eff_run_id,
            "gcs_uri": gcs_uri,
            "uploaded_files": uploaded,
            "redacted_files": len((report or {}).get("redacted") or []),
        }

    def _discover_local_run_dirs(self) -> List[Path]:
        if not self.results_dir.is_dir():
            return []
        found: List[Path] = []

        def _is_run_dir(p: Path) -> bool:
            return (
                (p / "metadata.json").is_file()
                or (p / "summary.json").is_file()
                or any(p.glob("eval_*.json"))
            )

        if _is_run_dir(self.results_dir):
            found.append(self.results_dir)
        for child in sorted(self.results_dir.iterdir()):
            if (
                child.is_dir()
                and not child.is_symlink()
                and not _is_hidden_name(child.name)
            ):
                if _is_run_dir(child):
                    found.append(child)
        return found

    def _scan_local_runs(self) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        for run_dir in self._discover_local_run_dirs():
            run_id = run_dir.name
            def read_run_json(name: str) -> Optional[Dict[str, Any]]:
                path = run_dir / name
                if path.is_symlink():
                    return None
                return _read_json_safe(path)

            meta = read_run_json("metadata.json")
            summary = read_run_json("summary.json")
            host = (meta or {}).get("host")
            started_at = (meta or {}).get("timestamp") or (summary or {}).get(
                "timestamp"
            )
            commit = _extract_commit(meta, summary)
            entries.append(
                {
                    "run_id": run_id,
                    "dedup_key": _dedup_key(run_id, host, started_at, commit),
                    "source": "local",
                    "local_path": str(run_dir),
                    "gcs_prefix": None,
                    "host": host,
                    "started_at": started_at or run_id,
                    "gbench_commit": commit,
                    "models": (meta or {}).get("models") or [],
                    "tags": (meta or {}).get("tags") or [],
                    "benchmark_mode": (meta or {}).get("benchmark_mode"),
                    "summary": summary,
                    "metadata": meta,
                }
            )
        return entries

    def _scan_gcs_runs(self) -> List[Dict[str, Any]]:
        if not self.bucket or not self._gcs_available():
            return []
        client = self._get_client()
        if client is None:
            return []
        prefix = f"{self.prefix}/"
        try:
            blobs = list(client.list_blobs(self.bucket, prefix=prefix))
        except Exception:  # noqa: BLE001
            return []

        by_run: Dict[str, Dict[str, Any]] = {}
        for blob in blobs:
            rel = (
                blob.name[len(prefix) :]
                if blob.name.startswith(prefix)
                else blob.name
            )
            parts = rel.split("/", 1)
            if len(parts) < 2:
                continue
            run_id, sub_path = parts[0], parts[1]
            try:
                validate_run_id(run_id)
            except PathSecurityError:
                continue
            rec = by_run.setdefault(
                run_id,
                {
                    "run_id": run_id,
                    "gcs_prefix": f"{self.prefix}/{run_id}",
                    "blobs": {},
                },
            )
            if sub_path in ("metadata.json", "summary.json"):
                rec["blobs"][sub_path] = blob

        entries: List[Dict[str, Any]] = []
        for run_id, rec in by_run.items():
            meta = None
            summary = None
            if "metadata.json" in rec["blobs"]:
                try:
                    meta = _sanitize_nonfinite(
                        json.loads(
                            rec["blobs"]["metadata.json"].download_as_text()
                        )
                    )
                except Exception:  # noqa: BLE001
                    meta = None
            if "summary.json" in rec["blobs"]:
                try:
                    summary = _sanitize_nonfinite(
                        json.loads(
                            rec["blobs"]["summary.json"].download_as_text()
                        )
                    )
                except Exception:  # noqa: BLE001
                    summary = None
            host = (meta or {}).get("host") if isinstance(meta, dict) else None
            started_at = (
                (meta or {}).get("timestamp")
                if isinstance(meta, dict)
                else None
            ) or (
                (summary or {}).get("timestamp")
                if isinstance(summary, dict)
                else None
            )
            commit = _extract_commit(meta, summary)
            entries.append(
                {
                    "run_id": run_id,
                    "dedup_key": _dedup_key(run_id, host, started_at, commit),
                    "source": "gcs",
                    "local_path": None,
                    "gcs_prefix": rec["gcs_prefix"],
                    "host": host,
                    "started_at": started_at or run_id,
                    "gbench_commit": commit,
                    "models": (meta or {}).get("models") or []
                    if isinstance(meta, dict)
                    else [],
                    "tags": (meta or {}).get("tags") or []
                    if isinstance(meta, dict)
                    else [],
                    "benchmark_mode": (meta or {}).get("benchmark_mode")
                    if isinstance(meta, dict)
                    else None,
                    "summary": summary,
                    "metadata": meta,
                }
            )
        return entries

    def list_runs(self) -> List[Dict[str, Any]]:
        """Return deduplicated local + GCS run records."""
        local_entries = self._scan_local_runs()
        gcs_entries = self._scan_gcs_runs()

        merged: Dict[str, Dict[str, Any]] = {}
        by_run_id: Dict[str, List[str]] = {}

        for entry in local_entries:
            key = entry["dedup_key"]
            merged[key] = entry
            by_run_id.setdefault(entry["run_id"], []).append(key)

        for entry in gcs_entries:
            key = entry["dedup_key"]
            match_key: Optional[str] = key if key in merged else None
            if match_key is None:
                for cand_key in by_run_id.get(entry["run_id"], []):
                    cand = merged.get(cand_key)
                    if cand is None:
                        continue
                    host_conflict = bool(
                        cand.get("host")
                        and entry.get("host")
                        and cand["host"] != entry["host"]
                    )
                    commit_conflict = bool(
                        cand.get("gbench_commit")
                        and entry.get("gbench_commit")
                        and cand["gbench_commit"] != entry["gbench_commit"]
                    )
                    if not host_conflict and not commit_conflict:
                        match_key = cand_key
                        break
            if match_key and match_key in merged:
                existing = merged[match_key]
                existing["source"] = "synced"
                existing["gcs_prefix"] = entry["gcs_prefix"]
                if not existing.get("summary") and entry.get("summary"):
                    existing["summary"] = entry["summary"]
                if not existing.get("metadata") and entry.get("metadata"):
                    existing["metadata"] = entry["metadata"]
            else:
                merged[key] = entry
                by_run_id.setdefault(entry["run_id"], []).append(key)

        result = sorted(
            merged.values(),
            key=lambda r: (str(r.get("started_at") or ""), r["run_id"]),
            reverse=True,
        )
        if self.db is not None:
            for item in result:
                self.db.upsert_run_index(item)
        return result

    def _find_run_entry(self, run_id: str) -> Optional[Dict[str, Any]]:
        clean_id = validate_run_id(run_id)
        for item in self.list_runs():
            if item["run_id"] == clean_id:
                return item
        return None

    def get_run_detail(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Load full run metadata, results (traces stripped), and files."""
        entry = self._find_run_entry(run_id)
        if entry is None:
            return None

        results: List[Dict[str, Any]] = []
        files: List[str] = []
        local_path = entry.get("local_path")
        if local_path and Path(local_path).is_dir():
            rdir = Path(local_path).resolve()
            is_root_run = rdir == self.results_dir
            for dirpath, dirnames, filenames in os.walk(
                rdir, followlinks=False
            ):
                cur_dir = Path(dirpath)
                dirnames[:] = [
                    dname
                    for dname in sorted(dirnames)
                    if not _is_hidden_name(dname)
                    and not (cur_dir / dname).is_symlink()
                    and not (
                        is_root_run and _is_sibling_run_dir(cur_dir / dname)
                    )
                ]
                for fname in sorted(filenames):
                    if _is_hidden_name(fname):
                        continue
                    p = cur_dir / fname
                    if p.is_symlink() or not p.is_file():
                        continue
                    rel = p.relative_to(rdir).as_posix()
                    files.append(rel)
                    if p.suffix == ".json" and p.name not in (
                        "metadata.json",
                        "summary.json",
                    ):
                        data = _read_json_safe(p)
                        if data is not None:
                            results.append(_strip_traces(data))
        elif entry.get("gcs_prefix") and self.bucket and self._gcs_available():
            client = self._get_client()
            if client is not None:
                prefix = f"{entry['gcs_prefix']}/"
                for blob in client.list_blobs(self.bucket, prefix=prefix):
                    rel = blob.name[len(prefix) :]
                    if any(
                        _is_hidden_name(part)
                        for part in PurePosixPath(rel).parts
                    ):
                        continue
                    files.append(rel)

        return {
            **entry,
            "files": files,
            "results": results,
        }

    def get_run_traces(
        self,
        run_id: str,
        suite: str,
        *,
        model: Optional[str] = None,
        offset: int = 0,
        limit: int = 50,
        max_bytes: int = _MAX_TRACE_FILE_BYTES,
    ) -> Dict[str, Any]:
        """Lazy-load paginated sample_traces for a suite with size guard.

        The file names only narrow the search: eval_mmlu_* also matches
        mmlu_pro and every model of the run. An oversized candidate is never
        read, so it raises ValueError only when no other candidate matches.
        """
        clean_id = validate_run_id(run_id)
        clean_suite = validate_run_id(suite).lower()
        entry = self._find_run_entry(clean_id)
        if entry is None:
            raise FileNotFoundError(f"run {clean_id!r} not found")

        payload: Optional[Dict[str, Any]] = None
        oversized: Optional[str] = None
        local_path = entry.get("local_path")
        if local_path and Path(local_path).is_dir():
            rdir = Path(local_path)
            matches = sorted(rdir.glob(f"eval_{clean_suite}_*.json"))
            for target in matches:
                if target.is_symlink() or not target.is_file():
                    continue
                if target.stat().st_size > max_bytes:
                    oversized = oversized or (
                        f"trace file {target.name} exceeds {max_bytes} bytes"
                    )
                    continue
                data = _read_json_safe(target)
                if data is None:
                    continue
                if _matches_eval_payload(
                    data, target.name, clean_suite, model
                ):
                    payload = data
                    break

        if (
            payload is None
            and entry.get("gcs_prefix")
            and self.bucket
            and self._gcs_available()
        ):
            client = self._get_client()
            if client is not None:
                prefix = f"{entry['gcs_prefix']}/eval_{clean_suite}_"
                blobs = sorted(
                    client.list_blobs(self.bucket, prefix=prefix),
                    key=lambda b: b.name,
                )
                for blob in blobs:
                    if not blob.name.endswith(".json"):
                        continue
                    blob_size = getattr(blob, "size", None)
                    if (
                        isinstance(blob_size, int)
                        and blob_size > max_bytes
                    ):
                        oversized = oversized or (
                            f"trace blob {blob.name} exceeds {max_bytes} bytes"
                        )
                        continue
                    raw = blob.download_as_bytes()
                    if len(raw) > max_bytes:
                        oversized = oversized or (
                            f"trace blob {blob.name} exceeds {max_bytes} bytes"
                        )
                        continue
                    try:
                        data = _sanitize_nonfinite(
                            json.loads(raw.decode("utf-8"))
                        )
                    except (UnicodeDecodeError, ValueError):
                        continue
                    if not isinstance(data, dict):
                        continue
                    fname = PurePosixPath(blob.name).name
                    if _matches_eval_payload(
                        data, fname, clean_suite, model
                    ):
                        payload = data
                        break

        if payload is None:
            if oversized is not None:
                raise ValueError(oversized)
            raise FileNotFoundError(
                f"no eval result for suite {clean_suite!r} in run {clean_id!r}"
            )

        traces = payload.get("sample_traces")
        if not isinstance(traces, list):
            traces = []
        sliced = traces[max(0, offset) : max(0, offset) + max(1, limit)]
        safe_traces = gbench_redaction.redact_secrets(sliced)
        return {
            "run_id": clean_id,
            "suite": clean_suite,
            "total": len(traces),
            "offset": max(0, offset),
            "limit": max(1, limit),
            "traces": safe_traces,
        }

    def resolve_download_file(self, run_id: str, rel_path: str) -> Path:
        """Resolve an artifact file strictly inside a local run directory."""
        clean_id = validate_run_id(run_id)
        entry = self._find_run_entry(clean_id)
        if entry is None or not entry.get("local_path"):
            raise FileNotFoundError(f"local run {clean_id!r} not found")
        run_dir = Path(entry["local_path"]).resolve()
        target = safe_resolve_under(run_dir, rel_path)
        rel = target.relative_to(run_dir)
        if any(_is_hidden_name(part) for part in rel.parts):
            raise PathSecurityError(
                f"access to hidden/internal file {rel_path!r} is blocked"
            )
        if run_dir == self.results_dir and len(rel.parts) > 1:
            sub_dir = run_dir / rel.parts[0]
            if sub_dir.is_dir() and _is_sibling_run_dir(sub_dir):
                raise PathSecurityError(
                    f"access to sibling run file {rel_path!r} is blocked"
                )
        if not target.is_file():
            raise FileNotFoundError(f"file {rel_path!r} not found")
        return target

    def compare_runs(
        self,
        run_ids: List[str],
        *,
        entries: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Compare multiple runs, surfacing scaffold and run_shape diffs."""
        if entries is None:
            details = [d for rid in run_ids if (d := self.get_run_detail(rid))]
        else:
            details = [dict(entry) for entry in entries]
        loaded_ids = [str(d["run_id"]) for d in details]
        commits = {
            d.get("gbench_commit") for d in details if d.get("gbench_commit")
        }
        scaffolds: set[str] = set()
        divergences: set[str] = set()
        if any(len(set(ids)) != len(ids) for ids in (run_ids, loaded_ids)):
            divergences.add("duplicate_run_id")
        if len(details) < len(run_ids):
            divergences.add("missing_run")
        if len(details) >= 2 and any(
            d.get("summary") is None for d in details
        ):
            divergences.add("missing_summary")
        if len(commits) > 1:
            divergences.add("gbench_commit")

        cond_pairs, _ = _aligned_pairs(
            details,
            "metadata",
            "conditions",
            _condition_key,
            "missing_condition",
            scaffolds,
            divergences,
            is_cond=True,
        )
        scaffold_diffs: List[Dict[str, Any]] = []
        aligned_conditions: List[List[Dict[str, Any]]] = [[] for _ in details]
        for key, conds in cond_pairs:
            extracted = [_scaffold_fields(c) for c in conds]
            scaf_ids = [s for s, _ in extracted]
            if None in scaf_ids:
                divergences.add("missing_scaffold_id")
            for per_run, cond in zip(aligned_conditions, conds):
                per_run.append(cond)
            field_maps = [f for _, f in extracted]
            changed: Dict[str, Dict[str, Any]] = {}
            values_by_run: Dict[str, Dict[str, Any]] = {}
            for fname in sorted({k for fm in field_maps for k in fm}):
                raw_vals = [
                    fm[fname] if fname in fm else _MISSING for fm in field_maps
                ]
                if any(v != raw_vals[0] for v in raw_vals[1:]):
                    entry: Dict[str, Any] = {}
                    if raw_vals[0] is not _MISSING:
                        entry["baseline"] = raw_vals[0]
                    cand = next(
                        (v for v in raw_vals[1:] if v != raw_vals[0]),
                        _MISSING,
                    )
                    if cand is not _MISSING:
                        entry["candidate"] = cand
                    changed[fname] = entry
                    values_by_run[fname] = {
                        rid: val
                        for rid, val in zip(loaded_ids, raw_vals)
                        if val is not _MISSING
                    }
                    divergences.add(fname)
            if len(set(scaf_ids)) > 1 or changed:
                divergences.add("scaffold_id")
                diff_entry: Dict[str, Any] = {
                    "pillar": key[0],
                    "scaffold_ids": dict(zip(loaded_ids, scaf_ids)),
                    "fields": changed,
                }
                if values_by_run:
                    diff_entry["values_by_run"] = values_by_run
                scaffold_diffs.append(diff_entry)

        failed_ids: set[int] = set()
        rec_pairs, unpaired_recs = _aligned_pairs(
            details,
            "summary",
            "models",
            _record_key,
            "missing_record",
            scaffolds,
            divergences,
            is_cond=False,
            failed_ids=failed_ids,
            aligned_conditions=aligned_conditions,
        )
        failure_diffs: List[Dict[str, Any]] = []
        for _key, recs in rec_pairs:
            failed_flags = [_is_failed_record(r, failed_ids) for r in recs]
            if any(failed_flags):
                divergences.add("failed_record")
                failure_diffs.append(
                    _failure_diff_entry(
                        recs[0], loaded_ids, list(recs), failed_ids, details
                    )
                )
            ok_recs = [r for r, is_f in zip(recs, failed_flags) if not is_f]
            if len(ok_recs) < 2:
                continue
            rec_scafs = [_scaffold_id(r) for r in ok_recs]
            if None in rec_scafs:
                divergences.add("missing_scaffold_id")
            if len(set(rec_scafs)) > 1:
                divergences.add("scaffold_id")
            shapes = [r.get("run_shape") for r in ok_recs]
            if not any(isinstance(s, dict) for s in shapes):
                continue
            if not all(isinstance(s, dict) for s in shapes):
                divergences.add("run_shape")
                continue
            shape_dicts = [s for s in shapes if isinstance(s, dict)]
            for sk in sorted({k for sd in shape_dicts for k in sd}):
                if sk in _UNCOMPARED_RUN_SHAPE_KEYS:
                    continue
                vals = [sd.get(sk) for sd in shape_dicts]
                if any(v != vals[0] for v in vals[1:]):
                    divergences.add(sk)

        for recs_opt in unpaired_recs:
            present = [r for r in recs_opt if r is not None]
            if not any(_is_failed_record(r, failed_ids) for r in present):
                continue
            divergences.add("failed_record")
            failure_diffs.append(
                _failure_diff_entry(
                    present[0], loaded_ids, recs_opt, failed_ids, details
                )
            )

        return {
            "runs": details,
            "comparable": (
                len(details) >= 2
                and len(scaffolds) >= 1
                and len(divergences) == 0
            ),
            "scaffold_ids": sorted(scaffolds),
            "divergences": sorted(divergences),
            "scaffold_diffs": scaffold_diffs,
            "failure_diffs": failure_diffs,
        }
