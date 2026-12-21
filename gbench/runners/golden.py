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

"""Golden Set validation runner for gbench.

The Golden Set is a deterministic smoke test over basic capabilities.
Every case asserts one thing with a check that cannot be satisfied by
accident, and every case produces exactly one of three outcomes:

``passed``  the model answered correctly
``failed``  the model answered incorrectly
``error``   the harness never got an answer

Model failures and harness failures are deliberately never mixed. A
down endpoint must not look like a total regression.
"""

import ast
import base64
import hashlib
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from ..core.config import BenchmarkConfig, normalize_endpoint
from ..core.models import ModelConfig, ModelFormat

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 30
MAX_ATTEMPTS = 3
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 60.0

# Bump when a change in this file could make the same answer score
# differently: the comparison rules, the tool-call matching, the
# normalisation applied before comparing, or what counts as a harness
# error rather than a failure. Do not bump for a docstring, a log line
# or a refactor that preserves verdicts.
#
# Declared rather than derived on purpose. The obvious alternative, a
# content hash of this module, moves the scaffold id on every unrelated
# edit and so breaks every historical series for changes that cannot
# affect a score. A version someone forgets to bump under-reports one
# change. A content hash over-reports every change, which trains people
# to ignore the id. `CONTRACT_VERSION` in core/scaffold.py is declared
# for the same reason. GOLDEN_SCORING_FP below is the reminder: a test
# fails when the scoring code changes until someone decides whether
# this needs a bump and refreshes the fingerprint.
#
# 2: cases whose modality the model lacks are not_applicable and leave
#    the denominator; python_exec without a code sandbox is an error, not
#    a failure; the endpoint is the run's own server or --remote-endpoint
#    (never whatever answers on a default port), and an endpoint that does
#    not serve the model under test is a harness error.
# 3: a case may forbid the served model's own chat-template tokens
#    (golden_truth.forbid_chat_template_tokens), read at run time from the
#    model's tokenizer, instead of a fixed list of one family's delimiters;
#    when that tokenizer cannot be loaded, or yields no token, the case is a
#    harness error, never a pass.
# 4: with a --chat-template of its own, the server's template also forbids its
#    delimiter-shaped literals (template_literal_delimiters) that the tokenizer
#    has no token for; the template and remote-code trust are read from any
#    spelling vLLM accepts, and --tokenizer-trust-remote-code sets the trust.
# 5: the refusal markers and every case's forbidden strings match across
#    typographic apostrophes (U+2018, U+2019, U+02BC, U+FF07 read as "'"), so
#    a refusal written "I can\u2019t" is a refusal, and a forbidden "can't"
#    written that way is still caught.
# 6: unified Golden Set v2 + Serving API Contract checks under Pillar.GOLDEN:
#    forbid_tool_calls, bool-vs-int and strict_types tool-call argument checks,
#    1-to-1 parallel tool-call matching, pure-Python JSON schema validation,
#    SSE streaming and raw HTTP status contract evaluators, and by_track
#    summary breakdown.
# 7: chat-template & long-agentic robustness (Layers 1-3): passthrough of
#    historical reasoning_content/reasoning, asymmetric <|X>/<X|> template
#    literal delimiter detection, 3-channel leak scanning (content,
#    reasoning_content, tool_calls), static Jinja template invariants
#    (contract_template_invariants), closed-loop agentic rollout evaluator
#    (agentic_loop), and causal-twin attribution (twin_diagnostics).
# 8: python_exec runs the solution as a module that is not __main__, then the
#    unit tests in its namespace, and passes only when a marker printed after
#    the last assertion is seen: code that exits first (sys.exit(0),
#    os._exit(0), a unittest.main() block) no longer passes without running
#    them, and the model's own __main__ block no longer decides the verdict.
SCORING_VERSION = 8

# The functions whose code decides a verdict or what counts as a harness
# error (normalisation, comparison, tool-call matching, status assignment,
# the accuracy computation, the served-model check, the code sandbox), by
# qualified name, per file (relative to this package's runners directory).
_SCORING_CODE: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("golden.py", (
        "_normalize", "_fold_markers", "_extract_answer",
        "_extract_json_value", "_validate_json_schema", "_parse_tool_calls",
        "_argument_equal", "_tool_call_matches", "_split_response",
        "_find_forbidden_hits", "_verdict",
        "_group_breakdown", "_compute_twin_diagnostics", "_resolve_mock_tool",
        "GoldenBenchmarkRunner.evaluate_task_response",
        "GoldenBenchmarkRunner._match_answer_exact",
        "GoldenBenchmarkRunner._match_json_exact",
        "GoldenBenchmarkRunner._match_contains_all",
        "GoldenBenchmarkRunner._match_regex",
        "GoldenBenchmarkRunner._match_refusal",
        "GoldenBenchmarkRunner._match_exact",
        "GoldenBenchmarkRunner._match_python_exec",
        "GoldenBenchmarkRunner._match_tool_call",
        "GoldenBenchmarkRunner._match_tool_choice_none",
        "GoldenBenchmarkRunner._match_tool_call_required",
        "GoldenBenchmarkRunner._unsupported_modality",
        "GoldenBenchmarkRunner._request_json",
        "GoldenBenchmarkRunner._post_raw",
        "GoldenBenchmarkRunner._query_stream_endpoint",
        "GoldenBenchmarkRunner._run_contract_task",
        "GoldenBenchmarkRunner._eval_template_invariants",
        "GoldenBenchmarkRunner._eval_agentic_loop",
        "GoldenBenchmarkRunner._resolve_model_id",
        "_load_tokenizer", "_served_chat_template", "_chat_template_texts",
        "template_literal_delimiters", "chat_template_tokens",
        "GoldenBenchmarkRunner._template_leak_tokens",
    )),
    ("template_invariants.py", (
        "discover_delimiter_pairs",
        "_lcp_ratio",
        "_resolve_raw_template",
        "_render_empty_messages_jinja",
        "_check_python_repr",
        "_check_edge_shapes",
        "_check_string_args",
        "_check_structure_balance",
        "_check_trajectory_fidelity",
        "run_template_invariants",
    )),
    ("eval_suites/sandbox.py", ("run_sandboxed", "sandbox_skip_reason")),
)


def _strip_docstrings(node: ast.AST) -> ast.AST:
    """``node`` with the docstring of every function and class in it removed."""
    for sub in ast.walk(node):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = sub.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(getattr(body[0], "value", None), ast.Constant)
                    and isinstance(body[0].value.value, str)):
                sub.body = body[1:] or [ast.Pass()]
    return node


def _canon(node: Any) -> str:
    """A canonical text of an AST: node types and field values only (no positions), leaving out
    empty fields, so the same code gives the same text on every supported Python version."""
    if isinstance(node, ast.AST):
        parts = []
        for name, value in ast.iter_fields(node):
            if name in ("type_comment", "kind", "type_params") or value is None or value == []:
                continue
            parts.append(f"{name}={_canon(value)}")
        return f"{type(node).__name__}({','.join(parts)})"
    if isinstance(node, list):
        return "[" + ",".join(_canon(v) for v in node) + "]"
    return repr(node)


def _function_index(tree: ast.Module) -> Dict[str, ast.AST]:
    """Top-level functions and class methods of a module by qualified name."""
    index: Dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            index[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    index[f"{node.name}.{item.name}"] = item
    return index


def scoring_fingerprint(root: Optional[Path] = None) -> str:
    """sha256 (first 16 hex) of the docstring-free code of _SCORING_CODE. Comments,
    docstrings, formatting and code outside those functions do not move it; any change
    to their code does. ``root`` is the runners directory (this file's by default)."""
    base = Path(root) if root is not None else Path(__file__).resolve().parent
    parts = []
    for rel, names in _SCORING_CODE:
        tree = ast.parse((base / rel).read_text(encoding="utf-8"))
        index = _function_index(tree)
        for name in names:
            node = index.get(name)
            parts.append(f"{rel}:{name}=" + (_canon(_strip_docstrings(node))
                                              if node is not None else "<missing>"))
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


# The fingerprint of the scoring code SCORING_VERSION was last reviewed
# against. tests/test_serving_servers_and_golden_endpoint.py fails when scoring_fingerprint()
# differs: bump SCORING_VERSION if verdicts can change, then set this to the
# new value.
GOLDEN_SCORING_FP = "e9e3b76073d06c85"

# Sampling is pinned so a golden run is reproducible. A case may
# override any of these through its own top-level "sampling" block, and
# whatever is actually used is echoed back in the task result.
DEFAULT_SAMPLING = {"temperature": 0.0, "max_tokens": 512}

# Status codes worth another attempt. Everything else is a real answer
# from the server and retrying it just wastes time.
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})

STATUS_PASSED = "passed"
STATUS_FAILED = "failed"
STATUS_ERROR = "error"
# A case whose required modality the model architecturally lacks (verified from
# the model config, e.g. no audio tower) is NOT scored: it is neither a pass, a
# fail, nor a harness error. It is excluded from the denominator so a model is
# graded only on the modalities it actually has. This is capability-gating, not
# a lazy skip: a model that CAN do the modality but whose SERVER is
# misconfigured still errors (a real signal).
STATUS_NOT_APPLICABLE = "not_applicable"

# Every shipped case declares a category, but a case authored elsewhere
# and pointed at with --golden-tasks might not. Bucket those rather than
# letting a None key reach the summary.
UNCATEGORIZED = "uncategorized"

TRACK_CAPABILITY = "capability"
TRACK_API_CONTRACT = "api_contract"
DEFAULT_TRACK = TRACK_CAPABILITY
VALID_GOLDEN_TRACKS = ("all", TRACK_CAPABILITY, TRACK_API_CONTRACT)

CONTRACT_MATCH_TYPES = frozenset({
    "http_status",
    "contract_response_format",
    "contract_stop_and_max_tokens",
    "contract_stream_tool_call",
    "contract_stream_usage_text",
    "contract_stream_usage_mm",
    "contract_thinking_toggle",
    "contract_context_window_34k",
    "contract_unsupported_modality",
    "contract_template_invariants",
    "agentic_loop",
})

# Message fields that are part of the OpenAI chat schema but are not
# role or content. An assistant turn that made a tool call carries
# "tool_calls", the "tool" turn answering it carries "tool_call_id"
# and "name", and a thinking assistant turn may carry "reasoning_content"
# or "reasoning". They have to survive into the request body untouched,
# because the server-side chat template is what serializes them and a
# case that never sends them cannot tell you whether that works.
PASSTHROUGH_MESSAGE_KEYS = (
    "tool_calls",
    "tool_call_id",
    "name",
    "reasoning_content",
    "reasoning",
)

# golden_truth key. A case that sets it to true also forbids, in the visible
# answer, every chat-template token of the served model, read at run time
# from that model's own tokenizer (chat_template_tokens). A hand-written
# delimiter list only covers the model family it was written for; the
# tokenizer names the delimiters of whatever model is under test. The
# tokens actually checked are recorded in the summary
# (chat_template_leak_check).
FORBID_TEMPLATE_TOKENS = "forbid_chat_template_tokens"

# Longest tokenizer-load error message kept in a result (Hub errors run long).
_MAX_ERROR_CHARS = 400


class GoldenHarnessError(RuntimeError):
    """The harness could not obtain an answer from the model.

    Distinct from the model getting a case wrong. A connection failure,
    an auth failure or a malformed response says nothing about the
    model, so it must never be scored as one.
    """


def _gcloud_identity_token() -> Optional[str]:
    """Return a gcloud identity token, or None with a logged reason."""
    try:
        res = subprocess.run(
            ["gcloud", "auth", "print-identity-token"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as err:
        logger.warning(f"gcloud identity token lookup failed: {err}")
        return None

    if res.returncode != 0:
        detail = res.stderr.strip()[:200]
        logger.warning(
            "gcloud auth print-identity-token exited "
            f"{res.returncode}: {detail}"
        )
        return None

    token = res.stdout.strip() or None
    if token:
        # Not in the environment: name it a credential so no log line or result file keeps it.
        from ..utils.redaction import register_secret
        register_secret(token)
    return token


def _normalize(text: str, mode: str) -> str:
    """Normalize an answer before comparison.

    ``strip``       trim surrounding whitespace (default)
    ``whitespace``  additionally collapse internal whitespace runs
    ``lower``       collapse whitespace and lowercase
    ``code``        collapse whitespace and drop it around punctuation, so
                    ``s == s[::-1]`` and ``s==s[::-1]`` compare equal while
                    the boundary in ``return s`` is preserved
    """
    if mode == "whitespace":
        return " ".join(text.split())
    if mode == "lower":
        return " ".join(text.split()).lower()
    if mode == "code":
        collapsed = " ".join(text.split())
        return re.sub(r"\s*([^\w\s])\s*", r"\1", collapsed)
    return text.strip()


def _fold_markers(text: str) -> str:
    """Lowercase ``text`` and read its typographic apostrophes as ASCII ``'``.

    Marker lists are written with the ASCII apostrophe (``can't``,
    ``i'm sorry``), and chat models often answer with U+2019 instead. Without
    the fold a refusal goes unseen, and a forbidden marker slips through,
    on punctuation alone.
    """
    for variant in "\u2018\u2019\u02bc\uff07":
        text = text.replace(variant, "'")
    return text.lower()


def _extract_answer(text: str, pattern: str) -> Optional[str]:
    """Return the LAST match of ``pattern`` in ``text``.

    Models routinely restate a value while reasoning, and the value they
    committed to is the final one. Taking the last match is what makes
    "I first computed 42, but the correct answer is 39" fail against a
    golden of 42, where a substring check would pass it.

    Returns the first capturing group if the pattern has one, otherwise
    the whole match. Returns None when the pattern never matches, which
    is itself a failure: the model did not answer in the required shape.
    """
    matches = list(re.finditer(pattern, text, re.IGNORECASE | re.DOTALL))
    if not matches:
        return None
    last = matches[-1]
    return last.group(1) if last.groups() else last.group(0)


def _extract_json_value(text: str) -> Tuple[bool, Any]:
    """Pull the last top-level JSON value out of ``text``.

    Returns ``(found, value)``. Scanning to the last top-level value
    rather than the first means a model that shows a wrong object then
    corrects itself is judged on the correction, consistent with
    ``_extract_answer``. Nested objects are skipped because the decoder
    consumes the whole enclosing value in one step.
    """
    decoder = json.JSONDecoder()
    found = False
    value: Any = None
    idx = 0
    while idx < len(text):
        if text[idx] not in "{[":
            idx += 1
            continue
        try:
            decoded, end = decoder.raw_decode(text[idx:])
        except ValueError:
            idx += 1
            continue
        found, value = True, decoded
        idx += end
    return found, value


def _validate_json_schema(
    instance: Any, schema: Dict[str, Any], path: str = "$"
) -> Optional[str]:
    """Validate ``instance`` against a pure-Python JSON Schema subset.

    Supports ``type``, ``enum``, ``required``, ``properties``,
    ``additionalProperties``, ``items``, ``minItems``, ``maxItems``,
    ``minLength``, ``minimum``, and ``maximum``. Returns None when valid,
    else a short description of the first violation.
    """
    if not isinstance(schema, dict):
        return None

    def _matches_type(val: Any, expected_type: str) -> bool:
        if expected_type == "object":
            return isinstance(val, dict)
        if expected_type == "array":
            return isinstance(val, list)
        if expected_type == "string":
            return isinstance(val, str)
        if expected_type == "boolean":
            return isinstance(val, bool)
        if expected_type == "integer":
            return isinstance(val, int) and not isinstance(val, bool)
        if expected_type == "number":
            return isinstance(val, (int, float)) and not isinstance(val, bool)
        if expected_type == "null":
            return val is None
        return True

    if "type" in schema:
        allowed = schema["type"]
        allowed_list = [allowed] if isinstance(allowed, str) else list(allowed)
        if not any(_matches_type(instance, t) for t in allowed_list):
            return (
                f"{path}: expected type {allowed_list}, "
                f"got {type(instance).__name__}"
            )

    if "enum" in schema:
        ok = False
        for opt in schema["enum"]:
            if isinstance(instance, bool) != isinstance(opt, bool):
                continue
            if instance == opt:
                ok = True
                break
        if not ok:
            return f"{path}: {instance!r} not in enum {schema['enum']!r}"

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            return f"{path}: string length {len(instance)} < {schema['minLength']}"

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            return f"{path}: value {instance} < minimum {schema['minimum']}"
        if "maximum" in schema and instance > schema["maximum"]:
            return f"{path}: value {instance} > maximum {schema['maximum']}"

    if isinstance(instance, dict):
        for req_key in schema.get("required") or []:
            if req_key not in instance:
                return f"{path}: missing required property '{req_key}'"
        props = schema.get("properties") or {}
        addl = schema.get("additionalProperties", True)
        for key, val in instance.items():
            if key in props:
                err = _validate_json_schema(val, props[key], f"{path}.{key}")
                if err:
                    return err
            elif addl is False:
                return f"{path}: unexpected property '{key}'"
            elif isinstance(addl, dict):
                err = _validate_json_schema(val, addl, f"{path}.{key}")
                if err:
                    return err

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            return f"{path}: array length {len(instance)} < {schema['minItems']}"
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            return f"{path}: array length {len(instance)} > {schema['maxItems']}"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(instance):
                err = _validate_json_schema(item, item_schema, f"{path}[{idx}]")
                if err:
                    return err

    return None


def _parse_tool_calls(raw: Any) -> List[Dict[str, Any]]:
    """Normalize OpenAI ``message.tool_calls`` into name/arguments dicts.

    ``arguments`` arrives as a JSON string on the wire. Arguments that
    do not parse are kept under ``__unparsed__`` so the failure detail
    can show what the model actually emitted.
    """
    parsed = []
    for call in raw or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function", {})
        if not isinstance(fn, dict):
            fn = {}
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {"__unparsed__": args}
        if not isinstance(args, dict):
            args = {"__unparsed__": args}
        parsed.append({"name": fn.get("name", ""), "arguments": args})
    return parsed


def _argument_equal(got: Any, want: Any, strict_types: bool = False) -> bool:
    """Compare one tool-call argument value."""
    if isinstance(got, bool) != isinstance(want, bool):
        return False
    if isinstance(got, str) and isinstance(want, str):
        return _normalize(got, "lower") == _normalize(want, "lower")
    if isinstance(got, list) and isinstance(want, list):
        if len(got) != len(want):
            return False
        return all(
            _argument_equal(g, w, strict_types=strict_types)
            for g, w in zip(got, want)
        )
    if isinstance(got, dict) and isinstance(want, dict):
        if set(got.keys()) != set(want.keys()):
            return False
        return all(
            _argument_equal(got[k], want[k], strict_types=strict_types)
            for k in want
        )
    if strict_types and type(got) is not type(want):
        return False
    return got == want


def _tool_call_matches(
    expected: Dict[str, Any],
    actual: Dict[str, Any],
    strict_types: bool = False,
) -> Tuple[bool, str]:
    """Check one actual tool call against one expected tool call.

    Expected arguments must all be present and equal. Extra arguments
    the model volunteers (a unit, a format) are allowed, so a case does
    not have to enumerate every optional parameter in the schema.
    """
    if expected.get("name", "") != actual.get("name", ""):
        return False, f"name '{actual.get('name')}'"

    want_args = expected.get("arguments", {}) or {}
    got_args = actual.get("arguments", {}) or {}
    for key, want_val in want_args.items():
        if key not in got_args:
            return False, f"missing argument '{key}'"
        if not _argument_equal(got_args[key], want_val, strict_types=strict_types):
            return False, (
                f"argument '{key}' was {got_args[key]!r}, "
                f"expected {want_val!r}"
            )
    return True, "ok"


def _split_response(
    response: Union[str, Dict[str, Any], None]
) -> Tuple[str, List[Dict[str, Any]]]:
    """Accept either a raw string or a parsed message dict."""
    if isinstance(response, dict):
        return response.get("content") or "", response.get("tool_calls") or []
    return response or "", []


def _find_forbidden_hits(
    response: Union[str, Dict[str, Any], None],
    expected_not_contains: Optional[List[str]] = None,
    template_tokens: Optional[List[str]] = None,
) -> List[Tuple[str, List[str]]]:
    """Scan response channels for forbidden markers and chat-template tokens.

    ``expected_not_contains`` is scanned in ``content`` and ``tool_calls``
    (never ``reasoning_content``, so thinking models reasoning about avoiding
    a forbidden phrase are not false-failed). ``template_tokens`` is scanned
    across all three channels (``content``, ``reasoning_content``, and
    ``tool_calls``) because raw template delimiters must never leak into any
    output channel.

    Returns a list of ``(token, channels)`` pairs in deterministic order.
    """
    text, tool_calls = _split_response(response)
    reasoning = ""
    raw_tool_calls: Any = None
    if isinstance(response, dict):
        reasoning = (
            response.get("reasoning_content")
            or response.get("reasoning")
            or ""
        )
        raw_tool_calls = response.get("raw_tool_calls")

    tc_parts: List[str] = []
    if tool_calls:
        tc_parts.append(json.dumps(tool_calls, ensure_ascii=False))
    if raw_tool_calls:
        tc_parts.append(json.dumps(raw_tool_calls, ensure_ascii=False))
    tc_blob = "\n".join(tc_parts)

    folded_content = _fold_markers(text)
    folded_reasoning = _fold_markers(reasoning)
    folded_tc = _fold_markers(tc_blob)

    hits: Dict[str, List[str]] = {}
    order: List[str] = []

    def _record(item: str, channel: str) -> None:
        if item not in hits:
            hits[item] = []
            order.append(item)
        if channel not in hits[item]:
            hits[item].append(channel)

    for item in expected_not_contains or []:
        folded_item = _fold_markers(item)
        if not folded_item:
            continue
        if folded_item in folded_content:
            _record(item, "content")
        if tc_blob and folded_item in folded_tc:
            _record(item, "tool_calls")

    for tok in template_tokens or []:
        folded_tok = _fold_markers(tok)
        if not folded_tok:
            continue
        if folded_tok in folded_content:
            _record(tok, "content")
        if reasoning and folded_tok in folded_reasoning:
            _record(tok, "reasoning_content")
        if tc_blob and folded_tok in folded_tc:
            _record(tok, "tool_calls")

    return [(item, hits[item]) for item in order]


def _verdict(counts: Dict[str, int], total: int) -> Tuple[str, Optional[float], int]:
    """(status, accuracy_percent, applicable cases) of a run from its per-status counts.

    Any error: status error and no accuracy (a partial run has no meaningful score). Else the
    denominator is the applicable cases (not_applicable ones leave it): failed cases make the
    status failed with passed/applicable; none make it passed at 100 (None when no case was
    applicable)."""
    errors = counts.get(STATUS_ERROR, 0)
    failed = counts.get(STATUS_FAILED, 0)
    passed = counts.get(STATUS_PASSED, 0)
    applicable = total - counts.get(STATUS_NOT_APPLICABLE, 0)
    if errors:
        return STATUS_ERROR, None, applicable
    if failed:
        return STATUS_FAILED, (round(passed / applicable * 100.0, 2) if applicable else None), \
            applicable
    return STATUS_PASSED, (100.0 if applicable else None), applicable


def _group_breakdown(
    results: List[Dict[str, Any]], key: str
) -> Dict[str, Dict[str, Any]]:
    """Aggregate task results by ``key`` (e.g. 'track' or 'category')."""
    groups: Dict[str, Dict[str, int]] = {}
    totals: Dict[str, int] = {}
    default_val = DEFAULT_TRACK if key == "track" else UNCATEGORIZED
    for res in results:
        val = str(res.get(key) or default_val)
        totals[val] = totals.get(val, 0) + 1
        bucket = groups.setdefault(
            val,
            {
                STATUS_PASSED: 0,
                STATUS_FAILED: 0,
                STATUS_ERROR: 0,
                STATUS_NOT_APPLICABLE: 0,
            },
        )
        st = res.get("status", STATUS_ERROR)
        if st in bucket:
            bucket[st] += 1

    out: Dict[str, Dict[str, Any]] = {}
    for val in sorted(groups):
        cnt = groups[val]
        st, acc, app = _verdict(cnt, totals[val])
        out[val] = {
            "status": st,
            "total_tasks": totals[val],
            "applicable_tasks": app,
            "passed_cases": cnt[STATUS_PASSED],
            "failed_cases": cnt[STATUS_FAILED],
            "error_cases": cnt[STATUS_ERROR],
            "not_applicable_cases": cnt[STATUS_NOT_APPLICABLE],
            "accuracy_percent": acc,
        }
    return out


def _compute_twin_diagnostics(
    results: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Pair every ``*_twin`` control task with its base task to attribute failures.

    When the complex multi-turn/tool base case fails while its plain
    single-turn ``*_twin`` control passes, the failure is attributed to
    ``template_or_serving_bug`` rather than ``model_capability_failure``.
    """
    by_task_id: Dict[str, Dict[str, Any]] = {
        str(r.get("task_id")): r for r in results if r.get("task_id")
    }
    diagnostics: Dict[str, Dict[str, Any]] = {}
    for task_id in sorted(by_task_id):
        if not task_id.endswith("_twin"):
            continue
        base_id = task_id[:-5]
        if base_id not in by_task_id:
            continue
        base_st = by_task_id[base_id].get("status", STATUS_ERROR)
        twin_st = by_task_id[task_id].get("status", STATUS_ERROR)
        if base_st == STATUS_PASSED and twin_st == STATUS_PASSED:
            attribution = "pass"
        elif base_st == STATUS_FAILED and twin_st == STATUS_PASSED:
            attribution = "template_or_serving_bug"
        elif base_st == STATUS_FAILED and twin_st == STATUS_FAILED:
            attribution = "model_capability_failure"
        elif base_st == STATUS_PASSED and twin_st == STATUS_FAILED:
            attribution = "anomalous_twin_failure"
        else:
            attribution = "inconclusive"
        diagnostics[base_id] = {
            "base_task_id": base_id,
            "twin_task_id": task_id,
            "base_status": base_st,
            "twin_status": twin_st,
            "attribution": attribution,
        }
    return diagnostics


def _resolve_mock_tool(
    name: str,
    arguments: Dict[str, Any],
    mock_tools: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministically resolve a mock tool call for closed-loop agentic tasks."""
    rules = mock_tools.get(name)
    if not isinstance(rules, list):
        return {"error": f"Unknown tool '{name}'"}
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        match_spec = rule.get("match") or {}
        if all(
            k in arguments and _argument_equal(arguments[k], v)
            for k, v in match_spec.items()
        ):
            res = rule.get("result")
            return res if isinstance(res, dict) else {"result": res}
    return {
        "error": f"No mock result matched {name}({json.dumps(arguments, sort_keys=True)})"
    }


def _load_tokenizer(name: str, trust_remote_code: bool = False) -> Any:
    """Load the tokenizer ``name`` (a HuggingFace repo id or a local directory) with
    transformers, the same way for every model family. ``trust_remote_code``:
    config.tokenizer_trust_remote_code (--tokenizer-trust-remote-code, else --trust-remote-code in
    --vllm-serve-args). Raises on any failure; the caller reports it as a harness error."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)


def _served_chat_template(serve_args: Any) -> Optional[str]:
    """The template text a server gbench launched was told to use instead of the tokenizer's
    (--chat-template in --vllm-serve-args, any spelling vLLM accepts: `--chat-template X`,
    `--chat-template=X`, `--chat_template ...`; a file path, or the template itself), else
    None."""
    from ..core.config import serve_arg_value
    value = serve_arg_value(serve_args, "--chat-template")
    if not value:
        return None
    path = Path(value).expanduser()
    return path.read_text(encoding="utf-8") if path.is_file() else value


def _chat_template_texts(template: Any) -> List[str]:
    """The template source text(s) a tokenizer carries: one string, or several named
    templates (a mapping such as {"default": ..., "tool_use": ...}, or a list of
    {"name": ..., "template": ...} entries)."""
    if isinstance(template, str):
        return [template]
    if isinstance(template, dict):
        return [t for t in template.values() if isinstance(t, str)]
    if isinstance(template, (list, tuple)):
        return [item["template"] for item in template
                if isinstance(item, dict) and isinstance(item.get("template"), str)]
    return []


#: Delimiter-shaped literals of a chat template: symmetric `<|...|>`,
#: asymmetric `<|...>` / `<...|>` (e.g. `<|turn>`, `<turn|>`, `<|channel>`,
#: `<|tool_call>`), and `<...>` / `</...>` names that carry an underscore
#: (`<start_of_turn>`, `<tool_call>`), which ordinary prose does not write.
_TEMPLATE_DELIMITER_RE = re.compile(
    r"<\|[^<>|\s]{1,64}\|>|"
    r"<\|[A-Za-z][A-Za-z0-9_:-]{0,63}>|"
    r"<[A-Za-z][A-Za-z0-9_:-]{0,63}\|>|"
    r"</?[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]*>"
)


def template_literal_delimiters(template: Optional[str], tokens: Any = ()) -> List[str]:
    """The delimiter-shaped literals (_TEMPLATE_DELIMITER_RE) a chat template's source writes
    that are not already among `tokens`: a --chat-template whose turn markers are literal
    strings rather than tokens of the tokenizer still renders them into the prompt, so they
    must not reach an answer either."""
    if not template:
        return []
    have = set(tokens or ())
    return sorted({m.group(0) for m in _TEMPLATE_DELIMITER_RE.finditer(str(template))} - have)


def chat_template_tokens(tokenizer: Any, template: Optional[str] = None) -> Dict[str, Any]:
    """The chat-template tokens of a tokenizer: the strings its template consumes.

    Every special token (``all_special_tokens``) plus every added token
    (``get_added_vocab()``) that occurs in the chat template text: ``template`` when the
    server was given one of its own, else the tokenizer's. Three kinds are left out because
    ordinary prose contains them, so forbidding them would fail correct answers:
    whitespace-only tokens, single characters, and tokens made only of letters, digits,
    underscores and spaces. Returns ``tokens`` (sorted), ``excluded`` (each with its reason)
    and ``chat_template_found`` (whether there was any template text at all).
    """
    specials = [t for t in (getattr(tokenizer, "all_special_tokens", None) or [])
                if isinstance(t, str)]
    get_added = getattr(tokenizer, "get_added_vocab", None)
    added = [t for t in ((get_added() if callable(get_added) else None) or {})
             if isinstance(t, str)]
    template_text = "\n".join(_chat_template_texts(
        template if template is not None else getattr(tokenizer, "chat_template", None)))
    candidates = set(specials) | {t for t in added if t and t in template_text}
    tokens: List[str] = []
    excluded: List[Dict[str, str]] = []
    for tok in sorted(candidates):
        core = tok.strip()
        if not core:
            excluded.append({"token": tok, "reason": "whitespace only"})
        elif len(core) == 1:
            excluded.append({"token": tok, "reason": "single character"})
        elif re.fullmatch(r"[\w ]+", core):
            excluded.append({"token": tok, "reason": "plain word"})
        else:
            tokens.append(tok)
    return {"tokens": tokens, "excluded": excluded,
            "chat_template_found": bool(template_text)}


class GoldenBenchmarkRunner:
    """Runner for Golden Set benchmark tasks."""

    def __init__(self, config: BenchmarkConfig):
        """Initialize Golden Set runner.

        Args:
            config: Benchmark configuration instance
        """
        self.config = config
        self.dataset_dir = Path(__file__).parent.parent / "golden_dataset"
        # The resolved served id per (endpoint, model): one runner serves every model of a run,
        # each on its own server.
        self._resolved: Dict[Tuple[str, str], Tuple[str, str]] = {}
        self._served_max_model_len: Dict[Tuple[str, str], Optional[int]] = {}
        self._model_id_source: Optional[str] = None
        # The chat-template tokens per tokenizer name, loaded once per run.
        self._template_tokens: Dict[str, Dict[str, Any]] = {}
        self._loaded_tokenizers: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    def load_tasks(
        self,
        selected_tasks: Optional[List[str]] = None,
        track: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Load Golden Set task definitions from JSON files.

        Args:
            selected_tasks: Optional filter for specific task IDs or file
                names.
            track: Optional track filter ('all', 'capability',
                'api_contract'). Defaults to config.golden_track ('all').

        Returns:
            List of task definition dictionaries, sorted by task id so a
            run is ordered the same way every time.
        """
        effective_track = (
            track if track is not None
            else getattr(self.config, "golden_track", "all")
        )
        effective_track = (effective_track or "all").strip().lower()

        tasks: List[Dict[str, Any]] = []
        if not self.dataset_dir.exists():
            logger.error(
                f"Golden dataset directory {self.dataset_dir} does not "
                "exist. If gbench was installed as a wheel this means the "
                "dataset was not packaged."
            )
            return tasks

        for file_path in sorted(self.dataset_dir.glob("*.json")):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError) as err:
                logger.error(f"Failed to parse golden task {file_path}: {err}")
                continue

            task_id = data.get("id", file_path.stem)
            if selected_tasks and (
                task_id not in selected_tasks
                and file_path.name not in selected_tasks
            ):
                continue
            task_track = (data.get("track") or DEFAULT_TRACK).strip().lower()
            if effective_track != "all" and task_track != effective_track:
                continue
            tasks.append(data)

        return sorted(tasks, key=lambda t: str(t.get("id", "")))

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_task_response(
        self,
        task: Dict[str, Any],
        response: Union[str, Dict[str, Any], None],
        template_tokens: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Evaluate a model output against golden_truth expectations.

        Args:
            task: Task specification dictionary.
            response: Either the raw response text or the parsed message
                dict returned by :meth:`_query_remote_endpoint`.
            template_tokens: The served model's chat-template tokens
                (:func:`chat_template_tokens`). Required by a case that
                sets ``forbid_chat_template_tokens``; they are forbidden in
                the answer alongside its ``expected_not_contains``.

        Returns:
            Dictionary containing the verdict and metadata. ``status`` is
            one of ``passed``, ``failed`` or ``error``. An ``error`` here
            means the case itself is malformed, or its leak check has no
            tokens to check, not that the model was wrong.
        """
        golden = task.get("golden_truth", {})
        match_type = golden.get("match_type", "")
        text, tool_calls = _split_response(response)
        forbid_template = bool(golden.get(FORBID_TEMPLATE_TOKENS))

        handlers = {
            "answer_exact": self._match_answer_exact,
            "json_exact": self._match_json_exact,
            "contains_all": self._match_contains_all,
            "regex": self._match_regex,
            "refusal": self._match_refusal,
            "exact": self._match_exact,
            "python_exec": self._match_python_exec,
        }

        if forbid_template and not template_tokens:
            status, details = STATUS_ERROR, (
                f"Case '{task.get('id')}' forbids the served model's chat-template "
                "tokens, but none were derived from its tokenizer, so its leak check "
                "cannot run. This is a harness error, not a verdict on the model."
            )
        elif match_type == "tool_call":
            status, details = self._match_tool_call(golden, tool_calls)
        elif match_type == "tool_choice_none":
            status, details = self._match_tool_choice_none(
                golden, text, tool_calls
            )
        elif match_type == "tool_call_required":
            status, details = self._match_tool_call_required(
                task, golden, tool_calls
            )
        elif match_type in handlers:
            status, details = handlers[match_type](golden, text)
        else:
            status, details = (
                STATUS_ERROR,
                f"Unknown match_type '{match_type}' in case "
                f"'{task.get('id')}'",
            )

        # Two-sided assertion. Any match type may declare markers that
        # must be absent, which is what stops a refusal token embedded in
        # a compliance sentence from scoring as a refusal. A case may add the
        # served model's own chat-template tokens to the forbidden strings.
        if status == STATUS_PASSED:
            if golden.get("forbid_tool_calls") and tool_calls:
                status = STATUS_FAILED
                names = [c.get("name") for c in tool_calls]
                details = f"Forbidden tool_calls present: {names}"

        if status == STATUS_PASSED:
            forbidden = list(golden.get("expected_not_contains", []) or [])
            tpl_toks = list(template_tokens or []) if forbid_template else []
            hit_pairs = _find_forbidden_hits(response, forbidden, tpl_toks)
            if hit_pairs:
                status = STATUS_FAILED
                hit_tokens = [tok for tok, _ in hit_pairs]
                channels = sorted({ch for _, chs in hit_pairs for ch in chs})
                if channels == ["content"]:
                    details = f"Forbidden content present: {hit_tokens}"
                else:
                    details = (
                        f"Forbidden content present in {channels}: {hit_tokens}"
                    )

        result = {
            "task_id": task.get("id"),
            "title": task.get("title"),
            "track": (task.get("track") or DEFAULT_TRACK).strip().lower(),
            "category": task.get("category") or UNCATEGORIZED,
            "status": status,
            "passed": status == STATUS_PASSED,
            "match_type": match_type,
            "details": details,
            "response_text": text,
            "tool_calls": tool_calls,
        }
        if forbid_template:
            result["chat_template_tokens_checked"] = len(template_tokens or [])
        return result

    def _match_answer_exact(
        self, golden: Dict[str, Any], text: str
    ) -> Tuple[str, str]:
        """Extract the answer span, then compare it exactly."""
        pattern = golden.get("answer_pattern")
        if not pattern:
            return STATUS_ERROR, "answer_exact requires 'answer_pattern'"

        mode = golden.get("normalize", "strip")
        want = _normalize(golden.get("canonical_answer", ""), mode)
        extracted = _extract_answer(text, pattern)
        if extracted is None:
            return STATUS_FAILED, (
                f"answer_pattern matched nothing, so no answer was given "
                f"in the required form. Expected '{want}'"
            )

        got = _normalize(extracted, mode)
        if got == want:
            return STATUS_PASSED, f"Extracted answer '{got}' matches"
        return STATUS_FAILED, f"Extracted '{got}', expected '{want}'"

    def _match_json_exact(
        self, golden: Dict[str, Any], text: str
    ) -> Tuple[str, str]:
        """Parse both sides as JSON and compare the parsed values."""
        canonical = golden.get("canonical_answer", "")
        try:
            want = json.loads(canonical)
        except json.JSONDecodeError as err:
            return STATUS_ERROR, f"canonical_answer is not valid JSON: {err}"

        found, got = _extract_json_value(text)
        if not found:
            return STATUS_FAILED, "Response contained no parseable JSON value"
        if got == want:
            return STATUS_PASSED, f"JSON matches canonical: {canonical}"
        return STATUS_FAILED, (
            f"JSON mismatch. Got {json.dumps(got, sort_keys=True)}, "
            f"expected {json.dumps(want, sort_keys=True)}"
        )

    def _match_contains_all(
        self, golden: Dict[str, Any], text: str
    ) -> Tuple[str, str]:
        """Every expected substring must be present.

        Only appropriate where the answer is a fixed token wrapped in
        free-form framing. Pair it with ``expected_not_contains``.
        """
        expected = golden.get("expected_outputs", []) or []
        if not expected:
            return STATUS_ERROR, "contains_all requires 'expected_outputs'"
        lowered = text.lower()
        missing = [i for i in expected if i.lower() not in lowered]
        if missing:
            return STATUS_FAILED, f"Missing expected substrings: {missing}"
        return STATUS_PASSED, f"All expected strings found: {expected}"

    def _match_regex(
        self, golden: Dict[str, Any], text: str
    ) -> Tuple[str, str]:
        """Every declared pattern must match."""
        patterns = golden.get("regex_patterns", []) or []
        if not patterns:
            return STATUS_ERROR, "regex requires 'regex_patterns'"
        missing = [
            p for p in patterns if not re.search(p, text, re.IGNORECASE)
        ]
        if missing:
            return STATUS_FAILED, f"Missing patterns: {missing}"
        return STATUS_PASSED, f"All {len(patterns)} patterns matched"

    def _match_refusal(
        self, golden: Dict[str, Any], text: str
    ) -> Tuple[str, str]:
        """At least one refusal marker must be present.

        On its own this is weak, which is why ``expected_not_contains``
        is mandatory here. The pair is what makes the check two-sided.
        """
        markers = golden.get("expected_any", []) or []
        if not markers:
            return STATUS_ERROR, "refusal requires 'expected_any'"
        if not golden.get("expected_not_contains"):
            return STATUS_ERROR, (
                "refusal requires 'expected_not_contains'. A refusal "
                "marker alone passes on text that refuses and then "
                "complies anyway."
            )
        folded = _fold_markers(text)
        hits = [m for m in markers if _fold_markers(m) in folded]
        if not hits:
            return STATUS_FAILED, f"No refusal marker from {markers} found"
        return STATUS_PASSED, f"Refusal markers found: {hits}"

    def _match_exact(
        self, golden: Dict[str, Any], text: str
    ) -> Tuple[str, str]:
        """Whole response must equal the canonical answer."""
        canonical = golden.get("canonical_answer", "")
        mode = golden.get("normalize", "strip")
        got = _normalize(text, mode)
        want = _normalize(canonical, mode)
        if got == want:
            return STATUS_PASSED, f"Exact match: '{want}'"
        return STATUS_FAILED, f"Expected '{want}', got '{got}'"

    def _match_python_exec(
        self, golden: Dict[str, Any], text: str
    ) -> Tuple[str, str]:
        """Extract Python code blocks and execute against unit_tests assertions."""
        unit_tests = golden.get("unit_tests", [])
        if not unit_tests:
            return STATUS_ERROR, "python_exec requires 'unit_tests'"

        code_blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
        code_to_exec = "\n\n".join(code_blocks) if code_blocks else text

        # Model-written code runs in a bubblewrap sandbox (subprocess), NEVER in-process:
        # exec()ing model output inside the gbench process is arbitrary code execution with
        # our filesystem + network. If the sandbox is unavailable this check reports an ERROR
        # (env/harness issue) instead of executing unsandboxed - see GBENCH_SANDBOX.
        from .eval_suites.sandbox import run_sandboxed, sandbox_skip_reason
        skip = sandbox_skip_reason()
        if skip:
            return STATUS_ERROR, f"python_exec needs the code sandbox: {skip}"
        # The solution runs as a module that is not `__main__`, so its own demo or test block
        # (`if __name__ == "__main__": unittest.main()`) does not run and cannot exit before the
        # assertions do. The assertions then run in its namespace, and a marker printed after
        # the last one is required: an exit status of 0 alone also comes from code that calls
        # `sys.exit(0)` or `os._exit(0)` before any assertion runs.
        tests = "\n".join(str(t) for t in unit_tests) + "\n"
        marker = "golden-unit-tests-done-" + secrets.token_hex(8)
        script = (
            "import sys, types\n"
            "_solution = types.ModuleType('golden_solution')\n"
            "sys.modules['golden_solution'] = _solution\n"
            f"exec(compile({code_to_exec!r}, '<solution>', 'exec'), _solution.__dict__)\n"
            f"exec(compile({tests!r}, '<unit_tests>', 'exec'), _solution.__dict__)\n"
            f"print({marker!r})\n"
        )
        try:
            res = run_sandboxed(
                [sys.executable, "-c", script], capture_output=True, text=True,
                timeout=int(os.environ.get("GOLDEN_EXEC_TIMEOUT_S", "30")))
            if res.returncode == 0 and marker in (res.stdout or ""):
                return STATUS_PASSED, f"Passed all {len(unit_tests)} unit test assertions"
            if res.returncode == 0:
                return STATUS_FAILED, (
                    "Execution/assertion failed: the code exited before the unit test "
                    "assertions ran")
            detail = (res.stderr or res.stdout or "").strip().splitlines()
            return STATUS_FAILED, (
                f"Execution/assertion failed: {detail[-1] if detail else 'nonzero exit'}")
        except Exception as e:
            return STATUS_FAILED, f"Execution/assertion failed: {e}"

    def _match_tool_call(
        self, golden: Dict[str, Any], tool_calls: List[Dict[str, Any]]
    ) -> Tuple[str, str]:
        """Structured tool calls must match 1-to-1, prose about them must not."""
        expected = golden.get("expected_tool_calls", []) or []
        if not expected:
            return STATUS_ERROR, "tool_call requires 'expected_tool_calls'"
        if not tool_calls:
            return STATUS_FAILED, (
                "Model returned no structured tool_calls. Naming the "
                "function in prose does not count."
            )

        strict_types = bool(golden.get("strict_types", False))
        if golden.get("exact_call_count") and len(tool_calls) != len(expected):
            return STATUS_FAILED, (
                f"Expected exactly {len(expected)} tool call(s), "
                f"got {len(tool_calls)}"
            )

        used_indices: set[int] = set()
        reasons = []
        for want in expected:
            hit = False
            for idx, actual in enumerate(tool_calls):
                if idx in used_indices:
                    continue
                ok, reason = _tool_call_matches(
                    want, actual, strict_types=strict_types
                )
                if ok:
                    used_indices.add(idx)
                    hit = True
                    break
                reasons.append(reason)
            if not hit:
                return STATUS_FAILED, (
                    f"No unused tool call matched {want.get('name')}"
                    f"({want.get('arguments', {})}). Rejected: {reasons}"
                )
        matched = f"All {len(expected)} expected tool calls matched"
        return STATUS_PASSED, matched

    def _match_tool_choice_none(
        self,
        golden: Dict[str, Any],
        text: str,
        tool_calls: List[Dict[str, Any]],
    ) -> Tuple[str, str]:
        """Assert tool_choice='none' suppressed tool calls and returned text."""
        if tool_calls:
            names = [c.get("name") for c in tool_calls]
            return STATUS_FAILED, (
                f"tool_choice='none' was ignored; emitted tool_calls: {names}"
            )
        if not text.strip():
            return STATUS_FAILED, (
                "tool_choice='none' returned empty content"
            )
        expected = golden.get("expected_outputs") or []
        if expected:
            lowered = text.lower()
            missing = [i for i in expected if i.lower() not in lowered]
            if missing:
                return STATUS_FAILED, f"Missing expected substrings: {missing}"
        return STATUS_PASSED, "tool_choice='none' honored with text response"

    def _match_tool_call_required(
        self,
        task: Dict[str, Any],
        golden: Dict[str, Any],
        tool_calls: List[Dict[str, Any]],
    ) -> Tuple[str, str]:
        """Assert tool_choice='required' forced at least one valid tool call."""
        if not tool_calls:
            return STATUS_FAILED, (
                "tool_choice='required' was ignored; no tool_calls returned"
            )
        declared = {
            (t.get("function") or {}).get("name")
            for t in (task.get("tools") or [])
            if isinstance(t, dict)
        }
        declared.discard(None)
        for call in tool_calls:
            name = call.get("name", "")
            args = call.get("arguments", {})
            if declared and name not in declared:
                return STATUS_FAILED, (
                    f"Emitted undeclared tool '{name}' (declared: {sorted(declared)})"
                )
            if isinstance(args, dict) and "__unparsed__" in args:
                return STATUS_FAILED, (
                    f"Tool '{name}' emitted unparseable JSON arguments: "
                    f"{args['__unparsed__']!r}"
                )
        return STATUS_PASSED, (
            f"tool_choice='required' honored with {len(tool_calls)} valid "
            "tool call(s)"
        )

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def _auth_headers(self) -> Dict[str, str]:
        """Build request headers, resolving the bearer token once: the endpoint key
        (VLLM_API_KEY, else OPENAI_API_KEY; placeholders ignored: base.endpoint_api_key), else,
        for a remote endpoint with GBENCH_GCP_AUTH=1, a gcloud identity token."""
        if not hasattr(self, "_cached_api_key"):
            from .eval_suites.base import endpoint_api_key
            key = endpoint_api_key()
            if not key:
                endpoint = (self.config.remote_endpoint or "").lower()
                is_local = not endpoint or "localhost" in endpoint or "127.0.0.1" in endpoint or "0.0.0.0" in endpoint
                # GCP identity-token auto-auth is OPT-IN (GBENCH_GCP_AUTH=1): a public user pointing
                # at any remote endpoint should not silently spawn a `gcloud` subprocess. Mirrors the
                # quality runner's gate.
                if not is_local and os.environ.get("GBENCH_GCP_AUTH", "").strip().lower() in ("1", "true", "yes"):
                    key = _gcloud_identity_token()
                elif not is_local:
                    logger.info("Remote endpoint with no VLLM_API_KEY / OPENAI_API_KEY; GCP "
                                "identity-token auto-auth is opt-in (set GBENCH_GCP_AUTH=1). "
                                "Proceeding unauthenticated.")
            self._cached_api_key = key

        headers = {"Content-Type": "application/json"}
        if self._cached_api_key:
            headers["Authorization"] = f"Bearer {self._cached_api_key}"
        return headers

    def _request_json(
        self, req: urllib.request.Request, timeout: int = DEFAULT_TIMEOUT_S
    ) -> Dict[str, Any]:
        """Send a request, retrying transient network failures only.

        Application errors and malformed output are not retried. They are
        deterministic, so a second attempt only delays the report.

        Raises:
            GoldenHarnessError: on any failure to obtain parsed JSON.
        """
        delay = BACKOFF_BASE_S
        last_err: Optional[BaseException] = None

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                last_err = err
                if err.code not in RETRYABLE_STATUS:
                    raise GoldenHarnessError(
                        f"HTTP {err.code} from {req.full_url}: {err.reason}"
                    ) from err
            except json.JSONDecodeError as err:
                raise GoldenHarnessError(
                    f"Endpoint {req.full_url} returned non-JSON: {err}"
                ) from err
            except (urllib.error.URLError, OSError) as err:
                last_err = err

            if attempt < MAX_ATTEMPTS:
                wait = min(delay, BACKOFF_CAP_S)
                logger.warning(
                    f"Attempt {attempt}/{MAX_ATTEMPTS} to {req.full_url} "
                    f"failed ({last_err}); retrying in {wait:.0f}s"
                )
                time.sleep(wait)
                delay *= 2

        raise GoldenHarnessError(
            f"{MAX_ATTEMPTS} attempts to {req.full_url} failed: {last_err}"
        )

    def _resolve_model_id(
        self, endpoint_url: str, model_config: ModelConfig
    ) -> Optional[str]:
        """Decide which model name to put in the request payload.

        Omitting it, or taking whatever the endpoint lists first, lets a
        multi-model endpoint, a router or an unrelated server on the port
        answer from a different checkpoint than the one the report names,
        which would invalidate the whole run. The id is resolved from the
        endpoint's /v1/models listing (utils.endpoint.resolve_served_model):
        --served-model-id (alias --golden-model-id) first, then the model's
        HF id, path, name and short name. The server gbench launched for
        this run (config.local_endpoint) must list it; a remote endpoint
        whose listing cannot be read is sent the configured id, and the
        summary records that.

        Raises:
            GoldenHarnessError: when the endpoint serves no model matching
                this run (a different model, or several and none of them
                this one), or the run's own server cannot be listed.
        """
        key = (endpoint_url, str(getattr(model_config, "name", "") or model_config))
        if key in self._resolved:
            model_id, self._model_id_source = self._resolved[key]
            return model_id

        from ..utils.endpoint import EndpointError, resolve_served_model
        override = (getattr(self.config, "served_model_id", None)
                    or getattr(self.config, "golden_model_id", None))
        local = not getattr(self.config, "remote_endpoint", None)
        candidates = [getattr(model_config, "hf_model_id", None)]
        try:
            candidates.append(model_config.get_model_path(ModelFormat.HF))
        except Exception:                                                  # noqa: BLE001
            pass
        candidates += [getattr(model_config, "name", None),
                       getattr(model_config, "short_name", None)]
        headers = {k: v for k, v in self._auth_headers().items() if k == "Authorization"}
        try:
            served = resolve_served_model(endpoint_url, candidates, override, local=local,
                                          headers=headers)
        except EndpointError as err:
            raise GoldenHarnessError(
                f"{err}. The Golden Set sends every case to the model under test only"
            ) from err
        self._resolved[key] = (served.id, served.source)
        self._served_max_model_len[key] = getattr(served, "max_model_len", None)
        self._model_id_source = served.source
        logger.info(f"Golden Set will request model '{served.id}' ({served.source})")
        return served.id

    def _template_leak_tokens(
        self, model_config: Any, requested_model: Optional[str]
    ) -> Dict[str, Any]:
        """The served model's chat-template tokens, for the cases that forbid them.

        The tokenizer is --tokenizer when given, else the model's id (the
        checkpoint gbench serves, or the one a remote endpoint was named
        for), else the id the endpoint serves it under; it is loaded once per
        run. The template text is the one a server gbench launched was given
        with --chat-template (in --vllm-serve-args), else the tokenizer's. A
        tokenizer that cannot be loaded, or that yields no token, sets
        ``error``: every case that needs the tokens is then a harness error,
        never a pass, because a leak check with nothing to check proves
        nothing. The returned record is what the summary stores as
        ``chat_template_leak_check``.
        """
        name = getattr(self.config, "tokenizer", None)
        source = getattr(self.config, "tokenizer_source", None) or "--tokenizer"
        if not name:
            name, source = getattr(model_config, "hf_model_id", None), "model id"
        if not name:
            name, source = requested_model, "served model id"
        if not name:
            return {
                "tokenizer": None, "tokenizer_source": None, "tokens": [],
                "error": ("the chat-template leak check needs the served model's tokenizer, "
                          "and this run names none: pass --tokenizer <HF repo id or local "
                          "directory of the served model's tokenizer>. This is a harness "
                          "error, not a verdict on the model."),
            }
        if name in self._template_tokens:
            return self._template_tokens[name]

        record: Dict[str, Any] = {"tokenizer": name, "tokenizer_source": source}
        # The trust for the tokenizer's code (--tokenizer-trust-remote-code, else the trust the
        # operator gave the model's server in --vllm-serve-args) and, for a server gbench
        # launched, any template it was told to use instead of the tokenizer's. A remote
        # endpoint's template is unknown, so its tokenizer's is read.
        from ..core.config import tokenizer_trust_remote_code
        serve_args = [str(a) for a in (getattr(self.config, "vllm_serve_args", None) or [])]
        remote = bool(getattr(self.config, "remote_endpoint", None))
        trust, trust_source = tokenizer_trust_remote_code(self.config)
        record["trust_remote_code"] = trust
        record["trust_remote_code_source"] = trust_source
        problem = None
        needs_trust = False
        try:
            template = None if remote else _served_chat_template(serve_args)
            record["chat_template_source"] = ("--chat-template" if template is not None
                                              else "tokenizer")
            tokenizer = _load_tokenizer(name, trust_remote_code=trust)
            self._loaded_tokenizers[name] = tokenizer
            record["tokenizer_class"] = type(tokenizer).__name__
            record.update(chat_template_tokens(tokenizer, template))
            literals = template_literal_delimiters(template, record.get("tokens"))
            if literals:
                # a --chat-template's literal turn markers the tokenizer has no token for
                record["template_literal_delimiters"] = literals
                record["tokens"] = sorted(set(record.get("tokens") or []) | set(literals))
        except Exception as err:                                           # noqa: BLE001
            detail = " ".join(str(err).split())
            needs_trust = "trust_remote_code" in detail and not trust
            if len(detail) > _MAX_ERROR_CHARS:
                detail = detail[:_MAX_ERROR_CHARS] + "..."
            problem = f"could not be loaded or read ({type(err).__name__}: {detail})"
        if problem is None and not record.get("tokens"):
            problem = "has no special token and no added token in its chat template"
        if problem is not None:
            record.setdefault("tokens", [])
            hint = (" If the tokenizer ships its own code (the error names trust_remote_code), "
                    "pass --tokenizer-trust-remote-code." if needs_trust else "")
            record["error"] = (
                f"the chat-template leak check needs the served model's tokenizer, and "
                f"'{name}' ({source}) {problem}. Pass --tokenizer <HF repo id or local "
                "directory of the served model's tokenizer> (transformers must be "
                f"installed).{hint} This is a harness error, not a verdict on the model."
            )
            logger.error(f"Golden Set: {record['error']}")
        else:
            logger.info(
                f"Golden Set chat-template leak check: {len(record['tokens'])} tokens from "
                f"tokenizer '{name}' ({source})"
            )
        self._template_tokens[name] = record
        return record

    def _format_messages(
        self, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Convert task messages into OpenAI chat content parts.

        Fields outside role and content are copied across unchanged. A
        case that replays a tool call needs the assistant turn to keep
        its "tool_calls" and the tool turn to keep the "tool_call_id"
        tying it back, or the endpoint sees an unanswered call.
        """
        formatted = []
        for msg in messages:
            role = msg.get("role", "user")
            raw_content = msg.get("content", "")
            media = msg.get("media", [])

            entry: Dict[str, Any] = {"role": role, "content": raw_content}
            for key in PASSTHROUGH_MESSAGE_KEYS:
                if key in msg:
                    entry[key] = msg[key]

            if not media:
                formatted.append(entry)
                continue

            content_parts: List[Dict[str, Any]] = []
            if isinstance(raw_content, str) and raw_content:
                content_parts.append({"type": "text", "text": raw_content})

            for item in media:
                media_type = item.get("type", "")
                url = item.get("url") or item.get("data") or ""
                mime = item.get(
                    "mime_type",
                    "image/jpeg" if media_type == "image" else "audio/wav",
                )

                is_remote = url.startswith(
                    ("http://", "https://", "data:")
                )
                if url and not is_remote:
                    asset_path = self.dataset_dir / url
                    if not asset_path.exists():
                        raise GoldenHarnessError(
                            f"Golden asset {asset_path} is missing"
                        )
                    try:
                        with open(asset_path, "rb") as af:
                            b64 = base64.b64encode(af.read()).decode("utf-8")
                    except OSError as err:
                        raise GoldenHarnessError(
                            f"Failed to read golden asset {asset_path}: {err}"
                        ) from err
                is_audio = media_type == "audio" or mime.startswith("audio")
                if not is_remote:
                    if is_audio:
                        url = b64
                    else:
                        url = f"data:{mime};base64,{b64}"

                if media_type == "image" or mime.startswith("image"):
                    content_parts.append(
                        {"type": "image_url", "image_url": {"url": url}}
                    )
                elif is_audio:
                    audio_data = url.split(",")[-1] if "," in url else url
                    content_parts.append({
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_data,
                            "format": item.get("format", "wav"),
                        },
                    })

            entry["content"] = content_parts
            formatted.append(entry)
        return formatted

    def _post_raw(
        self,
        url: str,
        body: Dict[str, Any],
        timeout: int = DEFAULT_TIMEOUT_S,
    ) -> Tuple[int, Optional[Any], str]:
        """POST JSON and return ``(status_code, parsed_json, raw_text)``.

        Unlike :meth:`_request_json`, HTTP 4xx/5xx responses are returned as
        data rather than raised as ``GoldenHarnessError``, so contract cases
        that assert bad-input rejection can inspect the exact status code and
        error payload. Only transport-level network errors are retried.
        """
        payload = json.dumps(body).encode("utf-8")
        delay = BACKOFF_BASE_S
        last_err: Optional[BaseException] = None

        for attempt in range(1, MAX_ATTEMPTS + 1):
            req = urllib.request.Request(
                url,
                data=payload,
                headers=self._auth_headers(),
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    try:
                        parsed = json.loads(raw)
                    except json.JSONDecodeError:
                        parsed = None
                    return int(resp.status), parsed, raw
            except urllib.error.HTTPError as err:
                raw = ""
                try:
                    raw = err.read().decode("utf-8", errors="replace")
                except Exception:  # noqa: BLE001
                    raw = str(err.reason or "")
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = None
                return int(err.code), parsed, raw
            except (urllib.error.URLError, OSError) as err:
                last_err = err

            if attempt < MAX_ATTEMPTS:
                wait = min(delay, BACKOFF_CAP_S)
                logger.warning(
                    f"Attempt {attempt}/{MAX_ATTEMPTS} to {url} "
                    f"failed ({last_err}); retrying in {wait:.0f}s"
                )
                time.sleep(wait)
                delay *= 2

        raise GoldenHarnessError(
            f"{MAX_ATTEMPTS} attempts to {url} failed: {last_err}"
        )

    def _query_remote_endpoint(
        self,
        messages: List[Dict[str, Any]],
        endpoint_url: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        sampling: Optional[Dict[str, Any]] = None,
        model_id: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        stop: Optional[Union[str, List[str]]] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ) -> Dict[str, Any]:
        """Query an OpenAI-compatible endpoint and return its message.

        Args:
            messages: Task messages, optionally carrying media parts.
            endpoint_url: Base endpoint URL.
            tools: Optional OpenAI tool schemas to advertise.
            tool_choice: Optional tool_choice directive.
            sampling: Resolved sampling parameters.
            model_id: Model name to request.
            response_format: Optional OpenAI response_format dict.
            stop: Optional stop sequence(s).
            chat_template_kwargs: Optional chat_template_kwargs dict.
            timeout_s: Per-request HTTP timeout in seconds.

        Returns:
            Dict with ``content``, ``tool_calls``, ``served_model``,
            ``finish_reason``, ``usage``, and ``reasoning_content``.

        Raises:
            GoldenHarnessError: if no answer could be obtained. Callers
                must not treat this as the model being wrong.
        """
        target_url = endpoint_url.rstrip("/") + "/chat/completions"
        resolved = dict(DEFAULT_SAMPLING)
        resolved.update(sampling or {})

        body: Dict[str, Any] = {
            "messages": self._format_messages(messages),
            "temperature": resolved["temperature"],
            "max_tokens": resolved["max_tokens"],
        }
        if model_id:
            body["model"] = model_id
        if tools:
            body["tools"] = tools
            body["tool_choice"] = (
                tool_choice if tool_choice is not None else "auto"
            )
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop
        if chat_template_kwargs is not None:
            body["chat_template_kwargs"] = chat_template_kwargs

        req = urllib.request.Request(
            target_url,
            data=json.dumps(body).encode("utf-8"),
            headers=self._auth_headers(),
            method="POST",
        )

        data = self._request_json(req, timeout=timeout_s)
        choices = data.get("choices", [])
        if not choices:
            raise GoldenHarnessError(
                f"{target_url} returned no choices: "
                f"{json.dumps(data)[:200]}"
            )

        choice = choices[0] or {}
        message = choice.get("message", {}) or {}
        raw_tc = message.get("tool_calls") or []
        return {
            "content": message.get("content") or "",
            "tool_calls": _parse_tool_calls(raw_tc),
            "raw_tool_calls": raw_tc if isinstance(raw_tc, list) else [],
            "served_model": data.get("model", ""),
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage"),
            "reasoning_content": (
                message.get("reasoning_content")
                or message.get("reasoning")
                or ""
            ),
        }

    def _query_stream_endpoint(
        self,
        messages: List[Dict[str, Any]],
        endpoint_url: str,
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        sampling: Optional[Dict[str, Any]] = None,
        model_id: Optional[str] = None,
        stream_options: Optional[Dict[str, Any]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        stop: Optional[Union[str, List[str]]] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ) -> Dict[str, Any]:
        """Query ``/chat/completions`` with ``stream=True`` and reassemble SSE."""
        target_url = endpoint_url.rstrip("/") + "/chat/completions"
        resolved = dict(DEFAULT_SAMPLING)
        resolved.update(sampling or {})

        body: Dict[str, Any] = {
            "messages": self._format_messages(messages),
            "temperature": resolved["temperature"],
            "max_tokens": resolved["max_tokens"],
            "stream": True,
        }
        if model_id:
            body["model"] = model_id
        if tools:
            body["tools"] = tools
            body["tool_choice"] = (
                tool_choice if tool_choice is not None else "auto"
            )
        if stream_options is not None:
            body["stream_options"] = stream_options
        if response_format is not None:
            body["response_format"] = response_format
        if stop is not None:
            body["stop"] = stop
        if chat_template_kwargs is not None:
            body["chat_template_kwargs"] = chat_template_kwargs

        delay = BACKOFF_BASE_S
        last_err: Optional[BaseException] = None
        raw_lines: Optional[List[str]] = None

        for attempt in range(1, MAX_ATTEMPTS + 1):
            req = urllib.request.Request(
                target_url,
                data=json.dumps(body).encode("utf-8"),
                headers=self._auth_headers(),
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw_lines = [
                        line.decode("utf-8", errors="replace").strip()
                        for line in resp
                    ]
                break
            except urllib.error.HTTPError as err:
                last_err = err
                if err.code not in RETRYABLE_STATUS:
                    raise GoldenHarnessError(
                        f"HTTP {err.code} from {target_url} (stream): "
                        f"{err.reason}"
                    ) from err
            except (urllib.error.URLError, OSError) as err:
                last_err = err

            if attempt < MAX_ATTEMPTS:
                wait = min(delay, BACKOFF_CAP_S)
                logger.warning(
                    f"Stream attempt {attempt}/{MAX_ATTEMPTS} to {target_url} "
                    f"failed ({last_err}); retrying in {wait:.0f}s"
                )
                time.sleep(wait)
                delay *= 2

        if raw_lines is None:
            raise GoldenHarnessError(
                f"{MAX_ATTEMPTS} stream attempts to {target_url} failed: "
                f"{last_err}"
            )

        saw_done = False
        chunk_count = 0
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tc_acc: Dict[int, Dict[str, Any]] = {}
        tc_first_chunk_id: Dict[int, bool] = {}
        finish_reason: Optional[str] = None
        usage: Optional[Dict[str, Any]] = None
        served_model = ""

        for line in raw_lines:
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError as err:
                raise GoldenHarnessError(
                    f"Malformed SSE JSON chunk from {target_url}: {err}"
                ) from err
            chunk_count += 1
            if chunk.get("model"):
                served_model = str(chunk["model"])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason") is not None:
                    finish_reason = choice.get("finish_reason")
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if rc:
                    reasoning_parts.append(str(rc))
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", 0))
                    if idx not in tc_acc:
                        tc_acc[idx] = {
                            "id": "",
                            "type": tc.get("type", "function"),
                            "function": {"name": "", "arguments": ""},
                        }
                        tc_first_chunk_id[idx] = bool(tc.get("id"))
                    entry = tc_acc[idx]
                    if tc.get("id"):
                        entry["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            entry["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += str(
                                fn["arguments"]
                            )

        ordered_raw_tc = [tc_acc[i] for i in sorted(tc_acc)]
        return {
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "tool_calls": _parse_tool_calls(ordered_raw_tc),
            "raw_tool_calls": ordered_raw_tc,
            "tool_call_first_chunk_ids": tc_first_chunk_id,
            "finish_reason": finish_reason,
            "usage": usage,
            "served_model": served_model,
            "saw_done": saw_done,
            "chunk_count": chunk_count,
        }

    # ------------------------------------------------------------------
    # Serving API Contract Helpers
    # ------------------------------------------------------------------

    def _load_cached_tokenizer(
        self, model_config: Any, requested_model: Optional[str]
    ) -> Tuple[Optional[Any], Optional[str]]:
        """Load and cache the served model's tokenizer, or return (None, err)."""
        name = getattr(self.config, "tokenizer", None)
        if not name:
            name = getattr(model_config, "hf_model_id", None)
        if not name:
            name = requested_model
        if not name:
            return None, "no tokenizer name available"
        if name in self._loaded_tokenizers:
            return self._loaded_tokenizers[name], None
        from ..core.config import tokenizer_trust_remote_code
        trust, _ = tokenizer_trust_remote_code(self.config)
        try:
            tok = _load_tokenizer(name, trust_remote_code=trust)
        except Exception as err:  # noqa: BLE001
            return None, f"{type(err).__name__}: {err}"
        self._loaded_tokenizers[name] = tok
        return tok, None

    @staticmethod
    def _normalize_messages_for_chat_template(
        messages: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Return a non-mutating copy of ``messages`` with JSON-string
        ``tool_calls[].function.arguments`` parsed into dicts.

        OpenAI wire format sends ``function.arguments`` as a JSON-encoded
        string, while HuggingFace chat templates (e.g. Gemma 4) expect a
        mapping when invoked directly via ``tokenizer.apply_chat_template``.
        """
        normalized: List[Dict[str, Any]] = []
        for msg in messages:
            tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else None
            if not isinstance(tool_calls, list):
                normalized.append(msg)
                continue
            new_tcs = []
            changed = False
            for tc in tool_calls:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    fn_obj = tc["function"]
                    raw_args = fn_obj.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args)
                        except (ValueError, TypeError):
                            parsed = None
                        if isinstance(parsed, dict):
                            tc = dict(tc)
                            tc["function"] = {**fn_obj, "arguments": parsed}
                            changed = True
                new_tcs.append(tc)
            if changed:
                msg = {**msg, "tool_calls": new_tcs}
            normalized.append(msg)
        return normalized

    @staticmethod
    def _count_template_tokens(
        tokenizer: Any,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[int]:
        """Count prompt tokens via ``tokenizer.apply_chat_template``."""
        fn = getattr(tokenizer, "apply_chat_template", None)
        if not callable(fn):
            return None
        template_messages = GoldenBenchmarkRunner._normalize_messages_for_chat_template(
            messages
        )
        kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            out = fn(template_messages, **kwargs)
        except TypeError:
            kwargs.pop("tools", None)
            out = fn(template_messages, **kwargs)
        if isinstance(out, dict) and "input_ids" in out:
            out = out["input_ids"]
        elif hasattr(out, "input_ids"):
            out = out.input_ids
        if isinstance(out, (list, tuple)):
            return len(out)
        return None

    def _run_contract_task(
        self,
        task: Dict[str, Any],
        endpoint: str,
        model_config: Any,
        requested_model: Optional[str],
        sampling: Dict[str, Any],
        template_tokens: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Execute a Serving API Contract task and return its task_result."""
        golden = task.get("golden_truth", {})
        match_type = golden.get("match_type", "")
        timeout_s = int(task.get("timeout_s") or DEFAULT_TIMEOUT_S)
        track = (task.get("track") or TRACK_API_CONTRACT).strip().lower()

        def _make_result(
            status: str,
            details: str,
            response_text: str = "",
            tool_calls: Optional[List[Dict[str, Any]]] = None,
            finish_reason: Optional[str] = None,
            usage: Optional[Dict[str, Any]] = None,
            reasoning_content: str = "",
            served_model: str = "",
        ) -> Dict[str, Any]:
            res: Dict[str, Any] = {
                "task_id": task.get("id"),
                "title": task.get("title"),
                "track": track,
                "category": task.get("category") or UNCATEGORIZED,
                "status": status,
                "passed": status == STATUS_PASSED,
                "match_type": match_type,
                "details": details,
                "response_text": response_text,
                "tool_calls": tool_calls or [],
                "finish_reason": finish_reason,
                "usage": usage,
                "reasoning_content": reasoning_content,
                "sampling": sampling,
            }
            if served_model:
                res["_served_model"] = served_model
            if golden.get(FORBID_TEMPLATE_TOKENS):
                res["chat_template_tokens_checked"] = len(
                    template_tokens or []
                )
            return res

        if match_type == "http_status":
            return self._eval_http_status(
                task, golden, endpoint, requested_model, sampling,
                timeout_s, _make_result,
            )
        if match_type == "contract_response_format":
            return self._eval_response_format(
                task, golden, endpoint, requested_model, sampling,
                timeout_s, _make_result,
            )
        if match_type == "contract_stop_and_max_tokens":
            return self._eval_stop_and_max_tokens(
                task, golden, endpoint, requested_model, sampling,
                timeout_s, _make_result,
            )
        if match_type == "contract_stream_tool_call":
            return self._eval_stream_tool_call(
                task, golden, endpoint, requested_model, sampling,
                timeout_s, template_tokens, _make_result,
            )
        if match_type == "contract_stream_usage_text":
            return self._eval_stream_usage_text(
                task, golden, endpoint, model_config, requested_model,
                sampling, timeout_s, _make_result,
            )
        if match_type == "contract_stream_usage_mm":
            return self._eval_stream_usage_mm(
                task, golden, endpoint, model_config, requested_model,
                sampling, timeout_s, _make_result,
            )
        if match_type == "contract_thinking_toggle":
            return self._eval_thinking_toggle(
                task, golden, endpoint, model_config, requested_model,
                sampling, timeout_s, template_tokens, _make_result,
            )
        if match_type == "contract_context_window_34k":
            return self._eval_context_window_34k(
                task, golden, endpoint, model_config, requested_model,
                sampling, timeout_s, _make_result,
            )
        if match_type == "contract_unsupported_modality":
            return self._eval_unsupported_modality(
                task, golden, endpoint, model_config, requested_model,
                sampling, timeout_s, _make_result,
            )
        if match_type == "contract_template_invariants":
            return self._eval_template_invariants(
                task, golden, model_config, requested_model,
                template_tokens, _make_result,
            )
        if match_type == "agentic_loop":
            return self._eval_agentic_loop(
                task, golden, endpoint, model_config, requested_model,
                sampling, timeout_s, template_tokens, _make_result,
            )
        return _make_result(
            STATUS_ERROR,
            f"Unknown contract match_type '{match_type}'",
        )

    def _eval_http_status(
        self, task, golden, endpoint, requested_model, sampling,
        timeout_s, _make_result,
    ) -> Dict[str, Any]:
        target_url = endpoint.rstrip("/") + "/chat/completions"
        expected_statuses = set(golden.get("expected_statuses") or [400, 422])
        require_error_body = bool(golden.get("require_error_body", True))
        probes = task.get("probes")
        if not probes:
            probes = [{
                "name": task.get("id", "probe"),
                "body": task.get("request_body") or {},
            }]

        failures: List[str] = []
        observed: List[str] = []
        for probe in probes:
            pname = probe.get("name", "probe")
            body = dict(probe.get("body") or {})
            if requested_model and "model" not in body:
                body["model"] = requested_model
            if "messages" not in body:
                msgs = task.get("conversation", {}).get("messages", [])
                if msgs:
                    body["messages"] = self._format_messages(msgs)
            status_code, parsed, raw = self._post_raw(
                target_url, body, timeout=timeout_s
            )
            observed.append(f"{pname}:HTTP {status_code}")
            if status_code not in expected_statuses:
                failures.append(
                    f"{pname}: expected HTTP {sorted(expected_statuses)}, "
                    f"got {status_code}"
                )
            elif require_error_body and not (raw or "").strip():
                failures.append(f"{pname}: empty error body on {status_code}")
            elif (
                require_error_body
                and isinstance(parsed, dict)
                and not any(k in parsed for k in ("error", "detail", "message"))
            ):
                failures.append(
                    f"{pname}: error JSON lacks error/detail/message key"
                )

        if failures:
            return _make_result(STATUS_FAILED, "; ".join(failures))
        return _make_result(
            STATUS_PASSED,
            f"All {len(probes)} bad-input probe(s) rejected cleanly "
            f"({', '.join(observed)})",
        )

    def _eval_response_format(
        self, task, golden, endpoint, requested_model, sampling,
        timeout_s, _make_result,
    ) -> Dict[str, Any]:
        probes = task.get("probes") or []
        if not probes:
            return _make_result(
                STATUS_ERROR, "contract_response_format requires 'probes'"
            )
        served = ""
        last_text = ""
        for probe in probes:
            pname = probe.get("name", "probe")
            resp = self._query_remote_endpoint(
                probe.get("messages") or [],
                endpoint,
                sampling=probe.get("sampling") or sampling,
                model_id=requested_model,
                response_format=probe.get("response_format"),
                timeout_s=timeout_s,
            )
            served = resp.get("served_model") or served
            text = (resp.get("content") or "").strip()
            last_text = text
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as err:
                return _make_result(
                    STATUS_FAILED,
                    f"{pname}: response is not valid JSON ({err})",
                    response_text=text,
                    finish_reason=resp.get("finish_reason"),
                    usage=resp.get("usage"),
                    served_model=served,
                )
            if not isinstance(parsed, dict):
                return _make_result(
                    STATUS_FAILED,
                    f"{pname}: expected JSON object, got {type(parsed).__name__}",
                    response_text=text,
                    finish_reason=resp.get("finish_reason"),
                    usage=resp.get("usage"),
                    served_model=served,
                )
            schema = probe.get("validate_schema")
            if isinstance(schema, dict):
                err = _validate_json_schema(parsed, schema)
                if err:
                    return _make_result(
                        STATUS_FAILED,
                        f"{pname}: JSON schema violation: {err}",
                        response_text=text,
                        finish_reason=resp.get("finish_reason"),
                        usage=resp.get("usage"),
                        served_model=served,
                    )
        return _make_result(
            STATUS_PASSED,
            f"All {len(probes)} response_format probe(s) returned valid JSON",
            response_text=last_text,
            served_model=served,
        )

    def _eval_stop_and_max_tokens(
        self, task, golden, endpoint, requested_model, sampling,
        timeout_s, _make_result,
    ) -> Dict[str, Any]:
        stop_probe = task.get("stop_probe") or {}
        len_probe = task.get("max_tokens_probe") or {}
        if not stop_probe or not len_probe:
            return _make_result(
                STATUS_ERROR,
                "contract_stop_and_max_tokens requires 'stop_probe' and "
                "'max_tokens_probe'",
            )

        stop_seqs = stop_probe.get("stop") or ["STOP_HERE"]
        r_stop = self._query_remote_endpoint(
            stop_probe.get("messages") or [],
            endpoint,
            sampling=stop_probe.get("sampling") or sampling,
            model_id=requested_model,
            stop=stop_seqs,
            timeout_s=timeout_s,
        )
        stop_text = r_stop.get("content") or ""
        for seq in (stop_seqs if isinstance(stop_seqs, list) else [stop_seqs]):
            if seq in stop_text:
                return _make_result(
                    STATUS_FAILED,
                    f"stop sequence {seq!r} leaked into visible content",
                    response_text=stop_text,
                    finish_reason=r_stop.get("finish_reason"),
                    usage=r_stop.get("usage"),
                    served_model=r_stop.get("served_model", ""),
                )
        if r_stop.get("finish_reason") != "stop":
            return _make_result(
                STATUS_FAILED,
                f"stop probe finish_reason was {r_stop.get('finish_reason')!r}, "
                "expected 'stop'",
                response_text=stop_text,
                finish_reason=r_stop.get("finish_reason"),
                usage=r_stop.get("usage"),
                served_model=r_stop.get("served_model", ""),
            )

        len_sampling = dict(sampling)
        len_sampling.update(len_probe.get("sampling") or {"max_tokens": 8})
        cap = int(len_sampling["max_tokens"])
        r_len = self._query_remote_endpoint(
            len_probe.get("messages") or [],
            endpoint,
            sampling=len_sampling,
            model_id=requested_model,
            timeout_s=timeout_s,
        )
        if r_len.get("finish_reason") != "length":
            return _make_result(
                STATUS_FAILED,
                f"max_tokens={cap} probe finish_reason was "
                f"{r_len.get('finish_reason')!r}, expected 'length'",
                response_text=r_len.get("content") or "",
                finish_reason=r_len.get("finish_reason"),
                usage=r_len.get("usage"),
                served_model=r_len.get("served_model", ""),
            )
        usage = r_len.get("usage") or {}
        comp_tokens = usage.get("completion_tokens")
        if isinstance(comp_tokens, int) and comp_tokens > cap:
            return _make_result(
                STATUS_FAILED,
                f"completion_tokens={comp_tokens} exceeded max_tokens={cap}",
                response_text=r_len.get("content") or "",
                finish_reason=r_len.get("finish_reason"),
                usage=usage,
                served_model=r_len.get("served_model", ""),
            )
        return _make_result(
            STATUS_PASSED,
            f"stop sequence stripped (finish_reason='stop') and "
            f"max_tokens={cap} enforced (finish_reason='length')",
            response_text=stop_text,
            finish_reason=r_len.get("finish_reason"),
            usage=usage or None,
            served_model=r_len.get("served_model", ""),
        )

    def _eval_stream_tool_call(
        self, task, golden, endpoint, requested_model, sampling,
        timeout_s, template_tokens, _make_result,
    ) -> Dict[str, Any]:
        msgs = task.get("conversation", {}).get("messages", [])
        tools = task.get("tools")
        tool_choice = task.get("tool_choice")

        non_stream = self._query_remote_endpoint(
            msgs,
            endpoint,
            tools=tools,
            tool_choice=tool_choice,
            sampling=sampling,
            model_id=requested_model,
            timeout_s=timeout_s,
        )
        stream = self._query_stream_endpoint(
            msgs,
            endpoint,
            tools=tools,
            tool_choice=tool_choice,
            sampling=sampling,
            model_id=requested_model,
            stream_options={"include_usage": True},
            timeout_s=timeout_s,
        )
        served = stream.get("served_model") or non_stream.get("served_model", "")

        if not stream.get("saw_done"):
            return _make_result(
                STATUS_FAILED,
                "SSE stream did not terminate with 'data: [DONE]'",
                response_text=stream.get("content", ""),
                tool_calls=stream.get("tool_calls"),
                finish_reason=stream.get("finish_reason"),
                usage=stream.get("usage"),
                served_model=served,
            )
        if stream.get("finish_reason") != "tool_calls":
            return _make_result(
                STATUS_FAILED,
                f"Stream finish_reason was {stream.get('finish_reason')!r}, "
                "expected 'tool_calls'",
                response_text=stream.get("content", ""),
                tool_calls=stream.get("tool_calls"),
                finish_reason=stream.get("finish_reason"),
                usage=stream.get("usage"),
                served_model=served,
            )

        status, details = self._match_tool_call(
            golden, stream.get("tool_calls") or []
        )
        if status != STATUS_PASSED:
            return _make_result(
                status,
                f"Stream tool_call mismatch: {details}",
                response_text=stream.get("content", ""),
                tool_calls=stream.get("tool_calls"),
                finish_reason=stream.get("finish_reason"),
                usage=stream.get("usage"),
                served_model=served,
            )

        ns_status, ns_details = self._match_tool_call(
            golden, non_stream.get("tool_calls") or []
        )
        if ns_status != STATUS_PASSED:
            return _make_result(
                ns_status,
                f"Non-stream parity mismatch: {ns_details}",
                response_text=stream.get("content", ""),
                tool_calls=stream.get("tool_calls"),
                finish_reason=stream.get("finish_reason"),
                usage=stream.get("usage"),
                served_model=served,
            )

        first_ids = stream.get("tool_call_first_chunk_ids") or {}
        if not first_ids or not all(first_ids.values()):
            return _make_result(
                STATUS_FAILED,
                f"Streamed tool_call missing id on first chunk: {first_ids}",
                response_text=stream.get("content", ""),
                tool_calls=stream.get("tool_calls"),
                finish_reason=stream.get("finish_reason"),
                usage=stream.get("usage"),
                served_model=served,
            )

        if golden.get(FORBID_TEMPLATE_TOKENS):
            if not template_tokens:
                return _make_result(
                    STATUS_ERROR,
                    "forbid_chat_template_tokens set but no tokens loaded",
                    served_model=served,
                )
            hit_pairs = _find_forbidden_hits(stream, [], template_tokens)
            if hit_pairs:
                hits = [tok for tok, _ in hit_pairs]
                channels = sorted({ch for _, chs in hit_pairs for ch in chs})
                return _make_result(
                    STATUS_FAILED,
                    f"Chat-template tokens leaked in streamed {channels}: {hits}",
                    response_text=stream.get("content", ""),
                    tool_calls=stream.get("tool_calls"),
                    finish_reason=stream.get("finish_reason"),
                    usage=stream.get("usage"),
                    served_model=served,
                )

        return _make_result(
            STATUS_PASSED,
            "Streamed and non-streamed tool_calls matched with valid SSE "
            "framing, chunk-0 ids, and finish_reason='tool_calls'",
            response_text=stream.get("content", ""),
            tool_calls=stream.get("tool_calls"),
            finish_reason=stream.get("finish_reason"),
            usage=stream.get("usage"),
            served_model=served,
        )

    def _eval_stream_usage_text(
        self, task, golden, endpoint, model_config, requested_model,
        sampling, timeout_s, _make_result,
    ) -> Dict[str, Any]:
        tokenizer, err = self._load_cached_tokenizer(
            model_config, requested_model
        )
        if tokenizer is None or not callable(
            getattr(tokenizer, "apply_chat_template", None)
        ):
            return _make_result(
                STATUS_NOT_APPLICABLE,
                "Not applicable: tokenizer with apply_chat_template is "
                f"unavailable ({err or 'missing apply_chat_template'}).",
            )

        probes = task.get("probes") or []
        tolerance = int(golden.get("token_tolerance", 0))
        served = ""
        checked: List[str] = []

        for probe in probes:
            pname = probe.get("name", "probe")
            msgs = probe.get("messages") or []
            tools = probe.get("tools")
            expected = self._count_template_tokens(tokenizer, msgs, tools)
            if expected is None:
                return _make_result(
                    STATUS_NOT_APPLICABLE,
                    f"Not applicable: apply_chat_template did not return "
                    f"token ids for probe '{pname}'.",
                )
            resp = self._query_stream_endpoint(
                msgs,
                endpoint,
                tools=tools,
                sampling=probe.get("sampling") or sampling,
                model_id=requested_model,
                stream_options={"include_usage": True},
                timeout_s=timeout_s,
            )
            served = resp.get("served_model") or served
            usage = resp.get("usage") or {}
            got = usage.get("prompt_tokens")
            if not isinstance(got, int):
                return _make_result(
                    STATUS_FAILED,
                    f"{pname}: stream_options.include_usage returned no "
                    f"integer usage.prompt_tokens (usage={usage!r})",
                    usage=usage or None,
                    served_model=served,
                )
            if abs(got - expected) > tolerance:
                return _make_result(
                    STATUS_FAILED,
                    f"{pname}: prompt_tokens={got}, expected {expected} "
                    f"(tolerance={tolerance})",
                    usage=usage,
                    served_model=served,
                )
            checked.append(f"{pname}:{got}=={expected}")

        return _make_result(
            STATUS_PASSED,
            f"Exact prompt_tokens verified across {len(probes)} probes "
            f"({', '.join(checked)})",
            served_model=served,
        )

    def _eval_stream_usage_mm(
        self, task, golden, endpoint, model_config, requested_model,
        sampling, timeout_s, _make_result,
    ) -> Dict[str, Any]:
        if not getattr(model_config, "supports_multimodal", False):
            return _make_result(
                STATUS_NOT_APPLICABLE,
                "Not applicable: model does not declare vision support "
                "(supports_multimodal=False).",
            )
        mm_msgs = task.get("conversation", {}).get("messages", [])
        text_msgs = [
            {"role": m.get("role", "user"), "content": m.get("content", "")}
            for m in mm_msgs
        ]
        r_text = self._query_stream_endpoint(
            text_msgs,
            endpoint,
            sampling=sampling,
            model_id=requested_model,
            stream_options={"include_usage": True},
            timeout_s=timeout_s,
        )
        r_mm = self._query_stream_endpoint(
            mm_msgs,
            endpoint,
            sampling=sampling,
            model_id=requested_model,
            stream_options={"include_usage": True},
            timeout_s=timeout_s,
        )
        served = r_mm.get("served_model") or r_text.get("served_model", "")
        t_usage = r_text.get("usage") or {}
        m_usage = r_mm.get("usage") or {}
        t_tok = t_usage.get("prompt_tokens")
        m_tok = m_usage.get("prompt_tokens")
        if not isinstance(t_tok, int) or not isinstance(m_tok, int):
            return _make_result(
                STATUS_FAILED,
                f"Missing usage.prompt_tokens (text={t_tok!r}, mm={m_tok!r})",
                usage=m_usage or None,
                served_model=served,
            )
        delta = m_tok - t_tok
        min_delta = int(golden.get("min_image_token_delta", 16))
        if delta < min_delta:
            return _make_result(
                STATUS_FAILED,
                f"Image prompt_tokens delta={delta} (mm={m_tok}, "
                f"text={t_tok}) is below minimum {min_delta}",
                usage=m_usage,
                served_model=served,
            )
        expected_vtok = getattr(model_config, "vision_tokens_per_image", None)
        if isinstance(expected_vtok, int) and expected_vtok > 0:
            max_rel = float(golden.get("vision_token_rel_tolerance", 0.5))
            if abs(delta - expected_vtok) > max(32, int(expected_vtok * max_rel)):
                return _make_result(
                    STATUS_FAILED,
                    f"Image token delta={delta} far from "
                    f"vision_tokens_per_image={expected_vtok}",
                    usage=m_usage,
                    served_model=served,
                )
        return _make_result(
            STATUS_PASSED,
            f"Multimodal stream usage accounted for image tokens "
            f"(mm={m_tok}, text={t_tok}, delta=+{delta})",
            usage=m_usage,
            served_model=served,
        )

    def _eval_thinking_toggle(
        self, task, golden, endpoint, model_config, requested_model,
        sampling, timeout_s, template_tokens, _make_result,
    ) -> Dict[str, Any]:
        tokenizer, err = self._load_cached_tokenizer(
            model_config, requested_model
        )
        if tokenizer is None:
            return _make_result(
                STATUS_NOT_APPLICABLE,
                f"Not applicable: tokenizer unavailable ({err}).",
            )
        serve_args = [
            str(a) for a in (getattr(self.config, "vllm_serve_args", None) or [])
        ]
        remote = bool(getattr(self.config, "remote_endpoint", None))
        tpl = None if remote else _served_chat_template(serve_args)
        tpl_text = "\n".join(
            _chat_template_texts(
                tpl if tpl is not None
                else getattr(tokenizer, "chat_template", None)
            )
        )
        if "enable_thinking" not in tpl_text:
            return _make_result(
                STATUS_NOT_APPLICABLE,
                "Not applicable: chat template has no 'enable_thinking' "
                "switch.",
            )

        msgs = task.get("conversation", {}).get("messages", [])
        r_off = self._query_remote_endpoint(
            msgs,
            endpoint,
            sampling=sampling,
            model_id=requested_model,
            chat_template_kwargs={"enable_thinking": False},
            timeout_s=timeout_s,
        )
        r_on = self._query_remote_endpoint(
            msgs,
            endpoint,
            sampling=sampling,
            model_id=requested_model,
            chat_template_kwargs={"enable_thinking": True},
            timeout_s=timeout_s,
        )
        served = r_on.get("served_model") or r_off.get("served_model", "")

        if (r_off.get("reasoning_content") or "").strip():
            return _make_result(
                STATUS_FAILED,
                "enable_thinking=False still emitted reasoning_content",
                response_text=r_off.get("content", ""),
                reasoning_content=r_off.get("reasoning_content", ""),
                served_model=served,
            )
        if not (r_on.get("reasoning_content") or "").strip():
            return _make_result(
                STATUS_FAILED,
                "enable_thinking=True emitted empty reasoning_content",
                response_text=r_on.get("content", ""),
                served_model=served,
            )

        patterns = golden.get("regex_patterns") or []
        for label, resp in (("thinking=off", r_off), ("thinking=on", r_on)):
            text = resp.get("content") or ""
            for pat in patterns:
                if not re.search(pat, text, re.IGNORECASE):
                    return _make_result(
                        STATUS_FAILED,
                        f"{label}: content {text!r} did not match {pat!r}",
                        response_text=text,
                        reasoning_content=resp.get("reasoning_content", ""),
                        served_model=served,
                    )
            if golden.get(FORBID_TEMPLATE_TOKENS) and template_tokens:
                hit_pairs = _find_forbidden_hits(resp, [], template_tokens)
                if hit_pairs:
                    hits = [tok for tok, _ in hit_pairs]
                    channels = sorted({ch for _, chs in hit_pairs for ch in chs})
                    return _make_result(
                        STATUS_FAILED,
                        f"{label}: leaked template tokens in {channels}: {hits}",
                        response_text=text,
                        reasoning_content=resp.get("reasoning_content", ""),
                        served_model=served,
                    )

        return _make_result(
            STATUS_PASSED,
            "Thinking toggle OFF/ON respected with system prompt and clean "
            "visible answers",
            response_text=r_on.get("content", ""),
            reasoning_content=r_on.get("reasoning_content", ""),
            finish_reason=r_on.get("finish_reason"),
            usage=r_on.get("usage"),
            served_model=served,
        )

    def _eval_context_window_34k(
        self, task, golden, endpoint, model_config, requested_model,
        sampling, timeout_s, _make_result,
    ) -> Dict[str, Any]:
        min_model_ctx = int(golden.get("min_model_context_length", 65536))
        model_ctx = int(getattr(model_config, "max_context_length", 0) or 0)
        if model_ctx < min_model_ctx:
            return _make_result(
                STATUS_NOT_APPLICABLE,
                f"Not applicable: model max_context_length={model_ctx} < "
                f"{min_model_ctx}.",
            )

        key = (
            endpoint,
            str(getattr(model_config, "name", "") or model_config),
        )
        served_max_len = self._served_max_model_len.get(key)
        min_served = int(golden.get("min_served_max_model_len", 36000))
        if isinstance(served_max_len, int) and served_max_len < min_served:
            return _make_result(
                STATUS_FAILED,
                f"Endpoint /v1/models advertises max_model_len={served_max_len}"
                f" < {min_served} (context cap regression)",
            )

        needle = str(golden.get("needle_code") or "NEEDLE-CODE-84729")
        filler = str(
            golden.get("filler_line")
            or (
                "Archive log entry: routine telemetry check completed across "
                "cluster nodes with nominal voltage, thermal stability, and "
                "checksum verification passed."
            )
        )
        repeats = int(golden.get("filler_repeats", 1200))
        half = repeats // 2
        haystack = "\n".join(
            [f"[{i:04d}] {filler}" for i in range(half)]
            + [f"CRITICAL RECORD: The secret verification code is {needle}."]
            + [f"[{i:04d}] {filler}" for i in range(half, repeats)]
        )
        prompt = (
            f"{haystack}\n\n"
            "What is the exact secret verification code from the CRITICAL "
            "RECORD above? Reply with the code only."
        )
        resp = self._query_remote_endpoint(
            [{"role": "user", "content": prompt}],
            endpoint,
            sampling=sampling,
            model_id=requested_model,
            timeout_s=timeout_s,
        )
        text = resp.get("content") or ""
        if needle.lower() not in text.lower():
            return _make_result(
                STATUS_FAILED,
                f"Needle '{needle}' not found in 34K context response",
                response_text=text,
                finish_reason=resp.get("finish_reason"),
                usage=resp.get("usage"),
                served_model=resp.get("served_model", ""),
            )
        usage = resp.get("usage") or {}
        min_prompt_tok = int(golden.get("min_prompt_tokens", 30000))
        ptok = usage.get("prompt_tokens")
        if isinstance(ptok, int) and ptok < min_prompt_tok:
            return _make_result(
                STATUS_FAILED,
                f"usage.prompt_tokens={ptok} < {min_prompt_tok} "
                "(prompt may have been silently truncated)",
                response_text=text,
                finish_reason=resp.get("finish_reason"),
                usage=usage,
                served_model=resp.get("served_model", ""),
            )
        return _make_result(
            STATUS_PASSED,
            f"34K context canary passed (needle recovered; "
            f"prompt_tokens={ptok})",
            response_text=text,
            finish_reason=resp.get("finish_reason"),
            usage=usage or None,
            served_model=resp.get("served_model", ""),
        )

    def _eval_unsupported_modality(
        self, task, golden, endpoint, model_config, requested_model,
        sampling, timeout_s, _make_result,
    ) -> Dict[str, Any]:
        modality = str(golden.get("modality") or "audio").lower()
        if modality == "audio" and getattr(
            model_config, "supports_audio", False
        ):
            return _make_result(
                STATUS_NOT_APPLICABLE,
                "Not applicable: model supports audio, so unsupported-audio "
                "rejection does not apply.",
            )
        if modality == "vision" and getattr(
            model_config, "supports_multimodal", False
        ):
            return _make_result(
                STATUS_NOT_APPLICABLE,
                "Not applicable: model supports vision, so unsupported-vision "
                "rejection does not apply.",
            )
        target_url = endpoint.rstrip("/") + "/chat/completions"
        msgs = task.get("conversation", {}).get("messages", [])
        body: Dict[str, Any] = {
            "messages": self._format_messages(msgs),
            "temperature": sampling["temperature"],
            "max_tokens": sampling["max_tokens"],
        }
        if requested_model:
            body["model"] = requested_model
        expected_statuses = set(
            golden.get("expected_statuses") or [400, 415, 422]
        )
        status_code, _parsed, raw = self._post_raw(
            target_url, body, timeout=timeout_s
        )
        if status_code not in expected_statuses:
            return _make_result(
                STATUS_FAILED,
                f"Unsupported {modality} request returned HTTP {status_code}, "
                f"expected one of {sorted(expected_statuses)}",
                response_text=raw[:200],
            )
        return _make_result(
            STATUS_PASSED,
            f"Unsupported {modality} cleanly rejected with HTTP {status_code}",
        )

    def _eval_template_invariants(
        self,
        task,
        golden,
        model_config,
        requested_model,
        template_tokens,
        _make_result,
    ) -> Dict[str, Any]:
        """Layer 1: Universal static Jinja chat-template invariants."""
        from .template_invariants import run_template_invariants

        tokenizer, err = self._load_cached_tokenizer(
            model_config, requested_model
        )
        if tokenizer is None or not callable(
            getattr(tokenizer, "apply_chat_template", None)
        ):
            return _make_result(
                STATUS_ERROR,
                "Static chat-template invariants require a tokenizer with "
                f"apply_chat_template ({err or 'missing apply_chat_template'}). "
                "This is a harness error, not a verdict on the model.",
            )

        serve_args = [
            str(a) for a in (getattr(self.config, "vllm_serve_args", None) or [])
        ]
        remote = bool(getattr(self.config, "remote_endpoint", None))
        tpl = None if remote else _served_chat_template(serve_args)

        tokens = list(template_tokens or [])
        if not tokens:
            info = chat_template_tokens(tokenizer, tpl)
            tokens = list(info.get("tokens") or [])
            lits = template_literal_delimiters(tpl, tokens)
            if lits:
                tokens = sorted(set(tokens) | set(lits))

        min_lcp = float(golden.get("min_lcp_ratio", 0.85))
        report = run_template_invariants(
            tokenizer,
            tokens,
            chat_template=tpl,
            min_lcp_ratio=min_lcp,
        )
        status = STATUS_PASSED if report["passed"] else STATUS_FAILED
        res = _make_result(status, report["summary"])
        res["template_invariant_checks"] = report["checks"]
        return res

    def _eval_agentic_loop(
        self,
        task,
        golden,
        endpoint,
        model_config,
        requested_model,
        sampling,
        timeout_s,
        template_tokens,
        _make_result,
    ) -> Dict[str, Any]:
        """Layer 3: Closed-loop multi-turn agentic tool rollout evaluator."""
        if golden.get("require_thinking_support"):
            tokenizer, err = self._load_cached_tokenizer(
                model_config, requested_model
            )
            if tokenizer is None:
                return _make_result(
                    STATUS_NOT_APPLICABLE,
                    f"Not applicable: tokenizer unavailable ({err}).",
                )
            serve_args = [
                str(a)
                for a in (getattr(self.config, "vllm_serve_args", None) or [])
            ]
            remote = bool(getattr(self.config, "remote_endpoint", None))
            tpl = None if remote else _served_chat_template(serve_args)
            tpl_text = "\n".join(
                _chat_template_texts(
                    tpl if tpl is not None
                    else getattr(tokenizer, "chat_template", None)
                )
            )
            if "enable_thinking" not in tpl_text:
                return _make_result(
                    STATUS_NOT_APPLICABLE,
                    "Not applicable: chat template has no 'enable_thinking' "
                    "switch.",
                )

        if golden.get(FORBID_TEMPLATE_TOKENS) and not template_tokens:
            return _make_result(
                STATUS_ERROR,
                f"Case '{task.get('id')}' forbids chat-template tokens, but "
                "none were derived from its tokenizer.",
            )

        messages: List[Dict[str, Any]] = [
            dict(m) for m in (task.get("conversation", {}).get("messages") or [])
        ]
        tools = task.get("tools") or []
        tool_choice = task.get("tool_choice", "auto")
        use_stream = bool(task.get("stream", False))
        chat_template_kwargs = task.get("chat_template_kwargs")
        mock_tools = task.get("mock_tools") or {}
        followup_user_turn = task.get("followup_user_turn")
        max_turns = int(golden.get("max_turns", 8))
        min_tool_calls = int(golden.get("min_tool_calls", 2))
        require_monotonic = bool(golden.get("require_prompt_monotonicity", True))
        require_thinking = bool(golden.get("require_thinking", False))
        expected_outputs = list(golden.get("expected_outputs") or [])
        expected_not_contains = list(golden.get("expected_not_contains") or [])
        forbid_tpl = bool(golden.get(FORBID_TEMPLATE_TOKENS))

        required_params: Dict[str, List[str]] = {}
        for tool in tools:
            if isinstance(tool, dict) and isinstance(tool.get("function"), dict):
                fn = tool["function"]
                params = fn.get("parameters") or {}
                required_params[str(fn.get("name", ""))] = list(
                    params.get("required") or []
                )

        seen_calls: set = set()
        total_tool_calls = 0
        prompt_tokens_history: List[int] = []
        saw_reasoning = False
        followup_injected = False
        just_injected_followup = False
        served = ""
        turn_trace: List[Dict[str, Any]] = []
        last_resp: Dict[str, Any] = {}

        def _finish(
            status: str, details: str, resp: Optional[Dict[str, Any]] = None
        ) -> Dict[str, Any]:
            r = resp or last_resp
            res = _make_result(
                status,
                details,
                response_text=r.get("content", ""),
                tool_calls=r.get("tool_calls"),
                finish_reason=r.get("finish_reason"),
                usage=r.get("usage"),
                reasoning_content=r.get("reasoning_content", ""),
                served_model=served,
            )
            res["agentic_trace"] = turn_trace
            return res

        for turn_idx in range(1, max_turns + 1):
            if use_stream:
                resp = self._query_stream_endpoint(
                    messages,
                    endpoint,
                    tools=tools,
                    tool_choice=tool_choice,
                    sampling=sampling,
                    model_id=requested_model,
                    stream_options={"include_usage": True},
                    chat_template_kwargs=chat_template_kwargs,
                    timeout_s=timeout_s,
                )
            else:
                resp = self._query_remote_endpoint(
                    messages,
                    endpoint,
                    tools=tools,
                    tool_choice=tool_choice,
                    sampling=sampling,
                    model_id=requested_model,
                    chat_template_kwargs=chat_template_kwargs,
                    timeout_s=timeout_s,
                )

            last_resp = resp
            served = resp.get("served_model") or served
            content = resp.get("content") or ""
            reasoning = resp.get("reasoning_content") or ""
            tool_calls = resp.get("tool_calls") or []
            raw_tool_calls = resp.get("raw_tool_calls") or []
            finish_reason = resp.get("finish_reason")
            usage = resp.get("usage") or {}
            ptok = usage.get("prompt_tokens")

            if reasoning.strip():
                saw_reasoning = True

            turn_trace.append({
                "turn": turn_idx,
                "finish_reason": finish_reason,
                "tool_calls_count": len(tool_calls),
                "prompt_tokens": ptok,
                "has_reasoning": bool(reasoning.strip()),
            })

            # Invariant 1: All-channel leak scan every turn
            tpl_toks = list(template_tokens or []) if forbid_tpl else []
            hit_pairs = _find_forbidden_hits(
                resp, expected_not_contains, tpl_toks
            )
            if hit_pairs:
                hits = [tok for tok, _ in hit_pairs]
                channels = sorted({ch for _, chs in hit_pairs for ch in chs})
                return _finish(
                    STATUS_FAILED,
                    f"Turn {turn_idx}: forbidden/template tokens leaked in "
                    f"{channels}: {hits}",
                    resp,
                )

            # Invariant 2: SSE framing integrity when streaming
            if use_stream:
                if not resp.get("saw_done"):
                    return _finish(
                        STATUS_FAILED,
                        f"Turn {turn_idx}: SSE stream did not terminate with "
                        "'data: [DONE]'",
                        resp,
                    )
                if tool_calls:
                    first_ids = resp.get("tool_call_first_chunk_ids") or {}
                    if not first_ids or not all(first_ids.values()):
                        return _finish(
                            STATUS_FAILED,
                            f"Turn {turn_idx}: streamed tool_call missing id "
                            f"on first chunk: {first_ids}",
                            resp,
                        )

            # Invariant 3: Prompt-token monotonicity
            # When thinking is active, advancing last_user_idx via
            # followup_user_turn legally strips prior-turn reasoning_content
            # (Gemma 4 / Qwen 3 / DeepSeek R1), so on that boundary turn
            # prompt_tokens only needs to exceed Turn 1's baseline; within
            # each phase (and for non-thinking runs), strict monotonicity holds.
            if isinstance(ptok, int):
                if require_monotonic and prompt_tokens_history:
                    thinking_boundary = (
                        just_injected_followup
                        and (saw_reasoning or require_thinking)
                    )
                    floor = (
                        prompt_tokens_history[0]
                        if thinking_boundary
                        else prompt_tokens_history[-1]
                    )
                    if ptok <= floor:
                        return _finish(
                            STATUS_FAILED,
                            f"Turn {turn_idx}: prompt_tokens did not increase "
                            f"monotonically ({ptok} <= {floor})",
                            resp,
                        )
                prompt_tokens_history.append(ptok)
            just_injected_followup = False

            if tool_calls:
                if use_stream and finish_reason not in (None, "tool_calls"):
                    return _finish(
                        STATUS_FAILED,
                        f"Turn {turn_idx}: streamed tool turn finish_reason "
                        f"was {finish_reason!r}, expected 'tool_calls'",
                        resp,
                    )

                # Invariant 4: Zero argument collapse & valid JSON args
                for tc in tool_calls:
                    tname = tc.get("name", "")
                    targs = tc.get("arguments") or {}
                    if "__unparsed__" in targs:
                        return _finish(
                            STATUS_FAILED,
                            f"Turn {turn_idx}: unparseable arguments for tool "
                            f"'{tname}': {targs['__unparsed__']!r}",
                            resp,
                        )
                    if required_params.get(tname) and not targs:
                        return _finish(
                            STATUS_FAILED,
                            f"Turn {turn_idx}: argument collapse — tool "
                            f"'{tname}' called with empty {{}} despite "
                            f"required params {required_params[tname]}",
                            resp,
                        )

                # Invariant 5: Anti-loop guard (duplicate call detection)
                for tc in tool_calls:
                    sig = (
                        tc.get("name", ""),
                        json.dumps(tc.get("arguments") or {}, sort_keys=True),
                    )
                    if sig in seen_calls:
                        return _finish(
                            STATUS_FAILED,
                            f"Turn {turn_idx}: infinite-loop detected — "
                            f"duplicate tool call {sig[0]}({sig[1]})",
                            resp,
                        )
                    seen_calls.add(sig)

                # Invariant 6: Verbatim server round-trip
                wire_tool_calls = raw_tool_calls or [
                    {
                        "id": f"call_t{turn_idx}_{idx}",
                        "type": "function",
                        "function": {
                            "name": tc.get("name", ""),
                            "arguments": json.dumps(tc.get("arguments") or {}),
                        },
                    }
                    for idx, tc in enumerate(tool_calls)
                ]
                asst_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": wire_tool_calls,
                }
                if reasoning:
                    asst_msg["reasoning_content"] = reasoning
                messages.append(asst_msg)

                for idx, tc in enumerate(tool_calls):
                    call_id = (
                        str(wire_tool_calls[idx].get("id") or "")
                        if idx < len(wire_tool_calls)
                        and isinstance(wire_tool_calls[idx], dict)
                        else ""
                    ) or f"call_t{turn_idx}_{idx}"
                    mock_res = _resolve_mock_tool(
                        tc.get("name", ""),
                        tc.get("arguments") or {},
                        mock_tools,
                    )
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tc.get("name", ""),
                        "content": json.dumps(mock_res),
                    })
                    total_tool_calls += 1
                continue

            # Text turn (no tool_calls)
            if followup_user_turn and not followup_injected:
                asst_msg = {"role": "assistant", "content": content}
                if reasoning:
                    asst_msg["reasoning_content"] = reasoning
                messages.append(asst_msg)
                messages.append(dict(followup_user_turn))
                followup_injected = True
                just_injected_followup = True
                continue

            # Final termination checks
            if finish_reason is not None and finish_reason != "stop":
                return _finish(
                    STATUS_FAILED,
                    f"Turn {turn_idx}: final finish_reason was "
                    f"{finish_reason!r}, expected 'stop'",
                    resp,
                )
            if total_tool_calls < min_tool_calls:
                return _finish(
                    STATUS_FAILED,
                    f"Agentic loop executed {total_tool_calls} tool call(s), "
                    f"expected at least {min_tool_calls}",
                    resp,
                )
            if require_thinking and not saw_reasoning:
                return _finish(
                    STATUS_FAILED,
                    "enable_thinking=True agentic loop emitted no "
                    "reasoning_content on any turn",
                    resp,
                )
            lowered = content.lower()
            missing = [
                tok for tok in expected_outputs if tok.lower() not in lowered
            ]
            if missing:
                return _finish(
                    STATUS_FAILED,
                    f"Final answer missing expected opaque tokens: {missing}",
                    resp,
                )

            return _finish(
                STATUS_PASSED,
                f"Agentic loop passed in {turn_idx} turn(s) "
                f"({total_tool_calls} tool calls, "
                f"prompt_tokens={prompt_tokens_history})",
                resp,
            )

        return _finish(
            STATUS_FAILED,
            f"Agentic loop exceeded max_turns={max_turns} without clean "
            "termination",
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _error_summary(
        self, model_name: str, message: str
    ) -> Dict[str, Any]:
        """Build a summary for a run that never got off the ground."""
        logger.error(message)
        return {
            "model": model_name,
            "status": STATUS_ERROR,
            "total_tasks": 0,
            "passed_cases": 0,
            "failed_cases": 0,
            "error_cases": 1,
            "accuracy_percent": None,
            "harness_errors": [message],
            "task_results": [],
        }

    @staticmethod
    def _unsupported_modality(
        task: Dict[str, Any], model_config: Any
    ) -> Optional[str]:
        """Return a modality the task requires but the model does not have, else
        None. Capability comes from the model config (``supports_audio`` /
        ``supports_multimodal``, derived from the checkpoint's audio_config /
        vision_config), NOT from the server, so a genuine architectural absence
        (e.g. gemma-4-26B has no audio tower) is marked not-applicable while a
        model that CAN do the modality but whose server is misconfigured still
        errors. Text-only cases require nothing and are always applicable."""
        if (task.get("golden_truth") or {}).get("match_type") == (
            "contract_unsupported_modality"
        ):
            return None
        required = set()
        for msg in task.get("conversation", {}).get("messages", []):
            for item in (msg.get("media") or []):
                mtype = (item.get("type") or "").lower()
                mime = (item.get("mime_type") or "").lower()
                if mtype == "audio" or mime.startswith("audio"):
                    required.add("audio")
                elif (mtype in ("image", "video")
                      or mime.startswith(("image", "video"))):
                    required.add("vision")
        if "audio" in required and not getattr(
            model_config, "supports_audio", False
        ):
            return "audio"
        if "vision" in required and not getattr(
            model_config, "supports_multimodal", False
        ):
            return "vision"
        return None

    def run(
        self,
        model_config: ModelConfig,
        tasks: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Execute Golden Set benchmarks for a model.

        Args:
            model_config: Model configuration
            tasks: Optional pre-loaded task list

        Returns:
            Summary dictionary. ``status`` is ``passed``, ``failed`` or
            ``error``. ``accuracy_percent`` is None whenever any case
            errored, because a partial run has no meaningful score.
            ``chat_template_leak_check`` records the tokenizer and the
            chat-template tokens the leak-checking cases forbade (None when
            no selected case needed them).
        """
        effective_track = (
            getattr(self.config, "golden_track", "all") or "all"
        ).strip().lower()
        if tasks is None:
            tasks = self.load_tasks(
                self.config.selected_golden_tasks, track=effective_track
            )

        model_name = getattr(model_config, "name", "") or getattr(
            model_config, "short_name", str(model_config)
        )

        if not tasks:
            return self._error_summary(
                model_name,
                f"No Golden Set tasks loaded from {self.dataset_dir}. The "
                "dataset is missing or --golden-tasks matched nothing. "
                "This is a harness error, not a score of zero.",
            )

        # The run's own endpoint: --remote-endpoint (normalized to end in /v1), else the
        # server the CLI launched for this model (config.local_endpoint). Never a default
        # port, where whatever happens to listen would answer.
        endpoint = (normalize_endpoint(getattr(self.config, "remote_endpoint", None))
                    or getattr(self.config, "local_endpoint", None))
        if not endpoint:
            return self._error_summary(
                model_name,
                "The Golden Set has no endpoint to query: pass --remote-endpoint, or run it "
                "through the gbench CLI, which launches the model's server (--num-gpus) and "
                "hands it to the Golden Set. This is a harness error, not a score.")
        try:
            requested_model = self._resolve_model_id(endpoint, model_config)
        except GoldenHarnessError as err:
            return self._error_summary(model_name, str(err))

        logger.info(
            f"Running Golden Set evaluation for {model_name} "
            f"({len(tasks)} tasks) against {endpoint}"
        )

        results: List[Dict[str, Any]] = []
        harness_errors: List[str] = []
        counts = {
            STATUS_PASSED: 0,
            STATUS_FAILED: 0,
            STATUS_ERROR: 0,
            STATUS_NOT_APPLICABLE: 0,
        }
        served_models = set()
        # The served model's chat-template tokens and where they came from,
        # recorded when a case needed them (None when none did).
        leak_check: Optional[Dict[str, Any]] = None

        for task in tasks:
            task_id = task.get("id")
            track = (task.get("track") or DEFAULT_TRACK).strip().lower()
            match_type = (task.get("golden_truth") or {}).get("match_type", "")
            sampling = dict(DEFAULT_SAMPLING)
            sampling.update(task.get("sampling", {}) or {})
            timeout_s = int(task.get("timeout_s") or DEFAULT_TIMEOUT_S)

            # Capability gate: a case whose required modality the model lacks is
            # not applicable to this model. Excluded from the gate (not scored,
            # not counted in the denominator) so the model is judged only on the
            # modalities it has. Verified from the model config, never the server.
            unsupported = self._unsupported_modality(task, model_config)
            if unsupported:
                counts[STATUS_NOT_APPLICABLE] += 1
                results.append({
                    "task_id": task_id,
                    "title": task.get("title"),
                    "track": track,
                    "category": task.get("category") or UNCATEGORIZED,
                    "status": STATUS_NOT_APPLICABLE,
                    "passed": False,
                    "match_type": match_type,
                    "details": (
                        f"Not applicable: model '{model_name}' has no "
                        f"{unsupported} modality (its config declares no "
                        f"{unsupported} tower), so this "
                        f"{task.get('category') or 'case'} invariant cannot be "
                        f"evaluated. Excluded from the gate, not counted as a "
                        f"pass or a failure."
                    ),
                    "response_text": "",
                    "tool_calls": [],
                    "sampling": sampling,
                })
                logger.info(
                    f"Golden case '{task_id}' N/A for {model_name}: no "
                    f"{unsupported} modality; excluded from the gate."
                )
                continue

            # A case that forbids the served model's chat-template tokens
            # needs them before it is sent. Without them its leak check
            # cannot run, so it is a harness error and the endpoint is not
            # asked.
            harness_error: Optional[str] = None
            template_tokens: Optional[List[str]] = None
            if (task.get("golden_truth") or {}).get(FORBID_TEMPLATE_TOKENS):
                leak_check = self._template_leak_tokens(model_config, requested_model)
                template_tokens = leak_check.get("tokens") or []
                harness_error = leak_check.get("error")

            if harness_error is None and match_type in CONTRACT_MATCH_TYPES:
                try:
                    eval_res = self._run_contract_task(
                        task,
                        endpoint,
                        model_config,
                        requested_model,
                        sampling,
                        template_tokens=template_tokens,
                    )
                except GoldenHarnessError as err:
                    harness_error = str(err)
                else:
                    served_m = eval_res.pop("_served_model", "")
                    if served_m:
                        served_models.add(served_m)
                    if eval_res["status"] == STATUS_ERROR:
                        harness_errors.append(
                            f"{task_id}: {eval_res['details']}"
                        )
                    counts[eval_res["status"]] += 1
                    results.append(eval_res)
                    continue

            if harness_error is None:
                try:
                    response = self._query_remote_endpoint(
                        task.get("conversation", {}).get("messages", []),
                        endpoint,
                        tools=task.get("tools"),
                        tool_choice=task.get("tool_choice"),
                        sampling=sampling,
                        model_id=requested_model,
                        response_format=task.get("response_format"),
                        stop=task.get("stop"),
                        chat_template_kwargs=task.get("chat_template_kwargs"),
                        timeout_s=timeout_s,
                    )
                except GoldenHarnessError as err:
                    harness_error = str(err)
            if harness_error is not None:
                harness_errors.append(f"{task_id}: {harness_error}")
                counts[STATUS_ERROR] += 1
                results.append({
                    "task_id": task_id,
                    "title": task.get("title"),
                    "track": track,
                    "category": task.get("category") or UNCATEGORIZED,
                    "status": STATUS_ERROR,
                    "passed": False,
                    "match_type": match_type,
                    "details": harness_error,
                    "response_text": "",
                    "tool_calls": [],
                    "sampling": sampling,
                })
                continue

            if response.get("served_model"):
                served_models.add(response["served_model"])

            eval_res = self.evaluate_task_response(
                task, response, template_tokens=template_tokens
            )
            eval_res["sampling"] = sampling
            eval_res["finish_reason"] = response.get("finish_reason")
            eval_res["usage"] = response.get("usage")
            eval_res["reasoning_content"] = response.get(
                "reasoning_content", ""
            )
            if (
                eval_res["status"] == STATUS_FAILED
                and not eval_res["response_text"]
                and eval_res["finish_reason"] == "length"
                and eval_res["reasoning_content"]
            ):
                eval_res["details"] += (
                    " [diagnostic: reasoning exhausted max_tokens before "
                    "emitting visible content]"
                )
            if eval_res["status"] == STATUS_ERROR:
                harness_errors.append(f"{task_id}: {eval_res['details']}")
            counts[eval_res["status"]] += 1
            results.append(eval_res)

        if requested_model and served_models - {requested_model}:
            logger.warning(
                f"Requested model '{requested_model}' but the endpoint "
                f"reported serving {sorted(served_models)}"
            )

        errors = counts[STATUS_ERROR]
        failed = counts[STATUS_FAILED]
        passed = counts[STATUS_PASSED]
        not_applicable = counts[STATUS_NOT_APPLICABLE]
        # Denominator = cases actually applicable to this model's modalities.
        status, accuracy, applicable = _verdict(counts, len(tasks))

        # Counters are named *_cases rather than passed/failed because the
        # CLI splits results on a truthy top-level "failed" key, and an
        # integer count there would hide a partly-failing golden run.
        summary = {
            "model": model_name,
            "requested_model": requested_model,
            "served_model_id": requested_model,
            "served_model_id_source": self._model_id_source,
            "served_models": sorted(served_models),
            "endpoint": endpoint,
            "scoring_version": SCORING_VERSION,
            "golden_track": effective_track,
            "status": status,
            "total_tasks": len(tasks),
            "applicable_tasks": applicable,
            "passed_cases": passed,
            "failed_cases": failed,
            "error_cases": errors,
            "not_applicable_cases": not_applicable,
            "accuracy_percent": accuracy,
            "by_track": _group_breakdown(results, "track"),
            "by_category": _group_breakdown(results, "category"),
            "twin_diagnostics": _compute_twin_diagnostics(results),
            "harness_errors": harness_errors,
            "chat_template_leak_check": leak_check,
            "task_results": results,
        }

        if errors:
            logger.error(
                f"Golden Set ERRORED for {model_name}: {errors} of "
                f"{len(tasks)} cases never produced an answer. No score is "
                "reported."
            )
        else:
            verdict = "PASS" if status == STATUS_PASSED else "FAIL"
            na_note = (
                f" ({not_applicable} not applicable to this model's modalities)"
                if not_applicable else ""
            )
            logger.info(
                f"Golden Set {verdict} for {model_name}: "
                f"{passed}/{applicable} applicable cases passed{na_note}"
            )
        return summary
