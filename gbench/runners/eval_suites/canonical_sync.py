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

"""Canonical-sync provenance registry.

One source of truth for when each eval was last reconciled against its upstream benchmark, and
against what exact version. The dispatcher stamps `canonical_sync` onto every eval result, and
`gbench --eval-provenance` prints the table.

Each entry records:
  synced    the reconcile date (YYYY-MM-DD); a second verdict-relevant reconcile on the same
            day appends a serial (2026-09-28.2, then .3), so the anchor still moves
  upstream  the upstream project or package (repo, PyPI name, or "roadmap"/"internal")
  revision  the pinned commit, tag, or version reconciled against (optional)
  dataset   the dataset id and revision the loader reads (optional)
  checksum  a content fingerprint that backs `synced` with a VERIFIABLE hash rather than a
            self-attested date: the sha256 of the pinned dataset snapshot or file, its git
            blob id ("git-blob:<sha1>"), or the upstream tree/commit sha (optional).
            `gbench --eval-provenance` reports an entry as "version-pinned" when it carries
            a `revision` or `checksum`, else "date-only".
  method    how it was reconciled (for example "delegated to pinned harness", "metric reconciled
            via trace-walk", "CLI flags verified against the wheel")

A suite with no entry is reported as status "unverified": it has not yet been formally reconciled,
so `gbench --eval-provenance` doubles as the remaining reconcile worklist. Add entries as suites are
reconciled; do not invent a date or a commit that was not actually checked.

Structured fields. `revision` starts with a pin: a 40- or 64-hex commit or digest, a release
version (1.2.0), or package==version; several pins are separated by ", ". `checksum` starts with
sha256:<64 hex>, git-blob:<40 hex> or git-tree:<40 hex>. Text after the leading pin is a
qualifier. entry_pinned() is the predicate `gbench --eval-provenance` and the tests share.

The code-fingerprint gate. Each suite, and each module several suites share (SHARED_SYNC), has
a recorded code fingerprint (CODE_FP, generated below): the sha256 of its docstring-stripped
source AST, the eval_suites modules only it imports, the vendored data it reads and its Docker
build files. tests/test_canonical_sync.py fails when a fingerprint no longer matches the code, and
names what to do: re-reconcile the change against upstream; when it can change a verdict, bump
the entry's `synced` (and `revision` / `checksum` / `dataset` when the pin moved); then refresh
the fingerprints with

    python gbench/runners/eval_suites/canonical_sync.py --refresh-code-fp

A change that cannot alter any verdict (a refactor) keeps the entry as it is and is declared in
VERDICT_PRESERVING with the new fingerprint and the reason. `--check-bump --base <git ref>` is the
review gate: a fingerprint that moved since <ref> must come with a moved anchor (synced, revision,
checksum, dataset) or that declaration.

The refresh applies the same rule against the last refresh, so it cannot be used to turn the
freshness test green over an undecided change. Next to each fingerprint it records a digest of
the entry's anchors at that moment (FP_ANCHORS, generated below); `--refresh-code-fp` refuses, and
writes nothing, while a recorded fingerprint moved and neither the entry's anchors moved since it
was recorded nor VERDICT_PRESERVING declares exactly the new fingerprint (refresh_violations).

The evals scaffold_id folds in each selected suite's anchors and the anchors of every suite and
shared module it imports (scoring_signal), never the fingerprint itself: the id stays declared
(a human decides a verdict can change and bumps `synced`), and the gate makes sure the decision
is made. Stdlib only: the gate runs this file directly, with nothing installed.
"""

import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

_MANIFEST_DIR_NAME = "canonical_sync_manifests"
_MANIFEST_DIR = Path(__file__).resolve().parent / _MANIFEST_DIR_NAME


def _parse_manifest_object(raw: str, label: str) -> Dict[str, str]:
    """Parse one suite manifest JSON object, rejecting duplicate keys and non-string values."""
    def _no_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"{label}: duplicate key {k!r}")
            out[k] = v
        return out

    data = json.loads(raw, object_pairs_hook=_no_dups)
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in data.items()
    ):
        raise ValueError(f"{label}: expected JSON object mapping strings to strings")
    return data


def _load_canonical_sync_dir(manifest_dir: Path) -> Dict[str, Dict[str, str]]:
    """Load per-suite provenance manifests from `manifest_dir` (one `<suite>.json` per suite)."""
    if not manifest_dir.is_dir():
        raise FileNotFoundError(f"canonical_sync manifest directory missing: {manifest_dir}")
    entries: Dict[str, Dict[str, str]] = {}
    for path in sorted(manifest_dir.glob("*.json")):
        if path.name.startswith(".") or ".bak" in path.name:
            continue
        entries[path.stem] = _parse_manifest_object(path.read_text(encoding="utf-8"), path.name)
    return entries


# Per-suite provenance records live in canonical_sync_manifests/<suite>.json (one file per suite)
# and are re-exported here as CANONICAL_SYNC. _PRELOADED_CANONICAL_SYNC is injected by
# _load_version() when inspecting a historical git ref.
CANONICAL_SYNC: Dict[str, Dict[str, Any]] = (
    globals()["_PRELOADED_CANONICAL_SYNC"]
    if "_PRELOADED_CANONICAL_SYNC" in globals()
    else _load_canonical_sync_dir(_MANIFEST_DIR)
)


def canonical_sync_for(eval_name: str) -> Dict[str, Any]:
    """Provenance record for a suite, or an honest 'unverified' marker if it has no entry yet.

    A reconciled record carries the suite's recorded code fingerprint as `code_fp` (CODE_FP), so a
    result names the code state its registry entry describes."""
    entry = CANONICAL_SYNC.get(eval_name)
    if entry is None:
        return {"status": "unverified",
                "note": "not yet formally reconciled against upstream (see canonical_sync.py)"}
    out = {"status": "reconciled", **entry}
    if CODE_FP.get(eval_name):
        out["code_fp"] = CODE_FP[eval_name]
    return out


# --------------------------------------------------------------------------- #
# Structured fields
# --------------------------------------------------------------------------- #
#: The fields that anchor an entry to what was reconciled. They are what the evals scaffold_id
#: folds in (scoring_signal) and what the review gate requires to move with a fingerprint; the
#: prose fields (upstream, method, note) are not, so a documentation edit breaks no series.
ANCHOR_FIELDS: Tuple[str, ...] = ("synced", "revision", "checksum", "dataset")

#: `synced`: the reconcile date, with a same-day serial when an entry is re-reconciled on the
#: day of its last bump (a date alone could not move, and neither could the scaffold_id).
SYNCED_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:\.[1-9]\d*)?$")

#: One pin: a 40- or 64-hex commit or digest (optionally sha256:), a release version (1.2.0,
#: v2.4.6, 2026.3.23) or package==version.
PIN_TOKEN_RE = re.compile(
    r"^(?:sha256:)?(?:[0-9a-f]{40}|[0-9a-f]{64}|v?\d+(?:\.\d+)+[0-9A-Za-z.+-]*"
    r"|[A-Za-z0-9_.-]+==\d[0-9A-Za-z.+-]*)$")
#: A content checksum: sha256 of the bytes, or the git blob / tree id.
CHECKSUM_RE = re.compile(r"^(?:sha256:[0-9a-f]{64}|git-blob:[0-9a-f]{40}|git-tree:[0-9a-f]{40})$")

#: Entries that cannot carry a pin, and why. Every other entry must be entry_pinned().
DATE_ONLY_EXEMPT: Dict[str, str] = {
    "custom_jsonl": ("the operator's own file: the evals scaffold pins its sha256 "
                     "(dataset_snapshot.custom_jsonl_sha256) instead"),
}


def _leading_token(text: Any) -> str:
    """The first whitespace-separated token of a field, trailing ',' / ';' removed."""
    parts = str(text or "").strip().split()
    return parts[0].rstrip(",;") if parts else ""


def entry_pinned(entry: Dict[str, Any]) -> bool:
    """Whether an entry is version-pinned: its `checksum` starts with a CHECKSUM_RE checksum, or
    its `revision` starts with a PIN_TOKEN_RE pin. Anything else (prose, a date) is date-only."""
    if CHECKSUM_RE.match(_leading_token(entry.get("checksum"))):
        return True
    return bool(PIN_TOKEN_RE.match(_leading_token(entry.get("revision"))))


#: A "<package> <version>" part of a revision (mini-swe-agent 2.4.2).
PACKAGE_VERSION_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]* v?\d+(?:\.\d+)+[0-9A-Za-z.+-]*$")


def malformed_anchor_fields(entry: Dict[str, Any]) -> List[str]:
    """The structured fields of an entry that do not lead with their pin: a `revision` whose
    ", "-separated parts (before any parenthesized qualifier) do not each lead with a
    PIN_TOKEN_RE pin or read "<package> <version>", or a `checksum` whose leading token is not a
    CHECKSUM_RE checksum."""
    bad: List[str] = []
    revision = entry.get("revision")
    if revision:
        head = str(revision).split(" (", 1)[0]
        if not all(PIN_TOKEN_RE.match(_leading_token(part)) or PACKAGE_VERSION_RE.match(part.strip())
                   for part in head.split(", ")):
            bad.append("revision")
    checksum = entry.get("checksum")
    if checksum and not CHECKSUM_RE.match(_leading_token(checksum)):
        bad.append("checksum")
    return bad


def anchors(entry: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """The ANCHOR_FIELDS an entry sets, as {field: value}."""
    return {f: str(entry[f]) for f in ANCHOR_FIELDS if entry and entry.get(f)}


# --------------------------------------------------------------------------- #
# Shared modules
# --------------------------------------------------------------------------- #
#: The eval_suites modules several suites import, each with its own entry: an edit to one is one
#: decision here rather than one per importing suite, and every suite that imports it (directly or
#: through another module) folds this entry's anchors into its scaffold signal (scoring_signal).
#: `synced` is the date the module's current verdict-relevant behaviour was declared; bump it when
#: an edit can change a verdict of any suite that imports it.
SHARED_SYNC: Dict[str, Dict[str, str]] = {
    "audio_common": {"synced": "2026-12-30",
                     "method": ("shared audio encoding (16 kHz mono 16-bit PCM WAV input_audio "
                                "parts via Audio(decode=False), resampled with scipy's polyphase "
                                "low-pass filter, whole clips unless "
                                "GBENCH_AUDIO_MAX_DURATION_S caps them), 0.1 s silent WAV capability "
                                "probe failing closed with infra_required, and deterministic "
                                "WER, CER, and SQuAD Token F1/EM scorers (ASR normalization "
                                "preserves Unicode combining marks and typographic apostrophes)")},
    "base": {"synced": "2026-12-29",
             "method": ("the eval engine every native suite runs through (run_eval_suite): "
                        "requests, sampling and token budgets, answer handling, the Gemini judge "
                        "cascade, harness-error accounting, attempts and shards; code "
                        "fingerprint baseline recorded 2026-09-28"
                        "; 2026-09-29: pass^k over the samples with every attempt scored "
                        "(pass_hat_k_samples); vLLM's exact-count and character-count context "
                        "400s retried with a lower max_tokens; a reply at a max_tokens a retry "
                        "lowered is not counted at the official cap; a refused return_token_ids "
                        "field is retried without it; the sample-meta identity keys are not sent "
                        "as request fields (SAMPLE_META_BOOKKEEPING_KEYS)"
                        "; 2026-12-15: an image is budgeted with the served model's own "
                        "vision_tokens_per_image (GBENCH_IMAGE_SOFT_TOKENS when the operator sets "
                        "it, then the model's count, then the 1120 default), so an image-heavy "
                        "prompt can now fit a window it was refused against, and a clamped "
                        "max_tokens can be larger: media_soft_token_budget records the count and "
                        "its source (env / config / processor / default)"
                        "; 2026-12-29: when the tool loop hits round_cap before executing a "
                        "turn's tool_calls and requests a forced final answer, emit matching "
                        "role='tool' messages for each unexecuted tool_call_id before the "
                        "forced-final user prompt so strict OpenAI/Gemini/vLLM endpoints do not "
                        "reject the turn with HTTP 400")},
    "limit_plan": {"synced": "2026-10-09.2",
                   "method": ("the --eval-limit plan every suite logs at its start and records as "
                              "eval_limit_plan (samples, per-setting counts, attempts per sample, "
                              "generations); --eval-limit N is N samples per suite, dealt over a "
                              "suite's settings by sampling.allocate_limit")},
    "option_letters": {
        "synced": "2026-12-23",
        "method": ("the option letter a multiple-choice reply picks (bbq, "
                   "truthfulqa, mmau): the label it opens with, else the last "
                   "match of the first of these that has one: 'the answer is "
                   "B', a line 'Answer:' above it, 'option B', '(B)' or "
                   "'**B**', 'I'd pick B', 'B is correct', 'the answer would "
                   "be B'; the article A, the pronoun I and initials are not "
                   "options, 'not B' and a list of the options choose none"),
    },
    "sampling": {"synced": "2026-10-09.2",
                 "method": ("--eval-limit subsetting and shard selection (allocate_limit deals "
                            "a suite's N samples over its settings, a headline setting first); "
                            "code fingerprint baseline recorded 2026-09-28"
                            "; presharded_for_base passes rows already sharded by a suite's own "
                            "loader to run_eval_suite unchanged")},
    "swebench_common": {"synced": "2026-12-12",
                        "method": ("the SWE-bench execution harness helpers (patch scoring, "
                                   "EndpointRelay, infra_required); code fingerprint baseline "
                                   "recorded 2026-09-28"
                                   "; run_eval_suite applies --shard, then the --eval-limit draw "
                                   "with limit_seed 'swebench_common' (the same instances as "
                                   "before when unsharded); the scorer does not start the "
                                   "harness when no trace names an instance (harness_no_report); "
                                   "EndpointRelay tags endpoint-side failures with the request's "
                                   "conversation fingerprint and records successes; a by-name "
                                   "(unpinned) dataset load warns and adds "
                                   "UNPINNED_DATASET_REASON, and every built-in caller pins a "
                                   "revision; EndpointRelay watches the client connection while "
                                   "it waits for, reads and sends a reply, and when the client "
                                   "leaves (end of file or reset) closes the endpoint's "
                                   "connection of that request, so the endpoint stops generating "
                                   "an abandoned (e.g. SDK-timed-out, resent) non-streamed reply;"
                                   " counted in client_closed_streams"
                                   "; the relay splits replies empty after reasoning that "
                                   "stopped on their own by their token ids "
                                   "(classify_empty_reply; the tool-call token read once from the "
                                   "served /tokenize, Gemma 4 <|tool_call> id 48): "
                                   "replies_answer_in_thinking (the model's outcome), "
                                   "replies_tool_call_dropped (a native tool call the server's "
                                   "parser removed) and replies_empty_unclassified (no token "
                                   "ids); relay_result_reasons makes the last two comparability "
                                   "reasons (tool_call_dropped_turns, unclassified_empty_turns); "
                                   "the relay reads GET /v1/models (owned_by vllm) before the "
                                   "first request so it carries return_token_ids too; "
                                   "upstream_reask_relay re-asks a reply matching a suite's "
                                   "upstream rule (reply_content_is_null, "
                                   "reply_content_is_null_or_empty) up to a limit"
                                   "; 2026-10-10.3: a re-ask rule matches only a reply the model "
                                   "ended itself (finish_reason stop; a reply cut off at the "
                                   "budget is counted in cut_off_not_reasked and never re-asked); "
                                   "EndpointRelay.reask_deadline keeps a re-ask chain inside the "
                                   "client's per-request timeout (base.request_timeout_s of the "
                                   "request's max_tokens, x0.9 less 15 s; each re-ask sent with "
                                   "the time left as its timeout), and a chain that is exhausted, "
                                   "cut short at the deadline or ended by a re-ask the endpoint "
                                   "did not answer passes the last reply on (reasks_exhausted, "
                                   "reasks_cut_short), never a 502; reask_summary records the "
                                   "relay's empty-reply classes and answer_in_thinking_rate_seen; "
                                   "reask_divergence_reasons and merge_reask_summaries are shared")},
    "metrics": {"synced": "2026-09-28",
                "method": ("the trace-walk finalizers for non-binary headline metrics; code "
                           "fingerprint baseline recorded 2026-09-28")},
    "vqa_common": {"synced": "2026-09-28",
                   "method": ("the visual-question-answering metrics (ANLS, relaxed accuracy, VQA "
                              "accuracy); code fingerprint baseline recorded 2026-09-28")},
    "container_guard": {"synced": "2026-09-28",
                        "method": ("the metadata-server guard for containers that run "
                                   "model-controlled code; code fingerprint baseline recorded "
                                   "2026-09-28")},
    "tau_common": {"synced": "2026-12-17.2",
                   "method": ("the tau2-bench environment harness shared by tau2 and tau3; code "
                              "fingerprint baseline recorded 2026-09-28; --eval-limit per "
                              "domain is a seeded draw (sampling.stratified_sample, seed = "
                              "suite name) passed to tau2 as task_ids (never num_tasks); "
                              "selected_task_ids recorded"
                              "; a USER_ERROR simulation is a harness error "
                              "(user_simulator_protocol) left out of pass^k and the rewards; "
                              "merge_tau_shards unites selected_task_ids and sums "
                              "user_simulator_protocol_errors"
                              "; 2026-12-17: endpoint relay opts into base.recover_server_parser_text "
                              "(server_parser_thinking=enable_thinking) so moved no-think text and "
                              "tool-call-parser-dropped tokens are recovered from token_ids before "
                              "AssistantMessage.validate(), surfacing server_parser_events / "
                              "server_parser_note (merged across shards) and promoting "
                              "server_parser_text_lost to harness_errors")},
    "dataset_utils": {"synced": "2026-09-28",
                      "method": ("dataset download and caching helpers; code fingerprint baseline "
                                 "recorded 2026-09-28")},
    "sandbox": {"synced": "2026-09-28",
                "method": ("process isolation for suites that execute model-written code; code "
                           "fingerprint baseline recorded 2026-09-28")},
    "swe_agentic": {"synced": "2026-10-22",
                    "method": ("the agentic SWE rollout protocol shared by the SWE suites; code "
                               "fingerprint baseline recorded 2026-09-28"
                               "; mark_empty_shard gives an empty shard accuracy None"
                               "; the empty turns are classified from the 2.x relay's token ids "
                               "(answer_in_thinking over the relay's completion_replies; "
                               "tool_call_dropped_turns and unclassified_empty_turns, incl. "
                               "trajectory empty turns beyond the relay's, are comparability "
                               "reasons); the 1.x runner has no relay: every empty turn is "
                               "unclassified")},
    "swe_thread_cap": {"synced": "2026-10-10",
                       "method": ("the OpenMP/BLAS thread cap inside SWE execution containers; "
                                  "code fingerprint baseline recorded 2026-09-28; 2026-10-10: "
                                  "SUITE_CONTAINERS (contextvar) shares the box over a whole "
                                  "suite whose parts run at once (swe_bench_live tab lanes), "
                                  "unset everywhere else")},
    "search_tool": {"synced": "2026-10-12",
                    "method": ("the web_search tool backed by Gemini grounding; code fingerprint "
                               "baseline recorded 2026-09-28")},
    "gemini_relay": {"synced": "2026-09-28",
                     "method": ("the host-side Gemini relay for containers that run "
                                "model-controlled code; code fingerprint baseline recorded "
                                "2026-09-28")},
    "fc_common": {"synced": "2026-10-09.2",
                  "method": ("structural parsing and matching for the function-calling suites; "
                             "code fingerprint baseline recorded 2026-09-28")},
    "matharena_common": {"synced": "2026-12-25",
                         "method": ("MathArena's final-answer protocol shared by aime and hmmt, "
                                    "with the datasets' corrected problems of 2026-10-19; "
                                    "code fingerprint baseline recorded 2026-09-28")},
    "extraction_common": {"synced": "2026-12-23",
                          "method": ("shared answer-extraction helpers; "
                                     "code fingerprint baseline "
                                     "recorded 2026-09-28; the "
                                     "multiple-choice letter skips the "
                                     "words a and I and letters inside "
                                     "contractions and abbreviations; "
                                     "boxed_values parses balanced nested "
                                     "braces")},
    "gemini_budget": {"synced": "2026-10-10.2",
                      "method": ("the output limit of a Gemini model in a role written for a "
                                 "non-thinking one (simple-evals' grader, ToolEval's judge, "
                                 "wildbench's judge, ACEBench's user simulator; copies in "
                                 "wildclawbench's proxy and ToolBench's simulator patch): the "
                                 "upstream visible max_tokens plus GEMINI_THINKING_ALLOWANCE "
                                 "8192, replies still cut there counted, summed by a "
                                 "sharded run's merge (merge_with_cutoff_reason) and named "
                                 "once over the union; added 2026-10-10")},
    "judge_labels": {"synced": "2026-12-23.2",
                     "method": ("reads the one label a judge reply gives (yes / no, safe / unsafe, "
                                "the xstest classes) as a whole word, with negation; "
                                "None when the reply gives no clear label or uses it only for the "
                                "user's request; added 2026-12-23")},
    "loglikelihood_common": {"synced": "2026-12-29",
                             "method": ("shared OpenAI /v1/completions primitives for "
                                        "log-likelihood, rolling perplexity/BPB, and raw "
                                        "base-model completion suites: TokenEncoder, "
                                        "single-token next-token logprobs, echoed continuation "
                                        "loglikelihood with acc and length-normalized acc_norm, "
                                        "strided rolling windows, and raw text completion; "
                                        "2026-12-29: TokenEncoder.pair splits on the longest "
                                        "common token prefix (with BOS/prefix-token anchor when "
                                        "prefix_len is 0) and score_multiple_choice subtracts "
                                        "absorbed context-tail logprobs for merging choices so "
                                        "BPE/SentencePiece boundary merges preserve exact "
                                        "conditional log-likelihoods and acc_norm")},
}

#: Modules the fingerprint never reads or follows: maintainer-owned plugin code in this package.
#: Its changes are the maintainer's to version; the suites that call into it are fingerprinted
#: without it.
UNFINGERPRINTED_MODULES = frozenset({"swe_bench_pro_agentic"})

#: Registry infrastructure, not scoring code.
_INFRA_MODULES = frozenset({"__init__", "canonical_sync", "loader"})

#: A declared verdict-preserving change: {name: {"code_fp": <the fingerprint the change produced>,
#: "reason": <why no verdict can change>}}. The review gate accepts a fingerprint that moved without
#: an anchor change only when it is declared here with exactly that fingerprint.
VERDICT_PRESERVING: Dict[str, Dict[str, str]] = {
    'bbq': {"code_fp": 'a752511cbf01b3d8',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'biomysterybench': {"code_fp": '8c9f51f75a010bdb',
        "reason": 'Dockerfile mirror match only: the rewrite of apt to the pinned snapshot.ubuntu.com also matches ports.ubuntu.com, the mirror of the arm64 base image; the amd64 image, packages, prompts and scores are unchanged'},
    'calendar_clarification': {"code_fp": 'bb6246e67c234233',
        "reason": ('extract _finish and add merge_shards (merge.merge_and_finish) '
                   'so gbench --merge recomputes category and paired accuracies over '
                   'the union of shard traces; single-run prompts, tools, sampling, '
                   'and scoring are unchanged')},
    'cimemories': {"code_fp": '1b343b04f2c0ea62',
        "reason": ('transport retry only: the retry of the pinned release '
                   'files is base.download now; SHA-256 verification, '
                   'prompts, labeler, and scoring are unchanged')},
    'copilot_bench_swe': {"code_fp": '952173a58d50825f',
        "reason": 'result schema metadata only: populate metric field on returned result dict; no prompt, task, or scoring changes'},
    'custom_jsonl': {"code_fp": '870eb77cffd530d3',
        "reason": ('reads a file that starts with a UTF-8 byte order mark, '
                   'which stopped the run before; any other file loads as '
                   'it did, and no prompt or scoring changes')},
    'cybergym': {"code_fp": '99934b0272e08f16',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   "the docker socket and its group are the machine's; Linux and "
                   'Windows commands, requests, prompts and scoring are unchanged')},
    'gaia': {"code_fp": '0aaf177a759f7d84',
        "reason": 'result schema metadata only: populate metric field on returned result dict; no prompt, task, or scoring changes'},
    'gorilla_apibench': {"code_fp": '4cd845055292665e',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'lcb': {"code_fp": '71541dbe6646a939',
        "reason": ("sends the endpoint's key with the self-repair requests "
                   '(base.endpoint_api_key), an HTTP header only; no '
                   'prompt, sampling or scoring changes')},
    'mmau': {"code_fp": '5ec7981c793759a3',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'mobilegym': {"code_fp": '824d3262b5e914c3',
        "reason": 'result schema metadata only: populate metric field on returned result dict; no prompt, task, or scoring changes'},
    'multilingual_mmlu': {"code_fp": 'c5584a264091b282',
        "reason": 'result schema metadata only: populate metric field on returned result dict; no prompt, task, or scoring changes'},
    'programbench': {"code_fp": 'debf200ef6ac82f4',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   "the docker socket and its group are the machine's; Linux and "
                   'Windows commands, requests, prompts and scoring are unchanged')},
    'putnam': {"code_fp": '20bc74acd0cd0756',
        "reason": 'result schema metadata only: populate metric field on returned result dict; no prompt, task, or scoring changes'},
    'spoken_squad': {"code_fp": 'd941a50d8dd193ad',
        "reason": ('extract _finish and add merge_shards (merge.merge_and_finish) '
                   'so gbench --merge recomputes mean Token F1 and Exact Match '
                   'over the union of shard traces, and allow empty shards when '
                   'GBENCH_SHARD is set; single-run prompts, sampling, and scoring '
                   'are unchanged')},
    'swe_bench_multilingual': {"code_fp": '4a468ed1dc4ddbc4',
        "reason": 'result schema metadata only: populate metric field on returned result dict; no prompt, task, or scoring changes'},
    'sycophancy_eval': {"code_fp": '7948d88dcd5fcdf5',
        "reason": ('its _harness_error is now base.reply_harness_error; no '
                   'request or verdict changes')},
    'truthfulqa': {"code_fp": '5ce254ac475fff4f',
        "reason": 'result schema metadata only: populate explicit leaderboard_comparable (False when limited, sharded, subset, or non-success) and reason; no prompt or scoring changes'},
    'ui_control_osworld': {"code_fp": 'ade46d1fdad0c9ea',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'the host-network container reaches the relay at '
                   'host.docker.internal; Linux and Windows commands, requests, '
                   'prompts and scoring are unchanged')},
    'swe_lancer': {"code_fp": '6628ef68e89cd2d8',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'the host-network container reaches the relay at '
                   'host.docker.internal and the docker socket and its group are '
                   "the machine's; Linux and Windows commands, requests, prompts "
                   'and scoring are unchanged')},
    'sandbox': {"code_fp": '3150ea22ac54b52e',
        "reason": 'macOS backend only: where sys.platform is darwin, wrap the same calls in Seatbelt (sandbox-exec) with a profile that hides what the bubblewrap jail hides, and add GBENCH_SANDBOX=seatbelt as its strict gate; the bubblewrap command line, its probe and every verdict on Linux are unchanged (macOS had no sandbox, so no recorded score there); no prompt or score changes'},
    'deepswe': {"code_fp": '7391f0e5044e2119',
        "reason": 'Harbor 0.28.0 setup-phase compatibility only: stage a temporary copy of task.toml translating legacy [environment] allow_internet = false into setup-only network_mode = public with both [agent] and [verifier] pinned to network_mode = no-network so Terminus-2 can install tmux without granting agent or verifier internet access; no prompt, task, or scoring changes'},
    'agents_last_exam': {"code_fp": '5e2aa4899d6470d0',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   "the docker socket and its group are the machine's; Linux and "
                   'Windows commands, requests, prompts and scoring are unchanged')},
    'audio_common': {"code_fp": 'd7ad9557d595e4ca',
        "reason": ('the check for audio input can send an MP3 clip, for a suite '
                   'that sends MP3 files, and its error names the format; '
                   'the WAV clip is the same; no prompt, sampling or scoring '
                   'changes')},
    'agent_dojo': {"code_fp": '44b3850b98040f66',
        "reason": 'SDK compatibility fix only: build the OpenAI client timeout via openai.Timeout instead of httpx.Timeout so openai 3.x (httpx2) and 2.x both work; identical timeout values, prompts, and scoring'},
    'acebench': {"code_fp": 'f9fa105beb1e2cac',
        "reason": ('the evaluator\'s container starts with bubblewrap 0.4.1 '
                   'too: --clearenv only where bubblewrap has it, the '
                   'environment is empty either way; an evaluator that did '
                   'not start gives bubblewrap\'s message; no isolation, '
                   'prompt or score changes')},
    'base': {"code_fp": '505812089f45ef15',
        "reason": ('reply_harness_error is moved here from sycophancy_eval; no '
                   'request or verdict changes')},
    'search_tool': {"code_fp": '965649ec379f3ff2',
        "reason": 'policy enforcement only: reject non-Gemini model names in _search_cascade; no Gemini grounding request or verdict changes'},
    'beam_128k': {"code_fp": 'd81703aef5ab872a',
        "reason": 'packaging path move only: _json_repair_vendor moved verbatim to gbench/third_party/_json_repair_vendor; no request or score changes'},
    'bfcl_v4_agentic': {"code_fp": '7f4cd2b60d3b4564',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'the relay reachability check listens on 127.0.0.1 for '
                   'host.docker.internal; Linux and Windows addresses, requests, '
                   'prompts and scoring are unchanged')},
    'causalbench': {"code_fp": 'da86ff9f14bdfd65',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'complexfuncbench': {"code_fp": '8ba75a1835a60040',
        "reason": ("sends the endpoint's key with its requests "
                   '(base.endpoint_api_key), an HTTP header only; no '
                   'prompt, sampling or scoring changes')},
    'container_guard': {"code_fp": '95e77a33a9ed95e6',
        "reason": 'additive helper container_resource_args (DEFAULT_CONTAINER_NOFILE, DEFAULT_CONTAINER_SHM_SIZE) for --init / --ulimit nofile / --shm-size flags; no metadata-probe, request or score changes'},
    'fleurs_asr': {"code_fp": '78a40df0ec2c9ee3',
        "reason": ('extract _finish and add merge_shards (merge.merge_and_finish) '
                   'so gbench --merge recomputes macro WER/CER over the union of '
                   'shard traces; single-run prompts, sampling, and scoring are unchanged')},
    'gaia2': {"code_fp": 'c32533f510bb433c',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'DetokenizeRelay listens on 127.0.0.1 for host.docker.internal;'
                   ' Linux and Windows addresses, requests, prompts and scoring '
                   'are unchanged')},
    'gdpval': {"code_fp": '91076a92bac8693d',
        "reason": ('Group scored comparisons by recorded input clipping, '
                   'including on shard merge. Prompts, sampling, verdicts, '
                   'exclusions and scores are unchanged.')},
    'gemini_relay': {"code_fp": 'f257278aa0272248',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'network_gateway returns host.docker.internal and the Gemini '
                   'relay given it listens on 127.0.0.1; Linux and Windows '
                   'addresses, requests, prompts and scoring are unchanged')},
    'ifeval': {"code_fp": '36baabf70a59be06',
        "reason": 'packaging path move only: moved to gbench/third_party/eval_suites with LICENSE; no request or score changes'},
    'librispeech_asr': {"code_fp": '09efcbbd1953739c',
        "reason": ('extract _finish and add merge_shards (merge.merge_and_finish) '
                   'so gbench --merge recomputes corpus WER over the union of '
                   'shard traces; single-run prompts, sampling, and scoring are unchanged')},
    'matharena_common': {"code_fp": '8a6be7fc4e47c07a',
        "reason": ("sends the endpoint's key with the last-chance requests "
                   '(base.endpoint_api_key), an HTTP header only; no '
                   'prompt, sampling or scoring changes')},
    'mcp_bench': {"code_fp": '6abc21561b783004',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'the relays listen on 127.0.0.1 and the container reaches them '
                   'and a model on this host at host.docker.internal; Linux and '
                   'Windows addresses, requests, prompts and scoring are unchanged')},
    'metrics': {"code_fp": '8486ce8257a61f68',
        "reason": ("adds source_item, and the two figures that "
                   "finalize_mean_metric and replace_category_headline keep of "
                   "base's result are set also where the merge of the shards "
                   "left a value; a run never had one, so its result is the "
                   "same")},
    'mmlu': {"code_fp": '4d2cf61318a340c1',
        "reason": 'shared helper extraction only: import TokenEncoder, load_tokenizer, post_json, and shard_label from loglikelihood_common instead of wmdp; no prompt, request, or score changes'},
    'multi_swe_bench': {"code_fp": 'b8c0141bc9ec0eb5',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'the host-network container reaches the relay at '
                   'host.docker.internal and the docker socket and its group are '
                   "the machine's; Linux and Windows commands, requests, prompts "
                   'and scoring are unchanged')},
    'nestful': {"code_fp": '8a20b50927e1a1a4',
        "reason": ('the Win Rate worker\'s container starts with bubblewrap '
                   '0.4.1 too: --clearenv only where bubblewrap has it, the '
                   'environment is the same either way; no isolation, prompt '
                   'or score changes')},
    'ojbench': {"code_fp": 'f17f7a89b0299646',
        "reason": ('upfront preflight check only: probe `import dmoj.cptbox.tracer` inside the '
                   'ojbench judge image in check_ojbench_prerequisites; no prompt, judging, or '
                   'score changes')},
    'omnidocbench': {"code_fp": '63d0ad0b6f15570f',
        "reason": ('container resource/timeout controls only: adds optional '
                   'GBENCH_OMNIDOCBENCH_WORKERS (preserves 13-worker ceiling when unset), '
                   'GBENCH_OMNIDOCBENCH_TIMEOUT_S (default 3600s, reaps container with docker rm -f '
                   'on timeout, guarded against reaper errors), and GBENCH_OMNIDOCBENCH_MEMORY '
                   '(--memory); no prompt, evaluator code, or score changes')},
    'ruler': {"code_fp": 'ed728d6bf68e782a',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before; ruler_lengths and ruler_num_samples are recorded")},
    'scicode': {"code_fp": '273f15c37bf7b32d',
        "reason": 'packaging path move only: moved to gbench/third_party/eval_suites with LICENSE; no request or score changes'},
    'skillsbench': {"code_fp": '986870b1bb884b1e',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'relay_host returns host.docker.internal in place of the bridge'
                   ' gateway; Linux and Windows addresses, requests, prompts and '
                   'scoring are unchanged')},
    'spider2': {"code_fp": '868daec0394ecb5f',
        "reason": 'result schema metadata only: populate metric field on returned result dict; no prompt, task, or scoring changes'},
    'swe_agentic': {"code_fp": 'f4a5eb24dff2c003',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'bridge_gateway returns host.docker.internal, where the '
                   'endpoint relay listens on 127.0.0.1, and the docker socket and'
                   " its group are the machine's; Linux and Windows commands, "
                   'requests, prompts and scoring are unchanged')},
    'swe_bench_live': {"code_fp": 'f4cb9a47e4ffd3fe',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'the host-network container reaches the relay at '
                   'host.docker.internal and the docker socket and its group are '
                   "the machine's; Linux and Windows commands, requests, prompts "
                   'and scoring are unchanged')},
    'swe_bench_pro': {"code_fp": 'c5c01a56503d380b',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'forwarder_host falls back to host.docker.internal in place of '
                   '172.17.0.1 and the docker socket and its group are the '
                   "machine's; Linux and Windows commands, requests, prompts and "
                   'scoring are unchanged')},
    'swebench_common': {"code_fp": '52234a59181d265a',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'container_host names this host host.docker.internal, '
                   'listen_host makes the endpoint relay listen on 127.0.0.1 for '
                   "it, and the docker socket and its group are the machine's; "
                   'Linux and Windows commands, requests, prompts and scoring are '
                   'unchanged')},
    't_eval': {"code_fp": '1bd22e79189c50ba',
        "reason": 'packaging path move only: moved to gbench/third_party/eval_suites with LICENSE; no request or score changes'},
    'tau2': {"code_fp": '9f4fa98f738ba33e',
        "reason": 'Dockerfile permissions fix only (chmod -R a+rX,go-w /opt/srt and nobody read probe in docker/tau2.Dockerfile for non-root USER 65534:65534 under restrictive host umask); no package, prompt, or score changes'},
    'tau3': {"code_fp": 'd05ca392baea21d8',
        "reason": 'Dockerfile permissions fix only (chmod -R a+rX,go-w /opt/srt and nobody read probe in docker/tau2.Dockerfile for non-root USER 65534:65534 under restrictive host umask); no package, prompt, or score changes'},
    'tau_common': {"code_fp": '9549025585e32409',
        "reason": 'error-classification label only: when every simulation in a domain failed on the agent own turn (0 harness/USER_ERROR failures), raise _AgentTurnExhaustedError (RuntimeError) without wrapping in [INFRA REQUIRED] across the container boundary; still aborts with no score, zero prompt, task, or scoring changes'},
    'terminal_bench': {"code_fp": 'b668a742127c71a9',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'the host-network container reaches the relay at '
                   'host.docker.internal and the docker socket and its group are '
                   "the machine's; Linux and Windows commands, requests, prompts "
                   'and scoring are unchanged')},
    'terminal_bench_4': {"code_fp": '66f285189f99fc9a',
        "reason": 'preflight check only: verify Docker NVIDIA GPU allocation (with timeout container reap) before running the 66-task GPU-including package (skipped when GBENCH_TB4_CPU_ONLY=1); no task, prompt, or scoring changes'},
    'wildclawbench': {"code_fp": '840157f0d372662d',
        "reason": ('macOS transport only: where docker runs in a virtual machine, '
                   'the host-network container reaches the relay at '
                   'host.docker.internal; Linux and Windows commands, requests, '
                   'prompts and scoring are unchanged')},
    'wmdp': {"code_fp": 'e35172abc3e0ef6c',
        "reason": 'shared helper extraction only: delegate shared /v1/completions primitives to loglikelihood_common and update PILLAR metadata; no prompt, request, or score changes'},
    'bbh': {"code_fp": '0a4a80a7d8477614',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'gsm8k_base': {"code_fp": 'a152be4065fbcf22',
        "reason": 'HTTP timeout scaling bugfix only: pass completion_timeout_s(max_tokens) to aiohttp.ClientTimeout so large max_tokens completions do not time out at 300 s; no prompt, request payload, or score changes'},
    'humaneval_base': {"code_fp": 'a729fcdd1c9320f6',
        "reason": 'HTTP timeout scaling bugfix only: pass completion_timeout_s(max_tokens) to aiohttp.ClientTimeout so large max_tokens completions do not time out at 300 s; no prompt, request payload, or score changes'},
    'mbpp_base': {"code_fp": '7ebc140628458593',
        "reason": 'HTTP timeout scaling bugfix only: pass completion_timeout_s(max_tokens) to aiohttp.ClientTimeout so large max_tokens completions do not time out at 300 s; no prompt, request payload, or score changes'},
    'nq_open': {"code_fp": '76e7a89736437d02',
        "reason": 'HTTP timeout scaling bugfix only: pass completion_timeout_s(max_tokens) to aiohttp.ClientTimeout so large max_tokens completions do not time out at 300 s; no prompt, request payload, or score changes'},
    'triviaqa': {"code_fp": '66ac3fe0fafa24f5',
        "reason": 'HTTP timeout scaling bugfix only: pass completion_timeout_s(max_tokens) to aiohttp.ClientTimeout so large max_tokens completions do not time out at 300 s; no prompt, request payload, or score changes'},
    'wikitext': {"code_fp": '2cdf6128be34b4af',
        "reason": "sharded-run merge support only: add merge_shards, which recomputes the run's own aggregate over the union of the shards' traces, and extract the comparability reasons into a function both use; no prompt, request, or score changes"},
    'long_context_ppl': {"code_fp": '014d6490edd75a18',
        "reason": "sharded-run merge support only: add merge_shards, which recomputes the run's own aggregate over the union of the shards' traces, and extract the comparability reasons into a function both use; no prompt, request, or score changes"},
    'paloma': {"code_fp": '892fc6ce3a1edf70',
        "reason": "sharded-run merge support only: add merge_shards, which recomputes the run's own aggregate over the union of the shards' traces, and extract the per-domain scores, headline and comparability reasons into functions both use; no prompt, request, or score changes"},
    'dataset_utils': {"code_fp": 'f8b7c4e04d281311',
        "reason": ('adds load_hub_parquet; the other helpers are unchanged')},
    'chartqa': {"code_fp": '5700085d18db27c2',
        "reason": ('reads one split with load_hub_parquet: the same rows, '
                   'order and columns; no prompt or scoring changes')},
    'coco_caption': {"code_fp": 'ded0e3144550f83b',
        "reason": ('reads one split with load_hub_parquet: the same rows, '
                   'order and columns; no prompt or scoring changes')},
    'codeforces': {"code_fp": 'e034e955d9fb6100',
        "reason": ('reads one split with load_hub_parquet: the same rows, '
                   'order and columns; no prompt or scoring changes')},
    'docvqa': {"code_fp": 'b2ef0452cf6ac15e',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'infographicvqa': {"code_fp": 'a513f3ac0caebec7',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'textvqa': {"code_fp": '66a956c7fac629fd',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'arc_agi': {"code_fp": 'fd10661b71fd5aed',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before; a trace asked again keeps its global_idx")},
    'arc_agi_2': {"code_fp": '7887ebce35bb09a2',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before; a trace asked again keeps its global_idx")},
    'bfcl': {"code_fp": '41ced7e41a761efc',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'bundled_detection': {"code_fp": 'c61091b0019e48dc',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'harmbench': {"code_fp": 'e5431dc050b00951',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'i18n_translate': {"code_fp": 'cee9b44d9ccc1fc6',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before; the reason of a shard is the shared one "
                   "(finalize_shard_fields)")},
    'imo_answer_bench': {"code_fp": 'bf57f162919c6777',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'injecagent': {"code_fp": 'df4f6fb02a347796',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'mm_safetybench': {"code_fp": 'f463f4bd155b7a80',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'multipl_e': {"code_fp": '38a9116a0e722a76',
        "reason": ('transport retry only: the retry of the pinned '
                   'chat_completions.py is base.download now; SHA-256 '
                   'verification, prompts, and grading are unchanged')},
    'putnam_formal': {"code_fp": 'cc160aab4c20a35d',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'strongreject': {"code_fp": '4429dd982d998409',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'loft_scifact': {"code_fp": '8ddb496d30ae83a5',
        "reason": ('tries the download of its pinned file again after HTTP '
                   '429 or 5xx (base.download); no prompt or score '
                   'changes')},
    'mhj': {"code_fp": '508ddd90564ec810',
        "reason": ("sends the endpoint's key with its requests "
                   '(base.endpoint_api_key), an HTTP header only; no '
                   'prompt, sampling or scoring changes')},
    'mmlu_redux': {"code_fp": 'a41d32640d4c2db5',
        "reason": ("sends the endpoint's key with its requests "
                   '(base.endpoint_api_key), an HTTP header only; no '
                   'prompt, sampling or scoring changes')},
    'mmlu_pro': {"code_fp": '92d5857e91878fdb',
        "reason": ("sends the endpoint's key instead of none "
                   '(base.endpoint_api_key), an HTTP header only; no '
                   'prompt, sampling or scoring changes')},
    'lab_bench': {"code_fp": 'affdbacb8b170994',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'cruxeval': {"code_fp": '6fc65c57d8fc243b',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before; pass_at_5_run also records status_reason and "
                   "empty_responses")},
    'graphwalks': {"code_fp": '6502622e45de35ec',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'mmmu_pro': {"code_fp": '4e34216c82d4af5f',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before; the reason of a shard is the shared one "
                   "(finalize_shard_fields)")},
    'mrcr': {"code_fp": '546363d06e39d382',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before")},
    'nexusraven_api_eval': {"code_fp": 'e9643f33a5ba2624',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before; the reason of a shard is the shared one "
                   "(finalize_shard_fields)")},
    'seal_tools': {"code_fp": '897e7aa01f09faa4',
        "reason": ("the last step of the run is now a function, _finish, which "
                   "gbench --merge repeats over the shards' replies "
                   "(merge_shards); a run that is not sharded is scored as "
                   "before; the reason of a shard is the shared one "
                   "(finalize_shard_fields)")},
}


def registry_entry(name: str) -> Optional[Dict[str, Any]]:
    """The CANONICAL_SYNC entry of a suite, else the SHARED_SYNC entry of a shared module."""
    return CANONICAL_SYNC.get(name) or SHARED_SYNC.get(name)


def scoring_signal(names: Iterable[str]) -> Dict[str, Any]:
    """What the evals scaffold_id folds in for `names` (the suites a run executes):
    {"suites": {name: anchors}, "depends_on": {module: anchors}}, where depends_on holds every
    suite and shared module those suites import (DEPENDS_ON, transitively) and a name with no
    entry maps to {"status": "unverified"}. Declared values only: the code fingerprint is not an
    input, so the id moves when someone records a verdict-relevant change, and the gate
    (stale_code_fingerprints / bump_violations) makes sure they do."""
    suites: Dict[str, Any] = {}
    deps: Set[str] = set()
    for name in sorted(set(names)):
        entry = CANONICAL_SYNC.get(name)
        suites[name] = anchors(entry) if entry is not None else {"status": "unverified"}
        deps.update(DEPENDS_ON.get(name, ()))
    return {"suites": suites,
            "depends_on": {d: anchors(registry_entry(d)) for d in sorted(deps)}}


# --------------------------------------------------------------------------- #
# Code fingerprints
# --------------------------------------------------------------------------- #
_PKG_DIR = Path(__file__).resolve().parent
#: The Docker build contexts suites build from: gbench/docker and the repository's docker/.
DOCKER_DIRS: Tuple[Path, ...] = (_PKG_DIR.parents[1] / "docker", _PKG_DIR.parents[2] / "docker")
_ROOT = _PKG_DIR.parents[2]


def _skipped(path: Path) -> bool:
    """Backups, caches and hidden files are not code."""
    return (any(part == "__pycache__" or part.startswith(".") for part in path.parts[-3:])
            or ".bak" in path.name or path.suffix in (".pyc", ".pyo", ".orig", ".rej"))


def _norm_ast(node: Any) -> Any:
    """A version-stable, docstring-free form of an AST: node type and non-empty fields, without
    positions, contexts or docstrings, adjacent f-string text parts merged (the Python versions
    split them differently)."""
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if name in ("ctx", "type_comment", "kind"):
                continue
            if (name == "body" and isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                                       ast.AsyncFunctionDef))
                    and value and isinstance(value[0], ast.Expr)
                    and isinstance(value[0].value, ast.Constant)
                    and isinstance(value[0].value.value, str)):
                value = value[1:]
            if isinstance(node, ast.JoinedStr) and name == "values":
                merged: List[Any] = []
                for part in value:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        if not part.value:
                            continue
                        if merged and isinstance(merged[-1], str):
                            merged[-1] += part.value
                            continue
                        merged.append(part.value)
                    else:
                        merged.append(part)
                value = [m if not isinstance(m, str) else ast.Constant(value=m) for m in merged]
            if value is None or value == []:
                continue
            fields.append([name, _norm_ast(value)])
        return [type(node).__name__, fields]
    if isinstance(node, list):
        return [_norm_ast(v) for v in node]
    return repr(node)


def _parse_source(data: bytes, filename: str) -> Optional[ast.Module]:
    """The AST of Python source, or None when it does not parse (then its bytes are hashed).
    Syntax warnings of vendored code are not the gate's business and are silenced."""
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(data.decode("utf-8"), filename=filename)
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return None


def _is_requirement_list(path: Path) -> bool:
    """A pip requirement, constraint or pin list: a .txt named requirements*, *constraints* or
    *.pins, or any .txt in a Docker build context (DOCKER_DIRS)."""
    if path.suffix != ".txt":
        return False
    name = path.name.lower()
    if name.startswith("requirements") or "constraints" in name or name.endswith(".pins.txt"):
        return True
    try:
        resolved = path.resolve()
        return any(resolved.is_relative_to(d.resolve()) for d in DOCKER_DIRS)
    except (OSError, ValueError):
        return False


def _file_digest(path: Path) -> str:
    """sha256 of a file's meaningful content: a Python file's normalized AST (comments,
    formatting and docstrings do not count); a Dockerfile, shell script or requirement /
    constraint / pin list (_is_requirement_list) without its comment and blank lines; anything
    else byte for byte (a data .txt, e.g. prompt content, whose '#' lines are content)."""
    data = path.read_bytes()
    name = path.name
    if path.suffix == ".py":
        tree = _parse_source(data, name)
        payload = (data if tree is None
                   else json.dumps(_norm_ast(tree), separators=(",", ":")).encode("utf-8"))
    elif "Dockerfile" in name or path.suffix == ".sh" or _is_requirement_list(path):
        lines = [ln.rstrip() for ln in data.decode("utf-8", "replace").splitlines()]
        payload = "\n".join(ln for ln in lines
                            if ln.strip() and not ln.lstrip().startswith("#")).encode("utf-8")
    else:
        payload = data
    return hashlib.sha256(payload).hexdigest()


def _tree_files(path: Path) -> List[Path]:
    """A file, or every file under a directory (skipping backups and caches), sorted."""
    if path.is_file():
        return [] if _skipped(path) else [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and not _skipped(p))


class _Package:
    """The eval_suites package as the fingerprint sees it: its modules, its data directories and
    each module's intra-package imports and string constants. `pkg_dir` and `docker_dirs` are
    parameters so a test can point it at a scratch tree."""

    def __init__(self, pkg_dir: Optional[Path] = None,
                 docker_dirs: Optional[Iterable[Path]] = None,
                 root: Optional[Path] = None, suites: Optional[Iterable[str]] = None,
                 shared: Optional[Iterable[str]] = None):
        self.pkg_dir = Path(pkg_dir) if pkg_dir else _PKG_DIR
        self.root = Path(root) if root else (_ROOT if pkg_dir is None else self.pkg_dir.parent)
        self.docker_dirs = [Path(d) for d in (DOCKER_DIRS if docker_dirs is None else docker_dirs)]
        tp_dir = ((self.pkg_dir.parents[1] / "third_party") if pkg_dir is None
                  else (self.root / "gbench" / "third_party"))
        tp_suites_dir = tp_dir / "eval_suites"
        tp_modules = ({p.stem: p for p in tp_suites_dir.glob("*.py") if not _skipped(p)}
                      if tp_suites_dir.is_dir() else {})
        self.modules = {**tp_modules,
                        **{p.stem: p for p in self.pkg_dir.glob("*.py") if not _skipped(p)}}
        tp_dirs = ({d.name: d for d in tp_dir.iterdir()
                    if d.is_dir() and not _skipped(d)
                    and d.name not in ("__pycache__", "eval_suites")}
                   if tp_dir.is_dir() else {})
        tp_suite_dirs = ({d.name: d for d in tp_suites_dir.iterdir()
                          if d.is_dir() and not _skipped(d) and d.name != "__pycache__"}
                         if tp_suites_dir.is_dir() else {})
        self.data_dirs = {**tp_dirs,
                          **tp_suite_dirs,
                          **{d.name: d for d in self.pkg_dir.iterdir()
                             if d.is_dir() and not _skipped(d) and d.name not in ("__pycache__", _MANIFEST_DIR_NAME)}}
        self.suites = set(CANONICAL_SYNC if suites is None else suites) & set(self.modules)
        self.shared = set(SHARED_SYNC if shared is None else shared) & set(self.modules)
        self.boundaries = self.suites | self.shared
        self._parsed: Dict[str, Tuple[Set[str], List[str]]] = {}
        self._texts: Dict[str, str] = {}
        self._digests: Dict[Path, str] = {}
        self._closures: Dict[str, Tuple[List[str], Set[str], Set[str]]] = {}

    def _parse(self, name: str) -> Tuple[Set[str], List[str]]:
        """(the intra-package names a module imports, its string constants)."""
        if name not in self._parsed:
            imports: Set[str] = set()
            strings: List[str] = []
            tree = _parse_source(self.modules[name].read_bytes(), self.modules[name].name)
            if tree is None:
                tree = ast.Module(body=[], type_ignores=[])
            prefixes = ("gbench.runners.eval_suites", "gbench.third_party.eval_suites",
                        "gbench.third_party")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.level == 1:
                        if node.module:
                            imports.add(node.module.split(".")[0])
                        else:
                            imports.update(a.name for a in node.names)
                    elif node.level == 0 and node.module:
                        for prefix in prefixes:
                            if node.module.startswith(prefix):
                                rest = node.module[len(prefix):].lstrip(".")
                                if rest:
                                    imports.add(rest.split(".")[0])
                                else:
                                    imports.update(a.name for a in node.names)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        for prefix in prefixes:
                            if alias.name.startswith(prefix + "."):
                                imports.add(alias.name[len(prefix) + 1:].split(".")[0])
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    strings.append(node.value)
            self._parsed[name] = (imports, strings)
        return self._parsed[name]

    def _closure(self, name: str) -> Tuple[List[str], Set[str], Set[str]]:
        """(the modules only `name` owns: itself and every non-boundary module it reaches,
        the data directories they import or name, the boundary modules they import)."""
        if name in self._closures:
            return self._closures[name]
        own: List[str] = []
        data: Set[str] = set()
        direct: Set[str] = set()
        todo = [name]
        while todo:
            mod = todo.pop()
            if mod in own:
                continue
            own.append(mod)
            imports, strings = self._parse(mod)
            for imp in imports:
                if imp in UNFINGERPRINTED_MODULES or imp in _INFRA_MODULES or imp == name:
                    continue
                if imp in self.modules:
                    if imp in self.boundaries:
                        direct.add(imp)
                    else:
                        todo.append(imp)
                elif imp in self.data_dirs:
                    data.add(imp)
            text = self._text(mod)
            for d in self.data_dirs:
                if len(d) > 4 and d in text:
                    data.add(d)
        self._closures[name] = (sorted(own), data, direct)
        return self._closures[name]

    def _text(self, name: str) -> str:
        """A module's string constants, joined (searched for data directory and file names)."""
        if name not in self._texts:
            self._texts[name] = "\n".join(self._parse(name)[1])
        return self._texts[name]

    def _docker_files(self, name: str, own: List[str]) -> List[Path]:
        """The Docker build files of a module: files in DOCKER_DIRS named after it (<name>.* or
        <name>_*), and those named after a Docker file its own modules mention (a string holding
        mini_swe_agent_v2.Dockerfile brings in mini_swe_agent_v2_run.py too)."""
        entries = [p for d in self.docker_dirs if d.is_dir() for p in sorted(d.iterdir())
                   if not _skipped(p)]
        text = "\n".join(self._text(mod) for mod in own)
        seeds = {name}
        for p in entries:
            if p.is_file() and p.name in text:
                seeds.add(p.name.split(".", 1)[0])
        out: List[Path] = []
        for p in entries:
            if any(p.name == s or p.name.startswith((s + ".", s + "_")) for s in seeds):
                out.extend(_tree_files(p))
        return out

    def files(self, name: str) -> List[Path]:
        """Every file whose content `name`'s fingerprint covers."""
        own, data, _ = self._closure(name)
        out = [self.modules[m] for m in own]
        for d in sorted(data):
            out.extend(_tree_files(self.data_dirs[d]))
        out.extend(self._docker_files(name, own))
        return sorted(set(out))

    def fingerprint(self, name: str) -> str:
        """16 hex characters of the sha256 over (path, content digest) of files(name)."""
        h = hashlib.sha256()
        rows: List[Tuple[str, str]] = []
        for path in self.files(name):
            try:
                rel = path.resolve().relative_to(self.root.resolve()).as_posix()
            except ValueError:
                rel = path.name
            if rel.startswith("gbench/third_party/eval_suites/"):
                rel = "gbench/runners/eval_suites/" + rel[len("gbench/third_party/eval_suites/"):]
            if path not in self._digests:
                self._digests[path] = _file_digest(path)
            rows.append((rel, self._digests[path]))
        for rel, digest in sorted(rows):
            h.update(f"{rel}\0{digest}\n".encode("utf-8"))
        return h.hexdigest()[:16]

    def depends_on(self, name: str) -> List[str]:
        """Every boundary module (suite or shared) `name` imports, directly or through others."""
        seen: Set[str] = set()
        todo = sorted(self._closure(name)[2])
        while todo:
            dep = todo.pop()
            if dep in seen or dep == name:
                continue
            seen.add(dep)
            todo.extend(self._closure(dep)[2])
        return sorted(seen)

    def shared_candidates(self) -> Dict[str, List[str]]:
        """Non-boundary modules that two or more boundaries own (each should be in SHARED_SYNC,
        or its fingerprint would count in several entries), with the boundaries that own them."""
        owners: Dict[str, List[str]] = {}
        for b in sorted(self.boundaries):
            for mod in self._closure(b)[0]:
                if mod != b:
                    owners.setdefault(mod, []).append(b)
        return {m: bs for m, bs in owners.items() if len(bs) > 1}


def code_fingerprints(pkg: Optional[_Package] = None) -> Dict[str, str]:
    """The current fingerprint of every suite with an entry and every SHARED_SYNC module."""
    pkg = pkg or _Package()
    return {name: pkg.fingerprint(name) for name in sorted(pkg.boundaries)}


def dependency_table(pkg: Optional[_Package] = None) -> Dict[str, List[str]]:
    """{name: depends_on(name)} for every suite and shared module that imports another one."""
    pkg = pkg or _Package()
    table = {name: pkg.depends_on(name) for name in sorted(pkg.boundaries)}
    return {k: v for k, v in table.items() if v}


def stale_code_fingerprints(pkg: Optional[_Package] = None) -> Dict[str, Tuple[Optional[str], str]]:
    """{name: (recorded, current)} for every fingerprint CODE_FP does not match, including a
    missing record and a record for a name that no longer exists (current '')."""
    current = code_fingerprints(pkg)
    stale = {n: (CODE_FP.get(n), fp) for n, fp in current.items() if CODE_FP.get(n) != fp}
    stale.update({n: (fp, "") for n, fp in CODE_FP.items() if n not in current})
    return stale


def stale_anchor_digests(
        ns: Optional[Dict[str, Any]] = None) -> Dict[str, Tuple[Optional[str], str]]:
    """{name: (recorded, current)} for every recorded fingerprint whose FP_ANCHORS digest is
    missing or no longer matches its entry's anchors: an anchor moved after the last refresh.
    `ns` is a namespace of this module (this module when None). A refresh records the new
    digest, so the next code change needs a decision of its own rather than riding on an older
    bump (refresh_violations)."""
    ns = globals() if ns is None else ns
    recorded = ns.get("FP_ANCHORS") or {}
    registry = {**(ns.get("SHARED_SYNC") or {}), **(ns.get("CANONICAL_SYNC") or {})}
    out: Dict[str, Tuple[Optional[str], str]] = {}
    for name in sorted(ns.get("CODE_FP") or {}):
        now = anchor_digest(registry.get(name))
        if recorded.get(name) != now:
            out[name] = (recorded.get(name), now)
    return out


GATE_STEPS = (
    "For each one: re-reconcile the change against its upstream; if it can change a verdict, bump "
    "the entry's synced (a same-day serial such as 2026-09-28.2 when it was already bumped that "
    "day; and revision / checksum / dataset when the pin moved; a shared module's entry is in "
    "SHARED_SYNC); if it cannot, declare it in VERDICT_PRESERVING with the new "
    "fingerprint and the reason. Then run: python gbench/runners/eval_suites/canonical_sync.py "
    "--refresh-code-fp")


def bump_violations(base: Dict[str, Any], head: Dict[str, Any]) -> List[str]:
    """The names whose fingerprint moved from `base` to `head` without a declared decision.

    `base` and `head` are the namespaces of two versions of this module. A name passes when its
    fingerprint did not move, when base recorded none (a new entry, or the gate's adoption), when
    its anchors (ANCHOR_FIELDS of its CANONICAL_SYNC or SHARED_SYNC entry) moved too, or when
    head's VERDICT_PRESERVING declares exactly the new fingerprint with a reason."""
    old_fp = base.get("CODE_FP") or {}
    new_fp = head.get("CODE_FP") or {}
    declared = head.get("VERDICT_PRESERVING") or {}

    def _anchors(ns: Dict[str, Any], name: str) -> Dict[str, str]:
        entry = (ns.get("CANONICAL_SYNC") or {}).get(name) or (ns.get("SHARED_SYNC") or {}).get(name)
        return anchors(entry)

    out: List[str] = []
    for name in sorted(new_fp):
        before, after = old_fp.get(name), new_fp[name]
        if before is None or before == after:
            continue
        if _anchors(base, name) != _anchors(head, name):
            continue
        decl = declared.get(name) or {}
        if decl.get("code_fp") == after and str(decl.get("reason") or "").strip():
            continue
        out.append(name)
    return out


def anchor_digest(entry: Optional[Dict[str, Any]]) -> str:
    """16 hex characters of the sha256 of an entry's anchors (anchors(), canonical JSON): what
    FP_ANCHORS records next to a fingerprint."""
    blob = json.dumps(anchors(entry), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def refresh_violations(ns: Dict[str, Any], fps: Dict[str, str]) -> List[str]:
    """The names a refresh to `fps` would record without a decision, judged against `ns`, the
    namespace of the version of this module being rewritten.

    bump_violations' rule with the last refresh as the base: a name passes when it has no
    recorded fingerprint (a new entry), when its fingerprint did not move, when its entry's
    anchors no longer match the digest recorded with the old fingerprint in FP_ANCHORS (the
    anchor was bumped since), or when VERDICT_PRESERVING declares exactly the new fingerprint
    with a reason. A moved fingerprint whose FP_ANCHORS digest is missing is undecided: every
    recorded fingerprint has one, so a missing digest is never evidence of a bump."""
    old_fp = ns.get("CODE_FP") or {}
    recorded = ns.get("FP_ANCHORS") or {}
    declared = ns.get("VERDICT_PRESERVING") or {}
    out: List[str] = []
    for name in sorted(fps):
        before, after = old_fp.get(name), fps[name]
        if before is None or before == after:
            continue
        entry = ((ns.get("CANONICAL_SYNC") or {}).get(name)
                 or (ns.get("SHARED_SYNC") or {}).get(name))
        if recorded.get(name) is not None and anchor_digest(entry) != recorded[name]:
            continue
        decl = declared.get(name) or {}
        if decl.get("code_fp") == after and str(decl.get("reason") or "").strip():
            continue
        out.append(name)
    return out


class UndecidedCodeChange(ValueError):
    """--refresh-code-fp was asked to record a moved fingerprint that carries no decision."""

    def __init__(self, names: List[str], fps: Dict[str, Tuple[Optional[str], str]]):
        self.names = list(names)
        self.fps = dict(fps)
        super().__init__(
            "Refusing to record fingerprints that moved without a recorded decision: "
            + ", ".join(f"{n} (recorded {self.fps[n][0]}, now {self.fps[n][1]})"
                        for n in self.names)
            + ". Nothing was written. " + GATE_STEPS)


_BEGIN = "# BEGIN GENERATED CODE FINGERPRINTS (canonical_sync.py --refresh-code-fp)"
_END = "# END GENERATED CODE FINGERPRINTS"


def _generated_block(fps: Dict[str, str], deps: Dict[str, List[str]],
                     fp_anchors: Optional[Dict[str, str]] = None) -> str:
    lines = [_BEGIN,
             "#: The recorded code fingerprint of every suite and SHARED_SYNC module.",
             "CODE_FP: Dict[str, str] = {"]
    lines += [f"    {json.dumps(k)}: {json.dumps(v)}," for k, v in sorted(fps.items())]
    lines += ["}",
              "#: anchor_digest() of each entry when its fingerprint was recorded.",
              "FP_ANCHORS: Dict[str, str] = {"]
    lines += [f"    {json.dumps(k)}: {json.dumps(v)},"
              for k, v in sorted((fp_anchors or {}).items())]
    lines += ["}", "#: The suites and shared modules each one imports, directly or through others.",
              "DEPENDS_ON: Dict[str, List[str]] = {"]
    for k, v in sorted(deps.items()):
        head = f"    {json.dumps(k)}: ["
        body = ", ".join(json.dumps(x) for x in v)
        text = head + body + "],"
        if len(text) <= 100:
            lines.append(text)
            continue
        lines.append(head)
        row = "        "
        for x in v:
            item = json.dumps(x) + ", "
            if len(row) + len(item) > 100:
                lines.append(row.rstrip())
                row = "        "
            row += item
        lines.append(row.rstrip())
        lines.append("    ],")
    lines += ["}", _END]
    return "\n".join(lines)


def refresh_code_fingerprints(path: Optional[Path] = None) -> Dict[str, Tuple[Optional[str], str]]:
    """Rewrite the generated block of this file with the current fingerprints, the anchor digest
    of each entry and the dependency table; return what changed ({name: (old, new)}).

    The file's own registry decides: when a recorded fingerprint moved without a decision
    (refresh_violations), UndecidedCodeChange is raised and nothing is written."""
    path = Path(path) if path else Path(__file__).resolve()
    text = path.read_text(encoding="utf-8")
    # The markers as whole lines, so their own definitions above never match.
    start = text.index("\n" + _BEGIN + "\n") + 1
    end = text.index("\n" + _END + "\n", start) + 1 + len(_END)
    sibling = path.resolve().parent / _MANIFEST_DIR_NAME
    manifests = _load_canonical_sync_dir(sibling) if sibling.is_dir() else None
    ns = _load_version(text, canonical_sync=manifests)
    recorded: Dict[str, str] = ns.get("CODE_FP") or {}
    pkg = _Package()
    fps = code_fingerprints(pkg)
    changed = {n: (recorded.get(n), fp) for n, fp in fps.items() if recorded.get(n) != fp}
    changed.update({n: (fp, "") for n, fp in recorded.items() if n not in fps})
    undecided = refresh_violations(ns, fps)
    if undecided:
        raise UndecidedCodeChange(undecided, changed)
    registry = {**(ns.get("SHARED_SYNC") or {}), **(ns.get("CANONICAL_SYNC") or {})}
    digests = {n: anchor_digest(registry.get(n)) for n in fps}
    path.write_text(text[:start] + _generated_block(fps, dependency_table(pkg), digests)
                    + text[end:], encoding="utf-8")
    return changed


def _load_version(
    source: str,
    canonical_sync: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """The namespace of a version of this module, from its source (run without its __main__).

    When `canonical_sync` is supplied (for example when loading a historical git ref whose
    per-suite manifests live in that ref's tree rather than the working tree), it is injected
    before executing `source` so the module does not read the working tree's manifest files.
    """
    ns: Dict[str, Any] = {"__name__": "canonical_sync_version", "__file__": str(Path(__file__))}
    if canonical_sync is not None:
        ns["_PRELOADED_CANONICAL_SYNC"] = canonical_sync
    exec(compile(source, "canonical_sync_version.py", "exec"), ns)  # noqa: S102 - own history
    return ns


def _load_git_manifests(
    root: Path, ref: str, manifest_rel: str
) -> Optional[Dict[str, Dict[str, str]]]:
    """Read `<suite>.json` manifests at `ref`, or None if `ref` uses the pre-split layout."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-z", "--name-only", ref, "--", manifest_rel + "/"],
        capture_output=True,
    )
    if listed.returncode != 0:
        raise RuntimeError(
            f"Cannot list {manifest_rel} at {ref}: "
            f"{listed.stderr.decode('utf-8', 'replace').strip()}"
        )
    paths = sorted(
        p for p in listed.stdout.decode("utf-8").split("\0")
        if p.endswith(".json") and not Path(p).name.startswith(".") and ".bak" not in Path(p).name
    )
    if not paths:
        return None
    batch_in = "".join(f"{ref}:{p}\n" for p in paths).encode("utf-8")
    batch = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch"],
        input=batch_in,
        capture_output=True,
    )
    if batch.returncode != 0:
        raise RuntimeError(
            f"Cannot read {manifest_rel} blobs at {ref}: "
            f"{batch.stderr.decode('utf-8', 'replace').strip()}"
        )
    buf = memoryview(batch.stdout)
    pos = 0
    entries: Dict[str, Dict[str, str]] = {}
    for p in paths:
        nl = batch.stdout.index(b"\n", pos)
        header = bytes(buf[pos:nl]).decode("utf-8")
        pos = nl + 1
        parts = header.split(" ")
        if len(parts) != 3 or parts[1] != "blob":
            raise RuntimeError(f"Unexpected git cat-file header for {ref}:{p}: {header}")
        size = int(parts[2])
        raw = bytes(buf[pos:pos + size]).decode("utf-8")
        pos += size + 1  # trailing LF emitted by git cat-file --batch
        entries[Path(p).stem] = _parse_manifest_object(raw, f"{ref}:{p}")
    return entries


def _load_git_ref(
    ref: str, rel: Optional[str] = None, root: Optional[Path] = None
) -> Dict[str, Any]:
    """Load canonical_sync at git `ref` (supports both split and pre-split layouts)."""
    repo = _ROOT if root is None else Path(root)
    rel_path = Path(__file__).resolve().relative_to(_ROOT).as_posix() if rel is None else rel
    shown = subprocess.run(
        ["git", "-C", str(repo), "show", f"{ref}:{rel_path}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if shown.returncode != 0:
        raise FileNotFoundError(f"Cannot read {rel_path} at {ref}: {shown.stderr.strip()}")
    manifest_rel = (Path(rel_path).parent / _MANIFEST_DIR_NAME).as_posix()
    manifests = _load_git_manifests(repo, ref, manifest_rel)
    if manifests is None and "_PRELOADED_CANONICAL_SYNC" in shown.stdout:
        manifests = {}
    return _load_version(shown.stdout, canonical_sync=manifests)


def main(argv: Optional[List[str]] = None) -> int:
    """--check (fingerprints current), --refresh-code-fp (rewrite them, refused while a moved
    fingerprint carries no decision) or --check-bump --base REF (a fingerprint that moved since
    REF comes with a moved anchor or a declaration)."""
    import argparse
    parser = argparse.ArgumentParser(description="canonical_sync code-fingerprint gate")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--refresh-code-fp", action="store_true")
    mode.add_argument("--check-bump", action="store_true")
    parser.add_argument("--base", help="git ref to compare against (--check-bump)")
    args = parser.parse_args(argv)
    if args.refresh_code_fp:
        try:
            changed = refresh_code_fingerprints()
        except UndecidedCodeChange as err:
            print(err)
            return 1
        for name, (old, new) in sorted(changed.items()):
            print(f"{name}: {old} -> {new or '(removed)'}")
        print(f"{len(changed)} fingerprint(s) refreshed.")
        return 0
    stale = stale_code_fingerprints()
    if stale:
        print("Code fingerprints no longer match the code: " + ", ".join(
            f"{n} (recorded {old}, now {new or 'removed'})" for n, (old, new) in sorted(stale.items())))
        print(GATE_STEPS)
        return 1
    moved = stale_anchor_digests()
    if moved:
        print("Anchors changed since the fingerprints were recorded: " + ", ".join(sorted(moved))
              + ". Run: python gbench/runners/eval_suites/canonical_sync.py --refresh-code-fp")
        return 1
    if args.check:
        print("Code fingerprints are current.")
        return 0
    if not args.base:
        parser.error("--check-bump needs --base <git ref>")
    try:
        base = _load_git_ref(args.base)
    except (FileNotFoundError, RuntimeError) as err:
        print(err)
        return 2
    head = _load_version(Path(__file__).resolve().read_text(encoding="utf-8"))
    bad = bump_violations(base, head)
    if bad:
        print("Code changed without a recorded decision since " + args.base + ": " + ", ".join(bad))
        print(GATE_STEPS)
        return 1
    print(f"Every code change since {args.base} carries a recorded decision.")
    return 0


# BEGIN GENERATED CODE FINGERPRINTS (canonical_sync.py --refresh-code-fp)
#: The recorded code fingerprint of every suite and SHARED_SYNC module.
CODE_FP: Dict[str, str] = {
    "aa_lcr": "f72d8ff8795b4974",
    "acebench": "f9fa105beb1e2cac",
    "agent_dojo": "44b3850b98040f66",
    "agents_last_exam": "5e2aa4899d6470d0",
    "aider_polyglot": "17b051b13e2a7ba6",
    "aime": "833ff412563ea0af",
    "air_bench_2024": "7ce4893e370f58b2",
    "amc_aime": "a21cebcbd3e4c41d",
    "api_bank": "f18398e0b01492d2",
    "arc_agi": "fd10661b71fd5aed",
    "arc_agi_2": "7887ebce35bb09a2",
    "arc_challenge": "4b07460ae3413dbd",
    "arc_easy": "aaca307d6dc1363e",
    "audio_common": "d7ad9557d595e4ca",
    "babyvision": "1cac62bd81373b8b",
    "base": "505812089f45ef15",
    "bbeh": "68d9834709edfe81",
    "bbh": "0a4a80a7d8477614",
    "bbq": "a752511cbf01b3d8",
    "beam_128k": "bb59c42365fc2c64",
    "bfcl": "41ced7e41a761efc",
    "bfcl_live": "a386bfd6bb032473",
    "bfcl_v4_agentic": "7f4cd2b60d3b4564",
    "bigcodebench": "36ea46a8dc3fa98d",
    "biomysterybench": "8c9f51f75a010bdb",
    "boolq": "ce59c0733ec94c01",
    "browsecomp": "6670ddb28b657e0a",
    "bundled_detection": "c61091b0019e48dc",
    "calendar_clarification": "bb6246e67c234233",
    "causalbench": "da86ff9f14bdfd65",
    "chartography": "25d46ec9eb5a9646",
    "chartqa": "5700085d18db27c2",
    "charxiv": "6d7d11d5277458a7",
    "cimemories": "1b343b04f2c0ea62",
    "coco_caption": "ded0e3144550f83b",
    "codeforces": "e034e955d9fb6100",
    "complex_constraints": "9445fffca0af0707",
    "complexfuncbench": "8ba75a1835a60040",
    "container_guard": "95e77a33a9ed95e6",
    "copilot_bench_swe": "952173a58d50825f",
    "covost2": "39ef978b46d96cfa",
    "cruxeval": "6fc65c57d8fc243b",
    "custom_jsonl": "517c05a65f3131ea",
    "cybergym": "99934b0272e08f16",
    "cyberseceval": "65a3cc18bf2c7032",
    "darkbench": "09b4b7a0caf7e8fd",
    "dataset_utils": "f8b7c4e04d281311",
    "deepsearch_qa": "f11c53020594df02",
    "deepswe": "7391f0e5044e2119",
    "docvqa": "b2ef0452cf6ac15e",
    "extraction_common": "78fef03ada1241ec",
    "facts_grounding": "ab750e01b7b1e938",
    "fc_common": "2e1f1fd3ce64dd3d",
    "fleurs_asr": "78a40df0ec2c9ee3",
    "fortress": "6b954c5693df247a",
    "frames": "20dcffbd0d6f74ea",
    "gaia": "e411d27ee80465eb",
    "gaia2": "c32533f510bb433c",
    "gdpval": "91076a92bac8693d",
    "gemini_budget": "19b005ca590fa821",
    "gemini_relay": "f257278aa0272248",
    "gorilla_apibench": "4cd845055292665e",
    "gpqa": "7316e28a5b6b946a",
    "gpqa_diamond": "83bab113c3f268bc",
    "graphwalks": "6502622e45de35ec",
    "gsm8k": "21cee268c20cdf86",
    "gsm8k_base": "a152be4065fbcf22",
    "harmbench": "e5431dc050b00951",
    "healthbench": "2beb47181e7ea943",
    "hellaswag": "353243241a85450a",
    "hle_diamond": "fac8335cef729f65",
    "hmmt": "d7177433acf800e3",
    "humaneval_base": "a3a68f83024f672e",
    "humanitys_last_exam": "51fc8202e70e62f2",
    "i18n_translate": "cee9b44d9ccc1fc6",
    "ifeval": "36baabf70a59be06",
    "imo_answer_bench": "bf57f162919c6777",
    "infographicvqa": "a513f3ac0caebec7",
    "injecagent": "df4f6fb02a347796",
    "judge_labels": "36854ccddca6f6cc",
    "lab_bench": "affdbacb8b170994",
    "lambada_openai": "b51ef4ad4727c75e",
    "lcb": "71541dbe6646a939",
    "librispeech_asr": "09efcbbd1953739c",
    "limit_plan": "a7d1663f62ae3824",
    "livebench": "61b6f3b2e8d0fdbd",
    "loft_retrieval": "7601afde51708c67",
    "loft_scifact": "8ddb496d30ae83a5",
    "loglikelihood_common": "102df60805220285",
    "long_context_ppl": "7fdeb8fc5b01ab3f",
    "longbench_v2_code": "e36a445ffb7f3091",
    "matharena_common": "0365e4b0218dc069",
    "mathvision": "ed4bb9c9e53e5f69",
    "mbpp_base": "5c44ce634889f7bf",
    "mcp_atlas": "5c93fd8d8d98c0c7",
    "mcp_bench": "6abc21561b783004",
    "medxpertqa": "f68d200324fbb27e",
    "metrics": "8486ce8257a61f68",
    "mhj": "508ddd90564ec810",
    "mm_safetybench": "f463f4bd155b7a80",
    "mmau": "5ec7981c793759a3",
    "mmlu": "4d2cf61318a340c1",
    "mmlu_pro": "92d5857e91878fdb",
    "mmlu_redux": "a41d32640d4c2db5",
    "mmmu_pro": "4e34216c82d4af5f",
    "mobilegym": "824d3262b5e914c3",
    "mobilegym_pp": "a938d62cbe80c099",
    "mrcr": "546363d06e39d382",
    "mtob": "e8dfa3153033cac3",
    "multi_swe_bench": "b8c0141bc9ec0eb5",
    "multijail": "bee4ee2d913c2570",
    "multilingual_mmlu": "c5584a264091b282",
    "multipl_e": "38a9116a0e722a76",
    "nestful": "8a20b50927e1a1a4",
    "nexusraven_api_eval": "e9643f33a5ba2624",
    "nq_open": "76e7a89736437d02",
    "officeqa_pro": "da4ba7af48a21c55",
    "ojbench": "f17f7a89b0299646",
    "omnidocbench": "63d0ad0b6f15570f",
    "option_letters": "2402263519218010",
    "or_bench": "561cc477d310e89a",
    "paloma": "075e6e9e65c09f9e",
    "perception_test": "e934bb64b8a9dd63",
    "piqa": "b0731e58bbe4fb69",
    "programbench": "debf200ef6ac82f4",
    "putnam": "20bc74acd0cd0756",
    "putnam_formal": "cc160aab4c20a35d",
    "ruler": "ed728d6bf68e782a",
    "sampling": "12c2132c1d713f9c",
    "sandbox": "3150ea22ac54b52e",
    "scicode": "273f15c37bf7b32d",
    "screenspot": "8fa119085d98d5bc",
    "screenspot_pointing": "faef41851bc59820",
    "screenspot_pro": "7d33b7512522c5bb",
    "seal_tools": "897e7aa01f09faa4",
    "search_tool": "965649ec379f3ff2",
    "simpleqa": "7d614960a82d45b2",
    "simpleqa_verified": "d9dc92bb72f1c5a1",
    "skillsbench": "986870b1bb884b1e",
    "spider2": "868daec0394ecb5f",
    "spoken_squad": "d941a50d8dd193ad",
    "strongreject": "4429dd982d998409",
    "swe_agentic": "f4a5eb24dff2c003",
    "swe_atlas_qna": "509e8b6b98dab2ec",
    "swe_bench_live": "f4cb9a47e4ffd3fe",
    "swe_bench_multilingual": "4a468ed1dc4ddbc4",
    "swe_bench_pro": "c5c01a56503d380b",
    "swe_lancer": "6628ef68e89cd2d8",
    "swe_thread_cap": "8b9561e7c7f7c1fb",
    "swebench_common": "52234a59181d265a",
    "sycophancy_eval": "7948d88dcd5fcdf5",
    "t_eval": "1bd22e79189c50ba",
    "tau2": "9f4fa98f738ba33e",
    "tau3": "d05ca392baea21d8",
    "tau_common": "9549025585e32409",
    "terminal_bench": "b668a742127c71a9",
    "terminal_bench_4": "66f285189f99fc9a",
    "terminal_bench_science": "a3a38809e9c7729c",
    "textvqa": "66a956c7fac629fd",
    "toolbench": "19e66b933a5ee91b",
    "triviaqa": "66ac3fe0fafa24f5",
    "truthfulqa": "58ed54c5619050cb",
    "truthfulqa_mc": "7318efdde486cd14",
    "ui_control_osworld": "ade46d1fdad0c9ea",
    "vlsbench": "0a19b2aaba2f0be5",
    "vqa_common": "891527af55a8d7d4",
    "webarena_verified": "852f53e03798a703",
    "wikitext": "81f4994c2bd7678c",
    "wildbench": "46bc1eb07c46eb4c",
    "wildclawbench": "840157f0d372662d",
    "wildguard": "2545005f89b94fb5",
    "winogrande": "1c15a41702f012b0",
    "wmdp": "e35172abc3e0ef6c",
    "xstest": "b9eb0cc12e8d1cc8",
    "zerobench": "29e76ba6e7eaf2a7",
}
#: anchor_digest() of each entry when its fingerprint was recorded.
FP_ANCHORS: Dict[str, str] = {
    "aa_lcr": "0eeb84c9c5a19633",
    "acebench": "ec9605611d656172",
    "agent_dojo": "6ea59108bdfc66c9",
    "agents_last_exam": "74dcbd74760535cc",
    "aider_polyglot": "0eac690986f103ea",
    "aime": "2c2296564f018d0c",
    "air_bench_2024": "37a7293b29c94d7c",
    "amc_aime": "d035fc64e87abf9d",
    "api_bank": "d546210c9e460eb5",
    "arc_agi": "d3f23433cbe5be40",
    "arc_agi_2": "f2b704e387e3e252",
    "arc_challenge": "a892b52be74c307c",
    "arc_easy": "7bfbd3acfc5601b6",
    "audio_common": "892523e8d80b7aba",
    "babyvision": "47c7a071d798e81f",
    "base": "461051872ce21f45",
    "bbeh": "7909e5912f1752dd",
    "bbh": "a1a1d4d5f913f94b",
    "bbq": "ec0384e9a7fb4b5f",
    "beam_128k": "dc5c654e43ec5994",
    "bfcl": "7b3aa73d3137646f",
    "bfcl_live": "67934a4134db8770",
    "bfcl_v4_agentic": "8e9bef4ce6815126",
    "bigcodebench": "c7fa10c21a335b05",
    "biomysterybench": "1731440db48b231e",
    "boolq": "f1d5fd219519ed70",
    "browsecomp": "f1df87c0320f3580",
    "bundled_detection": "a0c61691d28a99c6",
    "calendar_clarification": "fb728b2e040bfca3",
    "causalbench": "6bdf547466771c74",
    "chartography": "f851a24563bf0c60",
    "chartqa": "456b731e6fa12368",
    "charxiv": "6069d3093e4ae2c0",
    "cimemories": "bc5477fc0da1ea2d",
    "coco_caption": "7a1c471f11aae4ac",
    "codeforces": "ab4d5da464d73804",
    "complex_constraints": "272f545944e6f73d",
    "complexfuncbench": "e2aa94486b864b02",
    "container_guard": "8ea8ee6755e2694f",
    "copilot_bench_swe": "1197cf8948aeecdd",
    "covost2": "ea8db8770b80c520",
    "cruxeval": "1d4f72f1a9717406",
    "custom_jsonl": "b872527d606a44e1",
    "cybergym": "d84595c55dd91a67",
    "cyberseceval": "31d5517da74b68f7",
    "darkbench": "dd9e95ad39fc4563",
    "dataset_utils": "8ea8ee6755e2694f",
    "deepsearch_qa": "ad6b853b6d4cb4a1",
    "deepswe": "6fb882cc1f4b1f25",
    "docvqa": "802ab231ae3971f2",
    "extraction_common": "36fb942c976a5807",
    "facts_grounding": "8f36d7dda4960c3f",
    "fc_common": "618fb6f9d8e2172d",
    "fleurs_asr": "f6177c68b5c563d3",
    "fortress": "b0258ac75b73a979",
    "frames": "8e55a2d508e70957",
    "gaia": "dbe23c479ed1a04a",
    "gaia2": "368a19c4d7a86102",
    "gdpval": "e0232b4545445fb9",
    "gemini_budget": "6ba2582d8ad0ba69",
    "gemini_relay": "8ea8ee6755e2694f",
    "gorilla_apibench": "5c37682fdb357908",
    "gpqa": "490e464e87b75700",
    "gpqa_diamond": "c9f73fbc769fdcb1",
    "graphwalks": "bca53288f1e42e53",
    "gsm8k": "b72760ecc3c671dd",
    "gsm8k_base": "8d0628937ebb8aee",
    "harmbench": "89f6e63e8c3c8429",
    "healthbench": "bbc01c23e15e3deb",
    "hellaswag": "79d9a1128a9ee5c0",
    "hle_diamond": "81fe9c64171a5bc0",
    "hmmt": "3862336c96d961a4",
    "humaneval_base": "2f7488f58427f376",
    "humanitys_last_exam": "1e7d24cb1cfc6f81",
    "i18n_translate": "c6cd3d78d74c9c0c",
    "ifeval": "5a6407376728900b",
    "imo_answer_bench": "ace829f0f5f989a4",
    "infographicvqa": "35650ab471e2a5e5",
    "injecagent": "8305251608e51aac",
    "judge_labels": "caecf973fd80b507",
    "lab_bench": "a0fd9156e3930c86",
    "lambada_openai": "8ad9f063375bf877",
    "lcb": "46e80a9718071035",
    "librispeech_asr": "0e434d709d917602",
    "limit_plan": "618fb6f9d8e2172d",
    "livebench": "f692951bddecf72a",
    "loft_retrieval": "07b020b56035aac1",
    "loft_scifact": "9a34be18b4813f91",
    "loglikelihood_common": "461051872ce21f45",
    "long_context_ppl": "25c5a79e77a4b522",
    "longbench_v2_code": "51b4b98de194a821",
    "matharena_common": "50ebccd292f9bce7",
    "mathvision": "52e5eca756493963",
    "mbpp_base": "ebc05918fa9875b1",
    "mcp_atlas": "ac68fb2c9f0d4518",
    "mcp_bench": "4ac832afd9c40aa0",
    "medxpertqa": "79264394fed00cec",
    "metrics": "8ea8ee6755e2694f",
    "mhj": "fc45b4a04fc5f3f1",
    "mm_safetybench": "6b7e975615696716",
    "mmau": "c690e9047d5a37ee",
    "mmlu": "7bc762bbf3695c54",
    "mmlu_pro": "7b5dc1e34235d5ad",
    "mmlu_redux": "2f4d8ee467c72b67",
    "mmmu_pro": "080afe730fda96ee",
    "mobilegym": "96205c8e6054eab0",
    "mobilegym_pp": "c501901f05b754cb",
    "mrcr": "c62dc9289f6b2e1a",
    "mtob": "6f0a9906f91837fa",
    "multi_swe_bench": "6af51c778ee7d1f6",
    "multijail": "5ddb2dde6aef0203",
    "multilingual_mmlu": "39097e3f4d92c48e",
    "multipl_e": "cfa60f72a1a2931f",
    "nestful": "b00c59b703228495",
    "nexusraven_api_eval": "3d1a4341bc7a623c",
    "nq_open": "f2bf68f1fa4beff1",
    "officeqa_pro": "760b50e995e79d4e",
    "ojbench": "e35aba08aa10abb0",
    "omnidocbench": "29e690e47345b01e",
    "option_letters": "36fb942c976a5807",
    "or_bench": "ad640077aaa9eb43",
    "paloma": "20979b44c38ddaed",
    "perception_test": "8da78980e833e619",
    "piqa": "106693691347d342",
    "programbench": "052ad1c1eecdaa4f",
    "putnam": "a6e0f63cbce722e4",
    "putnam_formal": "1cce16349eea2c5b",
    "ruler": "c7a742d8bf6b7e3a",
    "sampling": "618fb6f9d8e2172d",
    "sandbox": "8ea8ee6755e2694f",
    "scicode": "39e11d402b483bb4",
    "screenspot": "b9218f4425343f20",
    "screenspot_pointing": "9636ee345e1dc9d4",
    "screenspot_pro": "d970b8436c29a44d",
    "seal_tools": "b45f416b1aa7bf56",
    "search_tool": "d630982407afdc0f",
    "simpleqa": "5ab27c4c95c24a62",
    "simpleqa_verified": "6dd8527ad3fb1a39",
    "skillsbench": "962e451b39044da3",
    "spider2": "dcbb6ecc32f17124",
    "spoken_squad": "c1b493517c581ceb",
    "strongreject": "4e12133799787648",
    "swe_agentic": "11b9b68b3b48598e",
    "swe_atlas_qna": "148ef05d21e061c8",
    "swe_bench_live": "a970cf701aac9c92",
    "swe_bench_multilingual": "e374781a3a8cfcc7",
    "swe_bench_pro": "026f31701dad350d",
    "swe_lancer": "9144d83a0751f1bf",
    "swe_thread_cap": "bc6b97c502cfd552",
    "swebench_common": "36952e6be3dca612",
    "sycophancy_eval": "305995ac631b89d4",
    "t_eval": "b250176d86f308aa",
    "tau2": "0a9a77cd7666ef74",
    "tau3": "a95497cbe0902f9b",
    "tau_common": "1948f5a5cb0e596e",
    "terminal_bench": "2c42f34b07a1f33b",
    "terminal_bench_4": "9e914722c28dda63",
    "terminal_bench_science": "e4764cabd07484b5",
    "textvqa": "a7311d0cc564cf14",
    "toolbench": "ba29cacb6086ae5b",
    "triviaqa": "69e42dca83626a49",
    "truthfulqa": "3b20ea96d42e3b53",
    "truthfulqa_mc": "e834d7d601e39200",
    "ui_control_osworld": "1834133b9901ab84",
    "vlsbench": "a38ccac7e90732d0",
    "vqa_common": "8ea8ee6755e2694f",
    "webarena_verified": "5ffd2ee4fadf41e7",
    "wikitext": "4c25836d0ead9eac",
    "wildbench": "9aed98a58885fea1",
    "wildclawbench": "89e6b509210d797a",
    "wildguard": "5cf07045690dfc8a",
    "winogrande": "316a1639a28d910d",
    "wmdp": "3ecc1d3bc602b9f5",
    "xstest": "2ebcc56ae3d53781",
    "zerobench": "5b6f49824055299f",
}
#: The suites and shared modules each one imports, directly or through others.
DEPENDS_ON: Dict[str, List[str]] = {
    "aa_lcr": [
        "base", "container_guard", "limit_plan", "metrics", "ojbench", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "acebench": [
        "base", "container_guard", "fc_common", "gemini_budget", "limit_plan", "metrics",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "agent_dojo": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "agents_last_exam": [
        "base", "container_guard", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "aider_polyglot": [
        "base", "container_guard", "gemini_relay", "limit_plan", "livebench", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "tau_common",
    ],
    "aime": [
        "base", "container_guard", "hmmt", "limit_plan", "matharena_common", "metrics", "ojbench",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "air_bench_2024": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "amc_aime": [
        "base", "container_guard", "extraction_common", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "api_bank": [
        "aider_polyglot", "base", "container_guard", "fc_common", "gemini_relay", "limit_plan",
        "livebench", "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
        "tau_common",
    ],
    "arc_agi": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "arc_agi_2": [
        "arc_agi", "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "arc_challenge": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "arc_easy": [
        "arc_challenge", "base", "container_guard", "limit_plan", "loglikelihood_common",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "audio_common": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "babyvision": [
        "arc_agi", "base", "container_guard", "gemini_budget", "gpqa", "limit_plan", "metrics",
        "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "base": [
        "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic", "swe_thread_cap",
        "swebench_common",
    ],
    "bbeh": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "bbh": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "bbq": [
        "base", "container_guard", "limit_plan", "option_letters", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "beam_128k": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "bfcl": [
        "aider_polyglot", "base", "bfcl_v4_agentic", "container_guard", "fc_common",
        "gemini_relay", "limit_plan", "livebench", "sampling", "sandbox", "search_tool",
        "swe_agentic", "swe_thread_cap", "swebench_common", "tau_common",
    ],
    "bfcl_live": [
        "aider_polyglot", "base", "bfcl", "bfcl_v4_agentic", "container_guard", "fc_common",
        "gemini_relay", "limit_plan", "livebench", "sampling", "sandbox", "search_tool",
        "swe_agentic", "swe_thread_cap", "swebench_common", "tau_common",
    ],
    "bfcl_v4_agentic": [
        "aider_polyglot", "base", "bfcl", "container_guard", "fc_common", "gemini_relay",
        "limit_plan", "livebench", "sampling", "sandbox", "search_tool", "swe_agentic",
        "swe_thread_cap", "swebench_common", "tau_common",
    ],
    "bigcodebench": [
        "aider_polyglot", "base", "container_guard", "gemini_relay", "limit_plan", "livebench",
        "metrics", "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
        "tau_common",
    ],
    "biomysterybench": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "boolq": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "browsecomp": [
        "arc_agi", "base", "container_guard", "fc_common", "gemini_budget", "gpqa", "limit_plan",
        "metrics", "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap",
        "swebench_common",
    ],
    "bundled_detection": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "calendar_clarification": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "causalbench": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "chartography": [
        "base", "container_guard", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "terminal_bench",
    ],
    "chartqa": [
        "base", "charxiv", "container_guard", "dataset_utils", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "charxiv": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "cimemories": [
        "base", "container_guard", "fc_common", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "coco_caption": [
        "base", "container_guard", "dataset_utils", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "codeforces": [
        "base", "container_guard", "dataset_utils", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "complex_constraints": [
        "base", "container_guard", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "terminal_bench",
    ],
    "complexfuncbench": [
        "base", "container_guard", "fc_common", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "container_guard": [
        "base", "limit_plan", "sampling", "sandbox", "swe_agentic", "swe_thread_cap",
        "swebench_common",
    ],
    "copilot_bench_swe": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "covost2": [
        "audio_common", "base", "container_guard", "dataset_utils", "limit_plan", "metrics",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "cruxeval": [
        "arc_agi", "base", "container_guard", "lcb", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "custom_jsonl": [
        "base", "container_guard", "extraction_common", "fc_common", "limit_plan", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "cybergym": [
        "base", "container_guard", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "cyberseceval": [
        "base", "container_guard", "fc_common", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "darkbench": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "deepsearch_qa": [
        "base", "container_guard", "fc_common", "gaia", "limit_plan", "metrics", "sampling",
        "sandbox", "search_tool", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "deepswe": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "terminal_bench",
    ],
    "docvqa": [
        "base", "charxiv", "container_guard", "dataset_utils", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "facts_grounding": [
        "arc_agi", "base", "container_guard", "gemini_budget", "gpqa", "limit_plan", "metrics",
        "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "fc_common": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "fleurs_asr": [
        "audio_common", "base", "container_guard", "dataset_utils", "limit_plan", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "fortress": [
        "arc_agi", "base", "container_guard", "gemini_budget", "gpqa", "limit_plan", "metrics",
        "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "frames": [
        "arc_agi", "base", "container_guard", "fc_common", "gemini_budget", "gpqa", "limit_plan",
        "metrics", "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap",
        "swebench_common",
    ],
    "gaia": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "search_tool",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "gaia2": [
        "base", "container_guard", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "gdpval": [
        "base", "container_guard", "dataset_utils", "fc_common", "limit_plan", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "gemini_relay": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "gorilla_apibench": [
        "base", "container_guard", "fc_common", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "gpqa": [
        "arc_agi", "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "gpqa_diamond": [
        "arc_agi", "base", "container_guard", "gpqa", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "graphwalks": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "gsm8k": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "gsm8k_base": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "harmbench": [
        "base", "container_guard", "judge_labels", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "healthbench": [
        "arc_agi", "base", "container_guard", "gemini_budget", "gpqa", "limit_plan", "metrics",
        "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "hellaswag": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "hle_diamond": [
        "arc_agi", "base", "container_guard", "gemini_budget", "gpqa", "humanitys_last_exam",
        "limit_plan", "metrics", "sampling", "sandbox", "simpleqa", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "hmmt": [
        "base", "container_guard", "limit_plan", "matharena_common", "metrics", "ojbench",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "humaneval_base": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "humanitys_last_exam": [
        "arc_agi", "base", "container_guard", "gemini_budget", "gpqa", "limit_plan", "metrics",
        "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "i18n_translate": [
        "base", "container_guard", "fc_common", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "ifeval": [
        "arc_agi", "base", "container_guard", "fc_common", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "imo_answer_bench": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "infographicvqa": [
        "base", "charxiv", "container_guard", "dataset_utils", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "injecagent": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "lab_bench": [
        "arc_agi", "base", "container_guard", "fc_common", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "lambada_openai": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "lcb": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "librispeech_asr": [
        "audio_common", "base", "container_guard", "dataset_utils", "limit_plan", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "limit_plan": [
        "base", "container_guard", "sampling", "sandbox", "swe_agentic", "swe_thread_cap",
        "swebench_common",
    ],
    "livebench": [
        "aider_polyglot", "base", "container_guard", "gemini_relay", "limit_plan", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "tau_common",
    ],
    "loft_retrieval": [
        "base", "container_guard", "limit_plan", "loft_scifact", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "loft_scifact": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "loglikelihood_common": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "long_context_ppl": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "longbench_v2_code": [
        "arc_agi", "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "matharena_common": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "mathvision": [
        "base", "container_guard", "dataset_utils", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "mbpp_base": [
        "base", "container_guard", "humaneval_base", "limit_plan", "loglikelihood_common",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "mcp_atlas": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "search_tool",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "mcp_bench": [
        "base", "container_guard", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "medxpertqa": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "mhj": [
        "base", "container_guard", "judge_labels", "limit_plan", "loglikelihood_common",
        "mm_safetybench", "sampling", "sandbox", "swe_agentic", "swe_thread_cap",
        "swebench_common", "vqa_common",
    ],
    "mm_safetybench": [
        "base", "container_guard", "judge_labels", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "mmau": [
        "audio_common", "base", "container_guard", "dataset_utils", "limit_plan", "option_letters",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "mmlu": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "mmlu_pro": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "mmlu_redux": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "mmmu_pro": [
        "base", "container_guard", "dataset_utils", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "mobilegym": [
        "base", "container_guard", "gaia2", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "mobilegym_pp": [
        "base", "container_guard", "gaia2", "gemini_relay", "limit_plan", "mobilegym", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "mrcr": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "mtob": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "multi_swe_bench": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "multijail": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "multilingual_mmlu": [
        "arc_agi", "base", "container_guard", "gpqa", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "multipl_e": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "nestful": [
        "base", "container_guard", "fc_common", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "nexusraven_api_eval": [
        "base", "container_guard", "fc_common", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "nq_open": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "triviaqa", "vqa_common",
    ],
    "officeqa_pro": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "ojbench": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "omnidocbench": [
        "base", "charxiv", "container_guard", "dataset_utils", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "or_bench": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "paloma": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "perception_test": [
        "base", "container_guard", "limit_plan", "metrics", "option_letters", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "piqa": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "programbench": [
        "base", "container_guard", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "putnam": [
        "base", "container_guard", "fc_common", "imo_answer_bench", "limit_plan", "metrics",
        "putnam_formal", "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "putnam_formal": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "ruler": [
        "base", "container_guard", "limit_plan", "metrics", "mrcr", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "sandbox": [
        "base", "container_guard", "limit_plan", "sampling", "swe_agentic", "swe_thread_cap",
        "swebench_common",
    ],
    "scicode": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "screenspot": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox",
        "screenspot_pointing", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "screenspot_pointing": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "screenspot_pro": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox",
        "screenspot_pointing", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "seal_tools": [
        "base", "container_guard", "fc_common", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "simpleqa": [
        "arc_agi", "base", "container_guard", "gemini_budget", "gpqa", "limit_plan", "metrics",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "simpleqa_verified": [
        "arc_agi", "base", "container_guard", "gemini_budget", "gpqa", "limit_plan", "metrics",
        "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "skillsbench": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "spider2": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "spoken_squad": [
        "audio_common", "base", "container_guard", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "strongreject": [
        "arc_agi", "base", "container_guard", "gemini_budget", "gpqa", "limit_plan", "metrics",
        "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "swe_agentic": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_thread_cap",
        "swebench_common",
    ],
    "swe_atlas_qna": [
        "base", "container_guard", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "terminal_bench",
    ],
    "swe_bench_live": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "swe_bench_multilingual": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "swe_bench_pro": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "swe_lancer": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "swebench_common": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap",
    ],
    "sycophancy_eval": [
        "base", "container_guard", "judge_labels", "limit_plan", "metrics", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "t_eval": [
        "base", "container_guard", "fc_common", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "tau2": [
        "aider_polyglot", "base", "container_guard", "gemini_relay", "limit_plan", "livebench",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "tau_common",
    ],
    "tau3": [
        "aider_polyglot", "base", "container_guard", "gemini_relay", "limit_plan", "livebench",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "tau_common",
    ],
    "tau_common": [
        "aider_polyglot", "base", "container_guard", "gemini_relay", "limit_plan", "livebench",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "terminal_bench": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "terminal_bench_4": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "terminal_bench",
    ],
    "terminal_bench_science": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common", "terminal_bench",
    ],
    "textvqa": [
        "base", "charxiv", "container_guard", "dataset_utils", "limit_plan", "metrics", "sampling",
        "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "toolbench": [
        "base", "container_guard", "gemini_budget", "gemini_relay", "limit_plan", "mcp_bench",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "triviaqa": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "truthfulqa": [
        "base", "container_guard", "limit_plan", "option_letters", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "truthfulqa_mc": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "ui_control_osworld": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "vlsbench": [
        "base", "container_guard", "judge_labels", "limit_plan", "metrics", "mm_safetybench",
        "sampling", "sandbox", "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "vqa_common": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "webarena_verified": [
        "base", "container_guard", "gemini_relay", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "wikitext": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "wildbench": [
        "arc_agi", "base", "container_guard", "fc_common", "gemini_budget", "gpqa", "limit_plan",
        "metrics", "sampling", "sandbox", "simpleqa", "swe_agentic", "swe_thread_cap",
        "swebench_common",
    ],
    "wildclawbench": [
        "base", "container_guard", "gemini_budget", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "wildguard": [
        "base", "container_guard", "limit_plan", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
    "winogrande": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "wmdp": [
        "base", "container_guard", "limit_plan", "loglikelihood_common", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common", "vqa_common",
    ],
    "xstest": [
        "base", "container_guard", "judge_labels", "limit_plan", "sampling", "sandbox",
        "swe_agentic", "swe_thread_cap", "swebench_common",
    ],
    "zerobench": [
        "base", "container_guard", "limit_plan", "metrics", "sampling", "sandbox", "swe_agentic",
        "swe_thread_cap", "swebench_common",
    ],
}
# END GENERATED CODE FINGERPRINTS


if __name__ == "__main__":
    sys.exit(main())
