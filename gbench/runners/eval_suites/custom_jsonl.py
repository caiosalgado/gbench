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

"""Generic JSONL Evaluation Suite runner for zero-code custom benchmark evaluation."""

from decimal import Decimal
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
from .base import run_eval_suite, strip_thinking_tags
from .fc_common import base_suite_plan, run_attempts

logger = logging.getLogger(__name__)


def _load_custom_jsonl_samples(
    jsonl_path: Union[str, Path],
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    """Load evaluation samples from a user-provided JSONL file."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Custom JSONL evaluation dataset not found: {path}")

    samples = []
    text_golds = []
    # utf-8-sig drops the byte order mark some Windows tools write; json.loads rejects one.
    with open(path, "r", encoding="utf-8-sig") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            # 1. Format messages
            if "messages" in item and isinstance(item["messages"], list):
                messages = item["messages"]
            elif "prompt" in item:
                messages = [{"role": "user", "content": item["prompt"]}]
            elif "question" in item:
                messages = [{"role": "user", "content": item["question"]}]
            elif "input" in item:
                messages = [{"role": "user", "content": item["input"]}]
            else:
                # A row with nothing to send would silently shrink the denominator.
                raise ValueError(
                    f"custom_jsonl: {path.name} line {idx + 1} has no prompt (one of "
                    "`messages`, `prompt`, `question`, `input`); fix or remove the row")

            # 2. Extract gold answer & eval_type.
            # First PRESENT key wins, by presence not truthiness: an `or` chain dropped a
            # legitimately falsy gold (0, 0.0, "", False) through to the next key and left
            # the row with gold=None, i.e. unscorable (always wrong).
            gold = None
            for _gk in ("gold", "answer", "gold_answer", "target"):
                if _gk in item:
                    gold = item[_gk]
                    break
            eval_type = str(item.get("eval_type") or "contains").lower().strip()
            if eval_type not in EVAL_TYPES + _MC_ALIASES:
                # A misspelled strict type must not fall back to the lenient `contains`.
                raise ValueError(
                    f"custom_jsonl: {path.name} line {idx + 1} has eval_type {eval_type!r}; "
                    f"allowed: {', '.join(EVAL_TYPES + _MC_ALIASES)}")
            gold_str = "" if gold is None else str(gold).strip()
            if (eval_type == "numeric" and gold_str
                    and _numeric_gold(gold_str)[0] is None):
                text_golds.append(idx + 1)
            options = _numeric_options(
                item, eval_type, gold_str, f"{path.name} line {idx + 1}")
            category = str(item.get("category") or item.get("domain") or "default")

            extra = {
                "eval_type": eval_type,
                "category": category,
            }
            # The scorer only receives (response, gold), so a per-row `eval_type` recorded
            # in the sample metadata never reached it: every row was graded with every
            # strategy at once, and `"eval_type": "exact"` still passed on containment.
            samples.append(
                (messages, {_ET_KEY: eval_type, "gold": gold, **options}, extra))
            if limit is not None and len(samples) >= limit:
                break

    if text_golds:
        # Not an error: such a file has always loaded, like one with rows that
        # have no gold.
        logger.warning(
            f"custom_jsonl: {path.name} has numeric rows whose gold is not one "
            "number, matched as text instead; line(s) "
            f"{', '.join(map(str, text_golds))}")
    logger.info(f"Loaded {len(samples)} custom evaluation samples from {path.name}")
    return samples


_ET_KEY = "__gbench_eval_type"

#: `eval_type` values a row may declare. `contains` stays the default so existing files
#: score exactly as before; the others narrow the check to what the row asked for.
EVAL_TYPES = ("contains", "exact", "numeric", "multiple_choice")
#: Accepted spellings of `multiple_choice`.
_MC_ALIASES = ("mc", "letter")


#: A gold that is a number and nothing else. A sign, commas, decimals, an
#: exponent, a percent sign and a currency symbol ($, cent, pound, yen, euro,
#: rupee) are allowed; a unit, a scale word or a letter is not.
_CURRENCY = "[$\u00a2\u00a3\u00a5\u20ac\u20b9]"
_NUMERIC_GOLD_RE = re.compile(
    rf"[-+]?\s*{_CURRENCY}?\s*[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)"
    rf"(?:[eE][-+]?\d+)?\s*(?:%|{_CURRENCY})?", re.ASCII)


#: Hyphen-minus and the Unicode minus sign.
_MINUS = "[-\u2212]"
#: Currency between a minus and its number (-$5, -US$5, -USD 5); LaTeX
#: escapes the dollar sign.
_CODE = "(?:USD|EUR|GBP|JPY|CNY|INR|CAD|AUD|CHF|Rs)"
_MONEY = rf"(?:{_CODE}|[A-Z]{{0,3}}\\?{_CURRENCY})\s?"
#: A group has exactly three digits and the first does not start with 0, so
#: 20,3000 and 0,125 are lists.
_GROUPED = r"(?!0)\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?"
#: A number in a text: comma-grouped thousands (299,792,458 or 1,234.5) read
#: as one number, else a plain integer or decimal, with its exponent if any.
#: `label`: a word that starts with a letter and holds digits (Q3, v1.2,
#: GPT-4). Not a label: a currency code (USD500), a factor (x3), a LaTeX
#: command (\approx41), grouped thousands (SEK1,200).
#: `joined`: a hyphen after a digit, a letter or a percent sign (10-20,
#: 2025-12-23), which is not a minus.
#: Unlike _NUMERIC_GOLD_RE this has no re.ASCII: a reply may write its number
#: in another script's digits (Arabic-Indic, full-width), which float() reads,
#: and a no-break space may stand between a currency and its number.
_NUMBER_RE = re.compile(
    rf"(?<![A-Za-z\d\\])(?!(?:{_CODE}|[xX])\d)"
    rf"(?P<label>[A-Za-z]+(?!{_GROUPED})[-_]?\d[A-Za-z\d]*(?:\.\d+)*)"
    rf"|(?:(?P<joined>(?:(?<=[A-Za-z\d%])|(?<=\d{_CURRENCY}))-)"
    rf"|(?P<sign>(?<![A-Za-z\d%])(?<!\d{_CURRENCY}){_MINUS})(?:{_MONEY})?)?"
    rf"(?P<num>{_GROUPED}|\d*\.?\d+)(?P<exp>[eE][-+]?\d+(?![A-Za-z]*\d))?")

#: What may separate the digit groups of a gold: 1,200; 1 200; 1'200; 1_200;
#: LaTeX 1{,}200 and 1\,200.
_GOLD_SEPARATOR = r"(?:\{,\}|\\,|[\s,'_\u2019])"
_GOLD_RUN_RE = re.compile(rf"\d+(?:{_GOLD_SEPARATOR}\d+)+")
#: A run that is one number: groups of three after the first, all with the
#: same separator. 85,90,100; 1,2; 1234,567 and 1,200 300 are not.
_GOLD_THOUSANDS_RE = re.compile(
    rf"(?!0)\d{{1,3}}(?P<sep>{_GOLD_SEPARATOR})\d{{3}}(?:(?P=sep)\d{{3}})*")


def _numbers(text: str) -> List[float]:
    """The numbers in `text`. One with commas is read both ways: as one
    comma-grouped number (299,792,458) and as a list (85,90,100). The digits
    of a label (Q3) count only when the text has no other number."""
    values: List[float] = []
    labels: List[float] = []
    for m in _NUMBER_RE.finditer(text.replace("{,}", ",")):
        if m["joined"]:
            continue
        if m["label"]:
            labels += map(float, re.findall(r"\d*\.?\d+", m["label"]))
            continue
        sign = -1.0 if m["sign"] else 1.0
        parts = m["num"].split(",")
        values.append(sign * float("".join(parts) + (m["exp"] or "")))
        if len(parts) > 1:
            values.append(sign * float(parts[0]))
            values += map(float, parts[1:])
    return values or labels


def _numeric_gold(gold_str: str) -> Tuple[Optional[float], bool]:
    """The number a `numeric` gold stands for, and whether it is also text.

    A gold is a number when it holds exactly one, whatever the unit
    (5 percent, -$1,200, 1.2e6). Any other gold (10-20, 85,90,100, Q3 2025,
    N/A) has no number and is text only; a lone label (Q3) and thousands
    separated by something else than a comma (1 200) are both. (100,200) and
    (1,200) have the same shape, so brackets do not make a list."""
    found = list(_NUMBER_RE.finditer(gold_str))
    as_text = len(found) != 1 or bool(found[0]["label"])
    # Only where a number starts: not in Q3 200, 2e3 400 or 1.200 300.
    starts = {m.start("num") for m in found}
    text = _GOLD_RUN_RE.sub(
        lambda run: re.sub(r"\D", "", run[0]) if run.start() in starts
        and _GOLD_THOUSANDS_RE.fullmatch(run[0]) else run[0], gold_str)
    found = list(_NUMBER_RE.finditer(text))
    if len(found) != 1:
        return None, as_text
    m = found[0]
    if m["label"]:
        values = _numbers(text)
        return (values[0] if len(values) == 1 else None), as_text
    # A gold may space its minus ("- 1,200"); in a reply that is a bullet or a
    # subtraction.
    negative = re.search(
        rf"(?<![A-Za-z\d%]){_MINUS}\D*$", text[:m.start("num")])
    value = float(m["num"] + (m["exp"] or ""))
    return (-value if negative else value), as_text


def _numeric_options(item: Dict[str, Any], eval_type: str, gold_str: str,
                     where: str) -> Dict[str, Any]:
    """The row's `answer_from` and `tolerance`, those that are set (null is
    not set). They are refused where they could not be applied."""
    options = {key: item[key] for key in ("answer_from", "tolerance")
               if item.get(key) is not None}
    if not options:
        return options
    names = " and ".join(f"`{key}`" for key in options)
    if eval_type != "numeric":
        raise ValueError(f"custom_jsonl: {where} has {names} with eval_type "
                         f"{eval_type!r}; only numeric rows take it")
    if options.get("answer_from", "final") != "final":
        raise ValueError(f"custom_jsonl: {where} has answer_from "
                         f"{options['answer_from']!r}; allowed: 'final'")
    tolerance = options.get("tolerance", 0)
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not 0 <= tolerance < math.inf):
        raise ValueError(f"custom_jsonl: {where} has tolerance {tolerance!r}; "
                         "it must be a finite number, zero or more")
    gold_num = _numeric_gold(gold_str)[0]
    if gold_num is None or math.isinf(gold_num):
        raise ValueError(f"custom_jsonl: {where} has {names} but its gold "
                         f"{gold_str!r} is not one number")
    return options


#: What introduces a stated answer: "Answer:" (also **Answer**: and
#: **Answer:**), or "answer is" directly before a number. Stricter than
#: extraction_common.anchored_span, for which "The answer is based on 120
#: deals" or "The best option is ..." after "Answer: 25" is the answer.
_STATED_RE = re.compile(
    r"(?:\b|final)answer(?:\*{0,3}\s*[:=]\*{0,3}\s*"
    rf"|\s+is:?\*{{0,3}}\s+(?=[^\w\n]{{0,9}}(?:{_MONEY})?\d))", re.IGNORECASE)


def _final_number(resp: str) -> Optional[float]:
    """The number `resp` states as its final answer, or None.

    It is read from the last \\boxed{}, else from the line after the last
    _STATED_RE, else from the whole reply. That text must hold exactly one
    number: picking one of several would be a guess, and could pass a number
    of the working. As in _numbers, the digits of a label count only when
    there is no other number."""
    from .extraction_common import boxed_values
    boxed = boxed_values(resp)
    text = boxed[-1] if boxed else resp.rstrip()
    if not boxed:
        ends = [m.end() for m in _STATED_RE.finditer(text)
                if m.end() < len(text)]
        if ends:
            text = text[ends[-1]:].split("\n", 1)[0]
    text = text.replace("{,}", ",")
    found = [m for m in _NUMBER_RE.finditer(text) if not m["label"]]
    if not found:
        labels = _numbers(text)
        return labels[0] if len(labels) == 1 else None
    if len(found) > 1 or found[0]["joined"]:
        return None
    m = found[0]
    value = float(m["num"].replace(",", "") + (m["exp"] or ""))
    return -value if m["sign"] else value


def _final_match(resp: str, gold_str: str,
                 tolerance: Optional[float]) -> bool:
    """The final answer `resp` states equals the gold."""
    gold_num = _numeric_gold(gold_str)[0]
    stated = _final_number(resp)
    return (gold_num is not None and stated is not None
            and _close(stated, gold_num, tolerance))


def _close(number: float, gold: float, tolerance: Optional[float]) -> bool:
    """Within 1e-4, or at most the row's `tolerance` away, compared as the
    decimals that were written: as floats 25.05 is over 0.05 from 25."""
    if tolerance is None:
        return abs(number - gold) < 1e-4
    return (abs(Decimal(str(number)) - Decimal(str(gold)))
            <= Decimal(str(tolerance)))


def _numeric_match(resp: str, gold_str: str,
                   tolerance: Optional[float] = None) -> bool:
    """Some number in `resp` equals the gold within 1e-4, or within the row's
    `tolerance`. A gold that is not one number passes when the response holds
    it as a whole token that is not part of a longer number."""
    if resp.lower() == gold_str.lower():
        return True
    gold_num, as_text = _numeric_gold(gold_str)
    if as_text and re.search(
            rf"(?<![\w\u2212-])(?<!{_CURRENCY})(?<!\d[.,/:])"
            + re.escape(gold_str) + r"(?!\w|[-.,/:\u2212]\d)",
            resp, re.IGNORECASE):
        return True
    return gold_num is not None and any(
        _close(n, gold_num, tolerance) for n in _numbers(resp))


def _contains_match(resp: str, gold_str: str) -> bool:
    """The gold as a whole token of the response, case-insensitively: no letter, digit or
    underscore right before or after it (so `Au` is not found in `because`, nor `4` in `14`)."""
    return re.search(r"(?<!\w)" + re.escape(gold_str) + r"(?!\w)", resp,
                     re.IGNORECASE) is not None


def _mc_match(resp: str, gold_str: str) -> bool:
    if not (len(gold_str) == 1 and gold_str.isalpha()):
        return False
    from .extraction_common import last_mc_letter
    picked = last_mc_letter(resp, letters="ABCDEFGHIJ")
    return bool(picked) and picked.lower() == gold_str.lower()


def _eval_custom_jsonl(response_text: str, gold_answer: Any) -> bool:
    """Score one row with the strategy the row declares in `eval_type`.

    Every strategy used to be tried on every row and any hit passed, so a row marked
    `"eval_type": "exact"` still passed on a substring. `contains` matches the gold as a whole
    token (_contains_match), so a short gold such as `4` or `Au` is not matched inside `14` or
    `because`.
    """
    eval_type = "contains"
    answer_from = tolerance = None
    if isinstance(gold_answer, dict) and _ET_KEY in gold_answer:
        answer_from = gold_answer.get("answer_from")
        tolerance = gold_answer.get("tolerance")
        eval_type = str(gold_answer.get(_ET_KEY) or "contains").lower().strip()
        gold_answer = gold_answer.get("gold")

    if not response_text or gold_answer is None:
        return False
    resp = response_text.strip()
    gold_str = str(gold_answer).strip()
    if not gold_str:
        return False

    if eval_type == "exact":
        return resp.lower() == gold_str.lower()
    if eval_type == "numeric":
        if answer_from == "final":
            return _final_match(resp, gold_str, tolerance)
        return _numeric_match(resp, gold_str, tolerance)
    if eval_type in ("multiple_choice",) + _MC_ALIASES:
        return _mc_match(resp, gold_str)

    # Default `contains`: exact, then the gold as a whole token, then the type-appropriate check.
    if resp.lower() == gold_str.lower() or _contains_match(resp, gold_str):
        return True
    if _mc_match(resp, gold_str):
        return True
    # Only for a gold that is a number: the digits of "$2.5 million" or "Q3"
    # alone passed "$2.5 billion" and "in Q2, when 3 deals closed".
    if _NUMERIC_GOLD_RE.fullmatch(gold_str) is None:
        return False
    return _numeric_match(resp, gold_str)


def _count_no_final_answer(traces: List[Dict[str, Any]]) -> int:
    """How many replies to `answer_from` rows state no final answer. A request
    that failed or came back empty is counted by base instead."""
    return sum(
        1 for t in traces
        if (t.get("gold_answer") or {}).get("answer_from")
        and not t.get("scoring_excluded")
        and str(t.get("response_text") or "").strip()
        and _final_number(strip_thinking_tags(t["response_text"])) is None)


def run_custom_jsonl(
    jsonl_path: Union[str, Path],
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run native evaluation on a user-provided JSONL benchmark file."""
    path = Path(jsonl_path)
    eval_name = path.stem.lower()
    # Base shards the full ordered dataset before drawing a stratified subset.
    samples = _load_custom_jsonl_samples(path)
    limit = kwargs.get("limit")
    attempts = run_attempts(kwargs)
    limit_plan = base_suite_plan(eval_name, samples, limit, attempts)
    result = run_eval_suite(
        eval_name=eval_name,
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=samples,
        eval_fn=_eval_custom_jsonl,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=limit,
        limit_seed="custom_jsonl",  # Renaming the file must keep the same rows.
        attempt_count=attempts,
        max_output_tokens=kwargs.get("max_output_tokens"),
    )
    traces = result.get("sample_traces") or []
    if any((t.get("gold_answer") or {}).get("answer_from") for t in traces):
        missing = _count_no_final_answer(traces)
        result["no_final_answer_responses"] = missing
        if missing:
            logger.warning(
                f"[{eval_name}] {missing} reply(ies) state no single final "
                "answer, scored as incorrect (no_final_answer_responses)")
    result["eval_limit_plan"] = limit_plan
    result["metric"] = "accuracy"
    result["leaderboard_comparable"] = False
    result["leaderboard_comparable_reason"] = (
        "user-supplied custom JSONL dataset (no public leaderboard)"
    )
    return result
