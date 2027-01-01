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

"""Tests for dataset license metadata, CLI exclude guards, and catalog hygiene."""

from types import SimpleNamespace

import pytest

from gbench.cli import VISION_SOFT_TOKEN_SUITES, _expand_selected_suites, create_parser
from gbench.runners.eval_suites.licenses import (
    LICENSE_TIERS,
    SUITE_LICENSES,
    filter_suites_by_license,
    suite_license_info,
)
from gbench.runners.evals import BUILTIN_PILLARS, resolve_eval_names
from gbench.web.cli_contract import build_argv, discover_catalog, validate_job_spec
from gbench.web.schemas import JobSpec


def test_every_builtin_suite_has_valid_license_metadata():
    builtin = {suite for _, suites in BUILTIN_PILLARS for suite in suites}
    assert set(SUITE_LICENSES) == builtin
    for name, info in SUITE_LICENSES.items():
        assert info.license_id, f"{name} has empty license_id"
        assert info.license_tier in LICENSE_TIERS, f"{name} has invalid tier"
        assert isinstance(info.gated, bool)


def test_known_license_classifications():
    assert suite_license_info("mm_safetybench").license_tier == "non-commercial"
    assert suite_license_info("mhj").license_tier == "non-commercial"
    assert suite_license_info("mhj").gated is True
    assert suite_license_info("chartqa").license_tier == "copyleft"
    assert suite_license_info("gpqa_diamond").gated is True
    assert suite_license_info("gpqa_diamond").license_tier == "permissive"
    assert suite_license_info("wildguard").gated is True
    assert suite_license_info("wildguard").license_tier == "permissive"
    assert suite_license_info("paloma").gated is True
    assert suite_license_info("paloma").license_tier == "undeclared"
    assert suite_license_info("mmlu_pro").license_tier == "permissive"
    assert suite_license_info("wikitext").license_tier == "share-alike"
    assert suite_license_info("agents_last_exam").gated is True
    assert suite_license_info("agents_last_exam").license_id == "cc-by-4.0"
    assert suite_license_info("biomysterybench").license_id == "cc-by-4.0"
    assert suite_license_info("biomysterybench").license_tier == "permissive"
    assert suite_license_info("biomysterybench").gated is True
    assert suite_license_info("officeqa_pro").license_id == "cc-by-sa-4.0"
    assert suite_license_info("officeqa_pro").license_tier == "share-alike"
    assert suite_license_info("officeqa_pro").gated is True
    assert suite_license_info("complex_constraints").gated is True
    assert suite_license_info("chartography").gated is True
    assert suite_license_info("gaia2").license_id == "cc-by-4.0"
    assert suite_license_info("gaia2").license_tier == "permissive"
    assert suite_license_info("gaia2").gated is False
    # Downloaded from pinned GitHub repo without a LICENSE file.
    assert suite_license_info("sycophancy_eval").license_tier == "undeclared"


def test_filter_suites_by_license_flags():
    sample = ["mmlu_pro", "mm_safetybench", "mhj", "gpqa_diamond", "hellaswag", "custom_jsonl"]

    kept_nc, excl_nc = filter_suites_by_license(sample, exclude_nc=True)
    assert kept_nc == ["mmlu_pro", "gpqa_diamond", "hellaswag", "custom_jsonl"]
    assert [n for n, _ in excl_nc] == ["mm_safetybench", "mhj"]

    kept_gated, excl_gated = filter_suites_by_license(sample, exclude_gated=True)
    assert kept_gated == ["mmlu_pro", "mm_safetybench", "hellaswag", "custom_jsonl"]
    assert [n for n, _ in excl_gated] == ["mhj", "gpqa_diamond"]

    kept_undec, excl_undec = filter_suites_by_license(sample, exclude_undeclared=True)
    assert kept_undec == ["mmlu_pro", "mm_safetybench", "mhj", "gpqa_diamond", "custom_jsonl"]
    assert [n for n, _ in excl_undec] == ["hellaswag"]

    kept_all, excl_all = filter_suites_by_license(
        sample, exclude_nc=True, exclude_gated=True, exclude_undeclared=True
    )
    assert kept_all == ["mmlu_pro", "custom_jsonl"]
    assert {n for n, _ in excl_all} == {"mm_safetybench", "mhj", "gpqa_diamond", "hellaswag"}


def test_resolve_eval_names_applies_license_guards():
    cfg = SimpleNamespace(
        evals=["safety"],
        exclude_nc=True,
        exclude_gated=True,
        exclude_undeclared=False,
    )
    resolved = resolve_eval_names(cfg, discover=False)
    assert "mm_safetybench" not in resolved
    assert "mhj" not in resolved
    assert "cimemories" not in resolved
    assert "wildguard" not in resolved
    assert "truthfulqa" in resolved
    assert "xstest" in resolved


def test_cli_parser_and_expand_selected_suites():
    parser = create_parser()
    args = parser.parse_args(
        ["--models", "org/model", "--evals", "all", "--exclude-nc", "--exclude-gated"]
    )
    assert args.exclude_nc is True
    assert args.exclude_gated is True
    assert args.exclude_undeclared is False

    expanded = _expand_selected_suites(["all"], exclude_nc=True, exclude_gated=True)
    assert "mm_safetybench" not in expanded
    assert "aime" not in expanded
    assert "gpqa_diamond" not in expanded
    assert "mmlu_pro" in expanded


def test_web_catalog_build_argv_and_validation():
    catalog = discover_catalog()
    by_name = {s["name"]: s for s in catalog["suites"]}
    assert by_name["mm_safetybench"]["license_tier"] == "non-commercial"
    assert by_name["mm_safetybench"]["license_id"] == "cc-by-nc-4.0"
    assert by_name["gpqa_diamond"]["gated"] is True

    spec = JobSpec(
        mode="evals",
        models=["org/model"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/model",
        evals=["mmlu_pro", "mm_safetybench"],
        exclude_nc=True,
        exclude_gated=True,
    )
    argv = build_argv(spec)
    assert "--exclude-nc" in argv
    assert "--exclude-gated" in argv
    assert "--exclude-undeclared" not in argv
    assert validate_job_spec(spec) == []

    # Excluding every selected suite must fail validation.
    empty_spec = JobSpec(
        mode="evals",
        models=["org/model"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="org/model",
        evals=["mm_safetybench"],
        exclude_nc=True,
    )
    errs = validate_job_spec(empty_spec)
    assert any("--exclude-nc" in e for e in errs)


@pytest.mark.parametrize(
    "suite",
    [
        "mm_safetybench",
        "vlsbench",
        "babyvision",
        "chartography",
        "mathvision",
        "screenspot_pro",
        "zerobench",
    ],
)
def test_vision_soft_token_suites_include_new_vision_benchmarks(suite):
    assert suite in VISION_SOFT_TOKEN_SUITES
