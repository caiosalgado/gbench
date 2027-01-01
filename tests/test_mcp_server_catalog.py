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

"""gbench-mcp's catalog of suites (gbench/mcp_server/catalog.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gbench.mcp_server import catalog
from gbench.mcp_server.catalog import list_benchmarks

REPO = Path(__file__).resolve().parents[1]


def _requires(name: str) -> list[str]:
    [row] = list_benchmarks(names=[name])["benchmarks"]
    return row["requires"]


def test_without_a_filter_the_suites_are_indexed_by_pillar():
    out = list_benchmarks()
    assert out["total"] > 100 and "benchmarks" not in out
    names = {n for suites in out["pillars"].values() for n in suites}
    assert len(names) == out["total"]
    assert len(json.dumps(out)) < 8000, "the index stays short"


def test_a_pillar_filter_matches_part_of_its_name():
    rows = list_benchmarks(pillar="tool use and agentic")["benchmarks"]
    assert rows
    assert {r["pillar"] for r in rows} == {"TOOL USE & AGENTIC WORKFLOWS"}


def test_an_unknown_pillar_names_the_pillars():
    with pytest.raises(ValueError, match="pillars: GENERAL KNOWLEDGE"):
        list_benchmarks(pillar="cooking")


def test_filters_combine():
    out = list_benchmarks(pillar="coding", query="swe")
    assert out["total"] == len(out["benchmarks"]) > 0
    assert all("CODING" in r["pillar"] for r in out["benchmarks"])


def test_requirements_come_from_the_registries():
    assert _requires("gsm8k") == []
    assert "docker_image" in _requires("terminal_bench")
    assert "gemini_api_key" in _requires("healthbench")
    assert "tool_calling" in _requires("bfcl")


def test_every_suite_scored_by_loglikelihood_requires_logprobs():
    scorers = (
        "score_multiple_choice(",
        "score_continuation_echo(",
        "score_rolling_loglikelihood(",
        "echo_payload(",
    )
    suites = REPO / "gbench" / "runners" / "eval_suites"
    found = {
        path.stem
        for path in suites.glob("*.py")
        if path.stem != "loglikelihood_common"
        and any(s in path.read_text(encoding="utf-8") for s in scorers)
    }
    assert found <= catalog.COMPLETION_LOGPROB_SUITES
    assert "completions_logprobs" in _requires("hellaswag")


def test_every_guide_exists():
    for suite in catalog._catalog()["suites"]:
        guide = catalog._describe(suite)["guide"].rsplit("/", 1)[1]
        assert (REPO / "docs" / "evals" / guide).is_file(), guide


def test_a_renamed_suite_is_found_by_its_old_name():
    [row] = list_benchmarks(names=["bfcl_v3_live"])["benchmarks"]
    assert row["name"] == "bfcl_live"


def test_an_unknown_name_suggests_the_closest():
    with pytest.raises(ValueError, match="gsm8k"):
        list_benchmarks(names=["gsm8"])


def test_detail_describes_every_suite():
    out = list_benchmarks(detail=True)
    assert len(out["benchmarks"]) == out["total"] > 100
