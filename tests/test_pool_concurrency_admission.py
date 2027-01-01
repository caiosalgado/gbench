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

"""Exercise pool admission and on-disk concurrency shares without subprocesses."""

from pathlib import Path

import pytest

from gbench import pool


class FakeProcess:
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode


def _run_pool(tmp_path, budget, exits, *, suites=("a", "b", "c", "d"),
              metrics_initially_full=False):
    plan = pool.build_plan(suites, 4, {}, env={})
    opts = pool.PoolOptions(parallel=4, pool_concurrency=budget, poll_s=0,
                            scan_s=float("inf"), reap_containers=False)
    processes = {}
    control_files = {}
    spawn_membership = []
    shares_by_poll = []

    def active_suites():
        return tuple(suite for suite, proc in processes.items()
                     if proc.returncode is None)

    def spawn(argv, *, env, **kwargs):
        suite = argv[argv.index("--evals") + 1]
        assert suite not in processes
        proc = processes[suite] = FakeProcess()
        control_file = env.get("GBENCH_POOL_CONCURRENCY_FILE")
        if control_file is not None:
            control_files[suite] = Path(control_file)
        spawn_membership.append(active_suites())
        return proc

    def advance(_delay):
        # run_pool sleeps after publishing shares, so observe the settled files
        # before marking any children as exited for the next poll.
        poll = len(shares_by_poll)
        assert poll < len(exits), "pool did not finish on the scripted polls"
        active = active_suites()
        shares_by_poll.append({
            suite: int(control_files[suite].read_text(encoding="utf-8"))
            if suite in control_files else None
            for suite in active
        })
        for suite in exits[poll]:
            assert suite in active, f"{suite} was not admitted by poll {poll}"
            processes[suite].returncode = 0

    def clock():
        return len(shares_by_poll) * (pool.METRICS_TTL_S + 1)

    def metrics(_url):
        running = 1 if metrics_initially_full and not shares_by_poll else 0
        return f"vllm:num_requests_running {running}\n"

    gate = pool.AdmissionGate("http://stub/metrics", 1, fetch=metrics, clock=clock)
    manifest = pool.run_pool(plan, [], tmp_path, opts, gate=gate, spawn=spawn,
                             clock=clock, sleep=advance, install_signals=False)
    assert {suite: row["exit_code"] for suite, row in manifest["suites"].items()} == {
        suite: 0 for suite in suites
    }
    return spawn_membership, shares_by_poll


def test_budget_two_limits_admission_and_redistributes_shares(tmp_path):
    spawned, shares = _run_pool(tmp_path, 2, [("a",), ("b",), ("c",), ("d",)])

    assert spawned == [("a",), ("a", "b"), ("b", "c"), ("c", "d")]
    assert shares == [{"a": 1, "b": 1}, {"b": 1, "c": 1},
                      {"c": 1, "d": 1}, {"d": 2}]


def test_budget_one_admits_every_suite_serially(tmp_path):
    spawned, shares = _run_pool(tmp_path, 1, [("a",), ("b",), ("c",), ("d",)])

    assert spawned == [("a",), ("b",), ("c",), ("d",)]
    assert shares == [{"a": 1}, {"b": 1}, {"c": 1}, {"d": 1}]


def test_budget_above_parallel_still_respects_parallel_limit(tmp_path):
    suites = ("a", "b", "c", "d", "e")
    spawned, shares = _run_pool(
        tmp_path, 8, [("a",), ("b", "c", "d", "e")], suites=suites,
    )

    assert spawned == [("a",), ("a", "b"), ("a", "b", "c"), ("a", "b", "c", "d"),
                       ("b", "c", "d", "e")]
    assert shares == [{"a": 2, "b": 2, "c": 2, "d": 2}, {"b": 2, "c": 2, "d": 2, "e": 2}]


@pytest.mark.parametrize("budget", [None, 0, -1])
def test_nonpositive_or_unset_budget_preserves_parallel_admission(tmp_path, budget):
    spawned, shares = _run_pool(tmp_path, budget, [("a", "b", "c", "d")])

    assert spawned == [("a",), ("a", "b"), ("a", "b", "c"), ("a", "b", "c", "d")]
    assert shares == [{"a": None, "b": None, "c": None, "d": None}]


def test_metrics_gate_delays_admission_when_a_budget_slot_is_free(tmp_path):
    spawned, shares = _run_pool(
        tmp_path, 2, [(), ("a",), ("b",), ("c",), ("d",)], metrics_initially_full=True,
    )

    assert spawned == [("a",), ("a", "b"), ("b", "c"), ("c", "d")]
    assert shares == [{"a": 2}, {"a": 1, "b": 1}, {"b": 1, "c": 1},
                      {"c": 1, "d": 1}, {"d": 2}]


def test_resource_conflicts_still_block_the_next_suite_under_a_tight_budget(tmp_path):
    spawned, shares = _run_pool(
        tmp_path, 2, [("c",), ("aime",), ("d",), ("hmmt",)],
        suites=("aime", "hmmt", "c", "d"),
    )

    assert spawned == [("aime",), ("aime", "c"), ("aime", "d"), ("d", "hmmt")]
    assert shares == [{"aime": 1, "c": 1}, {"aime": 1, "d": 1},
                      {"d": 1, "hmmt": 1}, {"hmmt": 2}]
