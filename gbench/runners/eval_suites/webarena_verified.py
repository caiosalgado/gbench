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

"""WebArena-Verified: 812 web tasks on six self-hosted sites, done in a real browser.

ServiceNow's audited version of WebArena (github.com/ServiceNow/webarena-verified). The served
model drives Chromium through BrowserGym's `webarena_verified` benchmark with AgentLab's
GenericAgent, in a local image (gbench/docker/webarena_verified.Dockerfile). webarena-verified's
own evaluators score the final answer and the browser's network trace. There is no judge model.

The tasks change the sites: they place orders, write posts and open issues. So each run starts
its own containers from the pinned upstream images and removes them at the end. They are on a
Docker network without internet access, and gBench's relay at its gateway passes the agent's
requests on to the model.

Sampling: AgentLab's agent sends temperature 0.1 and max_tokens 4096. The temperature follows
gBench's rule instead: 1.0 with `--thinking`, 0.0 without. `--temperature` overrides it, and
`GBENCH_WEBARENA_VERIFIED_TEMPERATURE` overrides both. max_tokens is AgentLab's 4096, or the run's
`--max-output-tokens` with `--thinking`.

The operator pulls the site images (docs/evals/webarena_verified.md); gBench never does.
GBENCH_WEBARENA_SITES=shopping,shopping_admin,... runs the tasks that need only these sites.
"""
import atexit
import json
import logging
import os
import subprocess
import tempfile
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from . import container_guard, gemini_relay
from .base import (OfficialSampling, add_comparability_reason, current_shard, endpoint_api_key,
                   finalize_shard_fields, get_run_knob, record_shard,
                   resolve_official_sampling, resolve_token_budget)
from .limit_plan import eval_limit_plan
from .sampling import shard_select, stratified_sample
from .swebench_common import (EndpointRelay, harness_errors_text, infra_required,
                              mark_harness_error, record_harness_errors, relay_result_reasons,
                              scored_headline, withhold_on_error)

logger = logging.getLogger("gbench.eval.webarena_verified")

EVAL = "webarena_verified"
DOCS_URL = "docs/evals/webarena_verified.md"
IMAGE = "gbench-webarena-verified:1.2.3"
BUILD = f"docker build -t {IMAGE} -f gbench/docker/webarena_verified.Dockerfile gbench/docker"
#: sha256 of webarena-verified.json in webarena-verified 1.2.3.
DATASET_SHA256 = "d65275660814663375028e9017e1f929e3c38321041b125795e2713b52243d30"
FULL_TASKS = 812
#: LAUNCHER in gbench/docker/webarena_verified_run.py.
LAUNCHER = 1


class Site(NamedTuple):
    """One site as webarena-verified's own CLI starts it (environments/container/config.py)."""
    image: str
    port: int = 80
    path: str = ""                          # what follows the address in WA_<SITE>
    volumes: Tuple[Tuple[str, str], ...] = ()
    platform: str = "linux/amd64"


SITES: Dict[str, Site] = {
    "shopping": Site(
        "am1n3e/webarena-verified-shopping@sha256:"
        "3e8cb9b945ea9b1c94ab26dba53e8d12dd0406abbf4bf686fd3bb2b6a5908feb"),
    "shopping_admin": Site(
        "am1n3e/webarena-verified-shopping_admin@sha256:"
        "d0531dd27ed98d0c459ff9e88118bf2ed8b660b0ed99c38837db46c065a5be13", path="/admin"),
    "reddit": Site(
        "am1n3e/webarena-verified-reddit@sha256:"
        "0594908059a03e5f610005689440a95c05e776e734006197c7b1eba12734cb46"),
    "gitlab": Site(
        "am1n3e/webarena-verified-gitlab@sha256:"
        "673ba94d757c5b3f4bb55751ad8b745a33bad2b987349322403cbc41035a92e0", port=8023),
    "wikipedia": Site(
        "am1n3e/webarena-verified-wikipedia@sha256:"
        "8c52e6cc8b7cc6f77daaf279929517399b1889bd02b09a257ebd465364ad387d", port=8080,
        path="/wikipedia_en_all_maxi_2022-05/A/User:The_other_Kiwix_guy/Landing",
        volumes=(("$GBENCH_WEBARENA_WIKIPEDIA_DIR", "/data:ro"),),
        platform="linux/arm64"),            # the only one published (upstream issue #41)
    "map": Site(
        "am1n3e/webarena-verified-map@sha256:"
        "c769aa312c979d68e696dace7049d58eeeb016ce608f0f8779a181bf3714206f", port=8080,
        volumes=tuple((f"webarena_verified_map_{name}", path) for name, path in (
            ("tile_db", "/data/database"), ("routing_car", "/data/routing/car"),
            ("routing_bike", "/data/routing/bike"), ("routing_foot", "/data/routing/foot"),
            ("nominatim_db", "/data/nominatim/postgres"),
            ("nominatim_flatnode", "/data/nominatim/flatnode"),
            ("website_db", "/var/lib/postgresql/14/main"), ("tiles", "/data/tiles"),
            ("style", "/data/style")))),
}

WIKIPEDIA_FILE = "wikipedia_en_all_maxi_2022-05.zim"
#: AgentLab's max_new_tokens for AGENT_4o, and its max_total_tokens, which is used when the served
#: window is not known.
AGENT_MAX_NEW_TOKENS = 4096
AGENT_WINDOW = 128_000
SAMPLING = OfficialSampling(
    reference="AgentLab 0.4.2, AGENT_4o (GenericAgent): temperature 0.1, max_new_tokens 4096",
    temperature=0.1, max_tokens=AGENT_MAX_NEW_TOKENS)
#: AgentLab's limit for a prompt. With less room it cuts the pages shorter.
AGENT_PROMPT_TOKENS = 40_000
MIN_PROMPT_TOKENS = 8_000
#: The tasks of one site run one after the other (BrowserGym's dependency graph), so more
#: browsers than this would wait.
MAX_BROWSERS = 5
LABEL = ("--label", f"org.gbench.suite={EVAL}")
#: How often a run looks whether it was asked to stop.
STOP_POLL_S = 1.0


def selected_sites() -> List[str]:
    """The sites whose tasks run: GBENCH_WEBARENA_SITES (comma-separated), else all six."""
    names = [n.strip() for n in (os.environ.get("GBENCH_WEBARENA_SITES") or "").split(",")]
    names = [n for n in names if n]
    unknown = sorted(set(names) - set(SITES))
    if unknown:
        raise ValueError(f"GBENCH_WEBARENA_SITES names unknown site(s) {', '.join(unknown)} "
                         f"(the sites are {', '.join(SITES)})")
    return [s for s in SITES if s in names] if names else list(SITES)


def _docker(*args: str, timeout: float = 120) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)


def _exists(kind: str, name: str) -> bool:
    return _docker(kind, "inspect", name).returncode == 0


def check_webarena_verified_prerequisites() -> Tuple[bool, str]:
    """(whether the suite can run on this host, what is missing)."""
    try:
        if _docker("version").returncode != 0:
            return False, "it needs Docker, and `docker version` cannot reach the daemon."
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, f"it needs Docker ({type(e).__name__}: {e})."
    if not _exists("image", IMAGE):
        return False, f"the image {IMAGE} is missing. Build it: {BUILD}"
    sites, todo = selected_sites(), []
    images = [SITES[s] for s in sites if not _exists("image", SITES[s].image)]
    if images:
        todo.append("pull the site images: docker pull --platform " +
                    " && docker pull --platform ".join(f"{s.platform} {s.image}" for s in images))
    if "wikipedia" in sites and not os.path.isfile(os.path.join(
            os.environ.get("GBENCH_WEBARENA_WIKIPEDIA_DIR") or "", WIKIPEDIA_FILE)):
        todo.append(f"set GBENCH_WEBARENA_WIKIPEDIA_DIR to the folder with {WIKIPEDIA_FILE}")
    volumes = [v for s in sites for v, _ in SITES[s].volumes if not v.startswith("$")]
    volumes = [v for v in volumes if not _exists("volume", v)]
    if volumes:
        todo.append(f"create the map's Docker volumes ({', '.join(volumes)})")
    if todo:
        return False, ("sites are missing. Name the sites that you have in GBENCH_WEBARENA_SITES, "
                       f"or {'; '.join(todo)}.")
    return True, ""


def select_tasks(tasks: Sequence[Dict[str, Any]], sites: Sequence[str],
                 limit: Optional[int]) -> List[Dict[str, Any]]:
    """This run's tasks: those that need only `sites`, then this node's shard of them, then the
    --eval-limit draw, spread over the sites. Each gets a `category`, the sites it needs."""
    rows = [{**t, "category": "+".join(sorted(t["sites"]))} for t in tasks
            if set(t["sites"]) <= set(sites)]
    shard = current_shard()
    if shard and shard.partial:
        rows = list(shard_select(rows, (shard.index, shard.count)))
    return list(stratified_sample(rows, limit, key_fn=lambda t: t["category"], seed=EVAL))


def site_address(name: str) -> str:
    port = SITES[name].port
    return f"http://{name.replace('_', '-')}.test" + ("" if port == 80 else f":{port}")


def _remove(*command: str) -> None:
    """Run a `docker rm` command. A failure is logged, so that the run keeps its result."""
    for _ in range(10):
        try:
            proc = _docker(*command, timeout=600)
            problem = proc.stderr.strip()[-300:] if proc.returncode else ""
        except (OSError, subprocess.TimeoutExpired) as e:
            problem = f"{type(e).__name__}: {e}"
        if "active endpoints" not in problem:
            break
        time.sleep(1)  # the container of an interrupted metadata check is still on the network
    if problem:
        logger.warning("[%s] `docker %s` failed: %s", EVAL, " ".join(command), problem)


class Cleanup:
    """Runs `action` once: when it is called, or else when gBench exits. With --suite-timeout the
    suite is in a thread that the exit doesn't wait for. A second caller waits for the first."""

    def __init__(self, action: Callable[[], None]) -> None:
        self.action, self.lock, self.done = action, threading.Lock(), False
        atexit.register(self)
        try:
            self.check()
        except RuntimeError:
            self.cancel()
            raise

    def check(self) -> None:
        """Raise after a stop. Called under `lock`, like the start that follows, so that the exit
        can't run `action` in between."""
        from ...utils.process_groups import stop_requested
        # A hook that is registered once the exit has begun never runs.
        if self.done or stop_requested() or not threading.main_thread().is_alive():
            raise RuntimeError(f"{EVAL} was stopped (--suite-timeout or a signal)")

    def __call__(self) -> None:
        with self.lock:
            if not self.done:
                self.action()
                self.done = True
        self.cancel()

    def cancel(self) -> None:
        atexit.unregister(self)


class RunningSites:
    """The sites' containers, on a Docker network without a way out. `network` is its name."""

    def __init__(self, sites: Sequence[str], base: str) -> None:
        self.sites, self.base, self.network = list(sites), base, f"{base}-net"
        self.started: List[str] = []

    def _start(self, what: str, *args: str) -> None:
        with self.remove.lock:
            self.remove.check()
            proc = _docker(*args, timeout=600)
            if proc.returncode != 0:
                self.remove.check()  # a signal to the process group ends the docker client too
                raise infra_required(
                    EVAL, f"{what} failed: {(proc.stderr or proc.stdout).strip()[-300:]}", DOCS_URL)

    def _remove_all(self) -> None:
        if self.started:
            _remove("rm", "-f", "-v", *self.started)
        _remove("network", "rm", self.network)

    def __enter__(self) -> "RunningSites":
        self.remove = Cleanup(self._remove_all)
        try:
            self._start("`docker network create`", "network", "create", "--internal", *LABEL,
                        self.network)
            # Before the sites start: some of them take minutes.
            container_guard.require_metadata_blocked(EVAL, IMAGE, self.network, DOCS_URL)
            for name in self.sites:
                site, volumes = SITES[name], []
                for source, target in site.volumes:
                    if source.startswith("$"):
                        source = os.path.abspath(os.path.expandvars(source))
                    elif _docker("ps", "-q", "--filter", f"volume={source}").stdout.strip():
                        raise infra_required(
                            EVAL, f"another container uses the Docker volume {source}. Two "
                            "databases on the same files would damage them.", DOCS_URL)
                    volumes += ["-v", f"{source}:{target}"]
                self.started.append(f"{self.base}-{name}")
                self._start(f"starting the site {name}", "run", "-d", "--pull", "never", *LABEL,
                            "--platform", site.platform, "--name", f"{self.base}-{name}",
                            "--network", self.network,
                            "--network-alias", site_address(name).split("/")[2].split(":")[0],
                            "--shm-size", "2g", *volumes,
                            "-e", f"WA_ENV_CTRL_EXTERNAL_SITE_URL={site_address(name)}",
                            site.image)
        except BaseException:
            self.remove()
            raise
        return self

    def stopped(self) -> List[str]:
        """The sites whose container has stopped."""
        try:
            return [name for name in self.sites if _docker(
                "inspect", "-f", "{{.State.Running}}", f"{self.base}-{name}"
            ).stdout.strip() == "false"]
        except (OSError, subprocess.TimeoutExpired) as e:
            logger.warning("[%s] cannot tell whether the sites still run: %s", EVAL, e)
            return []

    def __exit__(self, *_exc: Any) -> None:
        self.remove()


def launch(name: str, network: str, args: Sequence[str] = (),
           config: Optional[Dict[str, Any]] = None, sites: Sequence[str] = ()) -> Dict[str, Any]:
    """Run gbench/docker/webarena_verified_run.py in its image and return the JSON it prints. If it
    fails or is stopped, the containers `sites` go with the agent's, in one command: the Web UI
    kills gBench 5 seconds after its SIGTERM, and Docker finishes what it was told by then."""
    text: Optional[str] = json.dumps(config or {})
    output: Optional[str] = None
    cmd = ["docker", "run", "--rm", "-i", "--pull", "never", *LABEL, "--name", name,
           "--network", network, *container_guard.container_resource_args(shm_size="4g"),
           IMAGE, "python", "-m", "webarena_verified_run", *args]
    with tempfile.NamedTemporaryFile("w+", prefix="gbench_webarena_", suffix=".log") as log:
        if config:
            logger.info("[%s] %d tasks on %s; the agent's log is %s", EVAL,
                        len(config["task_ids"]), ", ".join(config["sites"]), log.name)
        proc: Optional[subprocess.Popen] = None

        def stop() -> None:
            if proc:
                proc.kill()  # first: it could still start the container
            _remove("rm", "-f", "-v", name, *sites)

        remove = Cleanup(stop)
        with remove.lock:
            remove.check()
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=log, text=True)
        with proc:
            try:
                while output is None:
                    try:
                        output, _ = proc.communicate(text, timeout=STOP_POLL_S)
                    except subprocess.TimeoutExpired:
                        text = None  # it is sent once
                    remove.check()  # also when it has ended: the exit kills it
            except BaseException:
                try:
                    remove()
                finally:
                    remove()  # again if a second signal interrupted it
                raise
        if proc.returncode == 0 and output.strip():
            remove.cancel()
            return json.loads(output)
        remove()
        log.seek(0)
        raise infra_required(EVAL, f"the launcher ended with code {proc.returncode} and no result "
                             f"(a harness failure, no 0%): {log.read()[-800:]}", DOCS_URL)


def task_traces(tasks: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
                stopped: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """One trace per task. A task without a score is a harness error and left out. So is one that
    ended at another address after one of its sites had `stopped`: Chromium's error page has an
    address of its own."""
    by_id = {r["task_id"]: r for r in rows}
    traces = []
    for task in tasks:
        row = by_id.get(task["task_id"]) or {"score": None, "end": "error",
                                             "error": "the launcher returned no result for it"}
        gone = set(task["sites"]) & set(stopped)
        if gone and row["end"] == "left_the_sites":
            row = {**row, "score": None, "error": f"site stopped: {', '.join(sorted(gone))}"}
        verdict = row.get("verdict") or {}
        trace = {"sample_key": f"task:{task['task_id']}", "sample_idx": task["task_id"],
                 "category": task["category"], "task_type": task["task_type"],
                 "hard": bool(task["hard"]), "question": task["intent"],
                 "response": verdict.get("answer"), "is_correct": row["score"] == 1.0,
                 "status": "OK", "end": row["end"], "n_steps": row.get("n_steps"),
                 "steps": row.get("steps"), "evaluators": verdict.get("evaluators_results"),
                 "evaluation_status": verdict.get("status"),
                 "evaluation_error": verdict.get("error_msg"),
                 "agent_stats": row.get("stats")}
        if row["score"] is None:
            mark_harness_error(trace, "episode_error", row["error"], status="HARNESS_ERROR")
        traces.append(trace)
    return traces


#: Labs report scores on this benchmark, each with an agent of its own.
OTHER_AGENTS = "published scores come from other agents than AgentLab's GenericAgent"


def _rate(traces: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    head = scored_headline(traces)
    return {"correct": head["correct_answers"], "total": head["scored_instances"],
            "accuracy": head["accuracy"]}


def _finish(result: Dict[str, Any]) -> Dict[str, Any]:
    """The score and everything else that follows from the traces and the relay's counts. A merge
    takes this step again over the shards' union."""
    traces = result["sample_traces"]
    head = scored_headline(traces)
    kinds = sorted({t["task_type"] for t in traces})
    ends = [t["end"] for t in traces]
    result.update({
        "status": "success", "status_reason": None,
        "total_questions": len(traces), "correct_answers": head["correct_answers"],
        "scored_instances": head["scored_instances"], "effective_n": head["scored_instances"],
        "scoring_excluded": head["scoring_excluded"], "failed_requests": head["scoring_excluded"],
        "accuracy": head["accuracy"], "category_accuracy": head["category_accuracy"],
        "task_type_accuracy": {k: _rate([t for t in traces if t["task_type"] == k])
                               for k in kinds},
        "hard_subset_accuracy": _rate([t for t in traces if t["hard"]]),
        "episode_ends": {e: ends.count(e) for e in sorted(set(ends))},
        "evaluator_errors": sum(t["evaluation_status"] == "error" for t in traces),
        "agent_steps_total": sum(int(t["n_steps"] or 0) for t in traces),
        "leaderboard_comparable": False, "leaderboard_comparable_reason": OTHER_AGENTS})
    for field in ("harness_errors", "harness_error_ids", "endpoint_failures"):
        result.pop(field, None)
    record_harness_errors(result, head)
    if head["scoring_excluded"]:
        text = (f"{head['scoring_excluded']} of {len(traces)} task(s) ended with a harness error "
                f"and are left out of the score ({harness_errors_text(head['harness_errors'])})")
        result.update({"status": "completed_with_errors" if head["scored_instances"] else "error",
                       "status_reason": text})
        add_comparability_reason(result, text)
    if len(traces) < FULL_TASKS:
        add_comparability_reason(result, f"subset: {len(traces)} of {FULL_TASKS} tasks (sites: "
                                 f"{', '.join(result['sites'])})")
    if result["temperature"]:
        add_comparability_reason(result, f"sampled at temperature {result['temperature']}")
    if result["prompt_tokens_limit"] < AGENT_PROMPT_TOKENS:
        add_comparability_reason(result, "the served window leaves "
                                 f"{result['prompt_tokens_limit']} tokens for a prompt (AgentLab: "
                                 f"{AGENT_PROMPT_TOKENS}), so longer pages are cut")
    # AgentLab sends its own max_tokens, so a reply that it cuts off is the model's outcome. With
    # --thinking the limit is the run's.
    relay = result["model_endpoint_relay"]
    for reason in relay_result_reasons(result, {**relay, "replies_cut_off": 0}, "AgentLab"):
        add_comparability_reason(result, reason)
    cut = result["truncated_turns"] = int(relay.get("replies_cut_off") or 0)
    if cut and result["thinking"]:
        add_comparability_reason(result, f"{cut} model turn(s) cut off at the run's "
                                 "--max-output-tokens")
    withhold_on_error(result)
    return finalize_shard_fields(result)


def run_webarena_verified(
    model_name: str,
    base_url: str,
    limit: Optional[int] = None,
    concurrency: int = MAX_BROWSERS,
    enable_thinking: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run WebArena-Verified (see the module docstring)."""
    started = time.time()
    sites, shard = selected_sites(), current_shard()
    ok, reason = check_webarena_verified_prerequisites()
    if not ok:
        raise infra_required(EVAL, reason, DOCS_URL)
    base = f"gbench-webarena-{uuid.uuid4().hex[:10]}"
    listing = launch(f"{base}-tasks", "none", ["--tasks"])
    if (listing.get("launcher"), listing["dataset_sha256"]) != (LAUNCHER, DATASET_SHA256):
        raise infra_required(EVAL, f"the image {IMAGE} is from another version of gBench. Build "
                             f"it again: {BUILD}", DOCS_URL)
    tasks = select_tasks(listing["tasks"], sites, limit)
    counts = {t["category"]: 0 for t in tasks}
    for t in tasks:
        counts[t["category"]] += 1
    plan = eval_limit_plan(EVAL, limit, len(tasks), counts, setting_noun="site", unit="episodes")
    temperature, temperature_source = resolve_official_sampling(EVAL, SAMPLING,
                                                                thinking=enable_thinking)
    budget = resolve_token_budget(EVAL, SAMPLING, thinking=enable_thinking,
                                  max_output_tokens=kwargs.get("max_output_tokens"))
    window = int(get_run_knob("max_model_len") or AGENT_WINDOW)
    room = window - budget.max_tokens
    if room < MIN_PROMPT_TOKENS:
        raise infra_required(EVAL, f"the served window of {window} tokens leaves {room} for a "
                             f"prompt next to {budget.max_tokens} for the reply. Serve a longer "
                             "window, or lower --max-output-tokens.", DOCS_URL)
    result: Dict[str, Any] = {
        "benchmark_type": "eval", "eval_name": EVAL, "model_name": model_name,
        "thinking": bool(enable_thinking), "eval_limit_plan": plan, "sites": sites,
        "metric": ("tasks that pass every evaluator of webarena-verified 1.2.3 (%), over the "
                   "tasks without a harness error; agent: AgentLab's GenericAgent, at most 30 "
                   "steps"),
        "scoring": "webarena-verified's evaluators (answer and network trace); no LLM judge",
        "prompt_tokens_limit": min(room, AGENT_PROMPT_TOKENS),
        "temperature": temperature, "temperature_source": temperature_source,
        "official_sampling": {**SAMPLING.record(temperature, temperature_source),
                              **budget.record()},
        "versions": listing["versions"], "sample_traces": [], "model_endpoint_relay": {},
    }
    if budget.note:
        result["max_output_tokens_note"] = budget.note
    record_shard(result, shard.label if shard and shard.partial else None)
    if not tasks:
        text = f"empty shard {result.get('shard')}: no tasks on this node"
        result.update({"status": "success", "status_reason": text, "empty_shard": True,
                       "accuracy": None, "accuracy_withheld_reason": text, "total_questions": 0})
        return finalize_shard_fields(add_comparability_reason(result, text))

    with RunningSites(sites, base) as running:
        gateway = gemini_relay.network_gateway(EVAL, running.network, DOCS_URL)
        relay = EndpointRelay(
            base_url, gateway, key=endpoint_api_key(), name="webarena-verified-relay",
            body_fields={"chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}})
        try:
            relay.start()
        except OSError as e:
            raise infra_required(EVAL, f"gBench's relay to the model cannot listen on {gateway} "
                                 f"({type(e).__name__}: {e}).", DOCS_URL) from e
        try:
            run = launch(f"{base}-agent", running.network, sites=running.started, config={
                "sites": {s: site_address(s) + SITES[s].path for s in sites},
                "task_ids": [t["task_id"] for t in tasks], "base_url": relay.url,
                "model": model_name, "temperature": temperature,
                "max_new_tokens": budget.max_tokens, "window": window,
                "jobs": max(1, min(int(concurrency or 1), MAX_BROWSERS))})
            stopped = running.stopped()
        finally:
            relay.stop()
    result.update({"sample_traces": task_traces(tasks, run["tasks"], stopped),
                   "model_endpoint_relay": relay.record(), "episode_rounds": run["rounds"],
                   "duration_s": round(time.time() - started, 2)})
    return _finish(result)


#: The counts in the relay's record.
RELAY_COUNTS = ("requests_relayed", "requests_refused", "endpoint_side_failures",
                "context_length_rejections", "completion_replies", "replies_cut_off",
                "replies_empty_after_reasoning", "replies_answer_in_thinking",
                "replies_tool_call_dropped", "replies_empty_unclassified",
                "client_closed_streams", "client_timeouts_suspected")


def _own_fields(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The relay's counts over all shards, and the most rounds one of them took."""
    records = [r["model_endpoint_relay"] for r in results if r.get("model_endpoint_relay")]
    errors: Dict[str, int] = {}
    for record in records:
        for kind, n in (record.get("upstream_errors") or {}).items():
            errors[kind] = errors.get(kind, 0) + int(n)
    relay = {"sets_body_fields": records[0].get("sets_body_fields"), "upstream_errors": errors,
             **{k: sum(int(r.get(k) or 0) for r in records) for k in RELAY_COUNTS}
             } if records else {}
    return {"model_endpoint_relay": relay,
            "episode_rounds": max(int(r.get("episode_rounds") or 0) for r in results)}


def merge_shards(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The merged result of the shards of one run (gbench --merge)."""
    from ...merge import merge_and_finish
    return merge_and_finish(EVAL, results, _finish, _own_fields)
