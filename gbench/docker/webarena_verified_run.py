#!/usr/bin/env python3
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

"""In-container launcher of gBench's `webarena_verified` suite.

    python -m webarena_verified_run --tasks          the benchmark's tasks as JSON
    python -m webarena_verified_run < CONFIG.json    runs the tasks CONFIG.json names

Only the result goes to stdout, as JSON. The episodes are upstream's: BrowserGym's
`webarena_verified` benchmark (tasks, order, step limit, observations, actions) with AgentLab's
GenericAgent (prompt, parser, retries) and webarena-verified's scorer. This launcher adds:

- The order through a task that does not run stays: with a before b before c, c waits for a.
- A task's score is webarena-verified's own, 1 only if every evaluator passes. BrowserGym's
  reward is the mean over the evaluators, so half a point is possible there.
- The scorer sees the bodies of requests and replies. BrowserGym records a Playwright trace, and
  webarena-verified reads bodies only from HAR files (its issue 62), so that none of the 342 tasks
  that check them could pass.
- An episode that ends with a harness error runs again, in at most three rounds, and in one only
  if more than 30% of them failed, as in AgentLab's `Study.run`.
- A reply without content (null, when the model only thought) counts as an empty one, for which
  AgentLab asks again. Its parser can't read null, and the episode would be a harness error.
- Once the model server does not answer, the episodes that remain fail at once. AgentLab would
  retry for four minutes in each of them.
- An episode whose browser hangs ends after five minutes. AgentLab would wait for its time limit,
  five hours here, and with it all episodes that come after this one. If its answer has a score
  already, that counts. If not, it is a harness error.
"""
import copy
import dataclasses
import functools
import gzip
import hashlib
import importlib.metadata
import importlib.resources
import json
import os
import pathlib
import pickle
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
import zipfile

try:
    from agentlab.experiments.loop import ExpArgs
except ImportError:  # gBench's unit tests import this file without AgentLab
    ExpArgs = object

#: Raised with each change of this file that the suite has to match: it refuses an image with
#: another number.
LAUNCHER = 1
BENCHMARK = "webarena_verified"
SITES = ("shopping", "shopping_admin", "reddit", "gitlab", "wikipedia", "map")
ROUNDS, MAX_ERROR_SHARE = 3, 0.3
#: AgentLab stops an episode after the step limit times this many seconds (its default is 60, too
#: little for a slow model).
STEP_TIMEOUT_S = 600
#: A call of BrowserGym takes seconds. If the page crashes during one, it may never end: Playwright
#: 1.44 (BrowserGym's version) keeps waiting for the page's reply.
BROWSER_TIMEOUT_S = 300
#: GitLab needs several minutes to start under a new address.
SITE_TIMEOUT_S = 1800
#: Where main() notes the number of its process. Ray's workers inherit it.
LAUNCHER_PID = "WEBARENA_VERIFIED_LAUNCHER_PID"
#: The (template, task) pairs with which BrowserGym warms up the sites (prepare_backend).
WARM_UP = {(23, 410), (330, 533), (87, 561), (88, 562), (165, 574), (16, 640), (253, 680),
           (94, 740)}
#: The bodies of requests and replies that webarena-verified can read.
BODY_TYPES = ("application/x-www-form-urlencoded", "application/json", "multipart/form-data")
PACKAGES = ("webarena-verified", "browsergym-core", "browsergym-webarena-verified", "agentlab",
            "playwright")


def benchmark_tasks() -> dict:
    """The tasks of the installed webarena-verified, and the checksum of its task file."""
    data = importlib.resources.files("webarena_verified") / "assets" / "dataset"
    raw = (data / "webarena-verified.json").read_bytes()
    hard = json.loads((data / "subsets" / "webarena-verified-hard.json").read_text())["task_ids"]
    tasks = []
    for t in json.loads(raw):
        answer = [e for e in t["eval"] if e["evaluator"] == "AgentResponseEvaluator"][0]
        tasks.append({"task_id": t["task_id"], "sites": t["sites"], "intent": t["intent"],
                      "task_type": answer["expected"]["task_type"], "hard": t["task_id"] in hard})
    return {"launcher": LAUNCHER, "dataset_sha256": hashlib.sha256(raw).hexdigest(), "tasks": tasks,
            "versions": {p: importlib.metadata.version(p) for p in PACKAGES}}


def set_environment(config: dict) -> None:
    """The variables BrowserGym and AgentLab read ("todo" is BrowserGym's value for no site)."""
    for site in SITES:
        os.environ["WA_" + site.upper()] = config["sites"].get(site, "todo")
    os.environ["WA_HOMEPAGE"] = "todo"
    os.environ["VLLM_API_URL"] = config["base_url"]
    os.environ["VLLM_API_KEY"] = "EMPTY"


def wait_for_site(url: str, seconds: float = SITE_TIMEOUT_S, pause: float = 5) -> None:
    """Wait until the site answers at `url` itself. A site that has not learned its new address
    yet sends the browser to the one it was built with."""
    host, deadline = urllib.parse.urlsplit(url).netloc, time.time() + seconds
    while True:
        try:
            with urllib.request.urlopen(url, timeout=120) as reply:
                final = urllib.parse.urlsplit(reply.geturl()).netloc
                if final == host:
                    return
                problem = f"it redirects to {final}"
        except OSError as e:
            problem = f"{type(e).__name__}: {e}"
        if time.time() > deadline:
            raise SystemExit(f"{url} did not come up within {seconds:.0f} s ({problem})")
        time.sleep(pause)


def reduced_graph(graph: dict, names: set) -> dict:
    """`graph` (task name -> the tasks before it) for `names` only, with the order through the
    tasks left out."""
    reduced = {}
    for name in names:
        before, seen, stack = set(), set(), list(graph.get(name) or ())
        while stack:
            task = stack.pop()
            if task not in seen:
                seen.add(task)
                if task in names:
                    before.add(task)
                else:
                    stack.extend(graph.get(task) or ())
        reduced[name] = sorted(before)
    return reduced


def warm_up_tasks(sites_of: dict, sites) -> list:
    """BrowserGym's warm-up tasks whose sites all run (`sites_of`: task name -> its sites; a name
    is benchmark.template.task.revision)."""
    return [name for name, needed in sites_of.items()
            if tuple(int(x) for x in name.split(".")[1:3]) in WARM_UP
            and set(needed) <= set(sites)]


def read_trace(path):
    """webarena-verified's NetworkTrace of a Playwright trace, with what is missing there: the
    bodies, which Playwright keeps in files of their own, and the cookies that a redirect sets.
    Those often arrive after Playwright has written the redirect. The request that follows it
    sends them back."""
    from webarena_verified.types.tracing import NetworkTrace
    trace = NetworkTrace.from_content(path)
    with zipfile.ZipFile(path) as files:
        names = set(files.namelist())
        for event in trace.events:
            for body in (event.data["request"].get("postData"),
                         event.data["response"].get("content")):
                name = f"resources/{(body or {}).get('_sha1')}"
                if (name in names and not body.get("text")
                        and any(kind in body.get("mimeType", "") for kind in BODY_TYPES)):
                    body["text"] = files.read(name).decode("utf-8", "replace")
    for i, event in enumerate(trace.events):
        request, reply = event.data["request"], event.data["response"]
        target = reply.get("redirectURL")  # empty for a 304
        if (target and 300 <= reply["status"] < 400
                and not any(h["name"].lower() == "set-cookie" for h in reply["headers"])):
            target = urllib.parse.urljoin(request["url"], target)
            sent = {c["name"]: c["value"] for c in request["cookies"]}
            for later in trace.events[i + 1:]:
                if later.data["request"]["url"] == target:
                    reply["cookies"] = [c for c in later.data["request"]["cookies"]
                                        if sent.get(c["name"]) != c["value"]]
                    break
    return trace


def keep_task_score(exp_dir) -> None:
    """Make webarena-verified's task score the reward, and keep its result in `exp_dir`."""
    from browsergym.webarena_verified import evaluators, task
    evaluators.NetworkTrace = types.SimpleNamespace(from_content=read_trace)

    class TaskScoreEvaluator(evaluators.WebArenaVerifiedEvaluator):
        def __call__(self, trajectory, config_file, page=None, client=None):
            results, evaluate = [], self.evaluator.evaluate_task

            def evaluate_task(*args, **kwargs):
                results.append(evaluate(*args, **kwargs))
                return results[-1]

            self.evaluator.evaluate_task = evaluate_task
            try:
                super().__call__(trajectory, config_file, page, client)
            finally:
                self.evaluator.evaluate_task = evaluate
            if not results:  # the agent has not answered yet
                return 0.0
            verdict = {**results[-1].model_dump(mode="json"),
                       "answer": trajectory[-1].get("answer")}
            (pathlib.Path(exp_dir) / "verdict.json").write_text(json.dumps(verdict))
            return float(results[-1].score)

    task.WebArenaVerifiedEvaluator = TaskScoreEvaluator


def prepare_model_client() -> None:
    """Allow long replies (the openai client gives up after 600 s) and replies without content."""
    from agentlab.llm import chat_api, llm_utils
    from openai import _base_client
    _base_client.DEFAULT_TIMEOUT = STEP_TIMEOUT_S * 10
    chat_api.AIMessage = lambda content: llm_utils.AIMessage(content or "")


def model_error() -> str:
    """What is wrong with the model server, or an empty string."""
    try:
        urllib.request.urlopen(os.environ["VLLM_API_URL"] + "/models", timeout=60).close()
    except urllib.error.HTTPError as e:
        return f"the model server answers with status {e.code}" if e.code >= 500 else ""
    except OSError as e:
        return f"the model server does not answer ({type(e).__name__}: {e})"
    return ""


def limit_browser_calls() -> None:
    """End this process if a call of BrowserGym takes longer than BROWSER_TIMEOUT_S. Ray then
    starts the episode in a new process (see Episode.settle). The launcher's own process has no
    such limit: with it, the other episodes would be lost."""
    if os.environ.get(LAUNCHER_PID) == str(os.getpid()):
        return
    from browsergym.core.env import BrowserEnv

    def limited(call):
        @functools.wraps(call)
        def wrapper(*args, **kwargs):
            timer = threading.Timer(BROWSER_TIMEOUT_S, os._exit, (1,))
            timer.daemon = True
            timer.start()
            try:
                return call(*args, **kwargs)
            finally:
                timer.cancel()
        return wrapper

    for name in ("reset", "step", "close"):
        call = getattr(BrowserEnv, name)
        if not hasattr(call, "__wrapped__"):  # one process runs many episodes
            setattr(BrowserEnv, name, limited(call))


@dataclasses.dataclass
class Episode(ExpArgs):
    """AgentLab's ExpArgs with webarena-verified's task score as the reward."""

    def run(self):
        folder = pathlib.Path(self.exp_dir)
        if (folder / "experiment.log").exists():
            self.settle(folder)
            return
        error = model_error()
        if error:
            self.save_summary_info([], folder, error, "")
            return
        keep_task_score(folder)
        prepare_model_client()
        limit_browser_calls()
        super().run()

    def settle(self, folder: pathlib.Path) -> None:
        """Save the result of an episode whose process died: Ray starts it again, in the same
        folder. An answer that has its score keeps it, because the task has changed the site. If
        there is none, it is a harness error, and the next round runs it in a new folder."""
        from agentlab.experiments.loop import StepInfo
        if (folder / "summary_info.json").exists():  # the browser hung when it was closed
            return
        steps, scored = saved_steps(folder), (folder / "verdict.json").exists()
        steps.append(StepInfo(step=len(steps), terminated=scored))
        error = None if scored else "the browser hung, or the episode's process died"
        self.save_summary_info(steps, folder, error, "")


def _read_json(path: pathlib.Path):
    return json.loads(path.read_text()) if path.exists() else None


def saved_steps(folder: pathlib.Path) -> list:
    """AgentLab's StepInfo of each step."""
    files = sorted(folder.glob("step_*.pkl.gz"), key=lambda p: int(p.name[5:].split(".")[0]))
    return [pickle.loads(gzip.decompress(path.read_bytes())) for path in files]


def steps_of(folder: pathlib.Path) -> list:
    """What the agent thought and did at each step, and the browser's error after it."""
    steps = []
    for info in saved_steps(folder):
        if steps:
            steps[-1]["error"] = (info.obs or {}).get("last_action_error") or None
        if info.action is not None:
            steps.append({"think": (info.agent_info or {}).get("think"), "action": info.action,
                          "error": None})
    return steps


def task_row(task_id: int, folder: pathlib.Path, max_steps: int) -> dict:
    """One task's result. `score` is None after a harness error."""
    summary = _read_json(folder / "summary_info.json")
    verdict = _read_json(folder / "verdict.json")
    error = "the episode left no summary" if summary is None else summary.get("err_msg")
    summary = summary or {}
    n_steps = int(summary.get("n_steps") or 0)
    if error:
        score, end = None, "error"
    elif verdict:
        score, end = float(verdict["score"]), "answered"
    elif summary.get("terminated"):  # BrowserGym ends an episode at any other address
        score, end = 0.0, "left_the_sites"
    else:
        score, end = 0.0, "step_limit" if n_steps >= max_steps else "no_action"
    return {"task_id": task_id, "score": score, "end": end, "n_steps": n_steps,
            "error": error[:2000] if error else None, "verdict": verdict,
            "steps": steps_of(folder),
            "stats": {k[len("stats.cum_"):]: v for k, v in summary.items()
                      if k.startswith("stats.cum_")}}


def run(config: dict, episode=Episode) -> dict:
    import bgym
    import browsergym.webarena_verified  # noqa: F401 (registers the tasks)
    from agentlab.agents.generic_agent.agent_configs import FLAGS_GPT_4o
    from agentlab.agents.generic_agent.generic_agent import GenericAgentArgs
    from agentlab.experiments.exp_utils import add_dependencies
    from agentlab.experiments.launch_exp import find_incomplete, non_dummy_count, run_experiments
    from agentlab.llm.chat_api import SelfHostedModelArgs
    from browsergym.experiments.benchmark.utils import massage_tasks

    started = time.time()
    for url in config["sites"].values():
        wait_for_site(url)
    benchmark = bgym.DEFAULT_BENCHMARKS[BENCHMARK]()
    rows = {r["task_name"]: r for r in benchmark.task_metadata.to_dict("records")}
    ids = {name: int(r["task_id"]) for name, r in rows.items()}
    wanted = set(config["task_ids"])
    env_args = [e for e in benchmark.env_args_list if ids[e.task_name] in wanted]
    if len(env_args) != len(wanted):
        raise SystemExit(f"{len(wanted)} tasks were asked for, the benchmark has {len(env_args)}")
    graph = reduced_graph(benchmark.dependency_graph_over_tasks(),
                          {e.task_name for e in env_args})

    model = SelfHostedModelArgs(
        model_name=config["model"], backend="vllm", temperature=config["temperature"],
        max_new_tokens=config["max_new_tokens"], max_total_tokens=config["window"],
        max_input_tokens=config["window"] - config["max_new_tokens"])
    agent = GenericAgentArgs(chat_model_args=model, flags=copy.deepcopy(FLAGS_GPT_4o))
    agent.set_benchmark(benchmark, demo_mode=False)
    episodes = add_dependencies(
        [episode(agent_args=agent, env_args=e, save_screenshot=False) for e in env_args], graph)

    warm_up = warm_up_tasks({n: r["sites"].split() for n, r in rows.items()}, config["sites"])
    out, rounds = pathlib.Path(tempfile.mkdtemp(prefix="webarena_verified_")), 0
    for rounds in range(1, ROUNDS + 1):
        massage_tasks(warm_up)
        # With "ray" each episode is in a worker process, also if there is only one job.
        run_experiments(config["jobs"], episodes, out, parallel_backend="ray",
                        avg_step_timeout=STEP_TIMEOUT_S)
        episodes = find_incomplete(out, include_errors=True)
        left, errors = non_dummy_count(episodes), sum(e.status == "error" for e in episodes)
        print(f"round {rounds}: {len(env_args)} tasks, {errors} with a harness error, "
              f"{left - errors} did not run", flush=True)
        if not left or errors > MAX_ERROR_SHARE * len(env_args):
            break
    return {"rounds": rounds, "seconds": round(time.time() - started, 1),
            "tasks": sorted((task_row(ids[e.env_args.task_name], pathlib.Path(e.exp_dir),
                                      e.env_args.max_steps) for e in episodes),
                            key=lambda r: r["task_id"])}


def main(argv: list) -> None:
    result_out = os.dup(1)
    os.dup2(2, 1)  # AgentLab prints to stdout
    result = benchmark_tasks()
    if argv != ["--tasks"]:
        config = json.load(sys.stdin)
        set_environment(config)
        os.environ[LAUNCHER_PID] = str(os.getpid())
        from webarena_verified_run import Episode as importable  # by AgentLab's workers
        result = {**result, **run(config, importable)}
    with os.fdopen(result_out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main(sys.argv[1:])
