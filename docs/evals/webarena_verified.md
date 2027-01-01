# webarena_verified

**Pillar:** 5. Tool Use & Agentic Workflows (named-only: `--evals all` leaves it out)
**Dataset:** [`ServiceNow/webarena-verified`](https://github.com/ServiceNow/webarena-verified) 1.2.3, pinned commit `6473f72d`, 812 tasks. License: Apache-2.0.

In WebArena ([arXiv 2307.13854](https://arxiv.org/abs/2307.13854)) an agent does tasks in a real browser, on copies of six websites: a shop, the shop's admin pages, a forum, GitLab, Wikipedia and a map. WebArena-Verified is ServiceNow's audited version. Every task, reference answer and evaluator was reviewed, and there is no LLM judge anymore.

## Protocol & Scoring

- The agent is AgentLab's GenericAgent 0.4.2 with its GPT-4o settings. BrowserGym 0.14.3 runs Chromium, gives the agent the page as text (its accessibility tree) and does the agent's actions. A task ends with the agent's answer or after 30 steps.
- webarena-verified's own evaluators check the answer and, for tasks that change or open something, the browser's network requests. A task counts only if all of its evaluators pass.
- gBench corrects two points of BrowserGym's integration. BrowserGym's reward is the mean over the evaluators, so gBench takes webarena-verified's task score. And in the Playwright trace that BrowserGym records, the evaluators do not see the content of requests and replies ([upstream issue 62](https://github.com/ServiceNow/webarena-verified/issues/62)), so that no agent could pass the 342 tasks that check it, and the cookies of a redirect are often missing (tasks 511 to 515 check them). gBench adds both.
- `accuracy` is the share of passed tasks. The result also has the score per combination of sites, per kind of task (retrieve, mutate, navigate) and for the Hard subset (258 tasks).
- `episode_ends` says how the episodes ended: `answered`, `step_limit`, `left_the_sites` (BrowserGym ends an episode at any other address), `no_action` (no valid action in four replies) or `error`. `evaluator_errors` counts the answers on which one of webarena-verified's evaluators crashed. They score 0.
- Runs are greedy, or have temperature 1.0 with `--thinking` (AgentLab: 0.1). A reply has at most 4,096 tokens, as in AgentLab. With `--thinking` it is the run's `--max-output-tokens`.
- AgentLab cuts the page when a prompt has more than 40,000 tokens (counted with GPT-4's tokenizer), or more than the served window leaves next to the reply. If the window is the smaller limit, the result says so. The suite does not run with less than 8,000 tokens for the prompt.
- No model can pass at least 22 of the tasks. The reference data of 319, 423, 699, 700 and 811 has errors. The checks of 429, 567 to 570, 742, 743, 745 and 746 exclude each other. And 528 to 530 and 689 to 693 expect a request for a form that is not submitted, which BrowserGym does not send ([upstream issue 51](https://github.com/ServiceNow/webarena-verified/issues/51)). [Upstream's open issues](https://github.com/ServiceNow/webarena-verified/issues) name more tasks that can reject a right result.
- An episode that fails for a technical reason, such as a page that doesn't load in time or a browser that hangs for five minutes, runs again, in at most three rounds, but not if more than 30% of them failed (as in AgentLab). If it still fails, it is a harness error and left out of the score.
- An episode has at most ten minutes per step (AgentLab's default is one), so five hours. The whole run has no limit. When the model server no longer answers, the episodes that remain fail at once.
- A result is never `leaderboard_comparable`. There is no public leaderboard for this agent, and labs report scores of agents of their own.

The tasks change the sites: they place orders, write posts and open issues. BrowserGym therefore runs most tasks of a site one after the other, and gBench starts new site containers for each run and removes them at the end. They are on a Docker network of their own without internet access. The agent reaches the model through gBench's relay at the network's gateway.

## Requirements

1. Docker, and the image with the agent, the browser and the scorer:

    ```bash
    docker build -t gbench-webarena-verified:1.2.3 -f gbench/docker/webarena_verified.Dockerfile gbench/docker
    ```

2. The sites. gBench never pulls them. If one is missing, the suite stops with `infra_required` and prints the `docker pull` commands with the pinned digests. Pull only the sites that you name in `GBENCH_WEBARENA_SITES` (below).

    | Site | Tasks that need it | Image: download / on disk | Also needed |
    |---|---|---|---|
    | `shopping` | 192 | 5.4 / 13.3 GB | |
    | `shopping_admin` | 184 | 1.3 / 2.9 GB | |
    | `reddit` | 129 | 4.6 / 8.4 GB | |
    | `gitlab` | 204 | 22 / 31.6 GB | |
    | `map` | 128 | 1.2 / 3.3 GB | 60 GB of map data |
    | `wikipedia` | 23 | 0.05 GB | 100 GB of articles |

**On 30 December 2026 the data of `map` and `wikipedia` could not be downloaded.** Without a copy of your own, the other four sites and their 678 tasks are what can run.

- `map` has its data in Docker volumes, which stay as they are after a run. So that two databases never use the same files, the suite does not start while another container uses these volumes. Upstream's `uvx webarena-verified@1.2.3 env setup init --site map --data-dir <folder>` downloads it and creates them, but the server refuses the download ([upstream issue 63](https://github.com/ServiceNow/webarena-verified/issues/63)).
- `wikipedia` needs the folder with `wikipedia_en_all_maxi_2022-05.zim` in `GBENCH_WEBARENA_WIKIPEDIA_DIR`. [CMU's server](http://metis.lti.cs.cmu.edu/webarena-images/wikipedia_en_all_maxi_2022-05.zim) for the file does not answer. The site's only image is for arm64 ([upstream issue 41](https://github.com/ServiceNow/webarena-verified/issues/41)), so an x86 host needs QEMU: `docker run --privileged --rm tonistiigi/binfmt --install arm64,arm` (the server in that image is a 32-bit program).

## Run

```bash
export GBENCH_WEBARENA_SITES=shopping,shopping_admin,reddit,gitlab
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 \
  --tokenizer <hf_model_id> --evals webarena_verified --eval-concurrency 4 \
  --max-output-tokens 4096
```

- `GBENCH_WEBARENA_SITES` names the sites. The run has the tasks that need no other site: 678 of the 812 with the four above, 480 without `gitlab`. Without the variable all six sites are needed.
- `--eval-concurrency` sets the number of browsers, at most 5. More would wait, because most tasks of a site run one after the other. With the four sites above, a fifth waits too.
- With `--shard I/N` each machine has its own sites, so N shards take about 1/N of the time. `--eval-limit` draws the tasks from all combinations of sites.

## Check against published scores

Gemma 4 26B-A4B-it (greedy, without thinking) passes 141 of the 480 tasks of the shop, its admin pages and the forum. That is 29.4%, and no task was a harness error. [LiquidAI](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) reports 25.62 for this model, with an agent of its own that has at most 40 browser actions. It does not say which tasks its score covers, so the comparison only shows that the level is plausible.

| Kind of task | Passed | Sites | Passed |
|---|---|---|---|
| `retrieve` | 35 of 178 | `shopping` | 48 of 187 |
| `mutate` | 88 of 239 | `shopping_admin` | 35 of 182 |
| `navigate` | 18 of 63 | `reddit` | 58 of 106 |
| | | `reddit+shopping` | 0 of 5 |

- 240 episodes ended with an answer and 206 at the step limit. 28 of the answers did not have the JSON format that the prompt asks for. They fail, although at least 8 of them had the right content.
- Greedy runs differ too: of 400 tasks that ran twice, 121 and 126 passed, and 27 changed their result.
- With 3 browsers, 60 tasks took one to two hours.
