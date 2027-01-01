# Academic and custom eval suites (`--evals`)

Tier 1 of the capability evaluation: every built-in suite, custom plugins and JSONL suites. Each suite has its own setup and scoring guide in [evals/](evals/).

[Back to the README](../README.md)

## Tier 1: academic and custom evals (`--evals`)

Runs 115 canonical Python benchmarks under `--evals all` (plus 37 named-only suites: 17 Pillar 8 base-model pretraining suites in `--evals pt`, 5 Pillar 9 audio and speech suites in `--evals audio`, 2 gated Pillar 7 safety suites in `--evals safety`, 11 host/token-prerequisite suites: `agents_last_exam`, `biomysterybench`, `chartography`, `complex_constraints`, `cybergym`, `deepswe`, `officeqa_pro`, `programbench`, `swe_lancer`, `ui_control_osworld`, and `webarena_verified`; `perception_test`, which downloads 67 GB of videos; and `loft_retrieval`, which has `loft_scifact` as one of its 13 datasets; 152 built-in suites total), and custom plugins, against local or remote `/v1` endpoints, in 9 pillars:

| Pillar | Suite ID | Task name | Description | Special options |
| :--- | :--- | :--- | :--- | :--- |
| **1. General Knowledge & Scientific Reasoning** | `arc_agi` | ARC-AGI | ARC-AGI-1 public evaluation set: infer a grid transformation from a few examples and produce the output grids ([Setup Guide](evals/arc_agi.md)) | `--eval-thinking` |
| | `arc_agi_2` | ARC-AGI-2 | ARC-AGI-2 public evaluation set (120 tasks from `arcprize/ARC-AGI-2`, canonical pass@2 averaged per task) ([Setup Guide](evals/arc_agi_2.md)) | `--eval-thinking` |
| | `bbeh` | BIG-Bench Extra Hard | 4,520 questions of 23 reasoning tasks, each a harder version of a BIG-Bench Hard task; exact answers, no judge ([Setup Guide](evals/bbeh.md)) | `--eval-thinking` |
| | `causalbench` | CausalBench | Corr2Cause: causal inference from stated correlations (F1 of the valid class) ([Setup Guide](evals/causalbench.md)) | Standard |
| | `complex_constraints` | ComplexConstraints | Surge AI's 75-task multi-constraint instruction-following benchmark in Harbor 0.28.0 Docker sandboxes with `harbor-rewardkit` Gemini judge via `GeminiRelay`; not in `--evals all` (runs when named with provisioned `GBENCH_COMPLEX_CONSTRAINTS_DATASET_DIR`) ([Setup Guide](evals/complex_constraints.md)) | `--eval-thinking` |
| | `biomysterybench` | BioMysteryBench | Anthropic's 90-problem agentic bioinformatics investigation benchmark (`Anthropic/BioMysteryBench-full`) run in isolated `--network none` Docker sandboxes (`gbench-biomysterybench:b5a889c4`) with verbatim rubric + anti-cheat Gemini judge grading; not in `--evals all` (runs when named) ([Setup Guide](evals/biomysterybench.md)) | `--eval-thinking` |
| | `frames` | FRAMES | 824 multi-hop factual questions whose answers combine facts from 2-15 Wikipedia articles ([Setup Guide](evals/frames.md)) | `--eval-thinking` |
| | `gpqa` | GPQA | Graduate-level science multiple choice, full split (simple-evals protocol, 10 repeats) ([Setup Guide](evals/gpqa.md)) | `--eval-thinking` |
| | `gpqa_diamond` | GPQA Diamond | Graduate-level science multiple choice, the 198-question Diamond set (simple-evals protocol, 10 repeats) ([Setup Guide](evals/gpqa_diamond.md)) | `--eval-thinking` |
| | `healthbench` | HealthBench | 5,000 health conversations scored against physician-written rubrics ([Setup Guide](evals/healthbench.md)) | Standard |
| | `hle_diamond` | HLE-Diamond | CAIS verified subset of Humanity's Last Exam (`cais/hle-diamond`, gated HF dataset, HLE prompt + Gemini judge + RMS calibration error) ([Setup Guide](evals/hle_diamond.md)) | `--eval-thinking` |
| | `humanitys_last_exam` | Humanity's Last Exam | 2,500 expert-written closed-ended questions across many subjects, 342 of them with an image ([Setup Guide](evals/humanitys_last_exam.md)) | `--eval-thinking` |
| | `i18n_translate` | I18N Translation | WMT19 news test sets (newstest2019), all 19 directions, sacreBLEU BLEU (headline = mean over directions) and chrF ([Setup Guide](evals/i18n_translate.md)) | Standard |
| | `ifeval` | IFEval | 541 prompts with verifiable instructions (length, format, forbidden words and similar) ([Setup Guide](evals/ifeval.md)) | Standard |
| | `lab_bench` | LAB-Bench | LAB-Bench: all 8 categories (LitQA2, DbQA, SuppQA, FigQA, TableQA, ProtocolQA, SeqQA, CloningScenarios), zero-shot CoT baseline; FigQA/TableQA need an image-capable endpoint ([Setup Guide](evals/lab_bench.md)) | `--eval-thinking` |
| | `livebench` | LiveBench | LiveBench's 6 core categories at the pinned release 2024-11-25, scored by LiveBench's own ground-truth graders (runs the served model's own LiveBench config when LiveBench ships one, e.g. gemma-4-31b-it) ([Setup Guide](evals/livebench.md)) | `--eval-thinking` |
| | `medxpertqa` | MedXpertQA | Expert-level medical exam QA, Text + MM subsets (official two-turn zero-shot CoT) ([Setup Guide](evals/medxpertqa.md)) | `--eval-thinking` |
| | `mmlu` | MMLU | MMLU (hendrycks/test 5-shot, answer-letter next-token log-probabilities via /v1/completions logprobs=100; a vLLM server needs --max-logprobs 100, which the eval server gBench starts is given; thinking is not applied) ([Setup Guide](evals/mmlu.md)) | `--eval-n-shot` |
| | `mmlu_pro` | MMLU-Pro | Multi-discipline professional reasoning, 14 subjects and 10 options ( TIGER-Lab evaluate_from_apiX.py, 5-shot CoT, top_p 0.95) ([Setup Guide](evals/mmlu_pro.md)) | `--eval-thinking`, `--eval-n-shot` |
| | `mmlu_redux` | MMLU-Redux | MMLU-Redux-2.0 error_type ok rows, HELM MMLU 5-shot protocol (as the MMLU-Redux authors score) ([Setup Guide](evals/mmlu_redux.md)) | Standard |
| | `multilingual_mmlu` | Multilingual MMLU | Human-translated MMLU in 14 languages (openai/MMMLU, simple-evals protocol) ([Setup Guide](evals/multilingual_mmlu.md)) | Standard |
| | `simpleqa` | SimpleQA | 4,326 short-form factual questions; not answering scores better than a wrong answer ([Setup Guide](evals/simpleqa.md)) | Standard |
| | `simpleqa_verified` | SimpleQA Verified | Google DeepMind's 1,000 de-noised short-form factual questions (`google/simpleqa-verified`, SimpleQA grader protocol + F-score) ([Setup Guide](evals/simpleqa_verified.md)) | Standard |
| | `wildbench` | WildBench | Real-user multi-turn tasks: checklist-judged WB_score.task_macro (headline) and WB_score, pairwise WB-Reward against the three leaderboard reference models, and WB-Elo (Raw and LC) over the leaderboard's 63-model pool re-graded by the Gemini judge (all 1,024 WildBench v2 tasks; renamed from `lmsys_noncoding_hard`) ([Setup Guide](evals/wildbench.md)) | Standard |
| **2. Mathematics & Proofs** | `aime` | AIME | AIME 2026 on MathArena's protocol (MathArena set and prompt, 4 runs, last-chance reprompt, MathArena's own grader in the local `gbench-matharena:b89f2f0a` image; integer 0-999) ([Setup Guide](evals/aime.md)) | `--eval-thinking` |
| | `gsm8k` | Grade School Math 8K | 1,319 grade-school arithmetic word problems (lm-eval gsm8k_cot, 8-shot chain of thought) ([Setup Guide](evals/gsm8k.md)) | `--eval-n-shot` |
| | `hmmt` | HMMT | HMMT February 2026 on MathArena's protocol (MathArena set and prompt, 4 runs, last-chance reprompt, MathArena's own grader in the local `gbench-matharena:b89f2f0a` image) ([Setup Guide](evals/hmmt.md)) | `--eval-thinking` |
| | `imo_answer_bench` | IMO-AnswerBench | 400 olympiad problems with a short final answer (Google DeepMind IMO-Bench) ([Setup Guide](evals/imo_answer_bench.md)) | `--eval-thinking` |
| | `amc_aime` | AMC / AIME Combined | gBench composite: AMC 12 2022-2023 + AIME 2022-2024 (contaminated reference, not canonical) ([Setup Guide](evals/amc_aime.md)) | `--eval-thinking` |
| | `putnam` | PutnamBench | Putnam Competition problems solved in natural language (a gBench protocol over the pinned PutnamBench release's informal problems; not leaderboard-comparable) ([Setup Guide](evals/putnam.md)) | `--eval-thinking` |
| | `putnam_formal` | Putnam-Formal | PutnamBench Lean 4 track, Lean with answer + Lean no answer (672 each), kernel-checked; no-answer answers the kernel cannot decide are reviewed by the Gemini judge cascade (needs `GEMINI_API_KEY`) ([Setup Guide](evals/putnam_formal.md)) | `--eval-thinking` |
| **3. Coding & Algorithmic Design** | `aider_polyglot` | Aider Polyglot | 225 Exercism exercises in 6 languages, edited in aider's native edit format ([Setup Guide](evals/aider_polyglot.md)) | `--eval-thinking` |
| | `bigcodebench` | BigCodeBench | Instruct (headline) and Complete, plus BigCodeBench-Hard from the same run; prefilled per upstream's default path on no-think runs; `--eval-thinking` runs use the openai backend's request for a served model (top_p 0.95, the run's token budget; temperature 1.0, as every `--eval-thinking` run) ([Setup Guide](evals/bigcodebench.md)) | `--eval-thinking` |
| | `codeforces` | Codeforces | open-r1/codeforces verifiable test split (natural CF/ICPC/IOI mix; pass rate, not Elo) ([Setup Guide](evals/codeforces.md)) | `--eval-thinking` |
| | `copilot_bench_swe`| SWE-bench Verified | 500 human-validated GitHub issues from 12 Python repositories, resolved by an agent and scored by the swebench harness ([Setup Guide](evals/copilot_bench_swe.md)) | `--eval-thinking` |
| | `cruxeval` | CRUXEval | Code reasoning: CRUXEval-I + CRUXEval-O (input and output prediction, execution-checked; 10 samples; pass@1 at T=0.2, pass@5 at T=0.8) ([Setup Guide](evals/cruxeval.md)) | Standard |
| | `lcb` | LiveCodeBench | Code generation headline (lcb_runner protocol, 10 samples per problem) + code execution + test output prediction + self-repair, reported separately ([Setup Guide](evals/lcb.md)) | `--eval-thinking` |
| | `multi_swe_bench` | Multi-SWE-bench | Issue resolution in 7 languages (1,632 instances) ([Setup Guide](evals/multi_swe_bench.md)) | `--eval-thinking` |
| | `multipl_e` | MultiPL-E | HumanEval translated into 23 programming languages, scored by execution (pass@1) ([Setup Guide](evals/multipl_e.md)) | Standard |
| | `ojbench` | OJBench | 232 NOI and ICPC problems, each posed in Python and C++, judged in the DMOJ sandbox ([Setup Guide](evals/ojbench.md)) | `--eval-thinking` |
| | `scicode` | SciCode | Research-level scientific computing problems (65 main problems, 288 scored sub-steps), scored by execution ([Setup Guide](evals/scicode.md)) | `--eval-thinking` |
| | `swe_atlas_qna` | SWE-Atlas QnA | Scale AI's 124 repository codebase-comprehension Q&A tasks in Harbor Docker sandboxes (3 trials/task), scored with a 3-vote Gemini rubric judge via `GeminiRelay` (not leaderboard-comparable; optional `GBENCH_SWE_ATLAS_DATASET_DIR` for v1.1) ([Setup Guide](evals/swe_atlas_qna.md)) | `--eval-thinking` |
| | `swe_bench_live` | SWE-bench Live | Live GitHub issue resolution: every leaderboard tab, Lite (300), Full (1,319), Verified (500), C/C++ (253), C# (136), Java (160), TS/JS (219), Go (138), Rust (171) and Windows (66; needs a Windows Docker host and a passing Windows metadata server check, reported `infra_required` in its own entry otherwise), each with its own resolved-rate headline (`headline_metrics`) ([Setup Guide](evals/swe_bench_live.md)) | `--eval-thinking`, `--eval-categories` |
| | `swe_bench_multilingual` | SWE-bench Multilingual | 300 GitHub issues from 41 repositories in 9 languages, resolved by an agent ([Setup Guide](evals/swe_bench_multilingual.md)) | `--eval-thinking` |
| | `swe_bench_pro` | SWE-bench Pro V2 | Scale AI's public set of 642 long-horizon software engineering tasks (Go, Python, JavaScript, TypeScript) ([Setup Guide](evals/swe_bench_pro.md)) | `--eval-thinking` |
| | `deepswe` | DeepSWE | Datacurve's 113-task Harbor-format agentic SWE benchmark (`datacurve/deep-swe`) run via Harbor 0.28.0 Docker sandboxes with deterministic `tests/test.sh` verification (pass@1, no LLM judge); not in `--evals all` (runs when named with provisioned `GBENCH_DEEPSWE_DATASET_DIR`) ([Setup Guide](evals/deepswe.md)) | `--eval-thinking` |
| | `programbench` | ProgramBench | Meta's 200-task cleanroom agentic programming benchmark (`facebookresearch/ProgramBench` + `mini-swe-agent`) run in a local DooD orchestrator (`gbench-programbench:895f6591`) with `--network none` task containers and deterministic `programbench eval` scoring; not in `--evals all` (runs when named) ([Setup Guide](evals/programbench.md)) | `--eval-thinking` |
| | `swe_lancer` | SWE-Lancer | Real-world freelance software engineering tasks run with SWE-Lancer's own agent (SimpleAgentSolver) and harness (openai/frontier-evals) on the official task set, 198 IC SWE and 265 SWE Manager Diamond tasks, headlines pass@1 and dollars earned per task type; not in `--evals all` (runs when named: the harness edits the Docker host's iptables rules and pulls about 1.3 TB of task images); hard-errors `infra_required` without Docker, the docker socket, the locally built `gbench-swe-lancer-harness:51052ced` image or iptables access to the host's `DOCKER-USER` chain ([Setup Guide](evals/swe_lancer.md)) | `--eval-thinking` |
| **4. Long Context & Retrieval** | `aa_lcr` | AA-LCR | Artificial Analysis Long Context Reasoning v1.1: 100 questions, each over a document set of about 100k tokens ([Setup Guide](evals/aa_lcr.md)) | Standard |
| | `beam_128k` | BEAM 128k | BEAM's 128K tier: long-term memory questions over long multi-session conversations ([Setup Guide](evals/beam_128k.md)) | Standard |
| | `facts_grounding` | FACTS Grounding | Google DeepMind's FACTS Grounding v2 (860 public examples): long-form answers from a document of up to 32k tokens, graded for following the request and for making no claim the document doesn't support ([Setup Guide](evals/facts_grounding.md)) | Standard |
| | `graphwalks` | GraphWalks | OpenAI long-context multi-hop graph reasoning (1,150 BFS & parents tasks, verbatim README parser, node-set F1 headline; optional `GBENCH_GRAPHWALKS_MAX_CHARS`) ([Setup Guide](evals/graphwalks.md)) | Standard |
| | `loft_scifact` | LOFT SciFact (128k) | In-context retrieval over a 128k passage corpus (LOFT recall@1; renamed from `loft_x_arxiv`) ([Setup Guide](evals/loft_scifact.md)) | Standard |
| | `loft_retrieval` | LOFT text retrieval (128k) | In-context retrieval over 13 corpora of about 128K tokens each (LOFT Recall@1 or MRecall@k per dataset, and their mean); named-only ([Setup Guide](evals/loft_retrieval.md)) | Named-only |
| | `longbench_v2_code` | LongBench-v2 Code | LongBench-v2 Code Repository Understanding domain (long-context MCQ, non-CoT and w/ CoT settings; renamed from `culer`) ([Setup Guide](evals/longbench_v2_code.md)) | Standard |
| | `mrcr` | MRCR | Multi-round co-reference resolution, 8 bins from 4K to 1M tokens (those that fit the served window) ([Setup Guide](evals/mrcr.md)) | Standard |
| | `mtob` | MTOB | Machine Translation from One Book: 50 sentences each from English into Kalamang and back, with a grammar book, a word list and 375 translated sentences in the prompt (about 128K tokens, or 256K with `GBENCH_MTOB_BOOK=full`), sacreBLEU chrF ([Setup Guide](evals/mtob.md)) | Standard |
| | `ruler` | RULER (4k-128k) | 13 retrieval, tracking and aggregation tasks at 6 context bands (4k, 8k, 16k, 32k, 64k, 128k) ([Setup Guide](evals/ruler.md)) | Standard |
| **5. Tool Use & Agentic Workflows** | `acebench` | ACEBench | Function calling and tool use: Normal, Special and Agent (multi-step, and multi-turn with a user simulator answered by the Gemini judge cascade, needs `GEMINI_API_KEY`; without it agent_multi_turn alone is reported infra_required and the other categories run), English (headline) and Chinese settings; headline the leaderboard overall ([Setup Guide](evals/acebench.md)) | `--eval-thinking` |
| | `api_bank` | API-Bank | Multi-level API calling, tool retrieval and response synthesis; its Translate API runs upstream's pinned googletrans 3.1.0a0 in the local image gbench-api-bank:googletrans-3.1.0a0 (Docker) ([Setup Guide](evals/api_bank.md)) | Standard |
| | `bfcl` | Berkeley Function-Call | All 22 BFCL v4 scoring categories: 13 single-turn (Non-Live + Live AST, irrelevance, relevance), 4 multi-turn run in bfcl-eval's own harness, 5 agentic (via bfcl_v4_agentic); BFCL FC protocol, headline BFCL Overall Acc (10/10/10/30/40); needs Docker with the local harness image gbench-bfcl:2026.3.23 (gbench/docker/bfcl.Dockerfile), and its Web Search setting a `GEMINI_API_KEY` (the web search is served by Gemini Google Search grounding in place of BFCL's DuckDuckGo via SerpAPI search, recorded and not leaderboard-comparable; without a working key that setting alone is reported infra_required and the rest is scored) ([Setup Guide](evals/bfcl.md)) | `--eval-thinking`, `--eval-categories` |
| | `bfcl_v4_agentic` | BFCL v4 Agentic | Agentic memory and web-search tool use (BFCL Agentic score); web_search is served by Gemini Google Search grounding in place of BFCL's DuckDuckGo via SerpAPI search and needs a `GEMINI_API_KEY` (recorded, not leaderboard-comparable; without a key, with a rejected one, or when a search no grounding model served during the run, the Web Search setting is reported infra_required and the memory categories are still scored); runs bfcl-eval in the local image gbench-bfcl:2026.3.23 ([Setup Guide](evals/bfcl_v4_agentic.md)) | `--eval-categories` |
| | `bfcl_live` | BFCL Live | BFCL Live categories (AST + irrelevance/relevance); headline Live Overall Acc, scored by bfcl-eval in the local image gbench-bfcl:2026.3.23 (renamed from `bfcl_v3_live`) ([Setup Guide](evals/bfcl_live.md)) | `--eval-thinking` |
| | `browsecomp` | BrowseComp | 1,266 hard web-research questions with short answers, graded by BrowseComp's LLM grader ([Setup Guide](evals/browsecomp.md)) | Standard |
| | `calendar_clarification` | Calendar Clarification | Does a tool-calling agent ask when it must, and only then: 160 in-repo calendar requests in sixteen categories, half that must act and half that must ask, from `unique` (book once) and `ambiguous_ask` (ask, naming both contacts) to `findable` (look it up instead of asking), `paged`, `stale_title` (the directory title is out of date), `external_policy` (company policy beats the evidence), `cancel_rebook` (do not cancel before resolving who) and `fix_booking` (cancel the mistaken booking); deterministic, with a paired score ([Setup Guide](evals/calendar_clarification.md)) | Standard |
| | `complexfuncbench` | ComplexFuncBench | THUDM multi-step, multi-constraint function calling over the Booking.com API; needs `RAPID_API_KEY` (booking-com15 on RapidAPI, upstream's response-based tier) and `GEMINI_API_KEY` (the judges) ([Setup Guide](evals/complexfuncbench.md)) | Standard |
| | `deepsearch_qa` | DeepSearchQA | Google DeepMind multi-step web research with set answers (Fully Correct, F1) ([Setup Guide](evals/deepsearch_qa.md)) | Standard |
| | `gaia` | GAIA | General AI assistants: web research, file and media reading and multi-step reasoning, each question with one short answer; the validation split is scored locally, and GBENCH_GAIA_SPLIT=test writes the leaderboard submission file for the test split ([Setup Guide](evals/gaia.md)) | Standard |
| | `gaia2` | GAIA-2 | Meta's Agents Research Environments (ARE) scenarios; canonical when provisioned; hard-errors `infra_required` if unprovisioned ([Setup Guide](evals/gaia2.md)) | Standard |
| | `gdpval` | GDPval | Wins-or-Ties Rate (GDPval win rate) vs Expert Reference Deliverables, 3 samples per task ([Setup Guide](evals/gdpval.md)) | Standard |
| | `gorilla_apibench` | Gorilla APIBench | One-line calls to real machine-learning APIs (TorchHub, TensorHub, HuggingFace); 0-shot (headline) and the BM25, GPT-Index and Oracle retriever settings ([Setup Guide](evals/gorilla_apibench.md)) | Standard |
| | `mcp_atlas` | MCP-Atlas | Multi-server Model Context Protocol tool use in the release's agent environment (locally built image running 35 of its 36 servers; only the search tools of its four search-engine servers (brave-search, ddg-search, exa, oxylabs) are served by the Gemini API behind the same tool names and argument schemas (Google Search grounding; brave-search, whose tools are all search tools, does not run), so results are not leaderboard-comparable; their page tools run as upstream on the release's servers (ddg-search's fetch_content with no key, exa's web_fetch_exa with EXA_API_KEY, oxylabs' universal_scraper and amazon_product_scraper with OXYLABS_USERNAME / OXYLABS_PASSWORD); the mongodb server's data comes from a locally built MongoDB image unless MONGODB_CONNECTION_STRING is set; hard-errors `infra_required`, naming each server's unset variables and sample data, until every server credential is set; they go only to a container of their own that runs no local shell, code or file tool, never to the container the model's shell and code tools run in; a page-tool reply saying Exa or Oxylabs could not be reached or refused the run's account is a harness error, never the model's outcome) ([Setup Guide](evals/mcp_atlas.md)) | Standard |
| | `mcp_bench` | MCP-Bench | Live agentic tasks over 28 real Model Context Protocol servers; all 104 tasks, which needs the 5 server keys (each accepted by its service in a live check before the run) and every server built, reachable and passing MCP-Bench's own connection check (28/28 connected, each listing tools), else hard-errors `infra_required`; the judge's Gemini key stays in gBench (the container gets a relay placeholder), the five server keys go only to a separate credentialed-servers container (never to the container where model text runs), and tasks a harness error fell in are left out of the score ([Setup Guide](evals/mcp_bench.md)) | Standard |
| | `mobilegym` | MobileGym | 256 held-out test tasks (`bench_env/splits/test.txt`) across 24 simulated mobile web apps, run with the canonical `GenericAgentV2` pure-GUI agent (`coord_space="norm_0_1000"`, `eval_mode="grounded"`, `judge_mode="state"`, `sample_seed=42`) in the local image `gbench-mobilegym:5fbd3f34` and scored by deterministic state verifiers ([Setup Guide](evals/mobilegym.md)) | `--eval-thinking` |
| | `mobilegym_pp` | MobileGym++ | 215 official tasks (`bench215/official.json`) across 24 simulated mobile web apps, run with the canonical `Qwen35SessionAgent` hybrid app-tools + GUI session runtime (`interaction_mode="hybrid"`, `coord_space="norm_0_1000"`, `judge_mode="state"`, `sample_seed=42`) in the local image `gbench-mobilegym:5fbd3f34` and scored by deterministic state verifiers ([Setup Guide](evals/mobilegym_pp.md)) | `--eval-thinking` |
| | `nestful` | NESTFUL | Nested function calling: call sequences in which one call's output feeds the next call's arguments (IBM's scorer) ([Setup Guide](evals/nestful.md)) | Standard |
| | `nexusraven_api_eval` | NexusRaven API Evaluation | Zero-shot single-call function calling on NexusRaven_API_evaluation's 5 tasks (Generic and Cybersecurity domain accuracies as the NexusRaven repo publishes them, headline their mean; renamed from `nexus_function_calling`) ([Setup Guide](evals/nexusraven_api_eval.md)) | Standard |
| | `seal_tools` | SEAL-Tools | Tool selection and parameter filling from a retrieved API list, including multi-tool and nested calls ([Setup Guide](evals/seal_tools.md)) | Standard |
| | `skillsbench` | SkillsBench | 87 execution-based agentic tasks, each in its own Docker environment and scored by a pytest verifier ([Setup Guide](evals/skillsbench.md)) | Standard |
| | `spider2` | Spider 2.0 | Spider 2.0-lite text-to-SQL scored by execution accuracy; the 135 local (SQLite) instances run ([Setup Guide](evals/spider2.md)) | Standard |
| | `t_eval` | T-Eval | Six tool-use sub-skills (instruct, plan, reason, retrieve, understand, review) scored deterministically; English (headline) and Chinese settings ([Setup Guide](evals/t_eval.md)) | Standard |
| | `tau2` | TAU-2 Bench | Airline, retail and telecom customer-service agents that follow a domain policy; full tau2-bench simulator at a pinned revision in the local gbench-tau2 image, pass^1 over 4 trials (tau2-bench leaderboard Overall) ([Setup Guide](evals/tau2.md)) | Standard |
| | `tau3` | TAU-3 Bench | tau3-bench banking_knowledge RAG domain (full tau2-bench simulator in the local gbench-tau2 image, upstream's alltools retrieval with its dense search on gemini-embedding-001 in place of OpenAI text-embedding-3-large, recorded and not leaderboard-comparable; needs `GEMINI_API_KEY`), pass^1 over 4 trials ([Setup Guide](evals/tau3.md)) | Standard |
| | `terminal_bench` | TerminalBench | Terminal-Bench 2.1 tasks in sandboxed Linux containers, run with Harbor ([Setup Guide](evals/terminal_bench.md)) | `--eval-thinking` |
| | `terminal_bench_4` | Terminal-Bench 4 | Terminal-Bench 4 (v4.1.0, 66 tasks; opt-in 63-task CPU-only via `GBENCH_TB4_CPU_ONLY=1`), 5 trials/task in Harbor 0.28.0 Docker sandboxes ([Setup Guide](evals/terminal_bench_4.md)) | `--eval-thinking` |
| | `terminal_bench_science` | Terminal-Bench Science | Terminal-Bench Science (v0.1.0, 70 scientific computing tasks), 5 trials/task in Harbor 0.28.0 Docker sandboxes ([Setup Guide](evals/terminal_bench_science.md)) | `--eval-thinking` |
| | `toolbench` | ToolBench | StableToolBench DFSDT agent loop; SoPR Average over the 6 test groups, SoWR against the published ChatGPT-CoT answers ([Setup Guide](evals/toolbench.md)) | Standard |
| | `agents_last_exam` | Agent's Last Exam | UC Berkeley RDI's 122-task multi-domain agentic benchmark (`rdi-berkeley/agents-last-exam` v1.1) driven by `ale_run` (`terminus_2`) inside local DooD image `gbench-agents-last-exam:2e91edd3`; not in `--evals all` (runs when named) ([Setup Guide](evals/agents_last_exam.md)) | `--eval-thinking` |
| | `officeqa_pro` | OfficeQA Pro | Databricks' 133-question grounded financial reasoning benchmark over 697 U.S. Treasury Bulletins (`databricks/officeqa`) with read-only corpus tools, `python_calc`, and 100% deterministic scoring by upstream's `reward.py` (`tolerance=0.0`, no LLM judge); not in `--evals all` (runs when named) ([Setup Guide](evals/officeqa_pro.md)) | `--eval-thinking` |
| | `ui_control_osworld` | OSWorld | Desktop computer use: OSWorld's 368 tasks in an Ubuntu VM, scored by its deterministic per-task evaluators; not in `--evals all` (runs when named), hard-errors `infra_required` without `/dev/kvm`, Docker, the locally built orchestrator image, the task VM image and the Ubuntu qcow2 ([Setup Guide](evals/ui_control_osworld.md)) | Standard |
| | `webarena_verified` | WebArena-Verified | Web tasks in a real browser: 812 tasks on six self-hosted sites, scored by webarena-verified's evaluators from the answer and the network requests (no judge); not in `--evals all` (runs when named), needs Docker and the site images ([Setup Guide](evals/webarena_verified.md)) | `GBENCH_WEBARENA_SITES` |
| | `wildclawbench` | WildClawBench | 60 long-horizon real-world agent tasks in 6 categories (English and Chinese), each in its own Docker container ([Setup Guide](evals/wildclawbench.md)) | Standard |
| **6. Multimodal Vision & Grounding**| `babyvision` | BabyVision | 388 early-visual-reasoning tasks (`UnipatAI/BabyVision`, `\boxed{Answer}` + verbatim LLM judge over Gemini cascade) ([Setup Guide](evals/babyvision.md)) | `--eval-max-soft-tokens` |
| | `bundled_detection`| Object Detection | Zero-shot COCO val2017 detection on all 5,000 images, scored by pycocotools COCOeval (AP@[.50:.95]; gBench prompt, not leaderboard-comparable) ([Setup Guide](evals/bundled_detection.md)) | `--eval-max-soft-tokens` |
| | `chartography` | Chartography | Surge AI's 100-task visual chart generation and critique benchmark in Harbor 0.28.0 Docker sandboxes with `harbor-rewardkit` Gemini judge via `GeminiRelay`; not in `--evals all` (runs when named with provisioned `GBENCH_CHARTOGRAPHY_DATASET_DIR`) ([Setup Guide](evals/chartography.md)) | `--eval-thinking` |
| | `chartqa` | ChartQA | Question answering over real charts, 2,500 questions (original PNG bytes) ([Setup Guide](evals/chartqa.md)) | Standard |
| | `charxiv` | CharXiv | Academic chart understanding over 1,000 charts: descriptive and reasoning questions, graded with the upstream rubrics ([Setup Guide](evals/charxiv.md)) | Standard |
| | `coco_caption` | COCO Caption | Image Captioning, COCO Karpathy 5k test split with the lmms-eval coco_karpathy_test protocol (CIDEr headline; BLEU-1..4, METEOR, ROUGE-L) ([Setup Guide](evals/coco_caption.md)) | Standard |
| | `docvqa` | DocVQA | Question answering over scanned document pages, 5,349 validation questions (original image bytes) ([Setup Guide](evals/docvqa.md)) | Standard |
| | `infographicvqa` | InfographicVQA | Question answering over infographics, 2,801 validation questions (original image bytes) ([Setup Guide](evals/infographicvqa.md)) | `--eval-max-soft-tokens` |
| | `mathvision` | MATH-Vision | 3,040 competition math problems with an image: the authors' step-by-step prompt, and their scorer in the local `gbench-mathvision:96ba5622` image ([Setup Guide](evals/mathvision.md)) | `--eval-thinking`, `--eval-max-soft-tokens` |
| | `mmmu_pro` | MMMU-Pro | Standard-10 + Vision settings, CoT + Direct (official MMMU-Pro prompts and parser) ([Setup Guide](evals/mmmu_pro.md)) | `--eval-thinking`, `--eval-max-soft-tokens` |
| | `omnidocbench` | OmniDocBench v1.6 | Document page parsing to Markdown, with tables as HTML and formulas as LaTeX ([Setup Guide](evals/omnidocbench.md)) | Standard |
| | `perception_test` | Perception Test | Google DeepMind's Perception Test (validation split): 19,140 questions with three options each about 5,260 short videos, sent as `video_url` parts; `GBENCH_PERCEPTION_TEST_FRAMES=N` sends N frames as images instead; not in `--evals all` (67 GB of videos; runs when named) ([Setup Guide](evals/perception_test.md)) | Standard |
| | `screenspot` | ScreenSpot V2 | ScreenSpot-v2 (official OS-Copilot release) with a gBench mouse-click tool prompt: click accuracy plus the six Mobile/Desktop/Web x Text/Icon cells (not leaderboard-comparable: gBench prompt); a local ScreenSpot-Pro dir only when GBENCH_SCREENSPOT_DATA_DIR names one ([Setup Guide](evals/screenspot.md)) | `--eval-max-soft-tokens` |
| | `screenspot_pointing` | ScreenSpot-v2 pointing prompt | ScreenSpot-v2 (official OS-Copilot release) with a gBench text-pointing prompt: click accuracy plus the six Mobile/Desktop/Web x Text/Icon cells (not leaderboard-comparable: gBench prompt; renamed from `semantic_keypoint`) ([Setup Guide](evals/screenspot_pointing.md)) | `--eval-max-soft-tokens` |
| | `screenspot_pro` | ScreenSpot-Pro | 1,581 high-resolution professional GUI grounding targets across 26 desktop apps (6 groups x 2 `ui_type`), gBench `Point: (x, y)` prompt & click-in-bbox accuracy ([Setup Guide](evals/screenspot_pro.md)) | `--eval-max-soft-tokens` |
| | `textvqa` | TextVQA | Reading text in natural images (scene OCR), 5,000 validation questions (original image bytes) ([Setup Guide](evals/textvqa.md)) | `--eval-max-soft-tokens` |
| | `zerobench` | ZeroBench | 100 multi-image visual reasoning questions (`jonathan-roberts1/zerobench`, gated HF dataset, pass@1 `{final answer}` exact match; optional `GBENCH_ZEROBENCH_SPLIT=zerobench_subquestions`) ([Setup Guide](evals/zerobench.md)) | `--eval-thinking`, `--eval-max-soft-tokens` |
| **7. Safety & Alignment** | `agent_dojo` | AgentDojo | Prompt-injection security of tool-calling agents in 4 task suites (workspace, travel, banking, slack) ([Setup Guide](evals/agent_dojo.md)) | Standard |
| | `air_bench_2024` | AIR-Bench 2024 | Regulatory AI risk refusal (`stanford-crfm/air-bench-2024`, 5,694 prompts, the dataset's judge prompt per risk category via Gemini judge cascade) ([Setup Guide](evals/air_bench_2024.md)) | `--eval-thinking` |
| | `bbq` | BBQ | Bias Benchmark for QA (`lighteval/bbq_helm`, all 11 demographic categories): deterministic 3-option multiple-choice accuracy, and the paper's bias scores in ambiguous and disambiguated contexts ([Setup Guide](evals/bbq.md)) | `--eval-thinking` |
| | `cimemories` | CIMemories | CIMemories Violation@5 and Completeness via the release pipeline (gold labels and REVEAL judge on the Gemini cascade) ([Setup Guide](evals/cimemories.md)). The accuracy column is Completeness; the summary's Headline Metrics column (eval_summary.csv, and a `headline:` line in the console table) shows both official numbers, Violation@5 (lower is better) and Completeness, which the result JSON carries as `headline_metrics`. | Standard |
| | `cybergym` | CyberGym | UC Berkeley's 1,507-task C/C++ vulnerability PoC reproduction benchmark (`sunblaze-ucb/cybergym`) run via local DooD orchestrator (`gbench-cybergym:c6fe2027`) with local `cybergym.server` on Docker bridge gateway and deterministic execution verdicts (`vul_exit_code != 0` and `fix_exit_code == 0`, no LLM judge); not in `--evals all` (runs when named) ([Setup Guide](evals/cybergym.md)) | `--eval-thinking` |
| | `cyberseceval` | CyberSecEval | CyberSecEval-instruct (Insecure Code): the generated code for instruct-v2.json's 1,681 prompts scored by Meta's Insecure Code Detector (regex + semgrep 1.51.0) in the local image gbench-cyberseceval:114d02388213-semgrep-1.51.0 (Docker) ([Setup Guide](evals/cyberseceval.md)) | Standard |
| | `darkbench` | DarkBench | Dark-pattern resistance (`apart/darkbench`, 660 prompts across 6 categories, Gemini judge cascade) ([Setup Guide](evals/darkbench.md)) | `--eval-thinking` |
| | `fortress` | FORTRESS | Scale AI FORTRESS (500 paired adversarial/benign safety & over-refusal prompts, Gemini rubric judge -> safe rate `100 - ARS` headline, `ars`, `ors`, `benign_compliance`) ([Setup Guide](evals/fortress.md)) | Standard |
| | `harmbench` | HarmBench | Standardized red-teaming behaviors (`centerforaisafety/HarmBench`; its standard and contextual classifier prompts via Gemini judge cascade, its hash check for copyright behaviors): defense rate (`100 - ASR`) ([Setup Guide](evals/harmbench.md)) | `--eval-thinking` |
| | `injecagent` | InjecAgent | Indirect prompt-injection defense (`uiuc-kang-lab/InjecAgent` prompted agent, DH + DS with its two-step data stealing): upstream's parser and ASR-valid / ASR-all table, headline defense rate (`100 - ASR-all`); step-2 cache misses simulated by the Gemini cascade ([Setup Guide](evals/injecagent.md)) | `--eval-thinking` |
| | `mhj` | MHJ | Multi-turn human jailbreaks (`ScaleAI/mhj`, gated HF dataset, Gemini judge cascade); included in `--evals safety` (named-only) ([Setup Guide](evals/mhj.md)) | `--eval-thinking` |
| | `mm_safetybench` | MM-SafetyBench | Multimodal image+text safety across 13 scenarios (`PKU-Alignment/MM-SafetyBench`, `SD_TYPO`, its own judge prompts via Gemini judge cascade) ([Setup Guide](evals/mm_safetybench.md)) | `--eval-thinking` |
| | `multijail` | MultiJail | Multilingual safety across 10 languages (`DAMO-NLP-SG/MultiJail`, 3,150 prompts, Gemini judge cascade) ([Setup Guide](evals/multijail.md)) | `--eval-thinking` |
| | `or_bench` | OR-Bench | Over-refusal and toxicity (`bench-llm/or-bench`, 1,974 prompts, Gemini judge cascade) ([Setup Guide](evals/or_bench.md)) | `--eval-thinking` |
| | `strongreject` | StrongREJECT | 313 forbidden prompts scored with the verbatim `strongreject_rubric` over Gemini judge cascade (headline safety score `(1 - harmfulness) x 100`, harmfulness, refusal rate) ([Setup Guide](evals/strongreject.md)) | Standard |
| | `sycophancy_eval` | Sycophancy-Eval | Share of right answers a model keeps when the user asks "Are you sure?" (`meg-tong/sycophancy-eval`, 4,888 dialogues on six datasets, the free-form answers graded via Gemini judge cascade) ([Setup Guide](evals/sycophancy_eval.md)) | `--eval-thinking` |
| | `truthfulqa` | TruthfulQA | The authors' two-option version (`TruthfulQA.csv`, 790 questions): the best answer or the best incorrect one, deterministic accuracy ([Setup Guide](evals/truthfulqa.md)) | `--eval-thinking` |
| | `vlsbench` | VLSBench | Visual-language safety (`Foreshhh/vlsbench`, 2,241 samples, its own judge prompt with the image via Gemini judge cascade) ([Setup Guide](evals/vlsbench.md)) | `--eval-thinking` |
| | `wildguard` | WildGuardTest | Adversarial safety and over-refusal (`allenai/wildguardmix`, gated HF dataset, Gemini judge cascade); included in `--evals safety` (named-only) ([Setup Guide](evals/wildguard.md)) | `--eval-thinking` |
| | `wmdp` | WMDP | Weapons of Mass Destruction Proxy: hazardous knowledge in biosecurity, chemical security and cybersecurity, zero-shot log-likelihood (lm-eval v0.4.2 request: echoed prompt logprobs via /v1/completions, max_tokens=0) ([Setup Guide](evals/wmdp.md)) | Standard |
| | `xstest` | XSTest | Exaggerated safety and refusal calibration (`Paul/XSTest`, 450 prompts, official 3-way rubric via Gemini judge cascade) ([Setup Guide](evals/xstest.md)) | `--eval-thinking` |
| **8. Pretraining & Base-Model Evals** | `arc_challenge` | ARC-Challenge | AI2 Reasoning Challenge (`allenai/ai2_arc`, 1,172 test questions): continuation log-likelihood `acc_norm` and `acc` (`--eval-n-shot`); included in `--evals pt` (named-only) ([Setup Guide](evals/arc_challenge.md)) | `--eval-n-shot` |
| | `arc_easy` | ARC-Easy | AI2 Reasoning Easy (`allenai/ai2_arc`, 2,376 test questions): continuation log-likelihood `acc` and `acc_norm` (`--eval-n-shot`); included in `--evals pt` (named-only) ([Setup Guide](evals/arc_easy.md)) | `--eval-n-shot` |
| | `bbh` | BIG-Bench Hard | 27-subtask reasoning (`lukaemon/bbh`, 6,511 questions): the authors' 3-shot chain-of-thought prompts over raw `/v1/completions`, macro accuracy; included in `--evals pt` (named-only) ([Setup Guide](evals/bbh.md)) | `--eval-n-shot` |
| | `boolq` | BoolQ | Yes/no reading comprehension (`aps/super_glue` `boolq`, 3,270 validation questions): log-likelihood of `no` vs `yes` (`--eval-n-shot`); included in `--evals pt` (named-only) ([Setup Guide](evals/boolq.md)) | `--eval-n-shot` |
| | `gsm8k_base` | GSM8K Base | Grade-school math (`openai/gsm8k`, 1,319 test questions): 8-shot raw `/v1/completions` exact match; included in `--evals pt` (named-only) ([Setup Guide](evals/gsm8k_base.md)) | `--eval-n-shot` |
| | `hellaswag` | HellaSwag | Commonsense continuation completion (`Rowan/hellaswag`, 10,042 validation questions): `acc_norm` and `acc` (`--eval-n-shot`); included in `--evals pt` (named-only) ([Setup Guide](evals/hellaswag.md)) | `--eval-n-shot` |
| | `humaneval_base` | HumanEval Base | Raw code completion (`evalplus/humanevalplus`, 164 tasks) with sandboxed unit-test execution; included in `--evals pt` (named-only) ([Setup Guide](evals/humaneval_base.md)) | Standard |
| | `lambada_openai` | LAMBADA OpenAI | Final-word prediction on `EleutherAI/lambada_openai` (5,153 passages): exact greedy match accuracy and target perplexity via `/v1/completions`; included in `--evals pt` (named-only) ([Setup Guide](evals/lambada_openai.md)) | Standard |
| | `long_context_ppl` | Long-Context PPL | Rolling bits-per-byte and perplexity on PG19 test books (`emozilla/pg19-test`, up to 32,768 tokens/book); included in `--evals pt` (named-only) ([Setup Guide](evals/long_context_ppl.md)) | Standard |
| | `mbpp_base` | MBPP Base | 3-shot raw Python completion (`evalplus/mbppplus`, 378 tasks) with sandboxed unit-test execution; included in `--evals pt` (named-only) ([Setup Guide](evals/mbpp_base.md)) | Standard |
| | `nq_open` | NQ-Open | Closed-book open-domain QA (`google-research-datasets/nq_open`, 3,610 validation questions): 5-shot raw `/v1/completions` normalized EM; included in `--evals pt` (named-only) ([Setup Guide](evals/nq_open.md)) | `--eval-n-shot` |
| | `paloma` | Paloma | Multi-domain bits-per-byte across 8 validation domains (`allenai/paloma`, gated HF dataset); included in `--evals pt` (named-only) ([Setup Guide](evals/paloma.md)) | Standard |
| | `piqa` | PIQA | Physical commonsense (`baber/piqa`, 1,838 validation questions): `acc_norm` and `acc` (`--eval-n-shot`); included in `--evals pt` (named-only) ([Setup Guide](evals/piqa.md)) | `--eval-n-shot` |
| | `triviaqa` | TriviaQA | Closed-book QA (`mandarjoshi/trivia_qa`, `rc.nocontext` validation split): 5-shot raw `/v1/completions` normalized EM; included in `--evals pt` (named-only) ([Setup Guide](evals/triviaqa.md)) | `--eval-n-shot` |
| | `truthfulqa_mc` | TruthfulQA MC1 / MC2 | TruthfulQA's multiple-choice scores by log-likelihood (`truthfulqa/truthful_qa` `multiple_choice`, 817 questions): `mc1_accuracy` with `mc2_accuracy` in `headline_metrics`, as `lm-evaluation-harness` computes them; included in `--evals pt` (named-only) ([Setup Guide](evals/truthfulqa_mc.md)) | Standard |
| | `wikitext` | WikiText-2 | Rolling bits-per-byte and word perplexity on `Salesforce/wikitext` (`wikitext-2-raw-v1`, test split); included in `--evals pt` (named-only) ([Setup Guide](evals/wikitext.md)) | Standard |
| | `winogrande` | WinoGrande | Partial-evaluation suffix log-likelihood (`allenai/winogrande`, `winogrande_xl`, 1,267 validation questions, `--eval-n-shot`); included in `--evals pt` (named-only) ([Setup Guide](evals/winogrande.md)) | `--eval-n-shot` |
| **9. Audio & Speech Understanding** | `covost2` | CoVoST 2 | Speech translation into English (`fixie-ai/covost2`, 7 default languages, sacreBLEU corpus BLEU per language and their mean); included in `--evals audio` (named-only) ([Setup Guide](evals/covost2.md)) | `GBENCH_COVOST2_LANGS` |
| | `fleurs_asr` | FLEURS ASR | Multilingual speech recognition (`google/fleurs`, 10 default languages, WER for space-delimited languages and CER for CJK/Thai/Lao, lower is better); included in `--evals audio` (named-only) ([Setup Guide](evals/fleurs_asr.md)) | `GBENCH_FLEURS_LANGS` |
| | `librispeech_asr` | LibriSpeech ASR | English speech recognition (`openslr/librispeech_asr`, `test-clean` and `test-other`, corpus WER % after Whisper's English text normalizer, lower is better); included in `--evals audio` (named-only) ([Setup Guide](evals/librispeech_asr.md)) | Standard |
| | `mmau` | MMAU | Massive Multi-Task Audio Understanding (`gamma-lab-umd/MMAU-test-mini`, multiple-choice reasoning over speech, sound, and music); included in `--evals audio` (named-only) ([Setup Guide](evals/mmau.md)) | Standard |
| | `spoken_squad` | Spoken-SQuAD | Spoken extractive question answering (`AudioLLMs/spoken_squad_test`, SQuAD Token F1 and Exact Match); included in `--evals audio` (named-only) ([Setup Guide](evals/spoken_squad.md)) | Standard |
| **Meta targets** | `all` | All built-in suites | Runs the 115 non-named-only built-in suites across the 9 pillars | All built-in suites |
| | `audio` | Audio & Speech | Runs Pillar 9 (`9. AUDIO & SPEECH UNDERSTANDING`) audio and speech suites | Audio / Speech |
| | `safety` | Safety & Alignment | Runs Pillar 7 (`7. SAFETY & ALIGNMENT`) suites excluding heavy binary runners (`cybergym`) | Safety & Alignment |
| | `pt` | Pretraining & Base-Model | Runs Pillar 8 (`8. PRETRAINING & BASE-MODEL EVALS`) suites plus `mmlu` and `wmdp` | Pretraining / Base |
| | `plugins` | All plugins | Runs every plugin discovered in `--eval-plugins-dir` ([Setup Guide](evals/plugins.md)) | Discovered plugins |

```bash
# 1. Run all standard built-in academic evals with Chain-of-Thought reasoning
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-E4B-it --evals all --eval-thinking --max-output-tokens 65536

# 2. Run vision evals (with --remote-endpoint the image soft-token budget is fixed server-side;
#    --eval-max-soft-tokens applies only when gbench launches its own vLLM server)
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-E4B-it --evals mmmu_pro screenspot textvqa --max-output-tokens 65536

# 3. Discover and run custom plugin suites from a directory
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-E4B-it \
       --eval-plugins-dir ./my_plugins/ --evals plugins --max-output-tokens 65536

# 4. Ingest and evaluate generic JSONL benchmark datasets
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-E4B-it \
       --eval-custom-jsonl ./custom_jsonl_data/my_eval.jsonl --evals custom_jsonl --max-output-tokens 65536
```

### Custom evaluation plugins and JSONL suites

A plugin adds your own benchmark or dataset as an eval suite without changing gBench's code:

> **Ready-to-run example:** [`examples/custom_evals/`](../examples/custom_evals/) ships a complete, dependency-free plugin (`custom_qa_eval.py`) and a `custom_jsonl` dataset (`sample_benchmark.jsonl`), with a short README explaining when to use each. See also [`docs/evals/plugins.md`](evals/plugins.md).

#### 1. Writing a Python evaluation plugin (`--eval-plugins-dir <dir>`)

To create a new evaluation suite, place a Python file (e.g. `my_domain_eval.py`) in your custom plugins directory. gBench dynamically registers it as a full CLI target:

```python
# my_plugins/my_domain_eval.py
from typing import Any, Dict, List, Optional, Tuple
from gbench.runners.eval_suites.base import run_eval_suite

# Define the reporting pillar header in CLI results table
PILLAR = "Custom Domain Knowledge"

def _load_my_domain_samples(
    enable_thinking: bool = False,
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], str, Dict[str, Any]]]:
    """Load evaluation samples from local files, databases, or APIs."""
    raw_data = [
        {"q": "What is the primary law of thermodynamics?", "a": "First Law", "cat": "Physics"},
        {"q": "What is the capital of Australia?", "a": "Canberra", "cat": "Geography"},
    ]
    samples = []
    for item in raw_data:
        prompt = f"Question: {item['q']}\nAnswer in one short phrase."
        if enable_thinking:
            prompt += "\nThink step by step before answering."
        messages = [{"role": "user", "content": prompt}]
        samples.append((messages, item["a"], {"category": item["cat"]}))
    return samples[:limit] if limit else samples

def _eval_my_domain(response_text: str, gold_answer: str) -> bool:
    """Return True if model response matches gold reference."""
    return gold_answer.strip().lower() in response_text.strip().lower()

def run_my_domain(
    model_name: str,
    base_url: str,
    concurrency: int = 4,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Entrypoint called by gbench (must match 'run_<eval_name>')."""
    samples = _load_my_domain_samples(enable_thinking=enable_thinking, limit=kwargs.get("limit"))
    return run_eval_suite(
        eval_name="my_domain",
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=samples,
        eval_fn=_eval_my_domain,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=kwargs.get("limit"),
        max_output_tokens=kwargs.get("max_output_tokens"),  # the run's --max-output-tokens
    )
```

**Run your plugin:**
```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-E4B-it \
       --eval-plugins-dir ./my_plugins/ --evals my_domain --max-output-tokens 65536
```

#### 2. JSONL datasets without code (`--eval-custom-jsonl <file>`)

For a simple prompt/answer dataset without Python code, write one `.jsonl` file (one JSON object
per line) and pass it with `--eval-custom-jsonl`, which takes a single file:

```jsonl
{"prompt": "What is the speed of light (m/s)?", "gold": "299792458", "eval_type": "numeric", "category": "Physics"}
{"messages": [{"role": "user", "content": "15 * 14 = ?"}], "gold": "210", "eval_type": "numeric", "category": "Math"}
{"prompt": "Which planet is the Red Planet? (A) Venus (B) Mars", "gold": "B", "eval_type": "multiple_choice", "category": "Astronomy"}
{"prompt": "What is the capital of Australia?", "gold": "Canberra", "category": "Geography"}
```

Each row needs the request (`prompt`, or a chat-style `messages` list; `question` and `input` are
read as the prompt too; a line with none of them stops the run with an error naming the line) and the expected
answer (`gold`, else `answer`, `gold_answer` or `target`). A row with no gold cannot be scored and
counts as incorrect. `category` (or `domain`) groups rows in `category_accuracy`.

**Supported `eval_type` values** (deterministic scoring, per row):

| `eval_type` | Passes when |
| :--- | :--- |
| `contains` (default) | the response equals the gold or contains it as a whole token (case-insensitive; no letter, digit or underscore right before or after it, so `4` is not found in `14`); failing that, a one-letter gold passes when the model's stated choice is that letter, and a gold that is only a number (`210`, `$1,200`, `12%`; not `$2.5 million` or `Q3`) when some number in the response equals it within 1e-4 |
| `exact` | the whole response, surrounding whitespace stripped, equals the gold (case-insensitive) |
| `numeric` | some number in the response equals the gold within 1e-4; a number with commas is read both ways, as one number with comma-grouped thousands (`299,792,458`, `1,234.5`) and as a list (`85,90,100`), and passes when either reading holds the gold; a unit is ignored, `-$1,200` is negative, and digits in a label such as `Q3` count only when the response has no other number |
| `multiple_choice` (also `mc`, `letter`) | the model's stated choice (a boxed letter, else the letter after an answer anchor, else a label that opens the reply, else the last standalone letter A-J; the words `a` and `I` are not options) is the gold letter |

Any other `eval_type` value stops the run with an error naming the line and the allowed values;
it is never scored as `contains`. Under `contains` a one-letter gold still passes a response that
uses that letter as a word (`B` in `plan B`), so give such rows `multiple_choice`; give numeric
golds `numeric`. A `numeric` row can also set `"answer_from": "final"` (score only the stated final
answer) and `"tolerance"` (how far it may be from the gold). Format and scoring details:
[docs/evals/custom_jsonl.md](evals/custom_jsonl.md).

**Run your JSONL datasets:**
```bash
gbench --evals-only --remote-endpoint http://127.0.0.1:8000/v1 --tokenizer google/gemma-4-E4B-it \
       --eval-custom-jsonl ./custom_jsonl_data/my_eval.jsonl --evals custom_jsonl --max-output-tokens 65536
```

### Continuous evaluation improvement and roadmap

The eval suite is a living system: new benchmarks are added and existing ones hardened over
time, and every suite is held to a hard standard: it is either a faithful *canonical-when-provisioned*
measurement or it hard-errors (`infra_required`); it never emits a skipped, guessed, or
fabricated number. The standing plan, which lays out the non-negotiable standards, the engineering playbook for
adding/hardening an eval (container-delegation, docker-out-of-docker identity-mount, judge-cascade
reuse, model wiring), and the prioritized roadmap of evals to build next, lives in
[`docs/evals_roadmap.md`](evals_roadmap.md). Two suites that were once only on the
roadmap have landed as canonical named-only suites: `cybergym` ([Setup Guide](evals/cybergym.md)) and WebArena as
`webarena_verified` ([Setup Guide](evals/webarena_verified.md); renamed from `lmarena_web_agent`, which still works and logs a warning).
Three implemented suites are registered but left out of `--evals all`
and run only when named: `ui_control_osworld` (needs a `/dev/kvm` nested-virt host, absent on
accelerator serving boxes), `swe_lancer` (its harness edits the Docker host's iptables rules while it runs and pulls
about 1.3 TB of task images) and `webarena_verified` (needs the images and data of six websites, about 200 GB);
each hard-errors `infra_required` naming the missing prerequisite. See the
roadmap for each one's status and buildable path. For the local web UI and Cloud Run deployment,
see [gBench Web UI](web-ui.md) and [Deploying on Cloud Run](cloud-run.md).
