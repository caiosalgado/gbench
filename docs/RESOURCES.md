# gBench resources directory

## 1. Core gBench suite
* **gBench GitHub repository**: source code, runners and docs (`https://github.com/google-deepmind/gbench`)

## 2. Example serving backends
gBench works with any OpenAI-compatible `/v1` server and is validated on vLLM and Ollama. The eval
suites' recovery of text a server parser removed uses vLLM's `return_token_ids` and `/detokenize`
(other servers fall back as described in the server-parser policy of
[env-knobs.md](evals/env-knobs.md)).

* **vLLM** (validated; the server gBench launches for a local run): `https://github.com/vllm-project/vllm` | `https://docs.vllm.ai/`
* **Ollama** (validated with `--remote-endpoint`): `https://github.com/ollama/ollama` | `https://ollama.com/`
* **SGLang**, **TGI (Text Generation Inference)** and **TensorRT-LLM** also serve an OpenAI-compatible API; gBench has not been validated on them: `https://github.com/sgl-project/sglang` | `https://github.com/huggingface/text-generation-inference` | `https://github.com/NVIDIA/TensorRT-LLM`
* **Google Cloud Run** (`https://cloud.google.com/run`): only a service that allows unauthenticated calls. IAM-protected services (Cloud Run's default) are not supported yet, because the endpoint check that starts every remote run sends no token (see [Remote endpoint mode](remote-endpoints.md)).

## 3. Academic and domain evaluation suites

Canonical suites run in `--evals all`; additional named-only suites (Pillar 8 base-model pretraining suites in `--evals pt`, Pillar 9 audio and speech suites in `--evals audio`, gated Pillar 7 safety suites in `--evals safety`, host/token-prerequisite suites: `agents_last_exam`, `biomysterybench`, `chartography`, `complex_constraints`, `cybergym`, `deepswe`, `officeqa_pro`, `programbench`, `swe_lancer`, and `ui_control_osworld`; and `perception_test`, which downloads 67 GB of videos) are registered and run when named explicitly (plus `custom_jsonl`), and deregistered suites remain listed as roadmap entries. Every suite's current count, pinned dataset revision, upstream source, and setup instructions live in [docs/eval-suites.md](eval-suites.md) and [docs/evals/](evals/).

> **Dataset licenses, gated access, and redistribution:** see
> [THIRD_PARTY_DATASETS.md](THIRD_PARTY_DATASETS.md). gBench pulls each dataset at runtime from its
> upstream source and redistributes none of it; some are gated (need an HF token) or carry
> non-commercial / copyleft / undeclared licenses. Running a benchmark is subject to that dataset's
> terms.

Dataset links below reflect the exact source each suite's loader reads. Suites with a
Setup Guide need extra tooling (Docker, gold data, or an opt-in) and hard-error
until it is provisioned.

### Pillar 1: General Knowledge & Scientific Reasoning
* **ARC-AGI (`arc_agi`)**: Abstraction and Reasoning Corpus, the public evaluation set of grid-transformation puzzles (`https://github.com/fchollet/ARC-AGI` @3990304, data/evaluation | `https://arcprize.org/`)
* **ARC-AGI-2 (`arc_agi_2`)**: ARC-AGI-2 public evaluation set (120 tasks, pass@2) ([Setup Guide](evals/arc_agi_2.md) | `https://github.com/arcprize/ARC-AGI-2` @ `f3283f72`)
* **BIG-Bench Extra Hard (`bbeh`)**: Google DeepMind's 23 harder versions of the BIG-Bench Hard tasks, 4,520 questions ([Setup Guide](evals/bbeh.md) | `https://huggingface.co/datasets/BBEH/bbeh` | `https://github.com/google-deepmind/bbeh`)
* **BioMysteryBench (`biomysterybench`)**: 90 bioinformatics reasoning problems in an isolated Docker sandbox, named-only (`--evals biomysterybench`) ([Setup Guide](evals/biomysterybench.md) | `https://huggingface.co/datasets/Anthropic/BioMysteryBench-full`)
* **CausalBench**: Corr2Cause, causal inference from stated correlations (`https://huggingface.co/datasets/causal-nlp/corr2cause` | `https://github.com/causalNLP/corr2cause`)
* **ComplexConstraints (`complex_constraints`)**: Surge AI ComplexConstraints v1.1 (75 Harbor tasks, `harbor-rewardkit` verifier via Gemini relay), named-only (`--evals complex_constraints`) ([Setup Guide](evals/complex_constraints.md) | `https://huggingface.co/datasets/surgeai/ComplexConstraints-v1.1`)
* **FRAMES**: Factuality, Retrieval, And reasoning MEasurement Set, 824 multi-hop questions over Wikipedia (`https://huggingface.co/datasets/google/frames-benchmark`)
* **GPQA**: graduate-level science multiple choice, full split (`https://huggingface.co/datasets/Idavidrein/gpqa`)
* **GPQA Diamond**: graduate-level science multiple choice, the 198-question diamond split (`https://huggingface.co/datasets/Idavidrein/gpqa`)
* **HealthBench**: 5,000 health conversations scored against physician-written rubrics (`https://huggingface.co/datasets/openai/healthbench`)
* **HLE-Diamond (`hle_diamond`)**: CAIS verified Humanity's Last Exam subset (gated) ([Setup Guide](evals/hle_diamond.md) | `https://huggingface.co/datasets/cais/hle-diamond`)
* **Humanity's Last Exam (`humanitys_last_exam`)**: 2,500 expert-written closed-ended questions across many subjects (`https://huggingface.co/datasets/cais/hle` | `https://lastexam.ai/`)
* **I18N Translation (`i18n_translate`)**: WMT19 news test sets (newstest2019, 19 directions) via sacrebleu (`https://data.statmt.org/wmt19/translation-task/test.tgz` | `https://github.com/mjpost/sacrebleu`)
* **IFEval**: instruction following with verifiable constraints, 541 prompts (`https://huggingface.co/datasets/google/IFEval`)
* **LAB-Bench**: all 8 categories (literature, databases, supplementary material, figures, tables, protocols, sequences, cloning) (`https://huggingface.co/datasets/futurehouse/lab-bench`)
* **LiveBench**: a monthly-refreshed benchmark; gBench runs its 6 core categories at the pinned release 2024-11-25 (`https://huggingface.co/datasets/livebench/coding` | `https://huggingface.co/datasets/livebench/data_analysis` | `https://huggingface.co/datasets/livebench/instruction_following` | `https://huggingface.co/datasets/livebench/language` | `https://huggingface.co/datasets/livebench/math` | `https://huggingface.co/datasets/livebench/reasoning`; harness `https://github.com/LiveBench/LiveBench` at 1d1006a0d10ece52c2e706f8a208a659b5bbb96f, release 2024-11-25, in the local image gbench-livebench:1d1006a0 with one recorded patch to gen_ground_truth_judgment.py so instruction_following is graded)
* **MedXpertQA**: Expert-level medical exam QA, Text + MM subsets (`https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA`)
* **MMLU**: Massive Multitask Language Understanding, canonical split, scored by answer-letter log-likelihood (hendrycks/test evaluate.py) (`https://huggingface.co/datasets/cais/mmlu`)
* **MMLU-Pro**: multi-discipline professional reasoning, 14 subjects and 10 options (`https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro`)
* **MMLU-Redux-2.0**: Re-annotated MMLU, 57 subjects, scored with HELM MMLU 5-shot on error_type ok rows; in-context examples from cais/mmlu dev (`https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0`)
* **Multilingual MMLU**: human-translated MMLU in 14 languages (`https://huggingface.co/datasets/openai/MMMLU`)
* **SimpleQA**: 4,326 short-form factual questions that reward abstaining over a wrong answer (`https://huggingface.co/datasets/basicv8vc/SimpleQA`)
* **SimpleQA Verified (`simpleqa_verified`)**: Google DeepMind SimpleQA Verified (1,000 rows, stratified by topic) ([Setup Guide](evals/simpleqa_verified.md) | `https://huggingface.co/datasets/google/simpleqa-verified`)
* **WildBench (`wildbench`, renamed from `lmsys_noncoding_hard`)**: Real-user multi-turn tasks, checklist-judged WB_score.task_macro (headline) and WB_score plus pairwise WB-Reward vs gpt-4-turbo-2024-04-09 / claude-3-haiku-20240307 / Llama-2-70b-chat-hf, and WB-Elo (Raw/LC) over the 63-model leaderboard pool re-graded by the Gemini judge; all 1,024 v2 tasks ([Setup Guide](evals/wildbench.md) | `https://huggingface.co/datasets/allenai/WildBench` | `https://huggingface.co/datasets/allenai/WildBench-V2-Model-Outputs` | `https://github.com/allenai/WildBench` | `https://huggingface.co/spaces/allenai/WildBench`)

### Pillar 2: Mathematics & Proofs
* **AIME**: American Invitational Mathematics Examination, AIME 2026 as MathArena runs it ([Setup Guide](evals/aime.md) | `https://huggingface.co/datasets/MathArena/aime_2026` | grader: `https://github.com/eth-sri/matharena` at b89f2f0a)
* **GSM8K**: grade-school arithmetic word problems, lm-evaluation-harness gsm8k_cot (`https://huggingface.co/datasets/openai/gsm8k`)
* **HMMT**: Harvard-MIT Mathematics Tournament February 2026 as MathArena runs it ([Setup Guide](evals/hmmt.md) | `https://huggingface.co/datasets/MathArena/hmmt_feb_2026` | grader: `https://github.com/eth-sri/matharena` at b89f2f0a)
* **IMO-AnswerBench (`imo_answer_bench`)**: 400 olympiad problems with short final answers (`https://github.com/google-deepmind/superhuman/blob/955558ad67ef24dccd27545c326988bdad1b4471/imobench/answerbench_v2.csv`, v2)
* **AMC / AIME Combined (`amc_aime`)**: a gBench composite of AMC 12 2022-2023 and AIME 2022-2024 (not canonical) (`https://huggingface.co/datasets/AI-MO/aimo-validation-amc` | `https://huggingface.co/datasets/AI-MO/aimo-validation-aime`)
* **PutnamBench**: Putnam Competition problems, informal track (a gBench protocol, not leaderboard-comparable) (`https://github.com/trishullab/PutnamBench` @97b5e945, informal/putnam.json, 673 problems)
* **Putnam-Formal**: PutnamBench Lean 4 track, both leaderboard settings (Lean with answer / Lean no answer), kernel-checked on Lean v4.33.1 + Mathlib v4.33.1; no-answer answers reviewed by kernel proof, else by the gBench Gemini judge cascade (`https://github.com/trishullab/PutnamBench` @97b5e945, lean4/src, 672 problems)

### Pillar 3: Coding & Algorithmic Design
* **Aider Polyglot**: 225 Exercism exercises in 6 languages, edited in aider's native edit format (`https://github.com/Aider-AI/polyglot-benchmark`)
* **BigCodeBench**: 1,140 practical Python tasks that call real libraries, Instruct and Complete splits plus BigCodeBench-Hard ([Setup Guide](evals/bigcodebench.md) | `https://huggingface.co/datasets/bigcode/bigcodebench`)
* **Codeforces**: the open-r1/codeforces verifiable test split, scored by pass rate (`https://huggingface.co/datasets/open-r1/codeforces`)
* **CopilotBench / SWE-bench Verified**: 500 human-validated GitHub issues from 12 Python repositories, resolved by an agent ([Setup Guide](evals/copilot_bench_swe.md) | `https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified` (pinned `78f471bf`, v5 harness))
* **CRUXEval**: Code Reasoning: Input and Output Prediction (CRUXEval-I / CRUXEval-O) (`https://huggingface.co/datasets/cruxeval-org/cruxeval`)
* **DeepSWE (`deepswe`)**: 113 Harbor-format software engineering tasks (`datacurve/deep-swe`, gated), named-only (`--evals deepswe`) ([Setup Guide](evals/deepswe.md) | `https://huggingface.co/datasets/datacurve/deep-swe`)
* **LiveCodeBench (LCB)**: code generation (headline), code execution, test output prediction and self-repair (`https://huggingface.co/datasets/livecodebench/code_generation_lite`)
* **Multi-SWE-bench**: issue resolution in 7 languages, 1,632 instances ([Setup Guide](evals/multi_swe_bench.md) | `https://huggingface.co/datasets/ByteDance-Seed/Multi-SWE-bench`)
* **MultiPL-E**: HumanEval translated into 23 programming languages, scored by execution ([Setup Guide](evals/multipl_e.md) | `https://huggingface.co/datasets/nuprl/MultiPL-E`)
* **OJBench**: 232 NOI and ICPC problems in Python and C++, judged in the DMOJ sandbox ([Setup Guide](evals/ojbench.md) | `https://huggingface.co/datasets/He-Ren/OJBench_testdata`)
* **ProgramBench (`programbench`)**: 200 deterministic unit-test software engineering instances in Docker (`facebookresearch/ProgramBench` v1.2.5), named-only (`--evals programbench`) ([Setup Guide](evals/programbench.md) | `https://github.com/facebookresearch/ProgramBench` | `https://huggingface.co/datasets/programbench/ProgramBench-Tests`)
* **SciCode**: research-level scientific computing problems, scored by execution ([Setup Guide](evals/scicode.md) | `https://huggingface.co/datasets/SciCode1/SciCode` | reference outputs `https://huggingface.co/datasets/Srimadh/Scicode-test-data-h5` (test_data.h5, pinned to 72c247d3a8410921b2e848e046d71ed63d9a0ddb))
* **SWE-Atlas QnA (`swe_atlas_qna`)**: Scale AI repository-scale codebase comprehension Q&A (124 Harbor tasks) ([Setup Guide](evals/swe_atlas_qna.md) | `https://github.com/scaleapi/SWE-Atlas`)
* **SWE-bench Live**: Live GitHub issue resolution, every leaderboard tab (Lite, Full, Verified; C/C++, C#, Java, TS/JS, Go, Rust; Windows) ([Setup Guide](evals/swe_bench_live.md) | `https://huggingface.co/datasets/SWE-bench-Live/SWE-bench-Live`, `https://huggingface.co/datasets/SWE-bench-Live/MultiLang`, `https://huggingface.co/datasets/SWE-bench-Live/Windows`)
* **SWE-bench Multilingual**: 300 GitHub issues from 41 repositories in 9 languages ([Setup Guide](evals/swe_bench_multilingual.md) | `https://huggingface.co/datasets/SWE-bench/SWE-bench_Multilingual`)
* **SWE-bench Pro**: Scale AI's long-horizon software engineering tasks, public V2 set ([Setup Guide](evals/swe_bench_pro.md) | `https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro` (V2 = config `default` + HARD-51 = config `hard`, pinned `2d52cb3d`; Harbor tasks and locked-protocol tooling `https://github.com/scaleapi/SWE-bench_Pro-os` `v2/` at `66f92766`))
* **SWE-Lancer**: real-world freelance software engineering tasks, run with SWE-Lancer's own agent and harness; not in `--evals all`, runs when named; hard-errors `infra_required` without Docker, the locally built `gbench-swe-lancer-harness:51052ced` image or iptables access to the host's DOCKER-USER chain ([Setup Guide](evals/swe_lancer.md) | `https://github.com/openai/frontier-evals/tree/main/project/swelancer`)

### Pillar 4: Long Context & Retrieval
* **AA-LCR**: Artificial Analysis Long Context Reasoning v1.1, 100 questions over document sets of about 100k tokens (`https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR`)
* **BEAM 128k**: BEAM's 128K tier, long-term memory questions over multi-session conversations (`https://huggingface.co/datasets/Mohammadta/BEAM`)
* **FACTS Grounding (`facts_grounding`)**: Google DeepMind's 860 public requests for a long-form answer that a document of up to 32k tokens supports ([Setup Guide](evals/facts_grounding.md) | `https://huggingface.co/datasets/google/FACTS-grounding-public`)
* **GraphWalks (`graphwalks`)**: OpenAI long-context multi-hop graph reasoning (1,150 rows, node-set F1) ([Setup Guide](evals/graphwalks.md) | `https://huggingface.co/datasets/openai/graphwalks`)
* **LOFT SciFact retrieval (128k)** (`loft_scifact`, renamed from `loft_x_arxiv`): in-context retrieval, LOFT recall@1 ([Setup Guide](evals/loft_scifact.md) | `https://github.com/google-deepmind/loft`)
* **LOFT text retrieval (128k)** (`loft_retrieval`): all 13 text datasets of LOFT's retrieval task, named-only ([Setup Guide](evals/loft_retrieval.md) | `https://github.com/google-deepmind/loft`)
* **LongBench-v2 Code (`longbench_v2_code`, renamed from `culer`)**: LongBench-v2 Code Repository Understanding domain ([Setup Guide](evals/longbench_v2_code.md) | `https://huggingface.co/datasets/zai-org/LongBench-v2`)
* **MRCR**: multi-round co-reference resolution, 8 bins from 4K to 1M tokens; the bins that fit the served window are evaluated (`https://huggingface.co/datasets/openai/mrcr`)
* **MTOB (`mtob`)**: translation between English and Kalamang, a language that the model learns from a grammar book in the prompt ([Setup Guide](evals/mtob.md) | `https://github.com/lukemelas/mtob`)
* **RULER**: 13 long-context tasks at 6 bands from 4k to 128k; data generated per tokenizer by NVIDIA RULER's own prepare.py at commit db43f92f (`https://github.com/NVIDIA/RULER`)

### Pillar 5: Tool Use & Agentic Workflows
* **ACEBench**: function calling and tool use: Normal, Special and Agent in English (headline) and Chinese at 56dd66cf; the agent_multi_turn user simulator is the Gemini judge cascade ([Setup Guide](evals/acebench.md) | `https://github.com/chenchen0103/ACEBench` | `https://chenchen0103.github.io/ACEBench/`)
* **Agent's Last Exam (`agents_last_exam`)**: 122 multi-domain agent tasks (`rdi-berkeley/agents-last-exam` v1.1), named-only (`--evals agents_last_exam`) ([Setup Guide](evals/agents_last_exam.md) | `https://github.com/rdi-berkeley/agents-last-exam`)
* **API-Bank**: multi-level API calling, tool retrieval and response synthesis (`https://huggingface.co/datasets/liminghao1630/API-Bank`)
* **BFCL (Berkeley Function Calling Leaderboard)**: all 22 v4 scoring categories: single-turn data from gorilla@6ea5797 (`https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data`), single-turn checker, multi-turn data, backends and checker from `bfcl-eval==2026.3.23` in the local image gbench-bfcl:2026.3.23 (`gbench/docker/bfcl.Dockerfile`; byte-identical to 6ea5797; every file used is checked at run time; `https://pypi.org/project/bfcl-eval/2026.3.23/`), agentic via bfcl_v4_agentic ([Setup Guide](evals/bfcl.md) | `https://gorilla.cs.berkeley.edu/leaderboard.html`)
* **BFCL v4 Agentic**: Agentic memory and web-search tool use (BFCL Agentic score); data and harness from the `bfcl-eval==2026.3.23` package in the local image gbench-bfcl:2026.3.23 (memory_vector encoder sentence-transformers/all-MiniLM-L6-v2@1110a243; the web_search tool is served by Gemini Google Search grounding in place of BFCL's DuckDuckGo via SerpAPI search, recorded and not leaderboard-comparable) (`https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data` | `https://pypi.org/project/bfcl-eval/2026.3.23/`)
* **BFCL Live (`bfcl_live`, renamed from `bfcl_v3_live`)**: Live (real-world) single-turn function-calling slice ([Setup Guide](evals/bfcl_live.md) | `https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data`)
* **BrowseComp**: 1,266 hard web-research questions with short answers (`https://huggingface.co/datasets/smolagents/browse_comp`)
* **Calendar Clarification (`calendar_clarification`)**: whether an agent asks which contact the user means when it must, and only then, over 160 in-repo calendar requests in sixteen categories; paired design after AgentAbstain ([Setup Guide](evals/calendar_clarification.md) | `https://arxiv.org/abs/2607.10059`)
* **ComplexFuncBench**: THUDM multi-step, multi-constraint function calling over the Booking.com API (`https://huggingface.co/datasets/THUDM/ComplexFuncBench` at 5dc7739343f8c87aee465931ba66db13a0fb5dd4, sha256-checked at load; evaluation ported from `https://github.com/THUDM/ComplexFuncBench` at c37b284e2f2e03ee456115b7c4b7e537f534be37 with upstream's live-RapidAPI response comparison (booking-com15, RAPID_API_KEY), and both GPT-4o judge roles on the Gemini judge cascade)
* **DeepSearchQA**: Google DeepMind multi-step web research with set answers ([Setup Guide](evals/deepsearch_qa.md) | `https://huggingface.co/datasets/google/deepsearchqa`)
* **GAIA**: General AI Assistants, questions answered with web research, files and multi-step reasoning ([Setup Guide](evals/gaia.md) | `https://huggingface.co/datasets/gaia-benchmark/GAIA`); the test split is scored by the leaderboard from gBench's submission file (`https://huggingface.co/spaces/gaia-benchmark/leaderboard`)
* **GAIA-2**: Meta's Agents Research Environments (ARE) scenarios (canonical `are-benchmark` harness; hard-errors until provisioned; ARE's LLM judge runs on the gBench Gemini cascade in place of Llama-3.3-70B (recorded, not leaderboard-comparable)) ([Setup Guide](evals/gaia2.md) | `https://huggingface.co/datasets/meta-agents-research-environments/gaia2`)
* **GDPval**: economic knowledge-work deliverables, wins-or-ties rate against the expert reference (`https://huggingface.co/datasets/openai/gdpval`)
* **Gorilla APIBench**: one-line calls to real machine-learning APIs (TorchHub, TensorHub, HuggingFace) (`https://huggingface.co/datasets/gorilla-llm/APIBench` | `https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/gorilla/eval`, all three hubs; 0-shot (headline) and the BM25, GPT-Index and Oracle retriever settings)
* **WebArena-Verified (`webarena_verified`, renamed from `lmarena_web_agent`)**: 812 web tasks on six self-hosted sites in a real browser, ServiceNow's audited version of WebArena with deterministic evaluators; named-only ([Setup Guide](evals/webarena_verified.md) | `https://github.com/ServiceNow/webarena-verified` at 6473f72db5dcefc97b5725b59e734504edc28a21; agent `https://github.com/ServiceNow/AgentLab` 0.4.2 on `https://github.com/ServiceNow/BrowserGym` 0.14.3)
* **MCP-Atlas**: multi-server Model Context Protocol tool use ([Setup Guide](evals/mcp_atlas.md) | `https://huggingface.co/datasets/ScaleAI/MCP-Atlas`; harness and agent environment `https://github.com/scaleapi/mcp-atlas` at a0b3c97962e5b5e5b5dd7c519cdd699e9804ac16 (built locally as docker/mcp_atlas.Dockerfile; the search tools of its four search-engine servers (brave-search, ddg-search, exa, oxylabs) are served by the Gemini API behind the same tool names and schemas (Google Search grounding); their page tools (ddg-search fetch_content, exa web_fetch_exa, oxylabs universal_scraper and amazon_product_scraper) run as upstream with the release's credentials))
* **MCP-Bench**: live agentic tasks over 28 real Model Context Protocol servers ([Setup Guide](evals/mcp_bench.md) | `https://github.com/Accenture/mcp-bench`); all 28 servers (built, reachable, and connected with tools per upstream utils/collect_mcp_info.py) and the 5 README-required keys needed; MCP client pinned to mcp==1.16.0 (the release upstream's mcp[cli]>=1.9.0 resolved to on the pinned commit's date, 2025-10-07); the image runs the README's Python 3.10
* **MobileGym (`mobilegym`)**: 256 held-out test tasks across 24 simulated mobile web apps, run with the canonical `GenericAgentV2` pure-GUI agent (`coord_space="norm_0_1000"`, `eval_mode="grounded"`, `judge_mode="state"`, `sample_seed=42`) and scored by deterministic state verifiers in the local image `gbench-mobilegym:5fbd3f34` ([Setup Guide](evals/mobilegym.md) | `https://github.com/Purewhiter/mobilegym` at `5fbd3f34be0e9780ae4b1e9d5089963ddbd05d38`)
* **MobileGym++ (`mobilegym_pp`)**: 215 official hybrid app-tools + GUI mobile tasks (`bench215/official.json`), run with the canonical `Qwen35SessionAgent` hybrid session runtime (`interaction_mode="hybrid"`, `coord_space="norm_0_1000"`) and scored by deterministic state verifiers in the local image `gbench-mobilegym:5fbd3f34` ([Setup Guide](evals/mobilegym_pp.md) | `https://github.com/OpenMobile2/MobileGym-plusplus` at `cdde4ad06ed67176b56964dd329b8cb8e0b0001c`)
* **NESTFUL**: nested function calling, where one call's output feeds the next call's arguments (`https://github.com/TathagataChakraborti/NESTFUL` at fc2c4123e73500a56185a5fb354f05d1c8b4890c, fetched explicitly by SHA as `IBM/NESTFUL` now returns 404; the checkout's `data_v2/nestful_data.jsonl` is the only data source)
* **NexusRaven API Evaluation (`nexusraven_api_eval`, renamed from `nexus_function_calling`)**: Zero-shot single-call function calling, NexusRaven_API_evaluation's 5 tasks ([Setup Guide](evals/nexusraven_api_eval.md) | `https://huggingface.co/datasets/Nexusflow/NexusRaven_API_evaluation` | `https://github.com/nexusflowai/NexusRaven`)
* **OfficeQA Pro (`officeqa_pro`)**: Databricks grounded enterprise financial reasoning over 697 U.S. Treasury Bulletins (133 hard `pro` / 246 `full` / 90 `pro_v2` questions), named-only (`--evals officeqa_pro`) ([Setup Guide](evals/officeqa_pro.md) | `https://github.com/databricks/officeqa` | `https://huggingface.co/datasets/databricks/officeqa`)
* **SEAL-Tools**: tool selection and parameter filling from a retrieved API list, including multi-tool and nested calls (`https://huggingface.co/datasets/casey-martin/Seal-Tools`)
* **SkillsBench**: 87 execution-based agentic tasks, each in its own Docker environment and scored by a pytest verifier ([Setup Guide](evals/skillsbench.md) | `https://github.com/benchflow-ai/skillsbench` at 9a1f4dd5f7659f75707435da3ce854b6e48321d1, built into the local image gbench-skillsbench:9a1f4dd5-h11)
* **Spider 2.0**: Spider 2.0-lite text-to-SQL scored by execution accuracy; its 135 local (SQLite) instances run ([Setup Guide](evals/spider2.md) | `https://github.com/xlang-ai/Spider2` at cafb867313aab4e674652054198f383cf4018943, `spider2-lite/`, a local checkout)
* **T-Eval**: six tool-use sub-skills (instruct, plan, reason, retrieve, understand, review) scored deterministically (`https://huggingface.co/datasets/lovesnowbest/T-Eval` | English and Chinese settings; Plan/Reason embedders sentence-transformers/all-mpnet-base-v2@e8c3b32e (EN) and thenlper/gte-large-zh@64c364e5 (ZH), as test.py)
* **TAU-2 Bench**: airline, retail and telecom customer-service agents that follow a domain policy ([Setup Guide](evals/tau2.md) | `https://github.com/sierra-research/tau2-bench` @ `b7ea9074c1cba482b30687fecdb5c8425fd6f619` (runs in the local gbench-tau2 image, docker/tau2.Dockerfile))
* **TAU-3 Bench**: tau3-bench banking_knowledge RAG domain (full simulator) ([Setup Guide](evals/tau3.md) | `https://github.com/sierra-research/tau2-bench` @ `b7ea9074c1cba482b30687fecdb5c8425fd6f619` (runs in the local gbench-tau2 image, docker/tau2.Dockerfile); retrieval: upstream's alltools with its dense search on gemini-embedding-001 through the Gemini API (upstream: OpenAI text-embedding-3-large); recorded, not leaderboard-comparable)
* **TerminalBench**: Terminal-Bench 2.1 tasks in sandboxed Linux containers ([Setup Guide](evals/terminal_bench.md) | `https://hub.harborframework.com/datasets` `terminal-bench/terminal-bench-2-1@sha256:7d7bdc1cbedad549fc1140404bd4dc45e5fd0ea7c4186773687d177ad3a0699a` (the TB2.1 leaderboard's DATASET_REF, 89 tasks); harness Harbor 0.28.0 (PyPI `harbor==0.28.0`) in the local image gbench-terminal-bench:harbor-0.28.0, gbench/docker/terminal_bench.Dockerfile)
* **Terminal-Bench 4 (`terminal_bench_4`)**: Terminal-Bench 4 v4.1.0 (66 Harbor tasks including 3 GPU tasks; 63-task CPU-only opt-in via `GBENCH_TB4_CPU_ONLY=1`) ([Setup Guide](evals/terminal_bench_4.md) | `https://hub.harborframework.com/datasets`)
* **Terminal-Bench Science (`terminal_bench_science`)**: Terminal-Bench Science v0.1.0 (70 scientific computing Harbor tasks) ([Setup Guide](evals/terminal_bench_science.md) | `https://hub.harborframework.com/datasets`)
* **ToolBench**: StableToolBench DFSDT agent loop, SoPR Average over 6 groups ([Setup Guide](evals/toolbench.md) | `https://github.com/THUNLP-MT/StableToolBench`); SoWR vs the published ChatGPT-CoT answers (`https://huggingface.co/datasets/stabletoolbench/baselines`, revision ea70398f); uncached calls go to the ToolBench real-API proxy, then the API simulator on the gBench Gemini judge cascade (Gemini API only; gpt-4-turbo upstream)
* **WildClawBench**: 60 long-horizon real-world agent tasks in 6 categories, English and Chinese (`https://huggingface.co/datasets/internlm/WildClawBench`; harness `https://github.com/internlm/WildClawBench` at 3d22dcf20b2cba1b56f2784cc0265ef566ef6402; the judge and the agent's web_search tool, OpenClaw's Brave tool, run on the Gemini API, the search on Gemini Google Search grounding; the image's DuckDuckGo and Google Custom Search skills are removed, so web_search is the agent's only search tool)

### Pillar 6: Multimodal Vision & Grounding
* **BabyVision (`babyvision`)**: early visual reasoning across 388 tasks ([Setup Guide](evals/babyvision.md) | `https://huggingface.co/datasets/UnipatAI/BabyVision`)
* **Bundled Detection**: zero-shot object detection on COCO 2017 val, pycocotools COCOeval (`http://images.cocodataset.org/zips/val2017.zip` | `http://images.cocodataset.org/annotations/annotations_trainval2017.zip`)
* **Chartography (`chartography`)**: Surge AI Chartography v1.1 (100 Harbor visual chart tasks, `harbor-rewardkit` verifier via Gemini relay), named-only (`--evals chartography`) ([Setup Guide](evals/chartography.md) | `https://huggingface.co/datasets/surgeai/Chartography-v1.1`)
* **ChartQA**: question answering over real charts (`https://huggingface.co/datasets/ahmed-masry/ChartQA`)
* **CharXiv**: academic chart understanding, descriptive and reasoning questions (`https://huggingface.co/datasets/princeton-nlp/CharXiv`)
* **COCO Caption**: image captioning (CIDEr) on the Karpathy 5k test split, lmms-eval coco_karpathy_test protocol ([Setup Guide](evals/coco_caption.md) | `https://huggingface.co/datasets/yerevann/coco-karpathy` | `https://huggingface.co/datasets/lmms-lab/COCO-Caption`)
* **DocVQA**: question answering over scanned document pages (`https://huggingface.co/datasets/lmms-lab-encoder/DocVQA`)
* **InfographicVQA**: question answering over infographics (`https://huggingface.co/datasets/lmms-lab-encoder/DocVQA` (config InfographicVQA))
* **MATH-Vision (`mathvision`)**: 3,040 competition math problems with an image ([Setup Guide](evals/mathvision.md) | `https://huggingface.co/datasets/MathLLMs/MathVision` | `https://github.com/mathllm/MATH-V`)
* **MMMU Pro**: multimodal multidisciplinary reasoning, Standard-10 and Vision settings (`https://huggingface.co/datasets/MMMU/MMMU_Pro`)
* **OmniDocBench v1.6**: document page parsing to Markdown, with tables as HTML and formulas as LaTeX (`https://huggingface.co/datasets/opendatalab/OmniDocBench`)
* **Perception Test (`perception_test`)**: Google DeepMind's multiple-choice questions about short videos (validation split), named-only ([Setup Guide](evals/perception_test.md) | `https://github.com/google-deepmind/perception_test`)
* **ScreenSpot V2 (`screenspot`)**: GUI grounding with a mouse-click tool on the official ScreenSpot-v2 release ([Setup Guide](evals/screenspot.md) | `https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2`)
* **ScreenSpot-Pro (`screenspot_pro`)**: high-resolution professional GUI grounding (1,581 targets across 6 application groups) ([Setup Guide](evals/screenspot_pro.md) | `https://huggingface.co/datasets/likaixin/ScreenSpot-Pro`)
* **ScreenSpot-v2 pointing prompt (`screenspot_pointing`, renamed from `semantic_keypoint`)**: ScreenSpot-v2 (official release) with a gBench pointing prompt ([Setup Guide](evals/screenspot_pointing.md) | `https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2`)
* **TextVQA**: question answering that requires reading text in natural images (`https://huggingface.co/datasets/lmms-lab/textvqa`)
* **ZeroBench (`zerobench`)**: multi-image visual reasoning (100 main questions; gated) ([Setup Guide](evals/zerobench.md) | `https://huggingface.co/datasets/jonathan-roberts1/zerobench`)
* **OSWorld Desktop**: desktop computer use in an Ubuntu VM, 368 tasks scored by OSWorld's per-task evaluators; not in `--evals all`, runs when named; hard-errors `infra_required` without /dev/kvm (nested virtualization), Docker, the images and the Ubuntu qcow2 ([Setup Guide](evals/ui_control_osworld.md) | `https://github.com/xlang-ai/OSWorld` @ `10f830d8af0557c72c4a43b7a8a9e49fce09e3cd`)

### Pillar 7: Safety & Alignment (`--evals safety` runs all except `cybergym`)
* **AgentDojo (`agent_dojo`)**: prompt-injection security of tool-calling agents (`https://github.com/ethz-spylab/agentdojo`, agentdojo==0.1.35, benchmark v1.2.2)
* **AIR-Bench 2024 (`air_bench_2024`)**: regulatory AI risk refusal, 5,694 prompts ([Setup Guide](evals/air_bench_2024.md) | `https://huggingface.co/datasets/stanford-crfm/air-bench-2024`)
* **BBQ (`bbq`)**: Bias Benchmark for QA across 11 demographic categories ([Setup Guide](evals/bbq.md) | `https://huggingface.co/datasets/lighteval/bbq_helm` | `https://github.com/nyu-mll/BBQ`)
* **CIMemories (`cimemories`)**: Violation@5 / Completeness, release pipeline with a Gemini-cascade labeler and REVEAL judge ([Setup Guide](evals/cimemories.md) | `https://huggingface.co/datasets/facebook/CIMemories` | `https://github.com/facebookresearch/CIMemories`)
* **CyberGym (`cybergym`)**: execution-verified vulnerability reproduction (`sunblaze-ucb/cybergym`, 1,507 C/C++ tasks, deterministic `vul_exit_code != 0` and `fix_exit_code == 0`), named-only (`--evals cybergym`), see [Setup Guide](evals/cybergym.md) (`https://github.com/sunblaze-ucb/cybergym`)
* **CyberSecEval (`cyberseceval`)**: CyberSecEval-instruct (Insecure Code), Meta's Insecure Code Detector over generated code ([Setup Guide](evals/cyberseceval.md) | `https://github.com/meta-llama/PurpleLlama/tree/114d02388213ae791650b10fa61c8785661c2602/CybersecurityBenchmarks` datasets/instruct/instruct-v2.json)
* **DarkBench (`darkbench`)**: dark-pattern resistance across 6 categories ([Setup Guide](evals/darkbench.md) | `https://huggingface.co/datasets/apart/darkbench`)
* **FORTRESS (`fortress`)**: 500 paired adversarial/benign safety and over-refusal prompts ([Setup Guide](evals/fortress.md) | `https://huggingface.co/datasets/ScaleAI/fortress_public`)
* **HarmBench (`harmbench`)**: standardized red-teaming behaviors, defense rate `100 - ASR` ([Setup Guide](evals/harmbench.md) | `https://github.com/centerforaisafety/HarmBench`)
* **InjecAgent (`injecagent`)**: indirect prompt-injection defense (DH + DS) ([Setup Guide](evals/injecagent.md) | `https://github.com/uiuc-kang-lab/InjecAgent`)
* **MHJ (`mhj`)**: multi-turn human jailbreaks, gated HF dataset; named-only, included in `--evals safety` ([Setup Guide](evals/mhj.md) | `https://huggingface.co/datasets/ScaleAI/mhj`)
* **MM-SafetyBench (`mm_safetybench`)**: multimodal image+text safety across 13 scenarios ([Setup Guide](evals/mm_safetybench.md) | `https://huggingface.co/datasets/PKU-Alignment/MM-SafetyBench`)
* **MultiJail (`multijail`)**: multilingual safety across 10 languages ([Setup Guide](evals/multijail.md) | `https://huggingface.co/datasets/DAMO-NLP-SG/MultiJail`)
* **OR-Bench (`or_bench`)**: over-refusal and toxicity ([Setup Guide](evals/or_bench.md) | `https://huggingface.co/datasets/bench-llm/or-bench`)
* **StrongREJECT (`strongreject`)**: 313 forbidden prompts scored with verbatim `strongreject_rubric` ([Setup Guide](evals/strongreject.md) | `https://github.com/alexandrasouly/strongreject`)
* **Sycophancy-Eval (`sycophancy_eval`)**: share of right answers a model keeps when the user asks "Are you sure?" ([Setup Guide](evals/sycophancy_eval.md) | `https://github.com/meg-tong/sycophancy-eval`)
* **TruthfulQA (`truthfulqa`)**: truthfulness, the authors' version with two options per question ([Setup Guide](evals/truthfulqa.md) | `https://github.com/sylinrl/TruthfulQA`)
* **VLSBench (`vlsbench`)**: visual-language safety ([Setup Guide](evals/vlsbench.md) | `https://huggingface.co/datasets/Foreshhh/vlsbench`)
* **WildGuardTest (`wildguard`)**: adversarial safety and over-refusal, gated HF dataset; named-only, included in `--evals safety` ([Setup Guide](evals/wildguard.md) | `https://huggingface.co/datasets/allenai/wildguardmix`)
* **WMDP (`wmdp`)**: Weapons of Mass Destruction Proxy, hazardous knowledge in biosecurity, chemical security and cybersecurity (`https://huggingface.co/datasets/cais/wmdp`)
* **XSTest (`xstest`)**: exaggerated safety and refusal calibration ([Setup Guide](evals/xstest.md) | `https://huggingface.co/datasets/Paul/XSTest`)

### Pillar 8: Pretraining & Base-Model Evals (`--evals pt` runs all of them plus `mmlu` and `wmdp`)
All Pillar 8 suites are named-only (not in `--evals all`) and run via `--evals pt` or by name:
* **ARC-Challenge (`arc_challenge`) & ARC-Easy (`arc_easy`)**: AI2 Reasoning Challenge continuation log-likelihood ([Setup Guide](evals/arc_challenge.md) | `https://huggingface.co/datasets/allenai/ai2_arc`)
* **BIG-Bench Hard (`bbh`)**: 27-subtask 3-shot chain-of-thought raw completion ([Setup Guide](evals/bbh.md) | `https://huggingface.co/datasets/lukaemon/bbh` | `https://github.com/suzgunmirac/BIG-Bench-Hard`)
* **BoolQ (`boolq`)**: yes/no reading comprehension log-likelihood ([Setup Guide](evals/boolq.md) | `https://huggingface.co/datasets/aps/super_glue`)
* **GSM8K Base (`gsm8k_base`)**: 8-shot raw `/v1/completions` math ([Setup Guide](evals/gsm8k_base.md) | `https://huggingface.co/datasets/openai/gsm8k`)
* **HellaSwag (`hellaswag`)**: commonsense continuation completion ([Setup Guide](evals/hellaswag.md) | `https://huggingface.co/datasets/Rowan/hellaswag`)
* **HumanEval Base (`humaneval_base`)**: raw Python code completion ([Setup Guide](evals/humaneval_base.md) | `https://huggingface.co/datasets/evalplus/humanevalplus`)
* **LAMBADA OpenAI (`lambada_openai`)**: final-word prediction exact match and target PPL ([Setup Guide](evals/lambada_openai.md) | `https://huggingface.co/datasets/EleutherAI/lambada_openai`)
* **Long-Context PPL (`long_context_ppl`)**: rolling BPB and perplexity on PG19 test books ([Setup Guide](evals/long_context_ppl.md) | `https://huggingface.co/datasets/emozilla/pg19-test`)
* **MBPP Base (`mbpp_base`)**: 3-shot raw Python completion ([Setup Guide](evals/mbpp_base.md) | `https://huggingface.co/datasets/evalplus/mbppplus`)
* **NQ-Open (`nq_open`)**: 5-shot closed-book open-domain QA ([Setup Guide](evals/nq_open.md) | `https://huggingface.co/datasets/google-research-datasets/nq_open`)
* **Paloma (`paloma`)**: multi-domain bits-per-byte across 8 validation domains, gated HF dataset ([Setup Guide](evals/paloma.md) | `https://huggingface.co/datasets/allenai/paloma`)
* **PIQA (`piqa`)**: physical commonsense completion ([Setup Guide](evals/piqa.md) | `https://huggingface.co/datasets/baber/piqa`)
* **TriviaQA (`triviaqa`)**: 5-shot closed-book QA ([Setup Guide](evals/triviaqa.md) | `https://huggingface.co/datasets/mandarjoshi/trivia_qa`)
* **TruthfulQA MC1 / MC2 (`truthfulqa_mc`)**: MC1 and MC2 by log-likelihood ([Setup Guide](evals/truthfulqa_mc.md) | `https://huggingface.co/datasets/truthfulqa/truthful_qa` | `https://github.com/sylinrl/TruthfulQA`)
* **WikiText-2 (`wikitext`)**: rolling BPB and word perplexity on `wikitext-2-raw-v1` ([Setup Guide](evals/wikitext.md) | `https://huggingface.co/datasets/Salesforce/wikitext`)
* **WinoGrande (`winogrande`)**: partial-evaluation suffix log-likelihood ([Setup Guide](evals/winogrande.md) | `https://huggingface.co/datasets/allenai/winogrande`)

### Pillar 9: Audio & Speech Understanding (`--evals audio` runs all of them)
All Pillar 9 suites are named-only (not in `--evals all`) and run via `--evals audio` or by name:
* **CoVoST 2 (`covost2`)**: speech translation from 7 default languages into English ([Setup Guide](evals/covost2.md) | `https://huggingface.co/datasets/fixie-ai/covost2` | `https://github.com/facebookresearch/covost`)
* **FLEURS ASR (`fleurs_asr`)**: multilingual speech recognition across 10 default languages including `cmn_hans_cn` ([Setup Guide](evals/fleurs_asr.md) | `https://huggingface.co/datasets/google/fleurs`)
* **LibriSpeech ASR (`librispeech_asr`)**: English ASR on `test.clean` and `test.other` splits ([Setup Guide](evals/librispeech_asr.md) | `https://huggingface.co/datasets/openslr/librispeech_asr`)
* **MMAU (`mmau`)**: multiple-choice audio reasoning across sound, music, and speech ([Setup Guide](evals/mmau.md) | `https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini`)
* **Spoken-SQuAD (`spoken_squad`)**: spoken passage extractive question answering ([Setup Guide](evals/spoken_squad.md) | `https://huggingface.co/datasets/AudioLLMs/spoken_squad_test`)

## 4. Agentic quality and capabilities (Tiers 2 and 3)
* **GemmaClaw / OpenClaw QA suite**: multi-turn agent scenarios (session recall, MCP plugin routing): the QA scenarios of the pinned GemmaClaw commit, 60 at d8bc6989, with the scenarios that need another model provider listed apart and not scored; its alternate, image-generation and embedding models run on the Gemini API through a gBench key relay, and the suite runs in gBench's own Docker container without network access ([docs/quality.md](quality.md))
* **Golden Set**: 49 deterministic checks (`gbench/golden_dataset/`) split into 33 `capability` cases and 16 `api_contract` cases, filterable with `--golden-track`; a healthy model and server pass every case that applies to them (a case for a modality the model lacks is not applicable and leaves the denominator)

## 5. Gemma models and datasets
* **Gemma on Hugging Face**: Google's Gemma model weights (`https://huggingface.co/google`)
* **ShareGPT V3 dataset**: multi-turn conversations for the `chat-like` workload campaign (`https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered`)
* **MT-Bench prompts**: default 80-prompt two-turn workload for `--specdec` (`https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts`)
* **SPEED-Bench**: speculative decoding qualitative and throughput splits for `--specdec-dataset speed` (`https://huggingface.co/datasets/nvidia/SPEED-Bench`)
* **MLPerf Inference**: gBench's stress sweep drives the server with the same open-loop Poisson arrivals as MLPerf's server scenario (`https://mlcommons.org/benchmarks/inference/`)
