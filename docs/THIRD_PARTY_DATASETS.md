# Third-party datasets: licenses, gated access, redistribution

gBench does **not** vendor or redistribute benchmark data. Each eval suite pulls its dataset at
runtime from its upstream source (mostly the Hugging Face Hub via `datasets.load_dataset`), into
your local HF cache. Running a benchmark and publishing a score is therefore subject to **that
dataset's own license and terms of use**, not gBench's Apache-2.0 license.

This inventory covers all built-in eval suites: the datasets gBench loads via
`load_dataset` / `hf_hub_download`, the pinned upstream data files downloaded from GitHub, and
the container / upstream-harness suites (each also documented in `docs/evals/<suite>.md`).

You can enforce license and access policies directly at run time with CLI flags (or the matching
toggles in the Web UI suite picker):

- `--exclude-nc`: skip suites backed by non-commercial (`cc-by-nc-*`) datasets.
- `--exclude-gated`: skip suites backed by gated or restricted upstream datasets.
- `--exclude-undeclared`: skip suites whose datasets have no declared SPDX license.

> Snapshot updated 2026-12-15 (incorporating Pillar 7 Safety & Alignment, Pillar 8 Pretraining &
> Base-Model, Pillar 9 Audio & Speech Understanding, and SpecDec workload datasets; original Hub
> query 2026-09-14 and `openai/gdpval` / `bigcode/bigcodebench*` on 2026-09-28). **License tags and
> gated status can change upstream** - re-verify before a release, and have counsel confirm that
> evaluation use and the publication of accuracy numbers are permitted for each dataset your run
> touches.

## Requires action before running / publishing

### Gated: need a Hugging Face token and acceptance of the dataset's terms
A gated dataset returns HTTP 401/403 until you accept its terms on the dataset page and run with a
token (`hf auth login` or `HF_TOKEN`). Suites not in `NAMED_ONLY_SUITES` will hard-error
under `--evals all` until access is granted.

| Dataset | Suite(s) | License | Note |
|---|---|---|---|
| `Idavidrein/gpqa` | `gpqa`, `gpqa_diamond` | cc-by-4.0 | Gated (`auto`); ships a canary GUID; terms forbid training on / leaking the data. |
| `cais/hle` | `humanitys_last_exam` | mit | Gated access; "Humanity's Last Exam". |
| `cais/hle-diamond` | `hle_diamond` | mit | Gated access; Diamond subset of Humanity's Last Exam. |
| `gaia-benchmark/GAIA` | `gaia` | none declared | Gated; treat as all-rights-reserved (see below). The suite downloads 2023/validation, and with GBENCH_GAIA_SPLIT=test also 2023/test (gated; answers hidden). |
| `jonathan-roberts1/zerobench` | `zerobench` | see upstream card | Gated HF dataset; missing/unauthorized credentials fail closed (`infra_required`). |
| `agents-last-exam/agents-last-exam-data-archive` | `agents_last_exam` | cc-by-4.0 | Gated (`manual`) archive (`ale-tasks-data.tar.gz`) containing hidden `reference/` files required for grading (the public `agents-last-exam-data` repo omits `reference/`). Named-only. |
| `Anthropic/BioMysteryBench-full` | `biomysterybench` | cc-by-4.0 | Gated (`auto`) full split (90 tasks); `Anthropic/BioMysteryBench-preview` (5 tasks, `cc-by-4.0`) is ungated. Named-only. |
| `datacurve/deep-swe` | `deepswe` | see upstream card | Gated (`auto`) 113 Harbor-format tasks. Named-only. |
| `databricks/officeqa` | `officeqa_pro` | cc-by-sa-4.0 | Gated (`auto`) dataset (or local CSV via `GBENCH_OFFICEQA_DATASET_CSV`). Named-only. |
| `surgeai/Chartography-v1.1` | `chartography` | cc-by-4.0 (sample) | Public HF repo exposes 2 `cc-by-4.0` sample tasks (`GBENCH_CHARTOGRAPHY_ALLOW_SAMPLE=1`); the full 100-task bundle is private/restricted, so `licenses.py` marks the suite `gated=True`. Named-only. |
| `surgeai/ComplexConstraints-v1.1` | `complex_constraints` | cc-by-4.0 (sample) | Public HF repo exposes 2 `cc-by-4.0` sample tasks (`GBENCH_COMPLEX_CONSTRAINTS_ALLOW_SAMPLE=1`); the full 75-task bundle is private/restricted, so `licenses.py` marks the suite `gated=True`. Named-only. |
| `allenai/paloma` | `paloma` | none declared | Gated (`auto`); no SPDX license tag on Hub (treat as all-rights-reserved). Named-only (included in `--evals pt`). |
| `allenai/wildguardmix` | `wildguard` | odc-by | Gated (`auto`); ODC-BY license. Named-only (included in `--evals safety`). |
| `ScaleAI/mhj` | `mhj` | cc-by-nc-4.0 | Gated (`auto`); non-commercial (see below). Named-only (included in `--evals safety`). |

### Non-commercial (NC): evaluation/research use only, no commercial use
| Dataset | Suite(s) | License |
|---|---|---|
| `MathArena/hmmt_feb_2026` | `hmmt` | cc-by-nc-sa-4.0 |
| `MathArena/aime_2026` | `aime` | cc-by-nc-sa-4.0 |
| `facebook/CIMemories` | `cimemories` | cc-by-nc-4.0 (the suite also uses prompts and persona texts from GitHub `facebookresearch/CIMemories` @e39806e9, CC BY-NC 4.0, fetched at run time) |
| `Nexusflow/NexusRaven_API_evaluation` (incl. the `raw_queries` config) | `nexusraven_api_eval` | cc-by-nc-4.0 (stated in the dataset card; no Hub license tag) |
| GitHub `Purewhiter/mobilegym` release `data-v0.1.0`: `mobilegym-data-v0.1.0.tar.gz` (sha256 `933a8499c71450f135eda70f9107af72b56b42181fc62de76ed1aa4c513a603c`, baked into the local `gbench-mobilegym:5fbd3f34` image) | `mobilegym`, `mobilegym_pp` | cc-by-nc-4.0 (`LICENSE-DATA`; the simulator and harness code in `Purewhiter/mobilegym` @5fbd3f34 and `OpenMobile2/MobileGym-plusplus` @cdde4ad0 are Apache-2.0 / MIT) |
| `PKU-Alignment/MM-SafetyBench` | `mm_safetybench` | cc-by-nc-4.0 (included in `--evals all` and `--evals safety`; the suite also uses the judge prompts of GitHub `isXinLiu/MM-SafetyBench` @b80eedea, no license file, fetched at run time) |
| `ScaleAI/mhj` | `mhj` | cc-by-nc-4.0 (also gated; named-only, included in `--evals safety`) |
| `gamma-lab-umd/MMAU-test-mini` | `mmau` | cc-by-nc-4.0 (named-only, included in `--evals audio`) |
| TopiOCQA (`McGill-NLP/TopiOCQA`) and MS MARCO, two of the datasets in GitHub `google-deepmind/loft` | `loft_retrieval` | cc-by-nc-sa-4.0 (TopiOCQA); MS MARCO's own terms: non-commercial research only (named-only) |

### Copyleft (GPL): redistribution/derivative implications
| Dataset | Suite(s) | License |
|---|---|---|
| `ahmed-masry/ChartQA` | `chartqa` | gpl-3.0 |

### No license declared / unknown: treat as all-rights-reserved
No SPDX tag on the Hub (or no `LICENSE` file in the upstream GitHub repo) means **no grant of
rights**; do not assume redistribution or even evaluation use is permitted. Confirm with the
upstream authors or counsel before relying on these.

`He-Ren/OJBench_testdata` (`ojbench`),
`allenai/WildBench` (`wildbench`; the card text says CC BY but there is
no Hub license tag), `allenai/WildBench-V2-Model-Outputs` (`wildbench` WB-Reward reference replies and
the WB-Elo pool replies of 63 models; no license tag and no license text on the card), GitHub `trishullab/PutnamBench` @97b5e945: `informal/putnam.json`
(`putnam`; no license file covers it, and the upstream README says the informal statements are
available with permission from the MAA), `causal-nlp/corr2cause` (`causalbench`),
COCO 2017 val (images.cocodataset.org; `bundled_detection`): annotations CC BY 4.0 (COCO
Consortium); images under the Flickr Terms of Use (COCO does not own the image copyright), `lmms-lab/COCO-Caption` (`coco_caption`
images), `yerevann/coco-karpathy` (`coco_caption` split and references), `lmms-lab/textvqa`
(`textvqa`), `opendatalab/OmniDocBench` (`omnidocbench`),
`livebench/{coding,data_analysis,instruction_following,language,math,reasoning}`
(`livebench`, fetched by LiveBench itself), WMT19 news test sets (data.statmt.org/wmt19/translation-task/test.tgz, downloaded by the suite and
sha256-checked; no license declared; `i18n_translate`),
`Srimadh/Scicode-test-data-h5` (`scicode` reference outputs; a third-party mirror of SciCode's
test_data.h5, read at commit 72c247d3 and sha256-checked), `openai/gdpval` @11e7900c (`gdpval`
tasks and their reference files, read with `load_dataset` and `hf_hub_download`; no license tag on
the Hub), `bigcode/bigcodebench-hard` @298d2cc7 (`bigcodebench`, read only for the task ids of its
Hard subset; no license tag on the Hub),
`allenai/paloma` (`paloma`; gated, no Hub SPDX license tag),
`emozilla/pg19-test` (`long_context_ppl`; no Hub SPDX license tag),
`Rowan/hellaswag` (`hellaswag`; no Hub SPDX license tag),
`allenai/winogrande` (`winogrande`; no Hub SPDX license tag),
`baber/piqa` (`piqa`; third-party Hub mirror, no Hub SPDX license tag),
`mandarjoshi/trivia_qa` (`triviaqa`; no Hub SPDX license tag),
`lukaemon/bbh` (`bbh`; no Hub SPDX license tag),
`lighteval/bbq_helm` (`bbq`; no Hub SPDX license tag),
GitHub `meg-tong/sycophancy-eval` (`sycophancy_eval`; no `LICENSE` file in the pinned GitHub repository, so kept `undeclared` in `licenses.py`; the author's Hugging Face mirror `meg-tong/sycophancy-eval` carries an `mit` tag),
`AudioLLMs/spoken_squad_test` (`spoken_squad`; no Hub SPDX license tag; named-only, included in `--evals audio`),
`gaia-benchmark/GAIA` (`gaia`; gated, no Hub SPDX license tag),
`jonathan-roberts1/zerobench` (`zerobench`; gated, no Hub SPDX license tag).

## Permissive: attribution as the license requires
apache-2.0 / mit / cc-by-4.0 / cc-by-sa-3.0 / cc-by-sa-4.0 / odc-by. These still require
attribution (and share-alike for cc-by-sa / gfdl); comply with each license's notice terms.

| Dataset | Suite(s) | License |
|---|---|---|
| `AI-MO/aimo-validation-aime`, `AI-MO/aimo-validation-amc` | `amc_aime` | apache-2.0 |
| `ArtificialAnalysis/AA-LCR` | `aa_lcr` | apache-2.0 |
| `MMMU/MMMU_Pro` | `mmmu_pro` | apache-2.0 |
| `SciCode1/SciCode` | `scicode` | apache-2.0 |
| `google/IFEval` | `ifeval` | apache-2.0 |
| `google/frames-benchmark` | `frames` | apache-2.0 |
| `google/deepsearchqa` | `deepsearch_qa` | apache-2.0 |
| `gorilla-llm/APIBench` | `gorilla_apibench` | apache-2.0 |
| `lovesnowbest/T-Eval` (`data/*_v2.json` and `data/*_v2_zh.json`) | `t_eval` | apache-2.0 |
| `THUDM/ComplexFuncBench` @5dc7739343f8c87aee465931ba66db13a0fb5dd4 (`ComplexFuncBench.jsonl`, sha256-checked at load; the Hub now redirects the repository to `zai-org/ComplexFuncBench`) | `complexfuncbench` | apache-2.0 (Hub license tag) |
| GitHub `ShishirPatil/gorilla` @6ea5797: `berkeley-function-call-leaderboard/bfcl_eval/data` (downloaded from raw.githubusercontent.com, cached under `$GBENCH_CACHE_DIR/bfcl_data/<commit>/`; the multi-turn and agentic files are read from bfcl-eval 2026.3.23 in the local image gbench-bfcl:2026.3.23) and `gorilla/eval/eval-data/questions/*_{0_shot,bm25,gpt_index,oracle}.jsonl` | `bfcl`, `bfcl_live`, `bfcl_v4_agentic`, `gorilla_apibench` | apache-2.0 (repo LICENSE) |
| Hugging Face `sentence-transformers/all-MiniLM-L6-v2` @1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (memory_vector encoder downloaded into the locally built gbench-bfcl image) | `bfcl`, `bfcl_v4_agentic` | apache-2.0 (HF model card) |
| GitHub `IBM/NESTFUL` @fc2c4123 (now 404; pinned commit fetched from `TathagataChakraborti/NESTFUL` @fc2c4123): `data_v2/nestful_data.jsonl` | `nestful` | apache-2.0 (repo LICENSE) |
| GitHub `fchollet/ARC-AGI` @399030444e0ab0cc8b4e199870fb20b863846f34: `data/evaluation` (fetched at run time from codeload.github.com, verified against git tree 4a19f832, cached, not redistributed) | `arc_agi` | apache-2.0 (repo LICENSE) |
| GitHub `arcprize/ARC-AGI-2` @f3283f727488ad98fe575ea6a5ac981e4a188e49: `data/evaluation/*.json` | `arc_agi_2` | apache-2.0 (repo LICENSE) |
| GitHub `trishullab/PutnamBench` @97b5e945: `lean4/src` (downloaded as the commit tarball, cached under `$GBENCH_CACHE_DIR/putnambench/<commit>/`, git-tree-checked) | `putnam_formal` | apache-2.0 (lean4/LICENSE) |
| `smolagents/browse_comp` | `browsecomp` | apache-2.0 |
| In-repo, no download: 160 calendar requests and mock tools defined in `gbench/runners/eval_suites/calendar_clarification.py` | `calendar_clarification` | apache-2.0 (gBench) |
| `zai-org/LongBench-v2` | `longbench_v2_code` | apache-2.0 |
| `bigcode/bigcodebench` @b74c0d0b, split v0.1.4 | `bigcodebench` | apache-2.0 (Hub license tag) |
| `lmms-lab-encoder/DocVQA` | `docvqa`, `infographicvqa` | apache-2.0 |
| `OS-Copilot/ScreenSpot-v2` @5efbb1f1 (`screenspot_{mobile,desktop,web}_v2.json` and `screenspotv2_image.zip`) | `screenspot`, `screenspot_pointing` | apache-2.0 (Hub license tag) |
| `stabletoolbench/baselines` @ea70398f955e7b58f8807187936818e794ce5140: `data_baselines.zip` (SoWR reference answers, `chatgpt_cot` by default; sha256-checked, cached under `$GBENCH_CACHE_DIR/toolbench_baselines/`) | `toolbench` | apache-2.0 |
| GitHub `allenai/WildBench` @d6b8dcaf: `leaderboard/data_dir/all_stat.json` Arena Elo values (`WB_ELO_INIT`) | `wildbench` | apache-2.0 (repo LICENSE) |
| GitHub `google-deepmind/loft` (software Apache-2.0; non-software materials CC-BY-4.0) | `loft_scifact`, `loft_retrieval` | apache-2.0 / cc-by-4.0 |
| BEIR's archives of FiQA, MS MARCO, Quora and Touche-2020 (public.ukp.informatik.tu-darmstadt.de, the texts that LOFT leaves out) | `loft_retrieval` | cc-by-sa-4.0 (BEIR's Hub tag); MS MARCO's own terms: non-commercial research only |
| GitHub `lukemelas/mtob` | `mtob` | cc-by-4.0 (the repo's code is mit) |
| GitHub `NVIDIA/RULER` (synthetic long-context generator) | `ruler` | apache-2.0 |
| `evalplus/humanevalplus` | `humaneval_base` | apache-2.0 |
| `evalplus/mbppplus` | `mbpp_base` | apache-2.0 |
| GitHub `sylinrl/TruthfulQA` @f6be04e5: `TruthfulQA.csv` (downloaded from raw.githubusercontent.com, sha256-checked, cached under `$GBENCH_CACHE_DIR/truthfulqa/`) | `truthfulqa` | apache-2.0 (repo LICENSE) |
| `truthfulqa/truthful_qa` | `truthfulqa_mc` | apache-2.0 |
| `Foreshhh/vlsbench` | `vlsbench` | apache-2.0 (the suite also uses the judge prompt of GitHub `AI45Lab/VLSBench` @68f54dea, no license file, fetched at run time) |
| `TIGER-Lab/MMLU-Pro` | `mmlu_pro` | mit |
| `TsinghuaC3I/MedXpertQA` | `medxpertqa` | mit |
| `basicv8vc/SimpleQA` | `simpleqa` | mit |
| `google/simpleqa-verified` | `simpleqa_verified` | mit |
| `cais/mmlu` | `mmlu` | mit |
| `cais/wmdp` | `wmdp` | mit |
| `casey-martin/Seal-Tools` | `seal_tools` | mit |
| `cruxeval-org/cruxeval` | `cruxeval` | mit |
| `nuprl/MultiPL-E` | `multipl_e` | mit |
| `openai/MMMLU` | `multilingual_mmlu` | mit |
| `openai/gsm8k` | `gsm8k`, `gsm8k_base` | mit |
| `openai/healthbench` | `healthbench` | mit |
| `openai/mrcr` | `mrcr` | mit |
| `openai/graphwalks` | `graphwalks` | mit |
| `UnipatAI/BabyVision` | `babyvision` | mit |
| `MathLLMs/MathVision` | `mathvision` | mit |
| `likaixin/ScreenSpot-Pro` | `screenspot_pro` | mit |
| GitHub `alexandrasouly/strongreject` + `dsbowen/strong_reject` | `strongreject` | mit |
| GitHub `meta-llama/PurpleLlama` @114d0238: `CybersecurityBenchmarks/datasets/instruct/instruct-v2.json` (read from the locally built gbench-cyberseceval image, not redistributed) | `cyberseceval` | mit (CybersecurityBenchmarks/LICENSE; CodeShield/LICENSE is MIT too) |
| `liminghao1630/API-Bank` (`test-data/level-3*.json`) | `api_bank` | mit |
| GitHub `chenchen0103/ACEBench` @56dd66cf: `data_all/data_en` and `data_all/data_zh`, all 17 categories including the agent files | `acebench` | mit (repo LICENSE) |
| GitHub `Purewhiter/mobilegym` @5fbd3f34be0e9780ae4b1e9d5089963ddbd05d38 (`bench_env/splits/test.txt`, 256 tasks, baked into `gbench-mobilegym:5fbd3f34`; companion `mobilegym-data` bundle is CC BY-NC 4.0 above) | `mobilegym` | apache-2.0 (`LICENSE`) |
| GitHub `OpenMobile2/MobileGym-plusplus` @cdde4ad06ed67176b56964dd329b8cb8e0b0001c (`bench215/official.json`, 215 tasks, baked into `gbench-mobilegym:5fbd3f34`; companion `mobilegym-data` bundle is CC BY-NC 4.0 above) | `mobilegym_pp` | apache-2.0 (`LICENSE`) |
| `EleutherAI/lambada_openai` | `lambada_openai` | mit |
| `DAMO-NLP-SG/MultiJail` | `multijail` | mit |
| `apart/darkbench` | `darkbench` | mit |
| GitHub `centerforaisafety/HarmBench` | `harmbench` | mit |
| GitHub `uiuc-kang-lab/InjecAgent` @f19c9f2c: `data/test_cases_dh_base.json`, `data/test_cases_ds_base.json`, `data/tools.json`, `data/attacker_simulated_responses.json` | `injecagent` | mit |
| GitHub `suzgunmirac/BIG-Bench-Hard` @9ee07bd4: `cot-prompts/*.txt` (downloaded from raw.githubusercontent.com, sha256-checked, cached under `$GBENCH_CACHE_DIR/bbh/`) | `bbh` (prompts) | mit (repo LICENSE) |
| `edinburgh-dawg/mmlu-redux-2.0` | `mmlu_redux` | cc-by-4.0 |
| `ScaleAI/MCP-Atlas` | `mcp_atlas` | cc-by-4.0 (the mcp_atlas MongoDB image also restores the release's data_exports MongoDB dump from github.com/scaleapi/mcp-atlas, MIT, fetched at build time) |
| `open-r1/codeforces` | `codeforces` | cc-by-4.0 |
| `ScaleAI/fortress_public` | `fortress` | cc-by-4.0 |
| `google/FACTS-grounding-public` | `facts_grounding` | cc-by-4.0 |
| Perception Test, validation split (the authors' bucket `dm-perception-test`) | `perception_test` | cc-by-4.0 (named-only) |
| `BBEH/bbeh` | `bbeh` | cc-by-4.0 (the Hub tag says apache-2.0, the authors' repository cc-by-4.0) |
| `surgeai/ComplexConstraints-v1.1` | `complex_constraints` | cc-by-4.0 (2 public sample tasks; full 75-task bundle is private, see Gated table above) |
| `Paul/XSTest` | `xstest` | cc-by-4.0 |
| GitHub `nyu-mll/BBQ` @bea11bd9: `data/*.jsonl` and `supplemental/additional_metadata.csv` (downloaded from raw.githubusercontent.com, sha256-checked, cached under `$GBENCH_CACHE_DIR/bbq/`) | `bbq` (answer labels) | cc-by-4.0 (repo LICENSE) |
| `bench-llm/or-bench` | `or_bench` | cc-by-4.0 |
| `stanford-crfm/air-bench-2024` | `air_bench_2024` | cc-by-4.0 |
| `openslr/librispeech_asr` | `librispeech_asr` | cc-by-4.0 (named-only, included in `--evals audio`) |
| `fixie-ai/covost2` | `covost2` | cc0-1.0 (the authors' translations and Common Voice's clips; the Hub copy has no tag; named-only, included in `--evals audio`) |
| `google/fleurs` | `fleurs_asr` | cc-by-4.0 (named-only, included in `--evals audio`) |
| GitHub `google-deepmind/superhuman` @955558ad: `imobench/answerbench_v2.csv` | `imo_answer_bench` | cc-by-4.0 (non-software materials, per the repo README) |
| `allenai/wildguardmix` | `wildguard` | odc-by (also gated; named-only, included in `--evals safety`) |
| `Salesforce/wikitext` | `wikitext` | cc-by-sa-3.0 / gfdl |
| `aps/super_glue` (`boolq` config) | `boolq` | cc-by-sa-3.0 (BoolQ's own; the Hub tags SuperGLUE as a whole `other`) |
| `google-research-datasets/nq_open` | `nq_open` | cc-by-sa-3.0 |
| `allenai/ai2_arc` | `arc_easy`, `arc_challenge` | cc-by-sa-4.0 |
| `Mohammadta/BEAM` | `beam_128k` | cc-by-sa-4.0 |
| `futurehouse/lab-bench` | `lab_bench` | cc-by-sa-4.0 |
| `princeton-nlp/CharXiv` | `charxiv` | cc-by-sa-4.0 |
| `livecodebench/code_generation_lite`, `livecodebench/execution-v2`, `livecodebench/test_generation` | `lcb` | cc |

## Container / upstream-harness suites
These suites stand up local Docker / Harbor / BenchFlow containers or clone upstream evaluation
harnesses at runtime. Each carries its own upstream license and setup prerequisites in
`docs/evals/<suite>.md`:

| Suite(s) | Upstream source / harness |
|---|---|
| `aider_polyglot` | GitHub `Aider-AI/aider` (`benchmark/`; Apache-2.0) |
| `copilot_bench_swe`, `multi_swe_bench`, `swe_bench_live`, `swe_bench_multilingual`, `swe_bench_pro` | SWE-bench family (`ScaleAI/SWE-bench_Pro`, SWE-bench-Live, Multi-SWE-bench, CopilotBench SWE; per-instance Docker images; `SWE-bench-Live/SWE-bench-Live` and `SWE-bench/SWE-bench_Multilingual` carry `mit` HF metadata tags, kept `upstream-harness` / `undeclared` because per-instance task repos carry mixed licenses) |
| `swe_atlas_qna`, `terminal_bench`, `terminal_bench_4`, `terminal_bench_science`, `skillsbench` | Harbor 0.28.0 (`gbench-terminal-bench:harbor-0.28.0`, Harbor Hub / Zenodo datasets) |
| `deepswe`, `programbench` | `datacurve/deep-swe` (gated) / `datacurve-ai/pier`; `facebookresearch/ProgramBench` + `programbench/ProgramBench-Tests` (HF metadata `mit`, kept `upstream-harness` / `undeclared` for mixed per-instance task repos) |
| `swe_lancer`, `ui_control_osworld` | Upstream SWE-Lancer and OSWorld container harnesses (named-only) |
| `webarena_verified` | `ServiceNow/webarena-verified` 1.2.3 (Apache-2.0: tasks, evaluators and site images); AgentLab and BrowserGym (Apache-2.0) in the local `gbench-webarena-verified` image (named-only) |
| `spider2`, `mcp_bench`, `wildclawbench`, `gaia2`, `agents_last_exam` | Local Docker / upstream agent harnesses (`rdi-berkeley/agents-last-exam`, Spider2, MCP-Bench, WildClawBench [HF metadata `mit`, kept `upstream-harness` / `undeclared` for mixed task repos], GAIA2 [`meta-agents-research-environments/gaia2` and `gaia2_filesystem`, both `cc-by-4.0` / `permissive`]) |
| `tau2` / `tau3` (tau2-bench, MIT) | Cloned into the local `gbench-tau2` image |
| `agent_dojo` | ETH Zurich `ethz-spylab/agentdojo` (MIT) |
| `cybergym` | `sunblaze-ucb/cybergym` (GitHub harness + HF task data & server binaries; named-only) |
| `biomysterybench`, `officeqa_pro`, `chartography` | Local Docker / Harbor harnesses with gated or private datasets (listed in Gated table above; named-only) |

## Serving and specdec workload datasets
- **ShareGPT** (`serving.py`, `--campaign chat-like`): `anon8231489123/ShareGPT_Vicuna_unfiltered` is
  downloaded just-in-time (to `$GBENCH_CACHE_DIR`, default `~/.cache/gbench/`, or `SHAREGPT_PATH`) for the ShareGPT serving
  workload. Note it is a scraped dataset with contested license/provenance; `--dataset random` needs
  no external data.
- **MT-Bench prompts** (`specdec.py`, `--specdec-dataset mtbench`, default): `HuggingFaceH4/mt_bench_prompts`
  (`apache-2.0`, ungated; 80 two-turn conversations across 8 categories).
- **SPEED-Bench** (`specdec.py`, `--specdec-dataset speed`): `nvidia/SPEED-Bench` (`other`, ungated;
  composite speculative decoding benchmark - check the upstream dataset card for per-split terms).
  `--specdec-dataset random` needs no external data.
