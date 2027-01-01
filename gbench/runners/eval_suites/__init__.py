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

"""Native built-in evaluation benchmark suites package for gbench."""

import logging
from pathlib import Path as _Path

_THIRD_PARTY_SUITES_DIR = str(_Path(__file__).resolve().parents[2] / "third_party" / "eval_suites")
if _THIRD_PARTY_SUITES_DIR not in __path__:
    __path__.append(_THIRD_PARTY_SUITES_DIR)

from .base import RENAMED_SUITES, ROADMAP_SUITES, roadmap_suite_error
from .loader import discover_and_register_plugins, CUSTOM_PILLARS

from .aa_lcr import run_aa_lcr
from .acebench import run_acebench
from .agent_dojo import run_agent_dojo
from .agents_last_exam import run_agents_last_exam
from .aider_polyglot import run_aider_polyglot
from .aime import run_aime
from .api_bank import run_api_bank
from .arc_agi import run_arc_agi
from .arc_agi_2 import run_arc_agi_2
from .babyvision import run_babyvision
from .beam_128k import run_beam_128k
from .bfcl import run_bfcl
from .bfcl_live import run_bfcl_live
from .bfcl_v4_agentic import run_bfcl_v4_agentic
from .bigcodebench import run_bigcodebench
from .biomysterybench import run_biomysterybench
from .browsecomp import run_browsecomp
from .bundled_detection import run_bundled_detection
from .causalbench import run_causalbench
from .chartography import run_chartography
from .chartqa import run_chartqa
from .charxiv import run_charxiv
from .cimemories import run_cimemories
from .coco_caption import run_coco_caption
from .codeforces import run_codeforces
from .complex_constraints import run_complex_constraints
from .complexfuncbench import run_complexfuncbench
from .copilot_bench_swe import run_copilot_bench_swe
from .cruxeval import run_cruxeval
from .custom_jsonl import run_custom_jsonl
from .cybergym import run_cybergym
from .cyberseceval import run_cyberseceval
from .deepsearch_qa import run_deepsearch_qa
from .deepswe import run_deepswe
from .docvqa import run_docvqa
from .facts_grounding import run_facts_grounding
from .fortress import run_fortress
from .frames import run_frames
from .gaia import run_gaia
from .gaia2 import run_gaia2
from .gdpval import run_gdpval
from .gorilla_apibench import run_gorilla_apibench
from .gpqa import run_gpqa
from .gpqa_diamond import run_gpqa_diamond
from .graphwalks import run_graphwalks
from .gsm8k import run_gsm8k
from .healthbench import run_healthbench
from .hle_diamond import run_hle_diamond
from .hmmt import run_hmmt
from .humanitys_last_exam import run_humanitys_last_exam
from .i18n_translate import run_i18n_translate
from .ifeval import run_ifeval
from .imo_answer_bench import run_imo_answer_bench
from .infographicvqa import run_infographicvqa
from .lab_bench import run_lab_bench
from .lcb import run_lcb
from .livebench import run_livebench
from .loft_retrieval import run_loft_retrieval
from .loft_scifact import run_loft_scifact
from .longbench_v2_code import run_longbench_v2_code
from .mathvision import run_mathvision
from .mcp_atlas import run_mcp_atlas
from .mcp_bench import run_mcp_bench
from .medxpertqa import run_medxpertqa
from .mmlu import run_mmlu
from .mmlu_pro import run_mmlu_pro
from .mmlu_redux import run_mmlu_redux
from .mmmu_pro import run_mmmu_pro
from .mobilegym import run_mobilegym
from .mobilegym_pp import run_mobilegym_pp
from .mrcr import run_mrcr
from .mtob import run_mtob
from .multi_swe_bench import run_multi_swe_bench
from .multilingual_mmlu import run_multilingual_mmlu
from .multipl_e import run_multipl_e
from .nestful import run_nestful
from .amc_aime import run_amc_aime
from .nexusraven_api_eval import run_nexusraven_api_eval
from .ojbench import run_ojbench
from .officeqa_pro import run_officeqa_pro
from .omnidocbench import run_omnidocbench
from .perception_test import run_perception_test
from .programbench import run_programbench
from .putnam import run_putnam
from .putnam_formal import run_putnam_formal
from .ruler import run_ruler
from .scicode import run_scicode
from .screenspot import run_screenspot
from .screenspot_pointing import run_screenspot_pointing
from .screenspot_pro import run_screenspot_pro
from .seal_tools import run_seal_tools
from .simpleqa import run_simpleqa
from .simpleqa_verified import run_simpleqa_verified
from .skillsbench import run_skillsbench
from .spider2 import run_spider2
from .strongreject import run_strongreject
from .swe_atlas_qna import run_swe_atlas_qna
from .swe_bench_live import run_swe_bench_live
from .swe_bench_multilingual import run_swe_bench_multilingual
from .swe_bench_pro import run_swe_bench_pro
from .swe_lancer import run_swe_lancer
from .t_eval import run_t_eval
from .tau2 import run_tau2
from .tau3 import run_tau3
from .terminal_bench import run_terminal_bench
from .terminal_bench_4 import run_terminal_bench_4
from .terminal_bench_science import run_terminal_bench_science
from .textvqa import run_textvqa
from .toolbench import run_toolbench
from .ui_control_osworld import run_ui_control_osworld
from .webarena_verified import run_webarena_verified
from .wildbench import run_wildbench
from .wildclawbench import run_wildclawbench
from .air_bench_2024 import run_air_bench_2024
from .arc_challenge import run_arc_challenge
from .arc_easy import run_arc_easy
from .bbh import run_bbh
from .bbeh import run_bbeh
from .bbq import run_bbq
from .boolq import run_boolq
from .calendar_clarification import run_calendar_clarification
from .covost2 import run_covost2
from .darkbench import run_darkbench
from .gsm8k_base import run_gsm8k_base
from .harmbench import run_harmbench
from .hellaswag import run_hellaswag
from .humaneval_base import run_humaneval_base
from .injecagent import run_injecagent
from .lambada_openai import run_lambada_openai
from .long_context_ppl import run_long_context_ppl
from .mbpp_base import run_mbpp_base
from .fleurs_asr import run_fleurs_asr
from .librispeech_asr import run_librispeech_asr
from .mhj import run_mhj
from .mm_safetybench import run_mm_safetybench
from .mmau import run_mmau
from .multijail import run_multijail
from .nq_open import run_nq_open
from .or_bench import run_or_bench
from .paloma import run_paloma
from .piqa import run_piqa
from .spoken_squad import run_spoken_squad
from .sycophancy_eval import run_sycophancy_eval
from .triviaqa import run_triviaqa
from .truthfulqa import run_truthfulqa
from .truthfulqa_mc import run_truthfulqa_mc
from .vlsbench import run_vlsbench
from .wikitext import run_wikitext
from .wildguard import run_wildguard
from .winogrande import run_winogrande
from .wmdp import run_wmdp
from .xstest import run_xstest
from .zerobench import run_zerobench

SUITES = {
    "aa_lcr": run_aa_lcr,
    "acebench": run_acebench,
    "agent_dojo": run_agent_dojo,
    "agents_last_exam": run_agents_last_exam,
    "aider_polyglot": run_aider_polyglot,
    "aime": run_aime,
    "api_bank": run_api_bank,
    "arc_agi": run_arc_agi,
    "arc_agi_2": run_arc_agi_2,
    "babyvision": run_babyvision,
    "beam_128k": run_beam_128k,
    "bfcl": run_bfcl,
    "bfcl_live": run_bfcl_live,
    "bfcl_v4_agentic": run_bfcl_v4_agentic,
    "bigcodebench": run_bigcodebench,
    "biomysterybench": run_biomysterybench,
    "browsecomp": run_browsecomp,
    "calendar_clarification": run_calendar_clarification,
    "bundled_detection": run_bundled_detection,
    "causalbench": run_causalbench,
    "chartography": run_chartography,
    "chartqa": run_chartqa,
    "charxiv": run_charxiv,
    "cimemories": run_cimemories,
    "coco_caption": run_coco_caption,
    "codeforces": run_codeforces,
    "complex_constraints": run_complex_constraints,
    "complexfuncbench": run_complexfuncbench,
    "copilot_bench_swe": run_copilot_bench_swe,
    "cruxeval": run_cruxeval,
    "custom_jsonl": run_custom_jsonl,
    "cybergym": run_cybergym,
    "cyberseceval": run_cyberseceval,
    "deepsearch_qa": run_deepsearch_qa,
    "deepswe": run_deepswe,
    "docvqa": run_docvqa,
    "facts_grounding": run_facts_grounding,
    "fortress": run_fortress,
    "frames": run_frames,
    "gaia": run_gaia,
    "gaia2": run_gaia2,
    "gdpval": run_gdpval,
    "gorilla_apibench": run_gorilla_apibench,
    "gpqa": run_gpqa,
    "gpqa_diamond": run_gpqa_diamond,
    "graphwalks": run_graphwalks,
    "gsm8k": run_gsm8k,
    "healthbench": run_healthbench,
    "hle_diamond": run_hle_diamond,
    "hmmt": run_hmmt,
    "humanitys_last_exam": run_humanitys_last_exam,
    "i18n_translate": run_i18n_translate,
    "ifeval": run_ifeval,
    "imo_answer_bench": run_imo_answer_bench,
    "infographicvqa": run_infographicvqa,
    "lab_bench": run_lab_bench,
    "lcb": run_lcb,
    "livebench": run_livebench,
    "loft_retrieval": run_loft_retrieval,
    "loft_scifact": run_loft_scifact,
    "longbench_v2_code": run_longbench_v2_code,
    "mathvision": run_mathvision,
    "mcp_atlas": run_mcp_atlas,
    "mcp_bench": run_mcp_bench,
    "medxpertqa": run_medxpertqa,
    "mmlu": run_mmlu,
    "mmlu_pro": run_mmlu_pro,
    "mmlu_redux": run_mmlu_redux,
    "mmmu_pro": run_mmmu_pro,
    "mobilegym": run_mobilegym,
    "mobilegym_pp": run_mobilegym_pp,
    "mrcr": run_mrcr,
    "mtob": run_mtob,
    "multi_swe_bench": run_multi_swe_bench,
    "multilingual_mmlu": run_multilingual_mmlu,
    "multipl_e": run_multipl_e,
    "nestful": run_nestful,
    "amc_aime": run_amc_aime,
    "nexusraven_api_eval": run_nexusraven_api_eval,
    "ojbench": run_ojbench,
    "officeqa_pro": run_officeqa_pro,
    "omnidocbench": run_omnidocbench,
    "perception_test": run_perception_test,
    "programbench": run_programbench,
    "putnam": run_putnam,
    "putnam_formal": run_putnam_formal,
    "ruler": run_ruler,
    "scicode": run_scicode,
    "screenspot": run_screenspot,
    "screenspot_pointing": run_screenspot_pointing,
    "screenspot_pro": run_screenspot_pro,
    "seal_tools": run_seal_tools,
    "simpleqa": run_simpleqa,
    "simpleqa_verified": run_simpleqa_verified,
    "skillsbench": run_skillsbench,
    "spider2": run_spider2,
    "strongreject": run_strongreject,
    "swe_atlas_qna": run_swe_atlas_qna,
    "swe_bench_live": run_swe_bench_live,
    "swe_bench_multilingual": run_swe_bench_multilingual,
    "swe_bench_pro": run_swe_bench_pro,
    "swe_lancer": run_swe_lancer,
    "t_eval": run_t_eval,
    "tau2": run_tau2,
    "tau3": run_tau3,
    "terminal_bench": run_terminal_bench,
    "terminal_bench_4": run_terminal_bench_4,
    "terminal_bench_science": run_terminal_bench_science,
    "textvqa": run_textvqa,
    "toolbench": run_toolbench,
    "ui_control_osworld": run_ui_control_osworld,
    "webarena_verified": run_webarena_verified,
    "wildbench": run_wildbench,
    "wildclawbench": run_wildclawbench,
    "air_bench_2024": run_air_bench_2024,
    "arc_challenge": run_arc_challenge,
    "arc_easy": run_arc_easy,
    "bbeh": run_bbeh,
    "bbh": run_bbh,
    "bbq": run_bbq,
    "boolq": run_boolq,
    "darkbench": run_darkbench,
    "gsm8k_base": run_gsm8k_base,
    "harmbench": run_harmbench,
    "hellaswag": run_hellaswag,
    "humaneval_base": run_humaneval_base,
    "injecagent": run_injecagent,
    "lambada_openai": run_lambada_openai,
    "long_context_ppl": run_long_context_ppl,
    "mbpp_base": run_mbpp_base,
    "mhj": run_mhj,
    "mm_safetybench": run_mm_safetybench,
    "multijail": run_multijail,
    "nq_open": run_nq_open,
    "or_bench": run_or_bench,
    "paloma": run_paloma,
    "piqa": run_piqa,
    "sycophancy_eval": run_sycophancy_eval,
    "triviaqa": run_triviaqa,
    "truthfulqa_mc": run_truthfulqa_mc,
    "truthfulqa": run_truthfulqa,
    "vlsbench": run_vlsbench,
    "wikitext": run_wikitext,
    "wildguard": run_wildguard,
    "winogrande": run_winogrande,
    "wmdp": run_wmdp,
    "xstest": run_xstest,
    "zerobench": run_zerobench,
    "covost2": run_covost2,
    "fleurs_asr": run_fleurs_asr,
    "librispeech_asr": run_librispeech_asr,
    "mmau": run_mmau,
    "spoken_squad": run_spoken_squad,
}

#: Suites whose requests to the served model carry native tools (`tools` in a chat request, sent by
#: gbench or by the harness it drives), so the server must return tool calls: a vLLM server needs
#: `--enable-auto-tool-choice` and the model's `--tool-call-parser`, or it answers HTTP 400. A local
#: run (gbench launches the server) that selects one of them without --tool-call-parser is refused
#: before any pillar runs. A new suite that sends tools must be added here; a plugin declares it
#: with a `requires_tool_calling = True` attribute on its runner function
#: (suite_requires_tool_calling).
TOOL_CALLING_SUITES = frozenset({
    "agent_dojo", "bfcl", "bfcl_live", "bfcl_v4_agentic", "biomysterybench", "complexfuncbench",
    "copilot_bench_swe", "cybergym", "deepsearch_qa", "gaia", "mcp_atlas", "mobilegym_pp", "nestful",
    "officeqa_pro", "screenspot", "swe_bench_live", "swe_bench_multilingual", "swe_bench_pro",
    "tau2", "tau3", "toolbench", "wildclawbench",
})

#: Suites whose concurrency is the number of containers or sandboxes they run at once: --sandboxes
#: when set, else --batch-sizes[0]. The CLI's host over-subscription guard checks that value when a
#: selected suite is one of these (and always checks an explicit --sandboxes, which plugins may
#: honor too); every other suite's --batch-sizes value is HTTP concurrency and is not guarded.
SANDBOXED_SUITES = frozenset({
    "terminal_bench", "terminal_bench_4", "terminal_bench_science", "swe_atlas_qna",
    "chartography", "complex_constraints", "deepswe", "programbench", "agents_last_exam",
    "biomysterybench", "cybergym", "putnam_formal",
    "swe_bench_live", "aider_polyglot", "copilot_bench_swe",
    "swe_bench_multilingual", "bigcodebench", "mobilegym", "mobilegym_pp", "multipl_e", "spider2",
    "multi_swe_bench", "ojbench", "swe_bench_pro", "swe_lancer", "tau2", "tau3", "skillsbench",
    "wildclawbench", "codeforces", "lcb", "scicode",
})

#: Suites that require Docker and a local harness/evaluator image (docs/evals/toolchains.md).
#: Distinct from SANDBOXED_SUITES: some suites (e.g. toolbench, bfcl, omnidocbench, gaia2,
#: livebench, api_bank, aime, hmmt, cyberseceval, mcp_atlas, mcp_bench, ui_control_osworld) run
#: inside a harness/evaluator image without per-task --sandboxes concurrency, while a few
#: SANDBOXED_SUITES (codeforces, lcb, scicode via bubblewrap; spider2 via local SQLite) need no
#: Docker image. A plugin declares it with a `requires_image = True` attribute on its runner
#: function (suite_requires_image).
DOCKER_IMAGE_SUITES = frozenset({
    "agents_last_exam", "aider_polyglot", "aime", "api_bank",
    "bfcl", "bfcl_live", "bfcl_v4_agentic", "bigcodebench", "biomysterybench",
    "chartography", "complex_constraints", "copilot_bench_swe", "cybergym", "cyberseceval",
    "deepswe", "gaia2", "hmmt", "livebench", "mathvision", "mcp_atlas", "mcp_bench",
    "mobilegym", "mobilegym_pp", "multi_swe_bench", "multipl_e", "ojbench", "omnidocbench",
    "programbench", "putnam_formal", "skillsbench", "swe_atlas_qna",
    "swe_bench_live", "swe_bench_multilingual", "swe_bench_pro", "swe_lancer",
    "tau2", "tau3", "terminal_bench", "terminal_bench_4", "terminal_bench_science",
    "toolbench", "ui_control_osworld", "webarena_verified", "wildclawbench",
})


def suite_requires_tool_calling(name: str) -> bool:
    """True when suite `name` sends native tools to the served model: TOOL_CALLING_SUITES, or a
    registered runner (a plugin) with a truthy `requires_tool_calling` attribute."""
    if name in TOOL_CALLING_SUITES:
        return True
    return bool(getattr(SUITES.get(name), "requires_tool_calling", False))


def suite_requires_image(name: str) -> bool:
    """True when suite `name` requires Docker and a local harness/evaluator image:
    DOCKER_IMAGE_SUITES, or a registered runner (a plugin) with a truthy `requires_image`
    attribute."""
    if name in DOCKER_IMAGE_SUITES:
        return True
    return bool(getattr(SUITES.get(name), "requires_image", False))


_RENAME_WARNED: set = set()


def resolve_suite_name(name: str) -> str:
    """The registered name for `name`: a renamed suite's old name maps to its new one.

    Logs a one-line deprecation warning (once per old name). A registered suite (a plugin, for
    example) that happens to use an old name keeps it. Old names are not listed in --help,
    --list or `--evals all`.

    A deregistered suite that is planned in docs/evals_roadmap.md (ROADMAP_SUITES) raises
    ValueError with a message naming its roadmap entry, instead of being an unknown suite.
    """
    if name in ROADMAP_SUITES and name not in SUITES:
        raise ValueError(roadmap_suite_error(name))
    new = RENAMED_SUITES.get(name)
    if new is None or name in SUITES:
        return name
    if name not in _RENAME_WARNED:
        _RENAME_WARNED.add(name)
        logging.getLogger(__name__).warning(
            "eval suite '%s' was renamed to '%s'; the old name is deprecated.", name, new)
    return new

__all__ = [
    "SUITES",
    "CUSTOM_PILLARS",
    "RENAMED_SUITES",
    "ROADMAP_SUITES",
    "DOCKER_IMAGE_SUITES",
    "SANDBOXED_SUITES",
    "TOOL_CALLING_SUITES",
    "discover_and_register_plugins",
    "resolve_suite_name",
    "suite_requires_image",
    "suite_requires_tool_calling",
    "run_aa_lcr",
    "run_acebench",
    "run_agent_dojo",
    "run_agents_last_exam",
    "run_aider_polyglot",
    "run_aime",
    "run_api_bank",
    "run_arc_agi",
    "run_arc_agi_2",
    "run_babyvision",
    "run_beam_128k",
    "run_bfcl",
    "run_bfcl_live",
    "run_bfcl_v4_agentic",
    "run_bigcodebench",
    "run_biomysterybench",
    "run_browsecomp",
    "run_calendar_clarification",
    "run_bundled_detection",
    "run_causalbench",
    "run_chartography",
    "run_chartqa",
    "run_charxiv",
    "run_cimemories",
    "run_coco_caption",
    "run_codeforces",
    "run_complex_constraints",
    "run_complexfuncbench",
    "run_copilot_bench_swe",
    "run_covost2",
    "run_cruxeval",
    "run_custom_jsonl",
    "run_cybergym",
    "run_cyberseceval",
    "run_deepsearch_qa",
    "run_deepswe",
    "run_docvqa",
    "run_facts_grounding",
    "run_fleurs_asr",
    "run_fortress",
    "run_frames",
    "run_gaia",
    "run_gaia2",
    "run_gdpval",
    "run_gorilla_apibench",
    "run_gpqa",
    "run_gpqa_diamond",
    "run_graphwalks",
    "run_gsm8k",
    "run_healthbench",
    "run_hle_diamond",
    "run_hmmt",
    "run_humanitys_last_exam",
    "run_i18n_translate",
    "run_ifeval",
    "run_imo_answer_bench",
    "run_infographicvqa",
    "run_lab_bench",
    "run_lcb",
    "run_librispeech_asr",
    "run_livebench",
    "run_loft_retrieval",
    "run_loft_scifact",
    "run_longbench_v2_code",
    "run_mathvision",
    "run_mcp_atlas",
    "run_mcp_bench",
    "run_medxpertqa",
    "run_mmau",
    "run_mmlu",
    "run_mmlu_pro",
    "run_mmlu_redux",
    "run_mmmu_pro",
    "run_mobilegym",
    "run_mobilegym_pp",
    "run_mrcr",
    "run_mtob",
    "run_multi_swe_bench",
    "run_multilingual_mmlu",
    "run_multipl_e",
    "run_nestful",
    "run_amc_aime",
    "run_nexusraven_api_eval",
    "run_ojbench",
    "run_officeqa_pro",
    "run_omnidocbench",
    "run_perception_test",
    "run_programbench",
    "run_putnam",
    "run_putnam_formal",
    "run_ruler",
    "run_scicode",
    "run_screenspot",
    "run_screenspot_pointing",
    "run_screenspot_pro",
    "run_seal_tools",
    "run_simpleqa",
    "run_simpleqa_verified",
    "run_skillsbench",
    "run_spider2",
    "run_spoken_squad",
    "run_strongreject",
    "run_swe_atlas_qna",
    "run_swe_bench_live",
    "run_swe_bench_multilingual",
    "run_swe_bench_pro",
    "run_swe_lancer",
    "run_t_eval",
    "run_tau2",
    "run_tau3",
    "run_terminal_bench",
    "run_terminal_bench_4",
    "run_terminal_bench_science",
    "run_textvqa",
    "run_toolbench",
    "run_ui_control_osworld",
    "run_webarena_verified",
    "run_wildbench",
    "run_wildclawbench",
    "run_air_bench_2024",
    "run_arc_challenge",
    "run_arc_easy",
    "run_bbh",
    "run_bbeh",
    "run_bbq",
    "run_boolq",
    "run_darkbench",
    "run_gsm8k_base",
    "run_harmbench",
    "run_hellaswag",
    "run_humaneval_base",
    "run_injecagent",
    "run_lambada_openai",
    "run_long_context_ppl",
    "run_mbpp_base",
    "run_mhj",
    "run_mm_safetybench",
    "run_multijail",
    "run_nq_open",
    "run_or_bench",
    "run_paloma",
    "run_piqa",
    "run_sycophancy_eval",
    "run_triviaqa",
    "run_truthfulqa",
    "run_truthfulqa_mc",
    "run_vlsbench",
    "run_wikitext",
    "run_wildguard",
    "run_winogrande",
    "run_wmdp",
    "run_xstest",
    "run_zerobench",
]
