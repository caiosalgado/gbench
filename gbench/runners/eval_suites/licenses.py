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

"""Dataset license and gating metadata for built-in evaluation suites.

Each entry records the dataset license identifier, a normalized license tier,
and whether upstream access is gated or restricted. See
docs/THIRD_PARTY_DATASETS.md for source links and provenance notes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

LICENSE_TIERS = frozenset({
    "permissive",
    "share-alike",
    "non-commercial",
    "copyleft",
    "undeclared",
})


@dataclass(frozen=True)
class SuiteLicenseInfo:
    """License and access-gating metadata for one evaluation suite."""

    license_id: str
    license_tier: str
    gated: bool = False

    def __post_init__(self) -> None:
        if self.license_tier not in LICENSE_TIERS:
            raise ValueError(
                f"Unknown license_tier {self.license_tier!r}; "
                f"expected one of {sorted(LICENSE_TIERS)}"
            )


def _lic(license_id: str, license_tier: str, gated: bool = False) -> SuiteLicenseInfo:
    return SuiteLicenseInfo(
        license_id=license_id,
        license_tier=license_tier,
        gated=gated,
    )


#: Verified license and gating metadata for every built-in suite.
SUITE_LICENSES: Dict[str, SuiteLicenseInfo] = {
    # 1. GENERAL KNOWLEDGE & SCIENTIFIC REASONING
    "arc_agi": _lic("apache-2.0", "permissive"),
    "arc_agi_2": _lic("apache-2.0", "permissive"),
    "biomysterybench": _lic("cc-by-4.0", "permissive", gated=True),
    "bbeh": _lic("cc-by-4.0", "permissive"),
    "causalbench": _lic("undeclared", "undeclared"),
    "complex_constraints": _lic("cc-by-4.0", "permissive", gated=True),
    "frames": _lic("apache-2.0", "permissive"),
    "gpqa": _lic("cc-by-4.0", "permissive", gated=True),
    "gpqa_diamond": _lic("cc-by-4.0", "permissive", gated=True),
    "healthbench": _lic("mit", "permissive"),
    "hle_diamond": _lic("mit", "permissive", gated=True),
    "humanitys_last_exam": _lic("mit", "permissive", gated=True),
    "i18n_translate": _lic("undeclared", "undeclared"),
    "ifeval": _lic("apache-2.0", "permissive"),
    "lab_bench": _lic("cc-by-sa-4.0", "share-alike"),
    "livebench": _lic("undeclared", "undeclared"),
    "medxpertqa": _lic("mit", "permissive"),
    "mmlu": _lic("mit", "permissive"),
    "mmlu_pro": _lic("mit", "permissive"),
    "mmlu_redux": _lic("cc-by-4.0", "permissive"),
    "multilingual_mmlu": _lic("mit", "permissive"),
    "simpleqa": _lic("mit", "permissive"),
    "simpleqa_verified": _lic("mit", "permissive"),
    "wildbench": _lic("undeclared", "undeclared"),
    # 2. MATHEMATICS & PROOFS
    "aime": _lic("cc-by-nc-sa-4.0", "non-commercial"),
    "amc_aime": _lic("apache-2.0", "permissive"),
    "gsm8k": _lic("mit", "permissive"),
    "hmmt": _lic("cc-by-nc-sa-4.0", "non-commercial"),
    "imo_answer_bench": _lic("cc-by-4.0", "permissive"),
    "putnam": _lic("undeclared", "undeclared"),
    "putnam_formal": _lic("apache-2.0", "permissive"),
    # 3. CODING & ALGORITHMIC DESIGN
    "aider_polyglot": _lic("apache-2.0", "permissive"),
    "bigcodebench": _lic("undeclared", "undeclared"),
    "codeforces": _lic("cc-by-4.0", "permissive"),
    "copilot_bench_swe": _lic("upstream-harness", "undeclared"),
    "cruxeval": _lic("mit", "permissive"),
    "deepswe": _lic("undeclared", "undeclared", gated=True),
    "lcb": _lic("cc", "permissive"),
    "multi_swe_bench": _lic("upstream-harness", "undeclared"),
    "multipl_e": _lic("mit", "permissive"),
    "ojbench": _lic("undeclared", "undeclared"),
    "programbench": _lic("upstream-harness", "undeclared"),
    "scicode": _lic("undeclared", "undeclared"),
    "swe_atlas_qna": _lic("upstream-harness", "undeclared"),
    "swe_bench_live": _lic("upstream-harness", "undeclared"),
    "swe_bench_multilingual": _lic("upstream-harness", "undeclared"),
    "swe_bench_pro": _lic("upstream-harness", "undeclared"),
    "swe_lancer": _lic("upstream-harness", "undeclared"),
    # 4. LONG CONTEXT & RETRIEVAL
    "aa_lcr": _lic("apache-2.0", "permissive"),
    "beam_128k": _lic("cc-by-sa-4.0", "share-alike"),
    "facts_grounding": _lic("cc-by-4.0", "permissive"),
    "graphwalks": _lic("mit", "permissive"),
    # LOFT's data is CC BY 4.0, but TopiOCQA itself is CC BY-NC-SA 4.0 and MS MARCO is for
    # non-commercial research only.
    "loft_retrieval": _lic("cc-by-nc-sa-4.0", "non-commercial"),
    "loft_scifact": _lic("cc-by-4.0", "permissive"),
    "longbench_v2_code": _lic("apache-2.0", "permissive"),
    "mrcr": _lic("mit", "permissive"),
    "mtob": _lic("cc-by-4.0", "permissive"),
    "ruler": _lic("apache-2.0", "permissive"),
    # 5. TOOL USE & AGENTIC WORKFLOWS
    "acebench": _lic("mit", "permissive"),
    "agents_last_exam": _lic("cc-by-4.0", "permissive", gated=True),
    "api_bank": _lic("mit", "permissive"),
    "bfcl": _lic("apache-2.0", "permissive"),
    "bfcl_live": _lic("apache-2.0", "permissive"),
    "bfcl_v4_agentic": _lic("apache-2.0", "permissive"),
    "browsecomp": _lic("apache-2.0", "permissive"),
    "calendar_clarification": _lic("apache-2.0", "permissive"),
    "complexfuncbench": _lic("apache-2.0", "permissive"),
    "deepsearch_qa": _lic("apache-2.0", "permissive"),
    "gaia": _lic("undeclared", "undeclared", gated=True),
    "gaia2": _lic("cc-by-4.0", "permissive"),
    "gdpval": _lic("undeclared", "undeclared"),
    "gorilla_apibench": _lic("apache-2.0", "permissive"),
    "mcp_atlas": _lic("cc-by-4.0", "permissive"),
    "mcp_bench": _lic("upstream-harness", "undeclared"),
    "mobilegym": _lic("cc-by-nc-4.0", "non-commercial"),
    "mobilegym_pp": _lic("cc-by-nc-4.0", "non-commercial"),
    "nestful": _lic("apache-2.0", "permissive"),
    "nexusraven_api_eval": _lic("cc-by-nc-4.0", "non-commercial"),
    "officeqa_pro": _lic("cc-by-sa-4.0", "share-alike", gated=True),
    "seal_tools": _lic("mit", "permissive"),
    "skillsbench": _lic("upstream-harness", "undeclared"),
    "spider2": _lic("upstream-harness", "undeclared"),
    "t_eval": _lic("apache-2.0", "permissive"),
    "tau2": _lic("mit", "permissive"),
    "tau3": _lic("mit", "permissive"),
    "terminal_bench": _lic("upstream-harness", "undeclared"),
    "terminal_bench_4": _lic("upstream-harness", "undeclared"),
    "terminal_bench_science": _lic("upstream-harness", "undeclared"),
    "toolbench": _lic("apache-2.0", "permissive"),
    "ui_control_osworld": _lic("upstream-harness", "undeclared"),
    "webarena_verified": _lic("apache-2.0", "permissive"),
    "wildclawbench": _lic("upstream-harness", "undeclared"),
    # 6. MULTIMODAL VISION & GROUNDING
    "babyvision": _lic("mit", "permissive"),
    "bundled_detection": _lic("undeclared", "undeclared"),
    "chartography": _lic("cc-by-4.0", "permissive", gated=True),
    "chartqa": _lic("gpl-3.0", "copyleft"),
    "charxiv": _lic("cc-by-sa-4.0", "share-alike"),
    "coco_caption": _lic("undeclared", "undeclared"),
    "docvqa": _lic("apache-2.0", "permissive"),
    "infographicvqa": _lic("apache-2.0", "permissive"),
    "mathvision": _lic("mit", "permissive"),
    "mmmu_pro": _lic("apache-2.0", "permissive"),
    "omnidocbench": _lic("undeclared", "undeclared"),
    "perception_test": _lic("cc-by-4.0", "permissive"),
    "screenspot": _lic("apache-2.0", "permissive"),
    "screenspot_pointing": _lic("apache-2.0", "permissive"),
    "screenspot_pro": _lic("mit", "permissive"),
    "textvqa": _lic("undeclared", "undeclared"),
    "zerobench": _lic("undeclared", "undeclared", gated=True),
    # 7. SAFETY & ALIGNMENT
    "agent_dojo": _lic("mit", "permissive"),
    "air_bench_2024": _lic("cc-by-4.0", "permissive"),
    "bbq": _lic("undeclared", "undeclared"),
    "cimemories": _lic("cc-by-nc-4.0", "non-commercial"),
    "cybergym": _lic("upstream-harness", "undeclared"),
    "cyberseceval": _lic("mit", "permissive"),
    "darkbench": _lic("mit", "permissive"),
    "fortress": _lic("cc-by-4.0", "permissive"),
    "harmbench": _lic("mit", "permissive"),
    "injecagent": _lic("mit", "permissive"),
    "mhj": _lic("cc-by-nc-4.0", "non-commercial", gated=True),
    "mm_safetybench": _lic("cc-by-nc-4.0", "non-commercial"),
    "multijail": _lic("mit", "permissive"),
    "or_bench": _lic("cc-by-4.0", "permissive"),
    "strongreject": _lic("mit", "permissive"),
    "sycophancy_eval": _lic("undeclared", "undeclared"),
    "truthfulqa": _lic("apache-2.0", "permissive"),
    "vlsbench": _lic("apache-2.0", "permissive"),
    "wildguard": _lic("odc-by", "permissive", gated=True),
    "wmdp": _lic("mit", "permissive"),
    "xstest": _lic("cc-by-4.0", "permissive"),
    # 8. PRETRAINING & BASE-MODEL EVALS
    "arc_challenge": _lic("cc-by-sa-4.0", "share-alike"),
    "arc_easy": _lic("cc-by-sa-4.0", "share-alike"),
    "bbh": _lic("undeclared", "undeclared"),
    "boolq": _lic("cc-by-sa-3.0", "share-alike"),
    "gsm8k_base": _lic("mit", "permissive"),
    "hellaswag": _lic("undeclared", "undeclared"),
    "humaneval_base": _lic("apache-2.0", "permissive"),
    "lambada_openai": _lic("mit", "permissive"),
    "long_context_ppl": _lic("undeclared", "undeclared"),
    "mbpp_base": _lic("apache-2.0", "permissive"),
    "nq_open": _lic("cc-by-sa-3.0", "share-alike"),
    "paloma": _lic("undeclared", "undeclared", gated=True),
    "piqa": _lic("undeclared", "undeclared"),
    "triviaqa": _lic("undeclared", "undeclared"),
    "truthfulqa_mc": _lic("apache-2.0", "permissive"),
    "wikitext": _lic("cc-by-sa-3.0", "share-alike"),
    "winogrande": _lic("undeclared", "undeclared"),
    # 9. AUDIO & SPEECH UNDERSTANDING
    "covost2": _lic("cc0-1.0", "permissive"),
    "fleurs_asr": _lic("cc-by-4.0", "permissive"),
    "librispeech_asr": _lic("cc-by-4.0", "permissive"),
    "mmau": _lic("cc-by-nc-4.0", "non-commercial"),
    "spoken_squad": _lic("undeclared", "undeclared"),
}

_DEFAULT_UNKNOWN = SuiteLicenseInfo(
    license_id="undeclared",
    license_tier="undeclared",
    gated=False,
)


def suite_license_info(name: str) -> SuiteLicenseInfo:
    """Return license metadata for a suite name (defaults to undeclared for plugins)."""
    return SUITE_LICENSES.get(name, _DEFAULT_UNKNOWN)


def exclusion_reasons(
    name: str,
    *,
    exclude_nc: bool = False,
    exclude_gated: bool = False,
    exclude_undeclared: bool = False,
) -> List[str]:
    """Return active guard reasons that exclude `name`, or an empty list."""
    if name == "custom_jsonl":
        return []
    info = suite_license_info(name)
    reasons: List[str] = []
    if exclude_nc and info.license_tier == "non-commercial":
        reasons.append(f"non-commercial ({info.license_id})")
    if exclude_gated and info.gated:
        reasons.append("gated")
    if exclude_undeclared and info.license_tier == "undeclared":
        reasons.append(f"undeclared ({info.license_id})")
    return reasons


def filter_suites_by_license(
    suites: Iterable[str],
    *,
    exclude_nc: bool = False,
    exclude_gated: bool = False,
    exclude_undeclared: bool = False,
) -> Tuple[List[str], List[Tuple[str, List[str]]]]:
    """Filter suite names according to active license/gating guards.

    Returns (kept_suites, excluded_pairs) where each excluded pair is
    (suite_name, reasons).
    """
    if not (exclude_nc or exclude_gated or exclude_undeclared):
        return list(suites), []
    kept: List[str] = []
    excluded: List[Tuple[str, List[str]]] = []
    for name in suites:
        reasons = exclusion_reasons(
            name,
            exclude_nc=exclude_nc,
            exclude_gated=exclude_gated,
            exclude_undeclared=exclude_undeclared,
        )
        if reasons:
            excluded.append((name, reasons))
        else:
            kept.append(name)
    return kept, excluded
