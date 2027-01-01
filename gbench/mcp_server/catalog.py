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

"""gBench's built-in suites, as gbench-web's catalog describes them.

Only the built-in registry is read: no plugin is discovered or loaded.
"""

from __future__ import annotations

import difflib
import functools
from typing import Any, Dict, List, Optional

from gbench.runners.eval_suites import RENAMED_SUITES
from gbench.smoke import COMPLETION_LOGPROB_SUITES, GEMINI_SUITES
from gbench.web.cli_contract import discover_catalog

_GUIDES = "https://github.com/google-deepmind/gbench/blob/main/docs/evals"


@functools.lru_cache(maxsize=1)
def _catalog() -> Dict[str, Any]:
    return discover_catalog()


def _requires(suite: Dict[str, Any]) -> List[str]:
    """What gBench's registries declare; the guide has every prerequisite."""
    declared = {
        "docker_image": suite["requires_image"],
        "docker_network_per_task": suite["per_task_network"],
        "gated_dataset_access": suite["gated"],
        "gemini_api_key": suite["name"] in GEMINI_SUITES,
        "completions_logprobs": suite["name"] in COMPLETION_LOGPROB_SUITES,
        "tool_calling": suite["tool_calling"],
    }
    return [name for name, needed in declared.items() if needed]


def _describe(suite: Dict[str, Any]) -> Dict[str, Any]:
    cat = _catalog()
    return {
        "name": suite["name"],
        "pillar": suite["pillar"],
        "categories": suite["categories"],
        "groups": [
            group
            for group in ("audio", "pt", "safety")
            if suite["name"] in cat[f"{group}_suites"]
        ],
        "named_only": suite["named_only"],
        "requires": _requires(suite),
        "license_tier": suite["license_tier"],
        "guide": f"{_GUIDES}/{suite['name']}.md",
    }


def _norm(text: str) -> str:
    return " ".join(text.replace("&", "and").lower().split())


def _in_pillar(pillar: str) -> List[Dict[str, Any]]:
    cat = _catalog()
    want = _norm(pillar)
    labels = [p["label"] for p in cat["pillars"]]
    if not any(want in _norm(label) for label in labels):
        raise ValueError(
            f"no pillar matches {pillar!r}; pillars: " + ", ".join(labels)
        )
    return [s for s in cat["suites"] if want in _norm(s["pillar"])]


def _check_names(names: List[str]) -> List[str]:
    """The registered names, or an error with the closest ones."""
    known = [s["name"] for s in _catalog()["suites"]]
    names = [RENAMED_SUITES.get(n, n) for n in names]
    for name in names:
        if name not in known:
            close = ", ".join(difflib.get_close_matches(name, known)) or "none"
            raise ValueError(f"no suite {name!r}; similar names: {close}")
    return names


def list_benchmarks(
    pillar: Optional[str] = None,
    query: Optional[str] = None,
    names: Optional[List[str]] = None,
    detail: bool = False,
) -> Dict[str, Any]:
    """The suites that match every filter given, or an index of them all.

    detail: describe the suites even when no filter is given.
    """
    cat = _catalog()
    if pillar is None and query is None and names is None and not detail:
        return {
            "total": len(cat["suites"]),
            "pillars": {p["label"]: p["suites"] for p in cat["pillars"]},
        }
    suites = cat["suites"] if pillar is None else _in_pillar(pillar)
    if names is not None:
        wanted = _check_names(names)
        suites = [s for s in suites if s["name"] in wanted]
    if query is not None:
        text = query.strip().lower()
        suites = [
            s
            for s in suites
            if any(text in t.lower() for t in [s["name"], *s["categories"]])
        ]
    return {
        "total": len(suites),
        "benchmarks": [_describe(s) for s in suites],
    }
