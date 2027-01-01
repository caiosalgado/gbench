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

"""The harness recipes that pin apt to an Ubuntu snapshot must rewrite the mirrors of both
architectures: the amd64 image lists archive/security.ubuntu.com, the arm64 one (Apple Silicon)
ports.ubuntu.com."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RECIPES = sorted(p.relative_to(ROOT).as_posix()
                 for d in ("docker", "gbench/docker") for p in (ROOT / d).glob("*.Dockerfile")
                 if re.search(r"sed -i -E .*snapshot\.ubuntu\.com", p.read_text(encoding="utf-8")))

#: The URIs lines of ubuntu:24.04's /etc/apt/sources.list.d/ubuntu.sources.
MIRRORS = {"amd64": ("http://archive.ubuntu.com/ubuntu/", "http://security.ubuntu.com/ubuntu/"),
           "arm64": ("http://ports.ubuntu.com/ubuntu-ports/",) * 2}


def test_the_recipes_are_found():
    assert "gbench/docker/skillsbench.Dockerfile" in RECIPES and len(RECIPES) >= 12


@pytest.mark.skipif(not (shutil.which("sh") and shutil.which("sed")), reason="needs sh and sed")
@pytest.mark.parametrize("arch", sorted(MIRRORS))
@pytest.mark.parametrize("recipe", RECIPES)
def test_the_snapshot_replaces_both_mirrors(recipe, arch):
    text = (ROOT / recipe).read_text(encoding="utf-8")
    script = re.search(r'sed -i -E ("s#\^URIs: .*?#") /etc/apt/sources', text).group(1)
    sources = "".join(f"Types: deb\nURIs: {uri}\nSuites: noble\n\n" for uri in MIRRORS[arch])
    out = subprocess.run(["sh", "-c", f"sed -E {script}"], input=sources, capture_output=True,
                         text=True, check=True, env={"PATH": "/usr/bin:/bin",
                                                     "UBUNTU_SNAPSHOT": "20260925T120000Z"}).stdout
    uris = re.findall(r"^URIs: (.*)$", out, re.M)
    assert uris == ["https://snapshot.ubuntu.com/ubuntu/20260925T120000Z/"] * 2
