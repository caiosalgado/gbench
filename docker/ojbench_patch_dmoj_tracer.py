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

"""Baked into gbench-ojbench at build time: fix kernel-release parsing in dmoj.cptbox.tracer.

Upstream line 33 does:
    BAD_SECCOMP = sys.platform == 'linux' and tuple(map(int, os.uname().release.partition('-')[0].split('.'))) < (4, 8)

On Container-Optimized OS (e.g. GKE), `os.uname().release` carries a trailing '+' such as
'6.6.110+', causing `ValueError: invalid literal for int() with base 10: '110+'` at import time
before any submission is judged. Patch parses leading ASCII digits per dot-separated component.
"""

import pathlib
import sys

DEFAULT_PATH = "/usr/local/lib/python3.11/site-packages/dmoj/cptbox/tracer.py"
OLD = (
    "BAD_SECCOMP = sys.platform == 'linux' and "
    "tuple(map(int, os.uname().release.partition('-')[0].split('.'))) < (4, 8)\n"
)
NEW = (
    "import re as _gbench_re\n"
    "BAD_SECCOMP = sys.platform == 'linux' and "
    "tuple(int(m.group(0)) for p in os.uname().release.partition('-')[0].split('.') "
    "if (m := _gbench_re.match(r'\\d+', p))) < (4, 8)\n"
)


def patch_file(path: str = DEFAULT_PATH) -> None:
    p = pathlib.Path(path)
    src = p.read_text(encoding="utf-8")
    if "_gbench_re" in src:
        print("ojbench_patch_dmoj_tracer: already patched; skipping")
        return
    if OLD not in src:
        sys.exit(
            "ojbench_patch_dmoj_tracer: FAILED - could not find BAD_SECCOMP line in "
            f"{path} (upstream dmoj changed). Update docker/ojbench_patch_dmoj_tracer.py."
        )
    p.write_text(src.replace(OLD, NEW, 1), encoding="utf-8")
    print("ojbench_patch_dmoj_tracer: patched dmoj/cptbox/tracer.py (strip non-digit kernel suffixes)")


if __name__ == "__main__":
    patch_file(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH)
