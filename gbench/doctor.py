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
"""Read-only environment diagnostics for gbench."""

import argparse
import importlib.metadata
import platform
import re
import shutil
import sys
from pathlib import Path

MIN_PYTHON = (3, 11)


def _project_metadata():
    """Read project metadata from pyproject.toml."""
    try:
        import tomllib

        path = Path(__file__).resolve().parent.parent / "pyproject.toml"
        with path.open("rb") as file:
            return tomllib.load(file).get("project", {})
    except (ImportError, OSError, ValueError):
        # tomllib is new in Python 3.11, and an older Python is one of the reported problems.
        return {}


def _distribution_name(requirement):
    """Extract a distribution name from a dependency declaration."""
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return match.group(1) if match else None


def _version(distribution):
    """Return an installed distribution version, if available."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _unmet_specifier(requirement, version):
    """Return the version constraint `version` does not meet, or None."""
    try:
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.version import InvalidVersion
    except ImportError:
        # Not a gbench dependency (datasets brings it): presence is all that can be checked.
        return None

    try:
        specifier = Requirement(requirement).specifier
    except InvalidRequirement:
        return None

    if not specifier:
        return None
    try:
        if specifier.contains(version, prereleases=True):
            return None
    except InvalidVersion:
        # packaging < 26 raises for a version that is not PEP 440; later ones return False.
        pass
    return str(specifier)


def _core_dependencies():
    """Return required dependencies from installed metadata or pyproject.toml."""
    try:
        requirements = importlib.metadata.requires("gbench")
    except importlib.metadata.PackageNotFoundError:
        requirements = None

    if requirements is None:
        return _project_metadata().get("dependencies") or []

    return [
        requirement
        for requirement in requirements
        if not re.search(r";[^;]*\bextra\s*==", requirement)
    ]


def _check_core_dependencies():
    """Check dependencies declared by the project itself."""
    dependencies = _core_dependencies()

    if not dependencies:
        print("[FAIL] Could not determine declared project dependencies.")
        return False

    ok = True

    for requirement in dependencies:
        name = _distribution_name(requirement)
        if not name:
            print("[WARN] Could not parse a declared dependency.")
            ok = False
            continue

        version = _version(name)
        if not version:
            print(f"[FAIL] {name} is not installed.")
            ok = False
            continue

        unmet = _unmet_specifier(requirement, version)
        if unmet:
            print(f"[FAIL] {name} {version} does not satisfy {unmet}.")
            ok = False
        else:
            print(f"[ OK ] {name} {version}")

    return ok


def _check_serving_components():
    """Report optional serving components without requiring them."""
    print("\nOptional serving components:")

    for distribution in ("vllm", "sglang", "torch"):
        version = _version(distribution)
        if version:
            print(f"[ OK ] {distribution} {version}")
        else:
            print(f"[INFO] {distribution} is not installed (optional).")


def _check_accelerators():
    """Report visible accelerators when supported by installed packages."""
    print("\nAccelerators:")

    try:
        import torch
    except ImportError:
        print("[INFO] PyTorch is not installed; accelerator detection skipped.")
        return

    try:
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            print(f"[ OK ] CUDA available ({count} device(s))")
            return

        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            print(f"[ OK ] XPU available ({xpu.device_count()} device(s))")
            return

        print("[INFO] No supported accelerator detected.")
    except Exception:
        print("[WARN] Accelerator availability could not be determined.")


def _check_docker():
    """Check Docker CLI availability without contacting the daemon."""
    print("\nDocker:")

    executable = shutil.which("docker")
    if executable is None:
        print("[INFO] Docker CLI not found on PATH.")
        return

    print("[ OK ] Docker CLI is available.")
    # Do not run `docker info`: it contacts the Docker daemon.


def _check_disk(results_dir):
    """Report free disk space without displaying the directory path."""
    print("\nResults directory disk space:")

    try:
        if "\0" in str(results_dir):
            raise ValueError("Invalid path")

        path = Path(results_dir).expanduser()

        while not path.exists() and path != path.parent:
            path = path.parent

        if not path.is_dir():
            print("[WARN] Could not determine results directory disk space.")
            return

        free_gb = shutil.disk_usage(path).free / 1_000_000_000
        print(f"[ OK ] {free_gb:.1f} GB free.")
    except (OSError, ValueError, RuntimeError):
        print("[WARN] Could not determine free disk space.")


def _resolve_suites(evals):
    """Resolve suite aliases and names using the existing gbench registry."""
    if not evals:
        return True

    from .cli import _expand_selected_suites
    from .runners.eval_suites import SUITES, resolve_suite_name

    names = [
        name.strip().lower()
        for value in evals
        for name in value.split(",")
        if name.strip()
    ]

    try:
        suites = _expand_selected_suites(names)
    except (ImportError, ValueError, RuntimeError) as error:
        print(f"[FAIL] Could not resolve evaluation suites: {error}")
        return False

    resolved = []

    for name in suites:
        try:
            suite_name = resolve_suite_name(name)
        except ValueError as error:
            print(f"[FAIL] {error}")
            return False

        if suite_name not in SUITES:
            print(f"[FAIL] Unknown evaluation suite: {name}")
            return False

        resolved.append(suite_name)

    if not resolved:
        print("[WARN] No runnable evaluation suites were selected.")
        return True

    print("\nEvaluation suite selection:")
    for suite in resolved:
        print(f"[ OK ] {suite}")

    return True

def run_doctor(evals=None, results_dir=Path("./results")):
    """Run local, read-only environment checks."""
    print("gbench doctor")
    print("Read-only diagnostics. No benchmarks, downloads, or network checks.")
    print()

    ok = True

    print(f"Operating system: {platform.system()} {platform.release()}")

    if sys.version_info >= MIN_PYTHON:
        print(f"[ OK ] Python {platform.python_version()}")
    else:
        print("[FAIL] Python 3.11 or newer is required.")
        ok = False

    project = _project_metadata()
    project_version = project.get("version")
    installed_version = _version("gbench")

    version = installed_version or project_version
    if version:
        print(f"gbench version: {version}")
    else:
        print("gbench version: unavailable")

    print("\nCore dependencies:")
    ok = _check_core_dependencies() and ok

    _check_serving_components()
    _check_accelerators()
    _check_docker()
    _check_disk(results_dir)

    ok = _resolve_suites(evals) and ok

    print("\nNext steps:")
    if ok:
        print("- Core environment checks passed.")
    else:
        print("- Resolve the reported issues before running benchmarks.")

    print("- Configure a serving backend for local model execution.")
    print("- Use --remote-endpoint when benchmarking a remote server.")
    print("- Check Docker availability for suites that require containers.")

    print("\nDoctor result: " + ("PASS" if ok else "ISSUES FOUND"))
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run read-only gbench environment diagnostics."
    )
    parser.add_argument("--evals", nargs="+")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("./results"),
    )
    args = parser.parse_args(argv)

    return run_doctor(
        evals=args.evals,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
