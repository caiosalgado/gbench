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

"""Process isolation for eval suites that execute model-written code.

`--sandboxes` only bounds how many of these run at once; it does not isolate anything.
Until now every code-executing suite ran `sys.executable -c <model output>` directly on the
host, with the user's full filesystem and network.

This wraps those calls in `bubblewrap`: read-only root, private `/tmp` and `/run` (so no
Docker socket), no network, new PID, IPC and UTS namespaces with a `/proc` that shows only the
sandbox's own processes, no capabilities, and an explicit writable bind for the scratch
directory the suite needs. The home directory ($HOME, and the account's home from the password
database when it differs) is replaced by an empty directory, into which only what a program
legitimately reads is bound back read-only: the interpreter's own directories and site-packages
when they live there, the Hugging Face hub cache (dataset files, e.g. SciCode's test_data.h5),
the data files an operator configures for sandboxed programs (SANDBOX_READABLE_ENV) and the
caller's `readable` paths. Credential files are then hidden wherever they are
(credential_paths: the huggingface_hub token files, $GOOGLE_APPLICATION_CREDENTIALS, the gcloud,
Docker, AWS, Azure, kube and gh configurations, ~/.netrc, ~/.ssh, ...), symlinked ones by their
target. run_sandboxed also passes the program an environment without the credential variables
(and without any variable whose value carries a credential), in every mode, `none` included;
with `none` nothing else is isolated, so the files are readable there.

On macOS, where bubblewrap does not exist, the same calls are wrapped in Seatbelt
(`/usr/bin/sandbox-exec`) with a profile that hides what the jail above hides
(_seatbelt_profile): nothing is writable but the scratch directories, the home directories and
the host's temporary directories are unreadable but for the same paths bound back above,
credential files are hidden wherever they are, there is no network, other processes can be
neither inspected nor signalled, and the system services that would act for the program outside
the sandbox (the keychain, the pasteboard, Launch Services) are out of reach. Seatbelt filters
what a process may do; it cannot mount or create namespaces. So the private `/tmp` becomes a
scratch directory of the program's own (TMPDIR, removed afterwards; the rest of `/tmp` is
denied), a hidden path fails with EPERM instead of not existing, IPC and the host name are shared
with the host, and what the program leaves running is killed by its process group (_run_group).

    GBENCH_SANDBOX=required (default) require bwrap (Seatbelt on macOS). If it is unavailable
                                     or blocked, code-executing suites SKIP (via
                                     sandbox_skip_reason) rather than run unsandboxed.
    GBENCH_SANDBOX=bwrap             require bwrap and FAIL LOUDLY (raise) if it is
                                     unavailable or blocked - a strict gate for CI.
    GBENCH_SANDBOX=seatbelt          the same strict gate for macOS: require Seatbelt.
    GBENCH_SANDBOX=none              run directly on the host (explicit unsandboxed opt-out)

Isolation is mandatory by default: executing model-written code without a sandbox is a
security risk, so there is no "degrade and run unsandboxed" policy - the only way to run
without isolation is to ask for it explicitly with `none`. Every mode self-probes once (a
bwrap that is installed but blocked - no user namespaces, a restrictive container - is
treated as unavailable, and so is a Seatbelt that cannot be applied because gbench itself
runs inside a sandbox) rather than assuming, so a broken sandbox surfaces as a clean skip
(or, under `bwrap` / `seatbelt`, a loud failure), not as a model that "cannot write code".
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

__all__ = ["sandbox_mode", "sandbox_available", "sandbox_skip_reason",
           "wrap_argv", "run_sandboxed", "credential_free_env", "credential_paths",
           "masked_homes"]

_PROBE_TIMEOUT = 30
_probe_lock = threading.RLock()
_probe_cache: Optional[bool] = None
_probe_timed_out = False
_available_cache: Optional[bool] = None

#: macOS's sandbox launcher. Part of the system, so named by its path, never found on PATH.
_SEATBELT = "/usr/bin/sandbox-exec"

#: The modes that name a backend and fail loudly when it does not work (a strict gate for CI).
_STRICT_MODES = ("bwrap", "seatbelt")


def sandbox_mode() -> str:
    mode = (os.environ.get("GBENCH_SANDBOX") or "required").strip().lower()
    return mode if mode in ("required", "none") + _STRICT_MODES else "required"


def _backend() -> str:
    """The isolation this platform offers: "seatbelt" on macOS, "bwrap" everywhere else."""
    return "seatbelt" if sys.platform == "darwin" else "bwrap"


def _clear_probe_cache() -> None:
    global _probe_cache, _probe_timed_out
    with _probe_lock:
        _probe_cache = None
        _probe_timed_out = False


def _clear_available_cache() -> None:
    global _available_cache
    with _probe_lock:
        _available_cache = None


def _probe_bwrap() -> bool:
    """Does bwrap (on macOS: Seatbelt) actually run here?

    Serialized and cached across samples; transient ``TimeoutExpired`` errors
    under heavy host load are NOT cached as ``False`` so later callers retry.
    """
    global _probe_cache, _probe_timed_out
    with _probe_lock:
        if _probe_cache is not None:
            return _probe_cache
        _probe_timed_out = False
        seatbelt = _backend() == "seatbelt"
        if not (os.path.isfile(_SEATBELT) if seatbelt else shutil.which("bwrap")):
            _probe_cache = False
            return False
        try:
            # Under Seatbelt a working directory inside a hidden home cannot even be named
            # (getcwd fails), so the probe runs from the root, as _run_seatbelt moves a program.
            proc = subprocess.run(
                wrap_argv([sys.executable, "-c", "print(1)"], force=True),
                capture_output=True, text=True, timeout=_PROBE_TIMEOUT,
                cwd=os.sep if seatbelt else None)
            ok = proc.returncode == 0 and proc.stdout.strip() == "1"
        except subprocess.TimeoutExpired as e:
            logger.warning(
                "%s probe timed out after %ss (not caching failure): %s",
                _backend(), _PROBE_TIMEOUT, e,
            )
            _probe_timed_out = True
            return False
        except Exception as e:  # pragma: no cover - environment dependent
            logger.debug("%s probe failed: %s", _backend(), e)
            ok = False
        _probe_cache = ok
        return ok


_probe_bwrap.cache_clear = _clear_probe_cache  # type: ignore[attr-defined]


def sandbox_available() -> bool:
    """True when execution will actually be isolated (bubblewrap works here; on macOS,
    Seatbelt does).

    Under the default `required` mode a False return means code-executing suites must
    SKIP (see `sandbox_skip_reason`) rather than run unsandboxed - so this stays silent
    there and lets the skip carry the message.
    """
    global _available_cache, _probe_timed_out
    with _probe_lock:
        if _available_cache is not None:
            return _available_cache
        mode = sandbox_mode()
        if mode == "none":
            logger.warning(
                "GBENCH_SANDBOX=none: model-written code runs directly on "
                "this host with full filesystem and network access."
            )
            _available_cache = False
            return False
        _probe_timed_out = False
        if mode in _STRICT_MODES and mode != _backend():
            raise RuntimeError(
                f"GBENCH_SANDBOX={mode} was requested but it does not exist "
                f"on this platform, whose sandbox is `{_backend()}`. Set "
                f"GBENCH_SANDBOX={_backend()} (or required, the default), "
                "or GBENCH_SANDBOX=none to run unsandboxed."
            )
        if _probe_bwrap():
            _available_cache = True
            return True
        if mode == "seatbelt":
            raise RuntimeError(
                "GBENCH_SANDBOX=seatbelt was requested but Seatbelt "
                f"(`{_SEATBELT}`) is unavailable or blocked here: it cannot "
                "be applied from inside another sandbox. Run gbench outside "
                "that sandbox, set GBENCH_SANDBOX=none to run unsandboxed, or "
                "GBENCH_SANDBOX=required to skip code-executing suites "
                "instead of failing."
            )
        if mode == "bwrap":
            raise RuntimeError(
                "GBENCH_SANDBOX=bwrap was requested but bubblewrap is "
                "unavailable or blocked here. Install `bubblewrap` and ensure "
                "unprivileged user namespaces are permitted, set "
                "GBENCH_SANDBOX=none to run unsandboxed, or "
                "GBENCH_SANDBOX=required to skip code-executing suites "
                "instead of failing."
            )
        # required: not isolated -> callers skip via sandbox_skip_reason();
        # never degrade. Do not cache a transient probe timeout as False.
        if not _probe_timed_out:
            _available_cache = False
        return False


sandbox_available.cache_clear = (  # type: ignore[attr-defined]
    _clear_available_cache
)


def sandbox_skip_reason() -> Optional[str]:
    """Reason a code-executing suite must SKIP, or None if it may proceed.

    Default (`required`): model-written code must not run without isolation, so if
    bubblewrap (on macOS: Seatbelt) is unavailable or blocked, return a message to skip with.
    `none` (explicit unsandboxed opt-out) and `bwrap` / `seatbelt` (fail loudly at the exec
    call instead of skipping) return None, so the suite proceeds.
    """
    mode = sandbox_mode()
    if mode == "none" or mode in _STRICT_MODES:
        return None
    with _probe_lock:
        if _probe_bwrap():
            return None
        timed_out = _probe_timed_out
    name = "Seatbelt" if _backend() == "seatbelt" else "bubblewrap"
    if timed_out:
        return (
            "this suite executes model-written code and gbench requires "
            f"{name} isolation (GBENCH_SANDBOX=required, the default). "
            f"The {name} self-probe timed out after {_PROBE_TIMEOUT}s "
            "(likely transient host load; the failure was not cached). "
            "Retry the run or check host load."
        )
    if _backend() == "seatbelt":
        # sandbox-exec ships with macOS, so a failed probe is almost always a nested sandbox:
        # the kernel refuses to apply a profile to a process that already runs under one.
        return ("this suite executes model-written code and gbench requires Seatbelt "
                f"isolation on macOS (GBENCH_SANDBOX=required, the default), but `{_SEATBELT}` "
                "did not run here. Seatbelt cannot be applied from inside another sandbox (a "
                "sandboxed terminal, IDE or agent): run gbench outside it. Or set "
                "GBENCH_SANDBOX=none to run UNSANDBOXED (model code executes directly on this "
                "host)")
    if shutil.which("bwrap"):
        # Installed but the probe failed - almost always blocked unprivileged user
        # namespaces (Ubuntu 23.10+/24.04 ships apparmor_restrict_unprivileged_userns=1).
        return ("this suite executes model-written code and gbench requires bubblewrap "
                "isolation (GBENCH_SANDBOX=required, the default). bubblewrap IS installed "
                "but is BLOCKED from creating an unprivileged user namespace here. On "
                "Ubuntu 23.10+/24.04 this is the AppArmor restriction - allow it with "
                "`sudo sysctl kernel.apparmor_restrict_unprivileged_userns=0` (persist under "
                "/etc/sysctl.d/). Or set GBENCH_SANDBOX=none to run UNSANDBOXED (model code "
                "executes directly on this host)")
    return ("this suite executes model-written code and gbench requires bubblewrap for "
            "process isolation (GBENCH_SANDBOX=required, the default), but bubblewrap is not "
            "installed. Install it (`sudo apt-get install bubblewrap`) and allow unprivileged "
            "user namespaces, or set GBENCH_SANDBOX=none to run UNSANDBOXED (model code "
            "executes directly on this host)")


def wrap_argv(argv: Sequence[str], writable: Sequence[str] = (), network: bool = False,
              force: bool = False, readable: Sequence[str] = ()) -> List[str]:
    """Prefix `argv` with a bubblewrap jail (on macOS: with `sandbox-exec` and the profile of
    _seatbelt_profile), or return it unchanged when disabled.

    `writable` lists directories the command legitimately needs to write (a compiler's
    scratch dir, the temp file holding the program); `readable` lists files or directories
    under the home directory it legitimately reads. Everything else is read-only, the home
    directory is empty but for what _home_binds binds back, and credential files are hidden.
    """
    if not force and not sandbox_available():
        if sandbox_mode() != "none":
            # Defense in depth: a code-executing suite reached here without gating on
            # sandbox_skip_reason(). Fail loudly rather than silently run unsandboxed.
            if _backend() == "seatbelt":
                raise RuntimeError(
                    "Refusing to execute model-written code unsandboxed: Seatbelt is required "
                    "(GBENCH_SANDBOX=required, the default) but is unavailable or blocked. Run "
                    "gbench outside any other sandbox, or set GBENCH_SANDBOX=none to run "
                    "unsandboxed on purpose.")
            raise RuntimeError(
                "Refusing to execute model-written code unsandboxed: bubblewrap is required "
                "(GBENCH_SANDBOX=required, the default) but is unavailable or blocked. Install "
                "`bubblewrap`, or set GBENCH_SANDBOX=none to run unsandboxed on purpose.")
        return list(argv)

    if _backend() == "seatbelt":
        profile = _seatbelt_profile(writable=writable, network=network, readable=readable)
        return [_SEATBELT, "-p", profile] + list(argv)

    # /run (and /var/run when it is not a link to it) holds the Docker daemon's socket; the
    # /proc mounted after --unshare-pid shows the sandbox's own PID namespace, not the host's
    # processes and their environments.
    cmd = ["bwrap", "--ro-bind", "/", "/", "--tmpfs", "/run"]
    if os.path.isdir("/var/run") and not os.path.islink("/var/run"):
        cmd += ["--tmpfs", "/var/run"]
    cmd += ["--dev", "/dev", "--unshare-pid", "--proc", "/proc", "--unshare-ipc",
            "--unshare-uts", "--cap-drop", "ALL", "--tmpfs", "/tmp", "--die-with-parent",
            "--new-session"]
    if not network:
        cmd += ["--unshare-net"]
    homes = masked_homes()
    for home in homes:
        cmd += ["--tmpfs", home]
    # Rebind wanted paths inside emptied homes (including explicit `readable`
    # paths), plus interpreter/venv/site-packages/cache paths strictly inside
    # /tmp (never /tmp itself, and never arbitrary `readable` files under /tmp
    # so callers that rely on --tmpfs /tmp hiding /tmp fixtures stay isolated).
    # Keep `homes` separate for credential_paths while passing every rebound
    # source in `shown` so credentials inside a rebound directory stay masked.
    binds = _home_binds(homes, readable)
    tmp_root = os.path.realpath("/tmp")
    if tmp_root != os.sep and tmp_root not in homes:
        for pair in _home_binds([tmp_root], ()):
            if pair not in binds and not any(
                _under(h, pair[0]) for h in homes
            ):
                binds.append(pair)
        binds.sort(key=lambda p: (p[1].count(os.sep), p[1]))
    for src, dest in binds:
        cmd += ["--ro-bind", src, dest]
    shown = [p for p in writable if p and os.path.isdir(p)]
    for path in shown:
        cmd += ["--bind", path, path]
    masked: List[str] = []
    for path, is_dir in credential_paths(homes, [src for src, _ in binds]
                                         + [os.path.realpath(p) for p in shown]):
        # A credential under a directory bound at a second path (see _home_binds) is visible
        # there too, so it is masked at both places.
        aliases = [dest if path == src else os.path.join(dest, os.path.relpath(path, src))
                   for src, dest in binds if dest != src and _under(path, src)]
        for target in [path] + aliases:
            if target not in masked:
                masked.append(target)
                cmd += ["--tmpfs", target] if is_dir else ["--ro-bind", "/dev/null", target]
    return cmd + list(argv)


#: Variables naming data files an operator configures for a sandboxed program to read by path
#: (scicode's test_data.h5); bound back read-only when they lie in an emptied home directory.
SANDBOX_READABLE_ENV = ("GBENCH_SCICODE_TEST_DATA", "SCICODE_TEST_DATA")

#: Host directories the jail replaces with an empty tmpfs whatever the home directory is.
_EMPTIED = ("/tmp", "/run", "/var/run")

#: Homes masked_homes has already warned about (it runs for every sandboxed program).
_WARNED_HOMES: set = set()


def _under(path: str, root: str) -> bool:
    """`path` is `root` or lies inside it (both real paths)."""
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _prefixes() -> List[str]:
    return sorted({os.path.realpath(p) for p in (sys.prefix, sys.exec_prefix, sys.base_prefix,
                                                 sys.base_exec_prefix) if p})


def masked_homes() -> List[str]:
    """The home directories the jail replaces with an empty one: $HOME and the account's home
    from the password database, when they are real directories. A home that is one of the
    interpreter's prefixes, or lies inside one, cannot be emptied without breaking the
    interpreter; it stays (with a warning), and credential_paths still hides the credential
    files in it."""
    candidates = [os.environ.get("HOME")]
    try:
        import pwd
        candidates.append(pwd.getpwuid(os.getuid()).pw_dir)
    except (ImportError, KeyError):  # pragma: no cover - platform dependent
        pass
    homes: List[str] = []
    for cand in candidates:
        if not cand:
            continue
        home = os.path.realpath(os.path.expanduser(cand))
        if not os.path.isdir(home) or home == os.sep or home in homes:
            continue
        if any(_under(home, p) for p in _prefixes()):
            if home not in _WARNED_HOMES:
                _WARNED_HOMES.add(home)
                logger.warning("code sandbox: %s holds the interpreter, so it is not emptied; "
                               "only its credential files are hidden", home)
            continue
        homes.append(home)
    return homes


def _hf_hub_cache() -> str:
    """huggingface_hub's cache directory (constants.HF_HUB_CACHE), from the environment."""
    env = os.environ
    return (env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")
            or os.path.join(env.get("HF_HOME") or os.path.join(
                env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
                "huggingface"), "hub"))


def _wanted_paths(readable: Sequence[str] = ()) -> List[str]:
    """The paths a sandboxed program legitimately reads, as written (not resolved): the
    interpreter's directories (its prefixes, the directory of the executable, the sys.path
    entries inside them or named site-packages / dist-packages, the user site), the Hugging Face
    hub cache (dataset and model files; the token files sit outside it), the files named by
    SANDBOX_READABLE_ENV and the caller's `readable` paths."""
    import site
    prefixes = _prefixes()
    wanted = [sys.prefix, sys.exec_prefix, sys.base_prefix, sys.base_exec_prefix] + prefixes
    wanted += [os.path.dirname(os.path.abspath(sys.executable)),
               os.path.dirname(os.path.realpath(sys.executable))]
    try:
        wanted.append(site.getusersitepackages())
    except Exception:  # noqa: BLE001 - this interpreter has no user site
        pass
    for entry in sys.path:
        real = os.path.realpath(entry) if entry else ""
        if real and (any(_under(real, p) for p in prefixes)
                     or os.path.basename(real) in ("site-packages", "dist-packages")):
            wanted.append(entry)
    wanted.append(_hf_hub_cache())
    wanted += [os.environ.get(name) or "" for name in SANDBOX_READABLE_ENV]
    wanted += list(readable)
    return wanted


def _home_rebinds(homes: Sequence[str], readable: Sequence[str] = ()) -> List[str]:
    """What is bound back, read-only, into the emptied home directories at its real path: every
    path of _wanted_paths whose real path lies inside an emptied home, never a home itself or a
    directory containing one."""
    if not homes:
        return []
    out: List[str] = []
    for path in _wanted_paths(readable):
        if not path:
            continue
        real = os.path.realpath(os.path.expanduser(path))
        if (real in out or not os.path.exists(real)
                or not any(_under(real, h) for h in homes)
                or any(_under(h, real) for h in homes)):
            continue
        out.append(real)
    # parents before children, so a child bind lands inside its parent's bind
    return sorted(out, key=lambda p: (p.count(os.sep), p))


def _through_home_link(path: str, homes: Sequence[str]) -> Optional[str]:
    """Where `path` (absolute) lands in the jail when a symlink inside an emptied home lies on
    it: its components up to that symlink resolved (so the result lies in the emptied home even
    when the home itself is reached through a symlink, e.g. /home linking to another disk), the
    rest as written. None when no symlink inside an emptied home lies on the path."""
    parts = [p for p in path.split(os.sep) if p]
    cur = os.sep
    for i, comp in enumerate(parts):
        nxt = os.path.join(cur, comp)
        if os.path.islink(nxt) and any(_under(cur, h) for h in homes):
            return os.path.join(nxt, *parts[i + 1:])
        cur = os.path.realpath(nxt)
    return None


def _home_binds(homes: Sequence[str], readable: Sequence[str] = ()) -> List[Tuple[str, str]]:
    """(source, destination) read-only binds into the emptied home directories: each path of
    _home_rebinds at its real location, plus, for a wanted path the program reaches through a
    symlink inside an emptied home (for example ~/.cache/huggingface linking to another disk,
    or an interpreter reached as ~/venv/bin/python), its real target bound again where that
    path lands in the jail (_through_home_link: the path as written, with the part before the
    link resolved). The emptied home no longer holds the link, so without the second bind that
    path would not resolve in the jail."""
    if not homes:
        return []
    rebinds = _home_rebinds(homes, readable)
    out = [(p, p) for p in rebinds]
    for path in _wanted_paths(readable):
        if not path:
            continue
        written = os.path.abspath(os.path.expanduser(path))
        real = os.path.realpath(written)
        dest = _through_home_link(written, homes) if os.path.exists(real) else None
        # Skip a symlink destination already strictly inside a rebound parent directory (for
        # example an HF Hub snapshot symlink inside ~/.cache/huggingface/hub): the symlink is
        # already present in the jail, its real target is bound too, and bwrap refuses to mount
        # on top of a symlink destination.
        if (dest is None or dest == real or (real, dest) in out
                or any(_under(h, dest) for h in homes)
                or any(dest != p and _under(dest, p) for p in rebinds)):
            continue
        out.append((real, dest))
    # parents before children, so a child bind lands inside its parent's bind
    return sorted(out, key=lambda p: (p[1].count(os.sep), p[1]))


# --------------------------------------------------------------------------- #
# macOS: Seatbelt
# --------------------------------------------------------------------------- #
#: Device nodes a sandboxed program may write (the jail's `--dev /dev` offers the same ones).
_SEATBELT_DEVICES = ("/dev/null", "/dev/zero", "/dev/tty", "/dev/dtracehelper")

#: The only Mach services a sandboxed program may look up: the user database (getpwuid),
#: notifications and logging. The others act for their caller from outside the sandbox: Launch
#: Services starts an application unsandboxed, securityd answers for the keychain, and so on.
_SEATBELT_SERVICES = ("com.apple.system.opendirectoryd.libinfo",
                      "com.apple.system.opendirectoryd.membership",
                      "com.apple.system.notification_center", "com.apple.system.logger",
                      "com.apple.logd")


def _seatbelt_path(path: str) -> str:
    """`path` as Seatbelt matches it: the kernel's own spelling of the real path (F_GETPATH).
    On a case-insensitive volume os.path.realpath keeps the letter case it was given, and a
    rule written with another case than the volume's would silently match nothing."""
    real = os.path.realpath(os.path.expanduser(path))
    try:
        import fcntl
        getpath = getattr(fcntl, "F_GETPATH", None)
        if getpath is None:     # not macOS
            return real
        # O_EVTONLY: a descriptor good for F_GETPATH only, so nothing is opened for reading
        fd = os.open(real, getattr(os, "O_EVTONLY", os.O_RDONLY))
        try:
            raw = fcntl.fcntl(fd, getpath, b"\0" * 1024)
        finally:
            os.close(fd)
        return os.fsdecode(raw.split(b"\0", 1)[0]) or real
    except (ImportError, OSError):
        return real


def _seatbelt_quote(path: str) -> str:
    """`path` as a string literal of the profile language."""
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _seatbelt_hidden_roots() -> List[str]:
    """The directories the profile makes unreadable, as real paths: the home directories
    (masked_homes) and what the jail empties (_EMPTIED), with the temporary directory macOS
    uses instead of /tmp (the per-user one, and $TMPDIR when it names another)."""
    roots = masked_homes()
    candidates = list(_EMPTIED) + [tempfile.gettempdir()]
    try:
        candidates.append(os.confstr("CS_DARWIN_USER_TEMP_DIR") or "")
    except (ValueError, OSError):   # not macOS
        pass
    for cand in candidates:
        if not cand or not os.path.isdir(cand):
            continue
        real = os.path.realpath(cand)
        if real != os.sep and real not in roots:
            roots.append(real)
    return roots


def _seatbelt_layout(writable: Sequence[str] = (), readable: Sequence[str] = ()
                     ) -> Tuple[List[str], List[str], List[str]]:
    """(hidden, shown, written), all real paths: what the profile makes unreadable, what it
    shows again read-only (what _home_rebinds binds back into the homes with the caller's
    `readable` paths, and into the other hidden directories without them, as wrap_argv does
    for /tmp) and the existing `writable` directories."""
    hidden = _seatbelt_hidden_roots()
    homes = masked_homes()
    shown = _home_rebinds(homes, readable)
    for path in _home_rebinds([h for h in hidden if h not in homes], ()):
        if path not in shown:
            shown.append(path)
    written = [os.path.realpath(p) for p in writable if p and os.path.isdir(p)]
    return hidden, shown, written


def _seatbelt_links(hidden: Sequence[str], shown: Sequence[str],
                    readable: Sequence[str] = ()) -> List[str]:
    """Symlinks inside a hidden directory that lie on the way to a wanted path (for example
    ~/.cache/huggingface linking to another disk, or an interpreter reached as
    ~/venv/bin/python), each at its real location. Seatbelt matches a path once the kernel has
    resolved it, so the target needs no second rule (the jail binds it a second time,
    _home_binds), but the kernel must be allowed to read the link itself on the way."""
    out: List[str] = []
    for path in _wanted_paths(readable):
        if not path:
            continue
        cur = os.sep
        for comp in os.path.abspath(os.path.expanduser(path)).split(os.sep):
            if not comp:
                continue
            nxt = os.path.join(cur, comp)
            if (os.path.islink(nxt) and nxt not in out and any(_under(nxt, h) for h in hidden)
                    and not any(_under(nxt, p) for p in shown)):
                out.append(nxt)
            cur = os.path.realpath(nxt)
    return out


def _seatbelt_visible(path: str, layout: Tuple[List[str], List[str], List[str]]) -> bool:
    """Can a sandboxed program read the directory `path` under `layout`?"""
    hidden, shown, written = layout
    real = os.path.realpath(path)
    return (not any(_under(real, h) for h in hidden)
            or any(_under(real, p) for p in shown + written))


def _seatbelt_profile(writable: Sequence[str] = (), network: bool = False,
                      readable: Sequence[str] = ()) -> str:
    """The Seatbelt profile that stands in for the bubblewrap jail of wrap_argv.

    A later rule overrides an earlier one, so the profile reads like the jail is built:
    everything is allowed, then nothing is writable and the hidden directories are unreadable,
    then the wanted paths are shown again and the `writable` directories opened, and last the
    credential files are hidden wherever they ended up. Ancestors of a path shown inside a
    hidden directory keep their metadata readable (the interpreter resolves its own path
    through them); their contents stay unlistable.
    """
    hidden, shown, written = _seatbelt_layout(writable, readable)
    links = _seatbelt_links(hidden, shown + written, readable)

    def q(path: str) -> str:
        return _seatbelt_quote(_seatbelt_path(path))

    rules = ["(version 1)", "(allow default)"]
    if not network:
        rules.append("(deny network*)")
    rules.append("(deny file-write*)")
    rules.append("(allow file-write* %s (regex #\"^/dev/fd/[0-9]+$\"))"
                 % " ".join("(literal %s)" % _seatbelt_quote(d) for d in _SEATBELT_DEVICES))
    for root in hidden:
        rules.append("(deny file-read* (subpath %s))" % q(root))
    if network:
        # The Docker daemon's socket lives in /var/run or the home: unreachable, as in the
        # jail. The resolver's socket stays, or no host name would resolve.
        rules.append("(deny network-outbound %s)"
                     % " ".join("(subpath %s)" % q(r) for r in hidden))
        rules.append('(allow network-outbound (literal "/private/var/run/mDNSResponder"))')
    ancestors: List[str] = []
    for path in shown + written + links:
        cur = os.path.dirname(path)
        while cur != os.sep and any(_under(cur, h) for h in hidden):
            if cur not in ancestors:
                ancestors.append(cur)
            cur = os.path.dirname(cur)
    if ancestors:
        rules.append("(allow file-read-metadata %s)"
                     % " ".join("(literal %s)" % q(p) for p in sorted(ancestors)))
    if links:
        # written as they are: resolving one would name its target, not the link
        rules.append("(allow file-read* %s)"
                     % " ".join("(literal %s)" % _seatbelt_quote(p) for p in links))
    for path in shown:
        rules.append("(allow file-read* (subpath %s))" % q(path))
    for path in written:
        rules.append("(allow file-read* file-write* (subpath %s))" % q(path))
        # a Unix socket of its own (multiprocessing.Manager listens on one in TMPDIR)
        rules.append("(allow network-bind network-inbound (local unix-socket (subpath %s)))"
                     % q(path))
        rules.append("(allow network-outbound (remote unix-socket (subpath %s)))" % q(path))
    for path, is_dir in credential_paths(masked_homes(), shown + written):
        rules.append("(deny file-read* file-write* (%s %s))"
                     % ("subpath" if is_dir else "literal", q(path)))
    # No PID namespace here: other processes exist, but can be neither inspected nor signalled.
    # sysctl kern.proc* lists them, and kern.procargs2 reads their arguments and environment
    # (gbench's own holds the credentials credential_free_env removes).
    rules += ["(deny process-info*)", "(allow process-info* (target same-sandbox))",
              "(deny signal)", "(allow signal (target same-sandbox))",
              '(deny sysctl-read (sysctl-name-regex #"^kern[.]proc"))']
    rules.append("(deny mach-lookup)")
    rules.append("(allow mach-lookup %s)" % " ".join("(global-name %s)" % _seatbelt_quote(s)
                                                     for s in _SEATBELT_SERVICES))
    rules += ["(deny job-creation)", "(deny appleevent-send)"]
    return "\n".join(rules)


def _run_seatbelt(argv: Sequence[str], writable: Sequence[str], network: bool,
                  readable: Sequence[str], kwargs: Dict[str, Any]
                  ) -> "subprocess.CompletedProcess":
    """run_sandboxed on macOS. Seatbelt cannot mount, so the jail's private /tmp is a scratch
    directory of the program's own: its TMPDIR, writable, removed when the program ends. A
    working directory the profile hides is replaced by that directory, as bubblewrap falls
    back to the emptied home when the working directory does not exist in the jail. It is made
    in /tmp: the per-user temporary directory's name is so long that a Unix socket below it
    would pass the 104 bytes a socket's path may have."""
    with tempfile.TemporaryDirectory(prefix="gbench_sandbox_", dir="/tmp",
                                     ignore_cleanup_errors=True) as scratch:
        scratch = os.path.realpath(scratch)
        kwargs["env"] = {**kwargs["env"], "TMPDIR": scratch, "TMP": scratch, "TEMP": scratch}
        opened = list(writable) + [scratch]
        try:
            cwd = os.fspath(kwargs.get("cwd") or os.getcwd())
        except OSError:
            cwd = ""
        if not cwd or not _seatbelt_visible(cwd, _seatbelt_layout(opened, readable)):
            kwargs["cwd"] = scratch
        return _run_group(wrap_argv(argv, writable=opened, network=network,
                                    readable=readable), **kwargs)


def _run_group(argv: Sequence[str], input: Any = None, capture_output: bool = False,
               timeout: Optional[float] = None, check: bool = False, **kwargs: Any
               ) -> "subprocess.CompletedProcess":
    """`subprocess.run` in a session of the program's own (the jail's --new-session), whose
    process group is killed when the program ends or runs out of time: without a PID namespace,
    nothing else ends the processes it started. One that moved to another session outlives it,
    still sandboxed."""
    if input is not None:
        kwargs["stdin"] = subprocess.PIPE
    if capture_output:
        kwargs["stdout"] = kwargs["stderr"] = subprocess.PIPE
    with subprocess.Popen(argv, start_new_session=True, **kwargs) as proc:
        try:
            out, err = proc.communicate(input, timeout=timeout)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):   # nothing is left of the group
                pass
    result = subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
    if check:
        result.check_returncode()
    return result


def credential_paths(homes: Sequence[str] = (), shown: Sequence[str] = ()
                     ) -> List[Tuple[str, bool]]:
    """Credential files and directories the jail hides, as (real path, is a directory): the
    huggingface_hub token files (the path base.secret_values reads, and stored_tokens next to
    it), $GOOGLE_APPLICATION_CREDENTIALS, the gcloud configuration ($CLOUDSDK_CONFIG and
    ~/.config/gcloud), the Docker client configuration ($DOCKER_CONFIG, else ~/.docker), the AWS,
    Azure, kube and gh configurations, ~/.netrc, ~/.git-credentials, ~/.pypirc, ~/.npmrc,
    ~/.boto, ~/.vault-token, ~/.ssh and ~/.gnupg. A symlink is hidden by its target. Only paths
    the jail would otherwise show are listed: those outside the emptied `homes` and _EMPTIED, or
    inside a directory `shown` in the jail (bound back or writable)."""
    env = os.environ
    home = os.path.expanduser("~")
    hf_home = env.get("HF_HOME") or os.path.join(
        env.get("XDG_CACHE_HOME") or os.path.join(home, ".cache"), "huggingface")
    config = env.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")
    files = [env.get("HF_TOKEN_PATH") or os.path.join(hf_home, "token"),
             os.path.join(hf_home, "stored_tokens"),
             os.path.join(home, ".cache", "huggingface", "token"),
             os.path.join(home, ".huggingface", "token"),
             env.get("GOOGLE_APPLICATION_CREDENTIALS"), env.get("AWS_SHARED_CREDENTIALS_FILE"),
             env.get("AWS_CONFIG_FILE"), env.get("BOTO_CONFIG"), env.get("NETRC"),
             *(env.get("KUBECONFIG") or "").split(os.pathsep),
             *(os.path.join(home, n) for n in (".netrc", ".git-credentials", ".pypirc",
                                                ".npmrc", ".boto", ".vault-token"))]
    dirs = [env.get("CLOUDSDK_CONFIG"), os.path.join(home, ".config", "gcloud"),
            os.path.join(config, "gcloud"), env.get("DOCKER_CONFIG"),
            os.path.join(home, ".docker"), env.get("AZURE_CONFIG_DIR"), env.get("GH_CONFIG_DIR"),
            os.path.join(config, "gh"),
            *(os.path.join(home, n) for n in (".aws", ".azure", ".kube", ".ssh", ".gnupg"))]
    emptied = list(homes) + [os.path.realpath(d) for d in _EMPTIED]
    out: List[Tuple[str, bool]] = []
    for paths, is_dir in ((files, False), (dirs, True)):
        for path in paths:
            if not path:
                continue
            real = os.path.realpath(os.path.expanduser(path))
            if (real, is_dir) in out or not (os.path.isdir(real) if is_dir
                                              else os.path.isfile(real)):
                continue
            if any(_under(real, e) for e in emptied) and not any(_under(real, v)
                                                                 for v in shown):
                continue                    # the jail does not show it anyway
            out.append((real, is_dir))
    return out


def credential_free_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """`env` (default: this process's environment) without the credential variables
    (base.is_secret_env_name) and without any variable whose value carries a credential value
    (a URL with a password, a copied key): what model-written code is given."""
    from .base import is_secret_env_name, secret_values
    env = dict(os.environ if env is None else env)
    secrets = secret_values()
    return {k: v for k, v in env.items()
            if not is_secret_env_name(k) and not any(s in (v or "") for s in secrets)}


def run_sandboxed(argv: Sequence[str], writable: Sequence[str] = (), network: bool = False,
                  readable: Sequence[str] = (), **kwargs: Any) -> "subprocess.CompletedProcess":
    """`subprocess.run` for model-written code, isolated when bubblewrap (on macOS: Seatbelt)
    is available (the jail of wrap_argv: the home emptied, credential files hidden). The program
    gets `kwargs["env"]` (default: this process's environment) without its credentials
    (credential_free_env)."""
    kwargs["env"] = credential_free_env(kwargs.get("env"))
    if _backend() == "seatbelt" and sandbox_available():
        return _run_seatbelt(argv, writable, network, readable, kwargs)
    return subprocess.run(wrap_argv(argv, writable=writable, network=network,
                                    readable=readable), **kwargs)
