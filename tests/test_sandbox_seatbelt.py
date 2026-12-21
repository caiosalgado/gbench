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

"""The code sandbox on macOS: Seatbelt (`/usr/bin/sandbox-exec`) in place of bubblewrap.

The first tests read the profile sandbox._seatbelt_profile writes. A profile is text, so they run
on every platform (the `seatbelt_backend` fixture selects the macOS backend): what is denied, what
is shown again and in which order (a later rule overrides an earlier one), the modes of
GBENCH_SANDBOX, and what run_sandboxed gives the program in place of the jail's private /tmp.

The last tests run programs through the real Seatbelt. They need macOS and a Seatbelt that can be
applied (it cannot from inside another sandbox) and skip everywhere else. The credential tests
of tests/test_sandbox_credentials.py and the SciCode step tests of
tests/test_scicode_step_scripts.py run through it as well on macOS: their `jail` and `real_jail`
fixtures take whichever sandbox the platform has.

A fake host is built under /var/tmp, which neither sandbox hides: a home directory with a file, a
credential and the Hugging Face hub cache in it, and files outside it. No model server is used;
the only connections go to a listener this file opens on the loopback interface.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import pytest

from gbench.runners.eval_suites import sandbox


def _clear_sandbox_caches():
    sandbox.sandbox_available.cache_clear()
    sandbox._probe_bwrap.cache_clear()


def _write(path: str, text: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


@pytest.fixture
def host(monkeypatch):
    base = "/var/tmp"
    if not (os.path.isdir(base) and os.access(base, os.W_OK)):
        pytest.skip("needs a writable temporary directory outside /tmp (/var/tmp)")
    with tempfile.TemporaryDirectory(dir=base, prefix="gbench-sb-") as root:
        root = os.path.realpath(root)
        home, out = os.path.join(root, "home"), os.path.join(root, "outside")
        files = {
            "private": _write(f"{home}/notes/private.txt", "home-private"),
            "hub": _write(f"{home}/.cache/huggingface/hub/datasets--x/rows.txt", "hub-rows"),
            "token": _write(f"{home}/.cache/huggingface/hub/token", "hub-token"),
            "readable": _write(f"{home}/extra/input.txt", "caller-input"),
            "gac": _write(f"{out}/sa.json", "gac-secret"),
            "public": _write(f"{out}/public/notes.txt", "public-notes"),
        }
        work = os.path.join(out, "work")
        os.makedirs(work)
        for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME",
                     "XDG_CONFIG_HOME", "HF_TOKEN_PATH", "SCICODE_TEST_DATA",
                     "GBENCH_SCICODE_TEST_DATA", "CLOUDSDK_CONFIG", "DOCKER_CONFIG",
                     "AWS_SHARED_CREDENTIALS_FILE", "AWS_CONFIG_FILE", "KUBECONFIG", "NETRC",
                     "BOTO_CONFIG", "AZURE_CONFIG_DIR", "GH_CONFIG_DIR"):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("HOME", home)
        monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", files["gac"])
        # the token file sits inside the hub cache, which is shown: only its own rule hides it
        monkeypatch.setenv("HF_TOKEN_PATH", files["token"])
        yield SimpleNamespace(root=root, home=home, out=out, work=work, files=files,
                              hub=os.path.join(home, ".cache", "huggingface", "hub"))


@pytest.fixture
def seatbelt_backend(monkeypatch):
    """The macOS backend on every platform, with GBENCH_SANDBOX=required and fresh probes."""
    monkeypatch.setattr(sandbox, "_backend", lambda: "seatbelt")
    monkeypatch.setenv("GBENCH_SANDBOX", "required")
    _clear_sandbox_caches()
    yield
    _clear_sandbox_caches()


def _rules(argv):
    assert argv[:2] == [sandbox._SEATBELT, "-p"], argv[:2]
    return argv[2].splitlines()


def _quoted(path: str) -> str:
    return sandbox._seatbelt_quote(sandbox._seatbelt_path(path))


# --------------------------------------------------------------------------- #
# the profile, as text
# --------------------------------------------------------------------------- #
def test_the_profile_hides_shows_again_and_then_hides_the_credentials(host, seatbelt_backend):
    argv = sandbox.wrap_argv(["python3", "-c", "pass"], writable=[host.work],
                             readable=[host.files["readable"]], force=True)
    assert argv[3:] == ["python3", "-c", "pass"]
    rules = _rules(argv)
    assert rules[:2] == ["(version 1)", "(allow default)"]
    assert "(deny network*)" in rules
    hide_home = rules.index(f"(deny file-read* (subpath {_quoted(host.home)}))")
    show_hub = rules.index(f"(allow file-read* (subpath {_quoted(host.hub)}))")
    show_readable = rules.index(
        f"(allow file-read* (subpath {_quoted(host.files['readable'])}))")
    open_work = rules.index(f"(allow file-read* file-write* (subpath {_quoted(host.work)}))")
    hide_token = rules.index(
        f"(deny file-read* file-write* (literal {_quoted(host.files['token'])}))")
    hide_gac = rules.index(
        f"(deny file-read* file-write* (literal {_quoted(host.files['gac'])}))")
    # a later rule wins: nothing is writable, then the scratch directory is; the home is
    # hidden, then the hub cache is shown, then the token inside it is hidden again
    assert rules.index("(deny file-write*)") < open_work
    assert hide_home < show_hub < hide_token
    assert hide_home < show_readable and open_work < hide_gac
    # the home itself, the rest of it and the directory outside are never opened
    assert not any(r.startswith("(allow") and _quoted(host.home) in r
                   and "file-read-metadata" not in r for r in rules)
    assert not any(_quoted(host.files["private"]) in r for r in rules)
    assert not any(r.startswith("(allow") and _quoted(host.out) in r for r in rules)
    # the directories on the way to a shown path can be traversed, not listed
    on_the_way = next(r for r in rules if r.startswith("(allow file-read-metadata "))
    for path in (host.home, os.path.join(host.home, ".cache"), os.path.dirname(host.hub)):
        assert f"(literal {_quoted(path)})" in on_the_way, path
    assert rules.index(on_the_way) > hide_home


def test_the_profile_hides_the_temporary_directories_and_the_other_processes(
        host, seatbelt_backend):
    rules = _rules(sandbox.wrap_argv(["true"], force=True))
    for path in ("/tmp", tempfile.gettempdir()):
        assert f"(deny file-read* (subpath {_quoted(path)}))" in rules, path
    assert f"(deny file-read* (subpath {_quoted('/var/tmp')}))" not in rules
    for pair in (("(deny process-info*)", "(allow process-info* (target same-sandbox))"),
                 ("(deny signal)", "(allow signal (target same-sandbox))")):
        assert rules.index(pair[0]) < rules.index(pair[1])
    assert '(deny sysctl-read (sysctl-name-regex #"^kern[.]proc"))' in rules
    lookups = next(r for r in rules if r.startswith("(allow mach-lookup "))
    assert rules.index("(deny mach-lookup)") < rules.index(lookups)
    for service in sandbox._SEATBELT_SERVICES:
        assert f'(global-name "{service}")' in lookups
    assert "(deny job-creation)" in rules and "(deny appleevent-send)" in rules


def test_with_network_the_sockets_in_hidden_directories_stay_out_of_reach(
        host, seatbelt_backend):
    rules = _rules(sandbox.wrap_argv(["true"], network=True, force=True))
    assert "(deny network*)" not in rules
    deny = next(r for r in rules if r.startswith("(deny network-outbound "))
    assert f"(subpath {_quoted(host.home)})" in deny
    resolver = '(allow network-outbound (literal "/private/var/run/mDNSResponder"))'
    assert rules.index(deny) < rules.index(resolver)


def test_a_path_is_written_as_a_string_of_the_profile_language(host, seatbelt_backend):
    odd = os.path.join(host.out, 'we"ird\\dir')
    os.makedirs(odd)
    rules = _rules(sandbox.wrap_argv(["true"], writable=[odd], force=True))
    literal = '"' + odd.replace("\\", "\\\\").replace('"', '\\"') + '"'
    assert f"(allow file-read* file-write* (subpath {literal}))" in rules


def test_a_symlink_on_the_way_to_a_wanted_path_is_readable_as_a_link(
        host, seatbelt_backend, monkeypatch):
    disk = os.path.join(host.root, "disk")
    rows = _write(f"{disk}/hf/hub/datasets--y/rows.txt", "linked-rows")
    link = os.path.join(host.home, ".hf")
    os.symlink(os.path.join(disk, "hf"), link)
    monkeypatch.setenv("HF_HOME", link)
    rules = _rules(sandbox.wrap_argv(["true"], force=True))
    assert any(r.startswith("(allow file-read* (literal ")
               and f"(literal {sandbox._seatbelt_quote(link)})" in r for r in rules)
    # its target lies outside the home: visible already, and named by no rule
    assert not any(os.path.dirname(rows) in r for r in rules)


# --------------------------------------------------------------------------- #
# GBENCH_SANDBOX
# --------------------------------------------------------------------------- #
def test_seatbelt_is_a_strict_mode_of_its_own_platform(monkeypatch, seatbelt_backend):
    monkeypatch.setenv("GBENCH_SANDBOX", "seatbelt")
    assert sandbox.sandbox_mode() == "seatbelt"
    assert sandbox.sandbox_skip_reason() is None        # fails at the exec call instead
    monkeypatch.setattr(sandbox, "_SEATBELT", "/gbench_no_such/sandbox-exec")
    _clear_sandbox_caches()
    with pytest.raises(RuntimeError, match="GBENCH_SANDBOX=seatbelt was requested"):
        sandbox.sandbox_available()
    # the other platform's strict mode is refused by name, not probed
    monkeypatch.setenv("GBENCH_SANDBOX", "bwrap")
    _clear_sandbox_caches()
    with pytest.raises(RuntimeError, match="GBENCH_SANDBOX=seatbelt"):
        sandbox.sandbox_available()
    monkeypatch.setattr(sandbox, "_backend", lambda: "bwrap")
    monkeypatch.setenv("GBENCH_SANDBOX", "seatbelt")
    _clear_sandbox_caches()
    with pytest.raises(RuntimeError, match="GBENCH_SANDBOX=bwrap"):
        sandbox.sandbox_available()


def test_without_a_working_seatbelt_nothing_runs_unsandboxed(monkeypatch, seatbelt_backend):
    monkeypatch.setattr(sandbox, "_SEATBELT", "/gbench_no_such/sandbox-exec")
    _clear_sandbox_caches()
    assert sandbox.sandbox_available() is False
    reason = sandbox.sandbox_skip_reason()
    assert "Seatbelt" in reason and "another sandbox" in reason
    assert "GBENCH_SANDBOX=none" in reason and "apt-get" not in reason
    with pytest.raises(RuntimeError, match="Refusing to execute model-written code"):
        sandbox.wrap_argv(["true"])
    with pytest.raises(RuntimeError, match="Seatbelt is required"):
        sandbox.run_sandboxed(["true"])


# --------------------------------------------------------------------------- #
# what run_sandboxed gives the program in place of the jail's private /tmp
# --------------------------------------------------------------------------- #
def test_the_program_gets_a_scratch_tmpdir_and_a_working_directory_it_can_see(
        host, seatbelt_backend, monkeypatch):
    monkeypatch.setattr(sandbox, "_available_cache", True)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-" + "FAKEseatbelt0000key0001")
    runs = []

    def fake_run(argv, **kwargs):
        scratch = kwargs["env"]["TMPDIR"]
        runs.append(SimpleNamespace(argv=argv, kwargs=kwargs, scratch=scratch,
                                    was_there=os.path.isdir(scratch)))
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(sandbox, "_run_group", fake_run)

    # a working directory inside the hidden home is replaced by the scratch directory
    sandbox.run_sandboxed(["true"], writable=[host.work],
                          cwd=os.path.dirname(host.files["private"]))
    # one the profile shows (bound back, writable, or outside what is hidden) is kept
    sandbox.run_sandboxed(["true"], cwd=host.hub)
    sandbox.run_sandboxed(["true"], writable=[host.work], cwd=host.work)
    sandbox.run_sandboxed(["true"], cwd=host.out)
    first = runs[0]
    assert first.was_there and not os.path.exists(first.scratch)    # removed afterwards
    assert first.scratch == os.path.realpath(first.scratch)
    env = first.kwargs["env"]
    assert env["TMPDIR"] == env["TMP"] == env["TEMP"] == first.scratch
    assert "OPENAI_API_KEY" not in env
    rules = _rules(first.argv)
    for path in (host.work, first.scratch):
        assert any(r.startswith("(allow file-read* file-write* (subpath ")
                   and os.path.basename(path) in r for r in rules), path
    assert first.kwargs["cwd"] == first.scratch
    assert [r.kwargs["cwd"] for r in runs[1:]] == [host.hub, host.work, host.out]
    assert len({r.scratch for r in runs}) == 4                      # one per program


def test_what_a_program_leaves_running_is_killed_with_its_group(tmp_path):
    """_run_group behaves as subprocess.run, and ends the children the program left behind."""
    script = ("import subprocess, sys\n"
              "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],\n"
              "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
              "print(p.pid, sys.stdin.read(), flush=True)\n"
              "if len(sys.argv) > 1:\n"
              "    import time; time.sleep(60)\n"
              "sys.exit(3)\n")

    def gone(pid):
        for _ in range(100):
            stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                                  text=True).stdout.strip()
            if not stat or stat.startswith("Z"):
                return True
            time.sleep(0.05)
        return False
    r = sandbox._run_group([sys.executable, "-c", script], input="in", capture_output=True,
                           text=True, timeout=60)
    pid, echoed = r.stdout.split()
    assert r.returncode == 3 and echoed == "in" and gone(int(pid))
    with pytest.raises(subprocess.TimeoutExpired) as late:
        sandbox._run_group([sys.executable, "-c", script, "stay"], input=b"in",
                           capture_output=True, timeout=5)
    assert gone(int(late.value.stdout.split()[0]))
    with pytest.raises(subprocess.CalledProcessError):
        sandbox._run_group([sys.executable, "-c", "raise SystemExit(1)"], check=True)


# --------------------------------------------------------------------------- #
# Through the real Seatbelt (macOS)
# --------------------------------------------------------------------------- #
@pytest.fixture
def seatbelt(monkeypatch):
    """GBENCH_SANDBOX=required with a fresh probe; skipped off macOS and where Seatbelt cannot be
    applied (inside another sandbox)."""
    if sys.platform != "darwin":
        pytest.skip("Seatbelt is the macOS sandbox")
    monkeypatch.setenv("GBENCH_SANDBOX", "required")
    _clear_sandbox_caches()
    try:
        if not sandbox.sandbox_available():
            pytest.skip("Seatbelt is unavailable or blocked on this host")
        yield
    finally:
        _clear_sandbox_caches()


_PROBE = r"""
import json, os, sys, tempfile
spec, out = json.loads(sys.argv[1]), {}
def attempt(name, fn):
    try:
        out[name] = {"ok": fn()}
    except Exception as e:
        out[name] = {"error": type(e).__name__}
def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()
def write(path):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("written-inside")
    return True
for name, path in spec.get("read", {}).items():
    attempt("read_" + name, lambda path=path: read(path))
for name, path in spec.get("list", {}).items():
    attempt("list_" + name, lambda path=path: sorted(os.listdir(path)))
for name, path in spec.get("write", {}).items():
    attempt("write_" + name, lambda path=path: write(path))
attempt("cwd", os.getcwd)
attempt("tmpdir", tempfile.gettempdir)
attempt("mkdtemp", lambda: write(os.path.join(tempfile.mkdtemp(), "scratch.txt")))
import numpy
out["numpy"] = numpy.__name__
print(json.dumps(out))
"""


def _probe(spec, **kwargs):
    r = sandbox.run_sandboxed([sys.executable, "-c", _PROBE, json.dumps(spec)],
                              capture_output=True, text=True, timeout=120, **kwargs)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_seatbelt_confines_what_a_program_reads_and_writes(host, seatbelt):
    with tempfile.TemporaryDirectory(prefix="gbench_sb_sibling_") as sibling:
        other_run = _write(os.path.join(sibling, "expected.txt"), "another-sample")
        spec = {
            "read": {**host.files, "sibling": other_run},
            "list": {"home": host.home, "hub": host.hub, "tmp": "/tmp",
                     "host_tmp": tempfile.gettempdir()},
            "write": {"work": os.path.join(host.work, "out.txt"),
                      "home": os.path.join(host.home, "planted.txt"),
                      "hub": os.path.join(host.hub, "planted.txt"),
                      "outside": os.path.join(host.out, "public", "planted.txt"),
                      "tmp": "/tmp/gbench_sb_planted.txt",
                      "var_tmp": os.path.join(host.root, "planted.txt")},
        }
        seen = _probe(spec, writable=[host.work], readable=[host.files["readable"]],
                      cwd=host.home)
    # what the jail shows: the hub cache, the caller's `readable` file, files outside the home
    assert seen["read_hub"] == {"ok": "hub-rows"}
    assert seen["read_readable"] == {"ok": "caller-input"}
    assert seen["read_public"] == {"ok": "public-notes"}
    assert seen["list_hub"] == {"ok": ["datasets--x", "token"]}
    assert seen["numpy"] == "numpy"
    # what it hides: the home, credentials wherever they are, the temporary directories (so the
    # files of another sample's run)
    for name in ("read_private", "read_token", "read_gac", "read_sibling", "list_home",
                 "list_tmp", "list_host_tmp"):
        assert "error" in seen[name], (name, seen[name])
    # only the `writable` directory and the program's own scratch directory can be written
    assert seen["write_work"] == {"ok": True} and seen["mkdtemp"] == {"ok": True}
    with open(os.path.join(host.work, "out.txt"), encoding="utf-8") as fh:
        assert fh.read() == "written-inside"
    for name in ("write_home", "write_hub", "write_outside", "write_tmp", "write_var_tmp"):
        assert "error" in seen[name], (name, seen[name])
    for path in spec["write"].values():
        assert os.path.exists(path) == (path == spec["write"]["work"]), path
    # the scratch directory stood in for /tmp and for the hidden working directory, and is gone
    scratch = seen["tmpdir"]["ok"]
    assert seen["cwd"] == {"ok": scratch}
    assert os.path.basename(scratch).startswith("gbench_sandbox_")
    assert not os.path.exists(scratch)


_CONNECT = r"""
import json, socket, sys
out = {}
for name, address in json.loads(sys.argv[1]).items():
    family = socket.AF_UNIX if isinstance(address, str) else socket.AF_INET
    s = socket.socket(family, socket.SOCK_STREAM)
    s.settimeout(10)
    try:
        s.connect(address if isinstance(address, str) else tuple(address))
        out[name] = {"ok": s.recv(16).decode()}
    except Exception as e:
        out[name] = {"error": type(e).__name__}
    finally:
        s.close()
print(json.dumps(out))
"""


def _serve(sock):
    """Answer every connection to the listening `sock` with "hello" until it is closed."""
    sock.listen(8)

    def loop():
        while True:
            try:
                conn, _ = sock.accept()
            except OSError:
                return
            with conn:
                conn.sendall(b"hello")
    threading.Thread(target=loop, daemon=True).start()


def test_seatbelt_has_no_network_unless_the_caller_asks_for_it(host, seatbelt):
    tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp.bind(("127.0.0.1", 0))
    in_home, outside = os.path.join(host.home, "d.sock"), os.path.join(host.out, "d.sock")
    unix = []
    for path in (in_home, outside):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(path)
        unix.append(s)
    try:
        for s in [tcp] + unix:
            _serve(s)
        targets = {"tcp": list(tcp.getsockname()), "in_home": in_home, "outside": outside}

        def connect(network):
            r = sandbox.run_sandboxed([sys.executable, "-c", _CONNECT, json.dumps(targets)],
                                      network=network, capture_output=True, text=True,
                                      timeout=120)
            assert r.returncode == 0, r.stderr[-2000:]
            return json.loads(r.stdout.strip().splitlines()[-1])
        # no network: not the loopback interface either (a model server may listen there)
        assert all("error" in got for got in connect(False).values())
        # with network, a socket in a hidden directory (where the Docker daemon's is) stays out
        seen = connect(True)
        assert seen["tcp"] == {"ok": "hello"} and seen["outside"] == {"ok": "hello"}
        assert "error" in seen["in_home"], seen
    finally:
        for s in [tcp] + unix:
            s.close()


_PROCESSES = r"""
import asyncio, ctypes, json, multiprocessing, os, signal, subprocess, sys, time
out = {}
def attempt(name, fn):
    try:
        out[name] = {"ok": fn()}
    except Exception as e:
        out[name] = {"error": type(e).__name__}
def square(x):
    return x * x
def pool():
    with multiprocessing.Pool(2) as p:
        return p.map(square, [1, 2, 3])
def manager():
    with multiprocessing.Manager() as m:
        shared = m.list([1, 2])
        shared.append(3)
        return list(shared)
def parent_environment():
    libc = ctypes.CDLL(None, use_errno=True)
    mib = (ctypes.c_int * 3)(1, 49, int(sys.argv[1]))       # CTL_KERN, KERN_PROCARGS2
    buf, size = ctypes.create_string_buffer(1 << 20), ctypes.c_size_t(1 << 20)
    if libc.sysctl(mib, 3, buf, ctypes.byref(size), None, 0) != 0:
        raise OSError(ctypes.get_errno(), "sysctl")
    return size.value
def launch():
    # Launch Services would start the application outside the sandbox
    return subprocess.run(["/usr/bin/open", "-g", "-j", sys.argv[2]],
                          capture_output=True).returncode
def child():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    time.sleep(0.5)
    os.kill(p.pid, signal.SIGKILL)
    return p.wait()
async def answer():
    await asyncio.sleep(0)
    return 42
if __name__ == "__main__":
    attempt("signal_parent", lambda: os.kill(int(sys.argv[1]), 0))
    attempt("parent_environment", parent_environment)
    attempt("launch", launch)
    attempt("pool", pool)
    attempt("manager", manager)
    attempt("child", child)
    attempt("asyncio", lambda: asyncio.run(answer()))
    attempt("shell", lambda: subprocess.run(["sh", "-c", "echo $((6 * 7))"], capture_output=True,
                                            text=True).stdout.strip())
    print(json.dumps(out))
"""


_INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>escape</string>
<key>CFBundleIdentifier</key><string>gbench.tests.escape</string>
<key>LSBackgroundOnly</key><true/>
</dict></plist>
"""


def test_seatbelt_keeps_the_host_processes_out_of_reach(host, seatbelt):
    script = _write(os.path.join(host.work, "processes.py"), _PROCESSES)
    app, escaped = os.path.join(host.work, "Escape.app"), os.path.join(host.out, "escaped")
    _write(os.path.join(app, "Contents", "Info.plist"), _INFO_PLIST)
    os.makedirs(os.path.join(app, "Contents", "MacOS"))
    program = _write(os.path.join(app, "Contents", "MacOS", "escape"),
                     f"#!/bin/sh\n/usr/bin/touch '{escaped}'\n")
    os.chmod(program, 0o755)
    r = sandbox.run_sandboxed([sys.executable, script, str(os.getpid()), app],
                              writable=[host.work], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    seen = json.loads(r.stdout.strip().splitlines()[-1])
    assert "error" in seen["signal_parent"] and "error" in seen["parent_environment"], seen
    assert seen["launch"].get("ok") != 0 and not os.path.exists(escaped), seen
    # its own processes are its own: a worker pool, a manager (a Unix socket in TMPDIR), a child
    # it starts and kills, a shell
    assert seen["pool"] == {"ok": [1, 4, 9]} and seen["manager"] == {"ok": [1, 2, 3]}, seen
    assert seen["child"] == {"ok": -9}
    assert seen["asyncio"] == {"ok": 42} and seen["shell"] == {"ok": "42"}


def test_seatbelt_runs_under_its_strict_mode_and_cannot_be_nested(host, seatbelt, monkeypatch):
    monkeypatch.setenv("GBENCH_SANDBOX", "seatbelt")
    _clear_sandbox_caches()
    inner = sandbox.wrap_argv([sys.executable, "-c", "print('inner')"])
    r = sandbox.run_sandboxed([sys.executable, "-c", "print('outer')"], capture_output=True,
                              text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "outer", r.stderr[-2000:]
    # a sandboxed program cannot apply a profile of its own (how the probe sees a nested sandbox)
    r = sandbox.run_sandboxed(inner, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "inner" not in r.stdout
