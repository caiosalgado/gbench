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


"""gbench's relays where docker runs in a virtual machine (macOS): they listen on 127.0.0.1 and
the containers get host.docker.internal, since a docker network's gateway is no address of this
host. Elsewhere the gateway is both, as before."""

import json
import os
import socket
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest

from gbench.runners.eval_suites import bfcl_v4_agentic as BF
from gbench.runners.eval_suites import gaia2 as G2
from gbench.runners.eval_suites import gemini_relay as GR
from gbench.runners.eval_suites import mcp_bench as MB
from gbench.runners.eval_suites import skillsbench as SB
from gbench.runners.eval_suites import swe_agentic as SA
from gbench.runners.eval_suites import swe_bench_pro as SP
from gbench.runners.eval_suites import terminal_bench as TB
from gbench.runners.eval_suites import ui_control_osworld as OS
from gbench.runners.eval_suites import swebench_common as SC

NAME = "host.docker.internal"
GATEWAY = "172.17.0.1"
#: The real function (tests/conftest.py replaces it during each test).
DOCKER_IN_VM = SC.docker_in_vm


@pytest.fixture
def gateway(monkeypatch):
    """`docker network inspect` answers with the default bridge's gateway."""
    def fake(argv, **kw):
        assert argv[:3] == ["docker", "network", "inspect"]
        as_json = any("json" in a for a in argv)
        return subprocess.CompletedProcess(
            argv, 0, json.dumps([{"Gateway": GATEWAY}]) if as_json else GATEWAY + " ", "")
    monkeypatch.setattr(subprocess, "run", fake)
    for name in ("GBENCH_SKILLSBENCH_TASK_HOST", "GBENCH_SWE_BENCH_PRO_TASK_HOST"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def vm(monkeypatch):
    monkeypatch.setattr(SC, "docker_in_vm", lambda: True)
    monkeypatch.setattr(SC, "_SOCKET_GROUPS", {})


@pytest.fixture
def binds(monkeypatch):
    """The addresses sockets are bound to."""
    seen, real = [], socket.socket.bind

    def bind(self, address):
        seen.append(address[0])
        return real(self, address)
    monkeypatch.setattr(socket.socket, "bind", bind)
    return seen


@pytest.fixture
def endpoint():
    """A served endpoint on 127.0.0.1."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"object": "list", "data": [{"id": "m"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def _hosts():
    return {"network_gateway": GR.network_gateway("x", "bridge"),
            "bridge_gateway": SA.bridge_gateway()[0],
            "skillsbench": SB.relay_host(),
            "swe_bench_pro": SP.forwarder_host(),
            "mcp_bench": MB._relay_bind_host("bridge"),
            "mcp_bench endpoint": urlsplit(
                MB.container_endpoint("http://127.0.0.1:8000", "bridge")).hostname}


@pytest.mark.parametrize("platform, in_vm", [("darwin", True), ("linux", False),
                                             ("win32", False)])
def test_only_macos_runs_docker_in_a_vm(monkeypatch, platform, in_vm):
    monkeypatch.setattr(SC.sys, "platform", platform)
    assert DOCKER_IN_VM() is in_vm


def test_containers_get_the_name_of_this_host_in_a_vm(gateway, vm):
    assert set(_hosts().values()) == {NAME}


def test_containers_get_the_gateway_elsewhere(gateway):
    assert set(_hosts().values()) == {GATEWAY}


def test_the_fallbacks_follow_the_same_rule(monkeypatch, vm):
    def no_docker(argv, **kw):
        raise OSError("no docker")
    monkeypatch.setattr(subprocess, "run", no_docker)
    for name in ("GBENCH_SKILLSBENCH_TASK_HOST", "GBENCH_SWE_BENCH_PRO_TASK_HOST"):
        monkeypatch.delenv(name, raising=False)
    assert SB.relay_host() == SP.forwarder_host() == NAME


def test_the_task_host_variables_still_win(monkeypatch, gateway, vm):
    monkeypatch.setenv("GBENCH_SKILLSBENCH_TASK_HOST", "192.168.5.2")
    monkeypatch.setenv("GBENCH_SWE_BENCH_PRO_TASK_HOST", "192.168.5.2")
    assert SB.relay_host() == SP.forwarder_host() == "192.168.5.2"


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "0.0.0.0", "[::1]"])
def test_mcp_bench_on_the_host_network_gets_the_name_in_a_vm(gateway, vm, host):
    """The host network there is the virtual machine's, not this host's."""
    assert MB._relay_bind_host("host") == NAME
    assert MB.container_endpoint(f"http://{host}:8000", "host") == f"http://{NAME}:8000/v1"
    assert MB.container_endpoint("http://10.0.0.5:8000", "host") == "http://10.0.0.5:8000/v1"


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "0.0.0.0", "[::1]"])
def test_mcp_bench_on_the_host_network_keeps_loopback_elsewhere(gateway, host):
    assert MB._relay_bind_host("host") == "127.0.0.1"
    assert MB.container_endpoint(f"http://{host}:8000", "host") == f"http://{host}:8000/v1"


def test_a_relay_that_cannot_listen_names_the_address_it_tried(vm, monkeypatch):
    def refuse(self, address):
        raise OSError(48, "Address already in use")
    monkeypatch.setattr(socket.socket, "bind", refuse)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    for relay in (GR.GeminiRelay("mcp_bench", NAME),
                  MB.CredentialedServersRelay("c", NAME, servers={})):
        with pytest.raises(Exception, match=r"could not listen on 127\.0\.0\.1") as e:
            relay.start()
        assert NAME not in str(e.value)


def test_only_the_vm_name_is_listened_for_on_loopback(vm):
    assert SC.listen_host(NAME) == "127.0.0.1"
    assert SC.listen_host("192.168.5.2") == "192.168.5.2"


def test_the_name_is_not_rewritten_elsewhere():
    assert SC.listen_host(NAME) == NAME
    with pytest.raises(ValueError, match="not on a host name"):
        GR._check_bind_host(SC.listen_host(NAME))


def test_the_endpoint_relay_listens_on_loopback_and_answers(vm, endpoint, binds):
    relay = SC.EndpointRelay(endpoint, NAME, key="k").start()
    try:
        url = urlsplit(relay.url)
        assert (url.hostname, binds) == (NAME, ["127.0.0.1"])
        with urllib.request.urlopen(f"http://127.0.0.1:{url.port}/v1/models", timeout=10) as r:
            assert json.load(r)["data"] == [{"id": "m"}]
    finally:
        relay.stop()


def test_the_gemini_relay_listens_on_loopback_and_names_the_host(monkeypatch, vm, binds):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("GEMINI_OPENAI_BASE_URL", raising=False)
    with GR.GeminiRelay("x", NAME) as relay:
        env = relay.client_env()
        assert binds == ["127.0.0.1"]
        assert urlsplit(env[GR.RELAY_URL_ENV]).hostname == NAME
        assert urlsplit(env["GEMINI_OPENAI_BASE_URL"]).hostname == NAME


def test_the_suites_own_listeners_use_loopback(vm, binds):
    detokenize = G2.DetokenizeRelay(NAME, decode=lambda ids: "").start()
    try:
        assert urlsplit(detokenize.url).hostname == NAME
    finally:
        detokenize._server.shutdown()
        detokenize._server.server_close()
    credentialed = MB.CredentialedServersRelay("c", NAME, servers={}).start()
    try:
        assert credentialed.client_env()["MCP_CREDENTIALED_RELAY"].startswith(NAME + ":")
    finally:
        credentialed.stop()
    assert binds == ["127.0.0.1", "127.0.0.1"]


def test_the_bfcl_check_probes_the_name_and_listens_on_loopback(monkeypatch, gateway, vm, binds):
    probed = []
    monkeypatch.setattr(BF, "_RELAY_HOSTS_OK", {})
    monkeypatch.setattr(BF, "_require_relay_reachable",
                        lambda name, host, port, docs: probed.append(host))
    assert BF._require_gateway_reachable("bfcl_v4_agentic", "docs") == NAME
    assert (probed, binds) == ([NAME], ["127.0.0.1"])


def test_a_host_network_container_gets_the_name_of_this_host(vm, endpoint, binds):
    relay = OS.model_endpoint_relay(endpoint, None)
    try:
        assert (urlsplit(relay.url).hostname, binds) == (NAME, ["127.0.0.1"])
    finally:
        relay.stop()


def test_a_host_network_container_keeps_loopback_elsewhere(endpoint):
    relay = OS.model_endpoint_relay(endpoint, None)
    try:
        assert urlsplit(relay.url).hostname == "127.0.0.1"
    finally:
        relay.stop()


def test_the_socket_is_the_machines_in_a_vm(monkeypatch, vm):
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    monkeypatch.setenv("DOCKER_HOST", "unix:///Users/u/.colima/default/docker.sock")
    assert SC.docker_socket_exists()
    assert not SC.docker_socket_exists("/Users/u/.colima/default/docker.sock")
    assert TB.docker_socket_path() == (SC.DOCKER_SOCKET, "")
    monkeypatch.setenv("DOCKER_HOST", "tcp://10.0.0.5:2375")
    assert TB.docker_socket_path()[0] is None


def test_the_socket_group_is_read_in_the_machine_once(monkeypatch, vm):
    calls = []

    def fake(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "991\n", "")
    monkeypatch.setattr(subprocess, "run", fake)
    assert SC.docker_socket_group("img") == SC.docker_socket_group("img") == ["--group-add", "991"]
    assert len(calls) == 1 and calls[0][calls[0].index("--entrypoint") + 1:][:2] == ["stat", "img"]
    assert "never" in calls[0]


def test_an_unreadable_socket_group_adds_nothing_and_is_asked_again(monkeypatch, vm):
    monkeypatch.setattr(subprocess, "run",
                        lambda argv, **kw: subprocess.CompletedProcess(argv, 1, "", "no stat"))
    assert SC.docker_socket_group("img") == [] and SC._SOCKET_GROUPS == {}


def test_the_socket_group_is_this_hosts_elsewhere(tmp_path):
    sock = tmp_path / "docker.sock"
    sock.write_text("")
    assert SC.docker_socket_group("img", str(sock)) == ["--group-add", str(sock.stat().st_gid)]
    assert SC.docker_socket_group("img", str(tmp_path / "absent")) == []
