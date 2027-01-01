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

"""Work around two Harbor terminus-2 bugs: the truncated-response salvage path, and a dead
terminal that ends a trial in silence (:func:`install_terminal_check`, at the end of this text).

Harbor 0.20.0, `harbor/agents/terminus_2/terminus_2.py`::

    1104    if salvaged_response:
    1110        return salvaged_response            # <- a plain str
    ...
    1168    result = self._parser.parse_response(llm_response.content)

`_query_llm` is declared to return an `LLMResponse`, and every other path does. The
salvage branch returns the salvaged text itself, so the caller immediately raises::

    AttributeError: 'str' object has no attribute 'content'

and the whole trial dies.

Reachability: the branch runs only when a turn hits `max_tokens` AND the parser exposes
`salvage_truncated_response` AND salvage succeeds. Only `terminus_xml_plain_parser`
implements salvage, so with terminus-2's default `json` parser the branch is dead code and
the bug is invisible. gbench switched to the XML parser to stop truncated turns
livelocking the agent (they were re-asked forever, burning trials to their timeout), which
made this reachable: on 2026-08-19, 2 of 3 trials died here, each after a single truncated
turn.

Turn size is not a workaround. Those trials averaged 153-790 tokens per turn against an
8192 cap - it is one runaway turn that trips it, so raising the cap lowers the odds without
removing them.

This patch coerces a `str` return into `LLMResponse(content=...)`, which is what the
caller has always expected. Everything else is left alone.

Runs *inside the `harbor` subprocess* via :func:`wrap_command` - patching gbench's own
process would do nothing, because terminal_bench shells out to the Harbor CLI. Mirrors
`swe_thread_cap`, which installs its container thread cap the same way.

A dead terminal. Harbor 0.28.0's agent loop starts every turn with::

    if not await self._session.is_session_alive():
        self.logger.debug("Session has ended, breaking out of agent loop")
        return

so when the task container's tmux server dies the agent stops as if the model had finished: no
exception, no retry, and the verifier scores the half-done work 0. The model's own commands can
end its terminal (`exit`, `kill -9 -1`), and then that 0 is its outcome. But a terminal can also
die with none of them: in one run under CPU emulation 2 of 5 trials lost it while a package was
compiling or a `sleep` was ending. `install_terminal_check` asks again before believing the
terminal is dead, looks in the container for what ended it, and when nothing points at the model
raises
:class:`AgentTerminalDiedError`, which Harbor retries (`--max-retries`) and
terminal_bench.trial_exception_verdict reads as a harness error.
"""

import asyncio
import logging
import os
import re
import shlex
from typing import Any, List, Optional, Sequence

logger = logging.getLogger(__name__)

#: Set to 0/off to run Harbor unpatched (restores the crash; useful for confirming it).
ENV_VAR = "GBENCH_TB_SALVAGE_PATCH"


def enabled() -> bool:
    return (os.environ.get(ENV_VAR) or "").strip().lower() not in ("0", "off", "false", "none")


def install(_agent_cls: Optional[type] = None, _response_cls: Optional[type] = None) -> bool:
    """Patch `TerminusAgent._query_llm` to always return an `LLMResponse`.

    Idempotent. Returns True when the patch is in place, False when it could not be
    applied - never raises, because failing to patch must not stop the eval running.

    `_agent_cls` / `_response_cls` are testing seams so the unit tests need not mutate the
    real Harbor classes; production callers leave them None.
    """
    agent_cls, response_cls = _agent_cls, _response_cls
    if agent_cls is None or response_cls is None:
        try:
            from harbor.agents.terminus_2.terminus_2 import Terminus2 as _A
            from harbor.llms.base import LLMResponse as _R
        except Exception as exc:                      # pragma: no cover - import shape varies
            try:
                import harbor.agents.terminus_2.terminus_2 as _m
                _A = next(v for k, v in vars(_m).items()
                          if isinstance(v, type) and k.lower().startswith("terminus"))
                from harbor.llms.base import LLMResponse as _R
            except Exception:
                logger.warning("terminus_salvage_patch: cannot import Harbor (%s); "
                               "leaving it unpatched.", exc)
                return False
        agent_cls = agent_cls or _A
        response_cls = response_cls or _R

    if getattr(agent_cls, "_gbench_salvage_patched", False):
        return True
    original = getattr(agent_cls, "_query_llm", None)
    if original is None:
        logger.warning("terminus_salvage_patch: %s has no _query_llm; not patching.",
                       agent_cls.__name__)
        return False

    async def _query_llm(self, *args: Any, **kwargs: Any):
        result = await original(self, *args, **kwargs)
        if isinstance(result, str):
            # The salvage branch. Wrap it in the type every caller expects.
            return response_cls(content=result)
        return result

    _query_llm.__name__ = "_query_llm"
    _query_llm.__doc__ = (original.__doc__ or "") + "\n\n[gbench] coerces a salvaged str "
    agent_cls._query_llm = _query_llm
    agent_cls._gbench_salvage_patched = True
    return True


class AgentTerminalDiedError(RuntimeError):
    """The agent's tmux session died and nothing points at the model.

    Harbor records the class name (`exception_type`); terminal_bench.TERMINAL_DIED_EXCEPTION is
    the same name."""


#: Seconds before each new look at a terminal that did not answer: one failed `docker exec` is
#: not a dead terminal.
RECHECK_DELAYS_S = (1.0, 2.0, 4.0)

#: Typed text that can end the terminal from outside its shell: a kill of any kind (kill, pkill,
#: killall, os.kill, SIGKILL), tmux itself, or a machine stop.
_KILLS = re.compile(
    r"(?<![a-z])[px]?kill(?:all|pg)?(?![a-z])|\bSIG(?:KILL|TERM|HUP|INT)\b|\bfuser\b|\btmux\b"
    r"|\b(?:reboot|shutdown|poweroff|halt)\b", re.IGNORECASE)
#: Typed text that can end the shell, for a session without a recording (see _model_cause):
#: Ctrl-D, a sourced file, `set -e`, and words that end or replace the shell when they start a
#: command (`sys.exit(1)` or "exit" in a sentence does not).
_ENDS_SHELL = re.compile(
    r"\bC-d\b|\^D|\x04|(?:^|[;&(){'\"]|\|\||\b(?:then|else|do|builtin|command|eval)\b)[ \t]*"
    r"(?:(?:exit|logout|exec|source)\b(?!\()|\.[ \t]"
    r"|set[ \t][^\n;&|]*(?:-\w*e|errexit))", re.MULTILINE)
#: What asciinema prints in Harbor's terminal when it starts recording the model's shell, and
#: when that shell ended by itself (exit, Ctrl-D, `set -e`, a sourced script). A tmux server that
#: is killed takes asciinema with it, so the second line is then missing.
_RECORDING = "asciinema: recording asciicast to"
_SHELL_ENDED = "asciinema: recording finished"


def _typed(pattern: "re.Pattern[str]", keys: Sequence[str]) -> Optional[str]:
    """The first match of `pattern` in what the model typed, or None."""
    found = next(filter(None, map(pattern.search, keys)), None)
    return (found.group(0).strip() or "Ctrl-D") if found else None


def _probe_command(pane_log: Any) -> str:
    """Shell for the task container: its processes, its out-of-memory kills and the recorder's
    lines of the terminal's log."""
    return ("echo gbench-up; grep -hsE '^(Name|State):' /proc/[0-9]*/status; "
            "cat /sys/fs/cgroup/memory.events /sys/fs/cgroup/memory/memory.oom_control "
            "2>/dev/null; grep -aoE 'asciinema: recording (asciicast to|finished)' "
            f"{shlex.quote(str(pane_log))} 2>/dev/null; true")


async def _model_cause(session: Any) -> Optional[str]:
    """Why a dead terminal stays the model's outcome, or None when nothing of the model's
    explains it. In doubt it is the model's, with one limit: a kill inside a script the model ran
    without typing the kill itself looks like a kill from outside."""
    keys = getattr(session, "_gbench_keys", ())
    typed = _typed(_KILLS, keys)
    if typed:
        return f"the model typed {typed!r}, which can end its terminal"
    try:
        result = await session.environment.exec(
            command=_probe_command(getattr(session, "_logging_path", "/dev/null")), user="root")
    except Exception as exc:                                            # noqa: BLE001
        return f"the task container does not answer ({type(exc).__name__})"
    out = result.stdout or ""
    if "gbench-up" not in out:
        return "the task container does not answer"
    if re.search(r"^oom_kill [1-9]", out, re.MULTILINE):
        return "the task container ran out of memory"
    if re.search(r"^Name:\s*tmux.*\nState:\s*[^ZX\s]", out, re.MULTILINE):
        return "tmux still runs but does not answer (its socket under /tmp was changed)"
    if _SHELL_ENDED in out:
        return "the model's shell ended by itself (exit, Ctrl-D, set -e or a sourced script)"
    if _RECORDING not in out:
        typed = _typed(_ENDS_SHELL, keys)
        if typed:
            return f"the model typed {typed!r}, which can end its shell"
    return None


def install_terminal_check(_session_cls: Optional[type] = None) -> bool:
    """Patch `TmuxSession` so a terminal that died by itself raises AgentTerminalDiedError.

    Idempotent; returns whether the patch is in place and never raises (see :func:`install`).
    A terminal the model's own commands can have ended behaves as in Harbor: the loop stops in
    silence, or send_keys raises Harbor's RuntimeError."""
    session_cls = _session_cls
    if session_cls is None:
        try:
            from harbor.agents.terminus_2.tmux_session import TmuxSession as session_cls
        except Exception as exc:                      # pragma: no cover - import shape varies
            logger.warning("terminus_salvage_patch: cannot import Harbor's TmuxSession (%s); "
                           "a dead terminal stays silent.", exc)
            return False
    if getattr(session_cls, "_gbench_terminal_patched", False):
        return True
    alive = getattr(session_cls, "is_session_alive", None)
    send = getattr(session_cls, "send_keys", None)
    if alive is None or send is None:
        logger.warning("terminus_salvage_patch: %s has no is_session_alive/send_keys; a dead "
                       "terminal stays silent.", session_cls.__name__)
        return False

    async def really_alive(self) -> bool:
        if await alive(self):
            return True
        for delay in RECHECK_DELAYS_S:
            await asyncio.sleep(delay)
            if await alive(self):
                return True
        return False

    async def raise_if_it_died_by_itself(self, cause: Optional[BaseException] = None) -> None:
        why = await _model_cause(self)
        if why is None:
            raise AgentTerminalDiedError(
                "the agent's tmux session died, and neither the model's commands nor the "
                "container's memory limit explain it") from cause
        logger.warning("terminus_salvage_patch: the agent's terminal ended: %s.", why)

    async def is_session_alive(self) -> bool:
        if await really_alive(self):
            return True
        await raise_if_it_died_by_itself(self)
        return False

    async def send_keys(self, keys: Any, *args: Any, **kwargs: Any) -> None:
        typed = [keys] if isinstance(keys, str) else list(keys)
        self.__dict__.setdefault("_gbench_keys", []).append("".join(typed))
        try:
            await send(self, keys, *args, **kwargs)
        except RuntimeError as exc:
            if not await really_alive(self):
                await raise_if_it_died_by_itself(self, exc)
            raise

    session_cls.is_session_alive = is_session_alive
    session_cls.send_keys = send_keys
    session_cls._gbench_terminal_patched = True
    return True


def _bootstrap_source(module_path: str) -> str:
    """Python for ``-c``: install the patches, then run Harbor's CLI.

    Loads this module by absolute path rather than as
    `gbench.runners.eval_suites.terminus_salvage_patch`, so the subprocess does not import
    the whole gbench package (and its 89 suites) to run a small shim. This module
    deliberately imports nothing from gbench so it can load standalone.
    """
    return (
        "import importlib.util,sys\n"
        f"_s=importlib.util.spec_from_file_location('_gb_salvage',{module_path!r})\n"
        "_m=importlib.util.module_from_spec(_s);_s.loader.exec_module(_m)\n"
        "_m.install()\n"
        "_m.install_terminal_check()\n"
        "from harbor.cli.main import app\n"
        "sys.argv[0]='harbor'\n"
        "app()\n"
    )


def wrap_command(cmd: Sequence[str], python: Optional[str] = None) -> List[str]:
    """Re-express `harbor run ...` so the patch is installed before Harbor starts.

    Returns `cmd` unchanged when disabled or when the shape is not the expected
    `["harbor", ...]`, so this can never be the reason terminal_bench stops working.
    """
    import sys
    cmd = list(cmd)
    if not enabled() or not cmd or os.path.basename(cmd[0]) != "harbor":
        return cmd
    return [python or sys.executable, "-c", _bootstrap_source(os.path.abspath(__file__)),
            *cmd[1:]]
