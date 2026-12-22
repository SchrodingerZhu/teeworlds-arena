"""The agent contract and the process that runs each agent."""

import contextlib
import ctypes
import importlib.util
import json
import os
import select
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .map import Map
from .types import Input, State

START_TIMEOUT = 60.0
_TIME = struct.Struct("d")


@dataclass(frozen=True)
class Context:
    """What an agent knows before the match starts."""

    team: int
    team_size: int
    map: Map
    seed: int

    @property
    def players(self) -> range:
        """Indices of your players in `State.players`."""
        return range(self.team * self.team_size, (self.team + 1) * self.team_size)

    @property
    def enemies(self) -> range:
        other = 1 - self.team
        return range(other * self.team_size, (other + 1) * self.team_size)


class AgentError(Exception):
    """An agent did not load, stopped, or answered too late."""


def find_agent(name: str) -> Path:
    """Finds an agent by folder path, or by name below ./agents."""
    for folder in (Path(name), Path("agents") / name):
        if (folder / "agent.py").is_file():
            return folder.resolve()
    raise AgentError(f"no agent.py in {name} or agents/{name}")


def load_agent_class(folder: Path):
    # The folder is importable, so an agent can have more modules beside agent.py.
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("agent", folder / "agent.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["agent"] = module
    spec.loader.exec_module(module)
    return module.Agent


class AgentProcess:
    """Runs one agent in its own process, so that it cannot affect the match or its opponent."""

    def __init__(self, folder: Path, team: int, team_size: int, map_name: str, seed: int):
        self.name = folder.name
        self.team_size = team_size
        self.calls = 0
        self.seconds = 0.0
        self.waiting = False
        self._reply_size = _TIME.size + ctypes.sizeof(Input) * team_size
        self._buffer = b""
        environment = os.environ | {
            "PYTHONPATH": os.pathsep.join(p or os.getcwd() for p in sys.path),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        setup = json.dumps(
            {"folder": str(folder), "team": team, "team_size": team_size, "map": map_name, "seed": seed}
        )
        self._process = subprocess.Popen(
            [sys.executable, "-m", "arena.worker", setup],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=environment,
            start_new_session=True,  # Ctrl+C goes to the arena, which then closes the agents
        )
        self._waiting_for_start = True

    def wait_until_ready(self) -> None:
        if self._waiting_for_start:
            self._read(1, START_TIMEOUT)
            self._waiting_for_start = False

    def send(self, state: State) -> None:
        try:
            self._process.stdin.write(state)
            self._process.stdin.flush()
        except BrokenPipeError:
            raise self._stopped() from None
        self.waiting = True

    def receive(self, timeout: float) -> bytes | None:
        """Returns the inputs of the team, or None when the agent is still busy."""
        reply = self._read(self._reply_size, timeout, required=False)
        if reply is None:
            return None
        self.waiting = False
        self.calls += 1
        self.seconds += _TIME.unpack_from(reply)[0]
        return reply[_TIME.size :]

    @property
    def mean_milliseconds(self) -> float:
        return 1000 * self.seconds / max(self.calls, 1)

    def close(self) -> None:
        with contextlib.suppress(BrokenPipeError):
            self._process.stdin.close()
        try:
            self._process.wait(1)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        self._process.stdout.close()

    def _stopped(self) -> AgentError:
        return AgentError(f"agent {self.name} stopped; its error is in the output above")

    def _read(self, size: int, timeout: float, required: bool = True) -> bytes | None:
        deadline = time.monotonic() + timeout
        descriptor = self._process.stdout.fileno()
        while len(self._buffer) < size:
            left = max(0.0, deadline - time.monotonic())
            if not select.select([descriptor], [], [], left)[0]:
                if required:
                    raise AgentError(f"agent {self.name} did not answer in {timeout:g} s")
                return None
            data = os.read(descriptor, size - len(self._buffer))
            if not data:
                raise self._stopped()
            self._buffer += data
        reply, self._buffer = self._buffer, b""
        return reply
