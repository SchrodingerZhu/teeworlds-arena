"""Agent folders and the processes that run the agents."""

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
from pathlib import Path

from .types import Input

START_TIMEOUT = 60.0
_TIME = struct.Struct("d")


class AgentError(Exception):
    """An agent did not load, stopped, or answered too late."""


def find_agent(game: str, name: str) -> Path:
    """Finds an agent by folder path, or by name below ./agents/<game>."""
    for folder in (Path(name), Path("agents") / game / name):
        if (folder / "agent.py").is_file():
            return folder.resolve()
    raise AgentError(f"no agent.py in {name} or agents/{game}/{name}")


def load_agent_class(folder: Path):
    # The folder is importable, so an agent can have more modules beside agent.py.
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("agent", folder / "agent.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["agent"] = module
    spec.loader.exec_module(module)
    return module.Agent


class AgentProcess:
    """Runs one agent in its own process, so that it cannot affect the match or its opponents."""

    def __init__(self, folder: Path, game: str, map_name: str, seed: int, num_inputs: int, **seat):
        """`seat` contains the fields of the game's `Context` that differ between agents."""
        self.name = folder.name
        self.calls = 0
        self.seconds = 0.0
        self.waiting = False
        self._reply_size = _TIME.size + ctypes.sizeof(Input) * num_inputs
        self._buffer = b""
        environment = os.environ | {
            "PYTHONPATH": os.pathsep.join(p or os.getcwd() for p in sys.path),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        setup = json.dumps(
            {
                "folder": str(folder),
                "game": game,
                "map": map_name,
                "seed": seed,
                "num_inputs": num_inputs,
                "seat": seat,
            }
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

    def send(self, state: ctypes.Structure) -> None:
        try:
            self._process.stdin.write(state)
            self._process.stdin.flush()
        except BrokenPipeError:
            raise self._stopped() from None
        self.waiting = True

    def receive(self, timeout: float) -> bytes | None:
        """Returns the inputs of the agent, or None when the agent is still busy."""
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


class AgentGroup:
    """The agents of one match. Their inputs follow each other in one array."""

    def __init__(self, processes: list[AgentProcess]):
        self.processes = processes
        #: Errors of the agents that failed, by position. These agents get no more turns.
        self.errors: dict[int, str] = {}

    def _for_each(self, action) -> None:
        for index, process in enumerate(self.processes):
            if index not in self.errors:
                try:
                    action(index, process)
                except AgentError as error:
                    self.errors[index] = str(error)

    def wait_until_ready(self) -> None:
        self._for_each(lambda _, process: process.wait_until_ready())

    def play_turn(self, state: ctypes.Structure, inputs: ctypes.Array, timeout: float) -> None:
        """Waits for all agents. A late agent fails, and the players of a failed agent stop."""
        size = ctypes.sizeof(inputs) // len(self.processes)

        def receive(index, process):
            reply = process.receive(timeout)
            if reply is None:
                raise AgentError(f"agent {process.name} did not answer in {timeout:g} s")
            ctypes.memmove(ctypes.addressof(inputs) + index * size, reply, size)

        self._for_each(lambda _, process: process.send(state))
        self._for_each(receive)
        for index in self.errors:
            ctypes.memset(ctypes.addressof(inputs) + index * size, 0, size)

    def play_live_turn(self, state: ctypes.Structure, inputs: ctypes.Array, timeout: float) -> None:
        """Gives all agents together `timeout` seconds. A late agent keeps its last inputs."""
        size = ctypes.sizeof(inputs) // len(self.processes)
        deadline = time.monotonic() + timeout
        for process in self.processes:
            if not process.waiting:
                process.send(state)
        for index, process in enumerate(self.processes):
            reply = process.receive(max(0.0, deadline - time.monotonic()))
            if reply is not None:
                ctypes.memmove(ctypes.addressof(inputs) + index * size, reply, size)

    def close(self) -> None:
        for process in self.processes:
            process.close()
