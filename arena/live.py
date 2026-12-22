"""Real-time matches on a network server that DDNet and Teeworlds clients can join."""

import ctypes
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import native
from .agent import AgentError, AgentProcess
from .types import Input

# Each server tick lasts 20 ms. An agent that is later keeps its last inputs.
ANSWER_SECONDS = 0.012


def run(
    agents: tuple[Path, Path],
    map_name: str,
    team_size: int,
    minutes: int,
    port: int,
    run_dir: Path,
    record: bool,
    watch: bool,
    seed: int,
) -> int:
    (run_dir / "demos" / "auto").mkdir(parents=True, exist_ok=True)
    processes = [AgentProcess(path, team, team_size, map_name, seed) for team, path in enumerate(agents)]
    size = ctypes.sizeof(Input) * team_size
    address = f"tw-0.7+udp://127.0.0.1:{port}"
    viewer = None
    failure = None
    stopped = False

    def before_tick(state, inputs, _):
        nonlocal failure
        if stopped:
            return 0
        # An exception cannot pass through the server, so it is kept for the caller.
        try:
            if state.contents.paused:
                return 1
            deadline = time.monotonic() + ANSWER_SECONDS
            for process in processes:
                if not process.waiting:
                    process.send(state.contents)
            for team, process in enumerate(processes):
                reply = process.receive(max(0.0, deadline - time.monotonic()))
                if reply is not None:
                    ctypes.memmove(ctypes.addressof(inputs.contents) + team * size, reply, size)
            return 1
        except Exception as error:
            failure = error
            return 0

    def stop(*_):
        nonlocal stopped
        stopped = True

    try:
        for process in processes:
            process.wait_until_ready()
        if watch:
            viewer = _start_viewer(address)
        print(f"Connect with DDNet: DDNet 'connect {address}'", flush=True)

        # An exception raised here would be lost between two callbacks, so set a flag.
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, stop)

        labels = [f"{path.name[:13]} {i + 1}" for path in agents for i in range(team_size)]
        clans = [path.name[:11] for path in agents for _ in range(team_size)]
        strings = ctypes.c_char_p * len(labels)
        status = native.library().arena_live_run(
            native.data_dir().encode(),
            str(run_dir.resolve()).encode(),
            map_name.encode(),
            team_size,
            port,
            minutes,
            strings(*(s.encode() for s in labels)),
            strings(*(s.encode() for s in clans)),
            record,
            native.TICK_CALLBACK(before_tick),
            None,
        )
    finally:
        for process in processes:
            process.close()
        if viewer:
            viewer.terminate()
    if failure:
        raise failure
    if status != 0:
        raise AgentError(f"the server did not start; is port {port} in use?")
    return 0


def _start_viewer(address: str) -> subprocess.Popen | None:
    client = shutil.which("DDNet")
    if not client:
        print("DDNet is not installed, so no window opens.", file=sys.stderr)
        return None
    return subprocess.Popen([client, f"connect {address}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
