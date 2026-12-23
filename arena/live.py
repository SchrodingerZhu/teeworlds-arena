"""Real-time matches on a network server that DDNet can join."""

import ctypes
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from .agent import AgentError, AgentGroup
from .types import Input

# Each server tick lasts 20 ms. An agent that is later keeps its last inputs.
ANSWER_SECONDS = 0.012


def strings(values: list[str]) -> ctypes.Array:
    return (ctypes.c_char_p * len(values))(*(value.encode() for value in values))


def run(
    group: AgentGroup,
    num_players: int,
    address: str,
    run_dir: Path,
    watch: bool,
    serve: Callable[[Callable], int],
) -> int:
    """Calls `serve` with a function that the server must call before each tick."""
    # The Teeworlds server records in the first folder, and the DDNet server in the second.
    (run_dir / "demos" / "auto" / "server").mkdir(parents=True, exist_ok=True)
    viewer = None
    failure = None
    stopped = False

    def before_tick(state, inputs, _):
        nonlocal failure
        if stopped:
            return 0
        # An exception cannot pass through the server, so it is kept for the caller.
        try:
            if not state.contents.paused:
                array = ctypes.cast(inputs, ctypes.POINTER(Input * num_players)).contents
                group.play_live_turn(state.contents, array, ANSWER_SECONDS)
            return 1
        except Exception as error:
            failure = error
            return 0

    def stop(*_):
        nonlocal stopped
        stopped = True

    group.wait_until_ready()
    if group.errors:
        raise AgentError("; ".join(group.errors.values()))
    try:
        if watch:
            viewer = _start_viewer(address)
        print(f"Connect with DDNet: DDNet 'connect {address}'", flush=True)

        # An exception raised here would be lost between two callbacks, so set a flag.
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, stop)
        status = serve(before_tick)
    finally:
        if viewer:
            viewer.terminate()
    if failure:
        raise failure
    if status != 0:
        raise AgentError("the server did not start; is the port in use?")
    return 0


def _start_viewer(address: str) -> subprocess.Popen | None:
    client = shutil.which("DDNet")
    if not client:
        print("DDNet is not installed, so no window opens.", file=sys.stderr)
        return None
    return subprocess.Popen([client, f"connect {address}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
