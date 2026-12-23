"""Process that hosts one agent. AgentProcess starts it."""

import ctypes
import importlib
import json
import os
import sys
import time
from pathlib import Path

from .agent import _TIME, load_agent_class
from .types import Input


def main() -> None:
    setup = json.loads(sys.argv[1])
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # output of the agent must not mix with its replies

    game = importlib.import_module(f"arena.{setup['game']}")
    context = game.Context(map=game.Map(setup["map"]), seed=setup["seed"], **setup["seat"])
    agent = load_agent_class(Path(setup["folder"]))(context)
    replies.write(b"R")
    replies.flush()

    num_inputs = setup["num_inputs"]
    state = game.State()
    requests = sys.stdin.buffer
    while requests.readinto(state) == ctypes.sizeof(state):
        start = time.perf_counter()
        answer = agent.act(state)
        elapsed = time.perf_counter() - start
        inputs = [answer] if isinstance(answer, Input) else list(answer)
        if len(inputs) != num_inputs:
            raise ValueError(f"act() returned {len(inputs)} inputs for {num_inputs} players")
        replies.write(_TIME.pack(elapsed))
        replies.write((Input * num_inputs)(*inputs))
        replies.flush()


if __name__ == "__main__":
    main()
