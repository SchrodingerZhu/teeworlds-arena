"""Process that hosts one agent. AgentProcess starts it."""

import ctypes
import json
import os
import sys
import time
from pathlib import Path

from .agent import _TIME, Context, load_agent_class
from .map import Map
from .types import Input, State


def main() -> None:
    setup = json.loads(sys.argv[1])
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # output of the agent must not mix with its replies

    context = Context(setup["team"], setup["team_size"], Map(setup["map"]), setup["seed"])
    agent = load_agent_class(Path(setup["folder"]))(context)
    replies.write(b"R")
    replies.flush()

    state = State()
    requests = sys.stdin.buffer
    while requests.readinto(state) == ctypes.sizeof(State):
        start = time.perf_counter()
        inputs = list(agent.act(state))
        elapsed = time.perf_counter() - start
        if len(inputs) != context.team_size:
            raise ValueError(f"act() returned {len(inputs)} inputs for {context.team_size} players")
        replies.write(_TIME.pack(elapsed))
        replies.write((Input * context.team_size)(*inputs))
        replies.flush()


if __name__ == "__main__":
    main()
