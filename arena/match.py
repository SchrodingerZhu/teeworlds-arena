"""Matches without a network server, as fast as the agents allow."""

import ctypes
from contextlib import closing
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from . import native
from .agent import AgentError, AgentProcess
from .map import Map
from .types import TICKS_PER_SECOND, Input, Player, State

TICK_TIMEOUT = 1.0


@dataclass
class Result:
    names: tuple[str, str]
    captures: tuple[int, int] = (0, 0)
    score: tuple[int, int] = (0, 0)
    milliseconds: tuple[float, float] = (0.0, 0.0)
    players: list[Player] = field(default_factory=list)
    error: str | None = None
    winner: int | None = None  # None is a draw


class Match:
    """The game itself. Use it as a building block for your own training loop."""

    def __init__(self, map: Map, team_size: int, seed: int, ticks: int):
        self._lib = native.library()
        self._map = map
        self.inputs = (Input * (team_size * 2))()
        self.state = State()
        self._handle = self._lib.arena_match_create(map.handle, team_size, seed, ticks)
        if not self._handle:
            raise ValueError("team size must be from 1 to 8")
        self._lib.arena_match_state(self._handle, self.state)

    def step(self) -> State:
        """Applies `inputs` for one tick."""
        self._lib.arena_match_step(self._handle, self.inputs)
        self._lib.arena_match_state(self._handle, self.state)
        return self.state

    def close(self) -> None:
        self._lib.arena_match_destroy(self._handle)
        self._handle = None


def play(agents: tuple[Path, Path], map_name: str, team_size: int, seconds: int, seed: int) -> Result:
    """Plays one match. An agent that fails loses the match."""
    result = Result((agents[0].name, agents[1].name))
    ticks = seconds * TICKS_PER_SECOND
    processes = [AgentProcess(path, team, team_size, map_name, seed) for team, path in enumerate(agents)]
    failed = None
    try:
        for failed, process in enumerate(processes):
            process.wait_until_ready()
        with closing(Match(Map(map_name), team_size, seed, ticks)) as match:
            size = ctypes.sizeof(Input) * team_size
            while match.state.ticks_left > 0:
                for failed, process in enumerate(processes):
                    process.send(match.state)
                for failed, process in enumerate(processes):
                    reply = process.receive(TICK_TIMEOUT)
                    if reply is None:
                        raise AgentError(f"agent {process.name} did not answer in {TICK_TIMEOUT:g} s")
                    ctypes.memmove(ctypes.byref(match.inputs, failed * size), reply, size)
                match.step()
            state = match.state
        captures = [0, 0]
        for player in state.players:
            captures[player.team] += player.flag_captures
        result.captures = tuple(captures)
        result.score = tuple(state.score)
        result.players = state.players
        if state.score[0] != state.score[1]:
            result.winner = int(state.score[1] > state.score[0])
    except AgentError as error:
        result.error = str(error)
        result.winner = 1 - failed
    finally:
        for process in processes:
            process.close()
    result.milliseconds = tuple(p.mean_milliseconds for p in processes)
    return result


def schedule(agents: list[Path], maps: list[str], games: int):
    """Yields (red, blue, map, seed). Each pair changes sides after every game."""
    for first, second in combinations(agents, 2):
        for map_name in maps:
            for game in range(games):
                pair = (second, first) if game % 2 else (first, second)
                yield pair, map_name, game // 2
