"""Matches of capture the flag between two agents."""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from .. import live
from ..agent import AgentGroup, AgentProcess
from ..game import TICK_TIMEOUT, Game, note_for
from ..types import TICKS_PER_SECOND
from . import native
from .map import Map
from .match import Match
from .types import Player


@dataclass
class Result:
    names: tuple[str, str]
    captures: tuple[int, int] = (0, 0)
    score: tuple[int, int] = (0, 0)
    milliseconds: tuple[float, float] = (0.0, 0.0)
    players: list[Player] = field(default_factory=list)
    error: str | None = None
    winner: int | None = None  # None is a draw


@dataclass(frozen=True)
class CaptureTheFlag(Game):
    team_size: int = 3

    name = "ctf"
    default_map = "ctf1"

    def _start(self, agents, map_name: str, seed: int) -> AgentGroup:
        return AgentGroup(
            [
                AgentProcess(path, self.name, map_name, seed, self.team_size, team=team, team_size=self.team_size)
                for team, path in enumerate(agents)
            ]
        )

    def check_agents(self, count):
        if count != 2:
            raise ValueError("a match of ctf needs two agents, one for each team")

    def schedule(self, agents, maps, games):
        for map_name in maps:
            for game in range(games):
                yield tuple(reversed(agents)) if game % 2 else tuple(agents), map_name, game // 2

    def play(self, agents, map_name, seconds, seed):
        """An agent that fails loses the match."""
        result = Result((agents[0].name, agents[1].name))
        with (
            closing(Match(Map(map_name), self.team_size, seed, seconds * TICKS_PER_SECOND)) as match,
            closing(self._start(agents, map_name, seed)) as group,
        ):
            group.wait_until_ready()
            while match.state.ticks_left > 0 and not group.errors:
                group.play_turn(match.state, match.inputs, TICK_TIMEOUT)
                match.step()
            state = match.state
        result.milliseconds = tuple(p.mean_milliseconds for p in group.processes)
        if group.errors:
            failed, result.error = next(iter(group.errors.items()))
            result.winner = 1 - failed
            return result

        captures = [0, 0]
        for player in state.players:
            captures[player.team] += player.flag_captures
        result.captures = tuple(captures)
        result.score = tuple(state.score)
        result.players = state.players
        if state.score[0] != state.score[1]:
            result.winner = int(state.score[1] > state.score[0])
        return result

    def describe(self, result):
        red, blue = result.names
        line = f"{red} {result.score[0]} - {result.score[1]} {blue}"
        line += f"  (captures {result.captures[0]} - {result.captures[1]})"
        return f"{line}  {result.error}" if result.error else line

    def table(self, matches):
        points = defaultdict(lambda: [0, 0, 0])
        captures = defaultdict(int)
        slowest = defaultdict(float)
        for agents, result in matches:
            for team, path in enumerate(agents):
                outcome = 1 if result.winner is None else 0 if result.winner == team else 2
                points[path][outcome] += 1
                captures[path] += result.captures[team] - result.captures[1 - team]
                slowest[path] = max(slowest[path], result.milliseconds[team])

        lines = [f"{'agent':20} {'win':>4} {'draw':>4} {'loss':>4} {'captures +/-':>13} {'ms/tick':>8}"]
        for path in sorted(points, key=lambda p: (points[p][0] - points[p][2], captures[p]), reverse=True):
            win, draw, loss = points[path]
            lines.append(
                f"{path.name:20} {win:4} {draw:4} {loss:4} {captures[path]:+13} "
                f"{slowest[path]:8.2f}{note_for(slowest[path])}"
            )
        return lines

    def live(self, agents, map_name, minutes, port, run_dir, record, watch, seed):
        names = [f"{path.name[:13]} {i + 1}" for path in agents for i in range(self.team_size)]
        clans = [path.name[:11] for path in agents for _ in range(self.team_size)]

        def serve(before_tick):
            return native.library().arena_live_run(
                native.data_dir().encode(),
                str(run_dir.resolve()).encode(),
                map_name.encode(),
                self.team_size,
                port,
                minutes,
                live.strings(names),
                live.strings(clans),
                record,
                native.TICK_CALLBACK(before_tick),
                None,
            )

        with closing(self._start(agents, map_name, seed)) as group:
            return live.run(group, len(names), f"tw-0.7+udp://127.0.0.1:{port}", run_dir, watch, serve)
