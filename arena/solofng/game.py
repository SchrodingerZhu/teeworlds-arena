"""Matches of solofng. Each agent controls one player."""

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .. import live
from ..agent import AgentGroup, AgentProcess
from ..game import TICK_TIMEOUT, Game, note_for
from ..types import TICKS_PER_SECOND
from . import native
from .map import Map
from .match import Match
from .types import MAX_PLAYERS


@dataclass
class Seat:
    """Result of one agent."""

    name: str
    score: int
    kills: int
    deaths: int
    milliseconds: float
    error: str | None = None
    place: int = 0


@dataclass
class Result:
    seats: list[Seat]

    @property
    def error(self) -> str | None:
        return "; ".join(seat.error for seat in self.seats if seat.error) or None


def _rank(seats: list[Seat]) -> None:
    """Sets the places. Agents with the same score share a place, and failed agents are last."""

    def key(seat):
        return seat.error is None, seat.score if seat.error is None else 0

    for seat in seats:
        seat.place = 1 + sum(key(other) > key(seat) for other in seats)


def _player_names(agents: tuple[Path, ...]) -> list[str]:
    """Names for the server. Agents that play more than once get a number."""
    names = [path.name for path in agents]
    return [
        f"{name[:12]} {names[: i + 1].count(name)}" if names.count(name) > 1 else name[:15]
        for i, name in enumerate(names)
    ]


@dataclass(frozen=True)
class SoloFng(Game):
    name = "solofng"
    default_map = "ctf5_solofng"

    def _start(self, agents, map_name: str, seed: int) -> AgentGroup:
        return AgentGroup(
            [
                AgentProcess(path, self.name, map_name, seed, 1, player=player, num_players=len(agents))
                for player, path in enumerate(agents)
            ]
        )

    def check_agents(self, count):
        if not 2 <= count <= MAX_PLAYERS:
            raise ValueError(f"a match of solofng needs from 2 to {MAX_PLAYERS} agents")

    def schedule(self, agents, maps, games):
        for map_name in maps:
            for game in range(games):
                # Each order is also played in reverse with the same seed, so that no agent is ahead of another more often.
                seed, is_reversed = divmod(game, 2)
                first = seed % len(agents)
                order = (*agents[first:], *agents[:first])
                yield order[::-1] if is_reversed else order, map_name, seed

    def play(self, agents, map_name, seconds, seed):
        """An agent that fails gets the last place. The others play on."""
        with (
            closing(Match(Map(map_name), len(agents), seed, seconds * TICKS_PER_SECOND)) as match,
            closing(self._start(agents, map_name, seed)) as group,
        ):
            group.wait_until_ready()
            while match.state.ticks_left > 0 and len(group.errors) < len(agents):
                group.play_turn(match.state, match.inputs, TICK_TIMEOUT)
                match.step()
            players = match.state.players
        seats = [
            Seat(path.name, p.score, p.kills, p.deaths, process.mean_milliseconds, group.errors.get(p.id))
            for path, p, process in zip(agents, players, group.processes)
        ]
        _rank(seats)
        return Result(seats)

    def describe(self, result):
        line = ", ".join(f"{s.name} {s.score}" for s in sorted(result.seats, key=lambda s: s.place))
        return f"{line}  {result.error}" if result.error else line

    def table(self, matches):
        seats = defaultdict(list)
        for agents, result in matches:
            for path, seat in zip(agents, result.seats):
                seats[path].append(seat)

        def mean(path, field):
            return sum(getattr(seat, field) for seat in seats[path]) / len(seats[path])

        lines = [f"{'agent':20} {'first':>6} {'place':>6} {'score':>7} {'kills':>6} {'deaths':>7} {'ms/tick':>8}"]
        for path in sorted(seats, key=lambda p: (mean(p, "place"), -mean(p, "score"))):
            first = sum(seat.place == 1 for seat in seats[path])
            slowest = max(seat.milliseconds for seat in seats[path])
            lines.append(
                f"{path.name:20} {first:6} {mean(path, 'place'):6.1f} {mean(path, 'score'):7.1f} "
                f"{mean(path, 'kills'):6.1f} {mean(path, 'deaths'):7.1f} {slowest:8.2f}{note_for(slowest)}"
            )
        return [*lines, "place, score, kills, and deaths are means for each match"]

    def live(self, agents, map_name, minutes, port, run_dir, record, watch, seed):
        def serve(before_tick):
            return native.library().arena_live_run(
                native.server_data_dir().encode(),
                str(run_dir.resolve()).encode(),
                map_name.encode(),
                len(agents),
                seed,
                port,
                minutes,
                live.strings(_player_names(agents)),
                live.strings([path.name[:11] for path in agents]),
                record,
                native.TICK_CALLBACK(before_tick),
                None,
            )

        with closing(self._start(agents, map_name, seed)) as group:
            return live.run(group, len(agents), f"127.0.0.1:{port}", run_dir, watch, serve)
