"""What the command line needs from a game."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

TICK_TIMEOUT = 1.0
SLOW_MILLISECONDS = 8.0


class Game(ABC):
    #: Module below `arena` and folder below `agents`.
    name: str
    default_map: str

    @abstractmethod
    def check_agents(self, count: int) -> None:
        """Raises ValueError if a match cannot have this number of agents."""

    @abstractmethod
    def schedule(self, agents: list[Path], maps: list[str], games: int) -> Iterator[tuple[tuple[Path, ...], str, int]]:
        """Yields (agents, map, seed) for repeated matches. The agents change places between the games."""

    @abstractmethod
    def play(self, agents: tuple[Path, ...], map_name: str, seconds: int, seed: int):
        """Plays one match without a network server and returns its result."""

    @abstractmethod
    def describe(self, result) -> str:
        """One line about a result."""

    @abstractmethod
    def table(self, matches: list[tuple[tuple[Path, ...], object]]) -> list[str]:
        """Lines that compare the agents after all matches."""

    @abstractmethod
    def live(
        self,
        agents: tuple[Path, ...],
        map_name: str,
        minutes: int,
        port: int,
        run_dir: Path,
        record: bool,
        watch: bool,
        seed: int,
    ) -> int:
        """Runs a server in real time until the user stops it."""


def note_for(milliseconds: float) -> str:
    return "  too slow for live games" if milliseconds > SLOW_MILLISECONDS else ""
