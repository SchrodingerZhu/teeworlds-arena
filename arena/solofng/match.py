"""Matches without a network server, as fast as the agents allow."""

from tempfile import TemporaryDirectory

from ..types import Input
from . import native
from .map import Map
from .types import MAX_PLAYERS, State


class Match:
    """The game itself. Use it as a building block for your own training loop.

    A process can have one open match at a time. Use more processes for more matches.
    """

    def __init__(self, map: Map, num_players: int, seed: int, ticks: int):
        if not 2 <= num_players <= MAX_PLAYERS:
            raise ValueError(f"solofng needs from 2 to {MAX_PLAYERS} players")
        self._lib = native.library()
        self.inputs = (Input * num_players)()
        self.state = State()
        self._run_dir = TemporaryDirectory(prefix="arena-")
        self._handle = self._lib.arena_match_create(
            native.server_data_dir().encode(), self._run_dir.name.encode(), map.name.encode(), num_players, seed, ticks
        )
        if not self._handle:
            self._run_dir.cleanup()
            raise RuntimeError("close the other match first; a process can have only one")
        self._lib.arena_match_state(self._handle, self.state)

    def step(self) -> State:
        """Applies `inputs` for one tick."""
        self._lib.arena_match_step(self._handle, self.inputs)
        self._lib.arena_match_state(self._handle, self.state)
        return self.state

    def close(self) -> None:
        self._lib.arena_match_destroy(self._handle)
        self._handle = None
        self._run_dir.cleanup()
