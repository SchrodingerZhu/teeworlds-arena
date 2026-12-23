"""Matches without a network server, as fast as the agents allow."""

from ..types import Input
from . import native
from .map import Map
from .types import State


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
