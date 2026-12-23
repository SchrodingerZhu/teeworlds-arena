"""What an agent knows before a match of solofng starts."""

from dataclasses import dataclass

from .map import Map


@dataclass(frozen=True)
class Context:
    player: int
    num_players: int
    map: Map
    seed: int

    @property
    def enemies(self) -> list[int]:
        """Indices of all other players in `State.players`."""
        return [i for i in range(self.num_players) if i != self.player]
