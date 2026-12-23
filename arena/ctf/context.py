"""What an agent knows before a match of capture the flag starts."""

from dataclasses import dataclass

from .map import Map


@dataclass(frozen=True)
class Context:
    team: int
    team_size: int
    map: Map
    seed: int

    @property
    def players(self) -> range:
        """Indices of your players in `State.players`."""
        return range(self.team * self.team_size, (self.team + 1) * self.team_size)

    @property
    def enemies(self) -> range:
        other = 1 - self.team
        return range(other * self.team_size, (other + 1) * self.team_size)
