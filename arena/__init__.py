"""Team capture-the-flag arena. Agents need only the names exported here."""

from .agent import Context
from .map import Map
from .types import (
    BLUE,
    RED,
    TICKS_PER_SECOND,
    FlagStatus,
    HookState,
    Input,
    PickupType,
    State,
    Tile,
    Weapon,
)

__all__ = [
    "BLUE",
    "RED",
    "TICKS_PER_SECOND",
    "Context",
    "FlagStatus",
    "HookState",
    "Input",
    "Map",
    "PickupType",
    "State",
    "Tile",
    "Weapon",
]
