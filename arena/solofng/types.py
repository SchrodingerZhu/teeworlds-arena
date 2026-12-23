"""Game state of solofng. The layout matches native/solofng/arena.h."""

from ctypes import Structure, c_float, c_int32
from enum import IntEnum

from ..types import Weapon

MAX_PLAYERS = 16


class Tile(IntEnum):
    EMPTY = 0
    SOLID = 1
    DEATH = 2
    UNHOOKABLE = 3
    SPIKE = 4
    GOLD_SPIKE = 5
    GREEN_SPIKE = 6
    PURPLE_SPIKE = 7
    TEAM_SPIKE = 8


#: Points for the last player that touched a frozen player before it hits the spikes.
SPIKE_POINTS = {
    Tile.SPIKE: 3,
    Tile.TEAM_SPIKE: 5,
    Tile.GOLD_SPIKE: 6,
    Tile.GREEN_SPIKE: 8,
    Tile.PURPLE_SPIKE: 10,
}


class Player(Structure):
    _fields_ = [
        ("id", c_int32),
        ("alive", c_int32),
        ("x", c_float),
        ("y", c_float),
        ("vx", c_float),
        ("vy", c_float),
        ("aim_x", c_float),
        ("aim_y", c_float),
        ("frozen_ticks", c_int32),
        ("last_touched_by", c_int32),
        ("weapon", c_int32),
        ("reload_ticks", c_int32 * len(Weapon)),
        ("grounded", c_int32),
        ("air_jump_used", c_int32),
        ("hook_state", c_int32),
        ("hook_x", c_float),
        ("hook_y", c_float),
        ("hooked_player", c_int32),
        ("score", c_int32),
        ("kills", c_int32),
        ("deaths", c_int32),
    ]


class State(Structure):
    _fields_ = [
        ("tick", c_int32),
        ("ticks_left", c_int32),
        ("paused", c_int32),
        ("num_players", c_int32),
        ("_players", Player * MAX_PLAYERS),
    ]

    @property
    def players(self) -> list[Player]:
        return self._players[: self.num_players]
