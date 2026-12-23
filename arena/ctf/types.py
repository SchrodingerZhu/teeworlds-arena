"""Game state of capture the flag. The layout matches native/ctf/arena.h."""

from ctypes import Structure, c_float, c_int32
from enum import IntEnum

from ..types import Weapon

MAX_PLAYERS = 16
MAX_PICKUPS = 128
MAX_PROJECTILES = 128
RED = 0
BLUE = 1


class FlagStatus(IntEnum):
    AT_STAND = 0
    CARRIED = 1
    DROPPED = 2


class PickupType(IntEnum):
    HEALTH = 0
    ARMOR = 1
    GRENADE = 2
    SHOTGUN = 3
    LASER = 4
    NINJA = 5
    GUN = 6
    HAMMER = 7


class Tile(IntEnum):
    EMPTY = 0
    SOLID = 1
    DEATH = 2
    UNHOOKABLE = 3


class Player(Structure):
    _fields_ = [
        ("id", c_int32),
        ("team", c_int32),
        ("alive", c_int32),
        ("x", c_float),
        ("y", c_float),
        ("vx", c_float),
        ("vy", c_float),
        ("aim_x", c_float),
        ("aim_y", c_float),
        ("health", c_int32),
        ("armor", c_int32),
        ("weapon", c_int32),
        ("has_weapon", c_int32 * len(Weapon)),
        ("ammo", c_int32 * len(Weapon)),
        ("reload_ticks", c_int32),
        ("grounded", c_int32),
        ("air_jump_used", c_int32),
        ("hook_state", c_int32),
        ("hook_x", c_float),
        ("hook_y", c_float),
        ("hooked_player", c_int32),
        ("score", c_int32),
        ("kills", c_int32),
        ("deaths", c_int32),
        ("damage_dealt", c_int32),
        ("damage_taken", c_int32),
        ("flag_grabs", c_int32),
        ("flag_returns", c_int32),
        ("flag_captures", c_int32),
    ]


class Flag(Structure):
    _fields_ = [
        ("x", c_float),
        ("y", c_float),
        ("stand_x", c_float),
        ("stand_y", c_float),
        ("status", c_int32),
        ("carrier", c_int32),
        ("return_ticks", c_int32),
    ]


class Pickup(Structure):
    _fields_ = [
        ("x", c_float),
        ("y", c_float),
        ("type", c_int32),
        ("available", c_int32),
        ("respawn_ticks", c_int32),
    ]


class Projectile(Structure):
    _fields_ = [
        ("x", c_float),
        ("y", c_float),
        ("vx", c_float),
        ("vy", c_float),
        ("weapon", c_int32),
        ("team", c_int32),
    ]


class State(Structure):
    _fields_ = [
        ("tick", c_int32),
        ("ticks_left", c_int32),
        ("paused", c_int32),
        ("score", c_int32 * 2),
        ("num_players", c_int32),
        ("num_pickups", c_int32),
        ("num_projectiles", c_int32),
        ("_players", Player * MAX_PLAYERS),
        ("flags", Flag * 2),
        ("_pickups", Pickup * MAX_PICKUPS),
        ("_projectiles", Projectile * MAX_PROJECTILES),
    ]

    @property
    def players(self) -> list[Player]:
        return self._players[: self.num_players]

    @property
    def pickups(self) -> list[Pickup]:
        return self._pickups[: self.num_pickups]

    @property
    def projectiles(self) -> list[Projectile]:
        return self._projectiles[: self.num_projectiles]
