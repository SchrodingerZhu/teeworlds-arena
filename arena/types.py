"""Values that all games share. The layout matches native/common/common.h."""

from ctypes import Structure, c_float, c_int32
from enum import IntEnum

TICKS_PER_SECOND = 50


class Weapon(IntEnum):
    NONE = 0
    HAMMER = 1
    GUN = 2
    SHOTGUN = 3
    GRENADE = 4
    LASER = 5
    NINJA = 6


class HookState(IntEnum):
    IDLE = 0
    FLYING = 1
    ATTACHED = 2
    RETRACTED = 3


class Input(Structure):
    """What one player does until the next call.

    direction: -1 left, 0 stop, 1 right.
    jump: hold to jump. Release before the second jump in the air.
    hook: hold to throw and keep the hook. Release to let go.
    fire: hold to keep firing.
    weapon: Weapon to change to, or Weapon.NONE to keep the current one.
    aim_x, aim_y: aim direction from the player, for weapons and for the hook.
    """

    _fields_ = [
        ("direction", c_int32),
        ("jump", c_int32),
        ("hook", c_int32),
        ("fire", c_int32),
        ("weapon", c_int32),
        ("aim_x", c_float),
        ("aim_y", c_float),
    ]
